"""End-to-end grounded RAG pipeline.

Stages: retrieve -> rerank -> refuse-check -> generate -> validate.

* **retrieve** -- call the hybrid retriever for candidate chunks.
* **rerank** -- score with the cross-encoder reranker, keep the top
  ``top_k_final`` chunks above ``refusal_threshold``.
* **refuse-check** -- if nothing was retrieved or the best rerank score is
  below ``refusal_threshold``, refuse without spending an LLM call.
* **generate** -- build the grounded prompt (untrusted context delimited by
  tags, numbered chunks) and call the LLM (blocking :meth:`invoke`).
* **validate** -- parse/validate ``[n]`` citations.  Invalid or missing
  citations are rejected; the user receives an explicit refusal instead.
* **deep mode** (off by default) -- one query rewrite before retrieval and
  one LLM faithfulness self-check after generation.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage

from rag_showoff.generation.citations import validate_citations
from rag_showoff.generation.llm import GroundedLLM
from rag_showoff.generation.prompt import (
    build_faithfulness_messages,
    build_messages,
    build_rewrite_messages,
    detect_language,
    normalize_language,
    refusal_text,
)
from rag_showoff.retrieval.rerank import Reranker, rerank_documents

DEFAULT_TOP_K_FINAL = 5
DEFAULT_REFUSAL_THRESHOLD = 0.5
DEFAULT_FAITHFULNESS_THRESHOLD = 0.5

_SCORE_RE = re.compile(r"(?<![\d.])([01](?:\.\d+)?|\.\d+)")


class RetrieverLike(Protocol):
    """Minimal retriever interface (satisfied by ``HybridRetriever``)."""

    def invoke(self, input: str) -> list[Document]: ...


@dataclass(frozen=True)
class Source:
    """A numbered context chunk used for generation."""

    index: int
    chunk_id: str | None
    doc_id: str | None
    title: str | None
    section_path: str | None
    page_start: int | None
    page_end: int | None
    source_url: str | None
    lang: str | None
    score: float
    text: str


@dataclass(frozen=True)
class PipelineResult:
    """Result of one grounded question-answering run."""

    question: str
    answer: str
    refused: bool
    refusal_reason: str | None
    citations: list[int]
    invalid_citations: list[int]
    citation_valid: bool
    sources: list[Source]
    rerank_scores: list[float]
    top_score: float | None
    language: str
    deep_mode: bool = False
    rewritten_query: str | None = None
    faithfulness_score: float | None = None
    raw_answer: str | None = None
    debug: dict[str, Any] = field(default_factory=dict)


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _message_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict):
            text = block.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "".join(parts)


def _sources(docs: Sequence[Document], scores: Sequence[float]) -> list[Source]:
    out: list[Source] = []
    for index, (doc, score) in enumerate(zip(docs, scores, strict=False), start=1):
        meta = doc.metadata
        out.append(
            Source(
                index=index,
                chunk_id=_optional_str(meta.get("chunk_id")),
                doc_id=_optional_str(meta.get("doc_id")),
                title=_optional_str(meta.get("title")),
                section_path=_optional_str(meta.get("section_path")),
                page_start=_optional_int(meta.get("page_start")),
                page_end=_optional_int(meta.get("page_end")),
                source_url=_optional_str(meta.get("source_url")),
                lang=_optional_str(meta.get("lang")),
                score=float(score),
                text=doc.page_content,
            )
        )
    return out


class RAGPipeline:
    """Retrieve -> rerank -> refuse-check -> generate -> validate."""

    def __init__(
        self,
        *,
        retriever: RetrieverLike,
        reranker: Reranker,
        llm: GroundedLLM,
        top_k_final: int = DEFAULT_TOP_K_FINAL,
        refusal_threshold: float = DEFAULT_REFUSAL_THRESHOLD,
        deep_mode: bool = False,
        faithfulness_threshold: float = DEFAULT_FAITHFULNESS_THRESHOLD,
    ) -> None:
        if top_k_final <= 0:
            raise ValueError("top_k_final must be positive")
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.top_k_final = top_k_final
        self.refusal_threshold = refusal_threshold
        self.deep_mode = deep_mode
        self.faithfulness_threshold = faithfulness_threshold

    def _refusal(
        self,
        *,
        question: str,
        lang: str,
        reason: str,
        citations: list[int] | None = None,
        invalid_citations: list[int] | None = None,
        citation_valid: bool = True,
        sources: list[Source] | None = None,
        rerank_scores: list[float] | None = None,
        top_score: float | None = None,
        deep: bool = False,
        rewritten_query: str | None = None,
        faithfulness_score: float | None = None,
        raw_answer: str | None = None,
        debug: dict[str, Any] | None = None,
    ) -> PipelineResult:
        return PipelineResult(
            question=question,
            answer=refusal_text(lang),
            refused=True,
            refusal_reason=reason,
            citations=citations or [],
            invalid_citations=invalid_citations or [],
            citation_valid=citation_valid,
            sources=sources or [],
            rerank_scores=rerank_scores or [],
            top_score=top_score,
            language=lang,
            deep_mode=deep,
            rewritten_query=rewritten_query,
            faithfulness_score=faithfulness_score,
            raw_answer=raw_answer,
            debug=debug or {},
        )

    def _rewrite_query(self, question: str) -> str:
        try:
            message = self.llm.invoke(build_rewrite_messages(question))
        except Exception:
            return question
        rewritten = _message_text(message).strip().strip('"').strip("'").strip()
        return rewritten or question

    def _faithfulness_check(
        self,
        question: str,
        answer: str,
        docs: Sequence[Document],
    ) -> float | None:
        try:
            message = self.llm.invoke(build_faithfulness_messages(question, answer, docs))
        except Exception:
            return None
        match = _SCORE_RE.search(_message_text(message))
        if match is None:
            return None
        value = float(match.group(1))
        return max(0.0, min(1.0, value))

    def run(
        self,
        question: str,
        *,
        lang: str | None = None,
        deep: bool | None = None,
    ) -> PipelineResult:
        """Answer ``question`` with grounded citations or an explicit refusal."""
        use_deep = self.deep_mode if deep is None else deep
        answer_lang = normalize_language(lang or detect_language(question))
        debug: dict[str, Any] = {}

        retrieval_query = question
        rewritten_query: str | None = None
        if use_deep:
            rewritten_query = self._rewrite_query(question)
            retrieval_query = rewritten_query
            debug["rewritten_query"] = rewritten_query

        # 1. Retrieve.
        docs = list(self.retriever.invoke(retrieval_query))
        debug["retrieved_count"] = len(docs)
        if not docs:
            return self._refusal(
                question=question,
                lang=answer_lang,
                reason="no_documents",
                deep=use_deep,
                rewritten_query=rewritten_query,
                debug=debug,
            )

        # 2. Rerank (filter to top_k_final, keep only >= threshold).
        kept_docs, scores = rerank_documents(
            self.reranker,
            question,
            docs,
            top_n=self.top_k_final,
            threshold=self.refusal_threshold,
        )
        top_score = max(scores) if scores else None
        debug["reranked_count"] = len(kept_docs)

        # 3. Refuse-check before spending an LLM call.
        if not kept_docs or top_score is None or top_score < self.refusal_threshold:
            return self._refusal(
                question=question,
                lang=answer_lang,
                reason="below_threshold",
                rerank_scores=scores,
                top_score=top_score,
                deep=use_deep,
                rewritten_query=rewritten_query,
                debug=debug,
            )

        sources = _sources(kept_docs, scores)

        # 4. Generate.
        messages = build_messages(question, kept_docs, lang=answer_lang)
        raw_answer = _message_text(self.llm.invoke(messages)).strip()

        # 5. Validate citations.
        validation = validate_citations(raw_answer, num_chunks=len(kept_docs))
        debug["citation_validation"] = {
            "valid": validation.valid,
            "reason": validation.reason,
            "citations": validation.citations,
            "invalid_citations": validation.invalid_citations,
            "is_refusal": validation.is_refusal,
        }
        if not validation.valid:
            return self._refusal(
                question=question,
                lang=answer_lang,
                reason=validation.reason or "invalid_citations",
                citations=validation.citations,
                invalid_citations=validation.invalid_citations,
                citation_valid=False,
                sources=sources,
                rerank_scores=scores,
                top_score=top_score,
                deep=use_deep,
                rewritten_query=rewritten_query,
                raw_answer=raw_answer,
                debug=debug,
            )

        if validation.is_refusal:
            return PipelineResult(
                question=question,
                answer=raw_answer,
                refused=True,
                refusal_reason="model_refusal",
                citations=validation.citations,
                invalid_citations=[],
                citation_valid=True,
                sources=sources,
                rerank_scores=scores,
                top_score=top_score,
                language=answer_lang,
                deep_mode=use_deep,
                rewritten_query=rewritten_query,
                faithfulness_score=None,
                raw_answer=raw_answer,
                debug=debug,
            )

        # 6. Optional deep-mode faithfulness self-check.
        faithfulness_score: float | None = None
        if use_deep:
            faithfulness_score = self._faithfulness_check(question, raw_answer, kept_docs)
            debug["faithfulness_score"] = faithfulness_score
            if faithfulness_score is not None and faithfulness_score < self.faithfulness_threshold:
                return self._refusal(
                    question=question,
                    lang=answer_lang,
                    reason="low_faithfulness",
                    citations=validation.citations,
                    citation_valid=False,
                    sources=sources,
                    rerank_scores=scores,
                    top_score=top_score,
                    deep=use_deep,
                    rewritten_query=rewritten_query,
                    faithfulness_score=faithfulness_score,
                    raw_answer=raw_answer,
                    debug=debug,
                )

        return PipelineResult(
            question=question,
            answer=raw_answer,
            refused=False,
            refusal_reason=None,
            citations=validation.citations,
            invalid_citations=[],
            citation_valid=True,
            sources=sources,
            rerank_scores=scores,
            top_score=top_score,
            language=answer_lang,
            deep_mode=use_deep,
            rewritten_query=rewritten_query,
            faithfulness_score=faithfulness_score,
            raw_answer=raw_answer,
            debug=debug,
        )
