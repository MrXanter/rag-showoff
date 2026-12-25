"""Reranker abstraction for the retrieval pipeline.

Wraps a cross-encoder-style reranker (Qwen3-Reranker-0.6B primary,
BAAI/bge-reranker-v2-m3 fallback) behind a small scorer interface so the
pipeline (3.4) can swap backends without changing retrieval logic.

Qwen3-Reranker-0.6B is a generative reranker (causal LM): each
(query, passage) pair is instruction-formatted and fed to the model; the
score is the sigmoid of the yes/no logit difference at the last position,
yielding a value in [0, 1] where higher = more relevant.

The embed/query functions are injected (not constructed here) so tests can
run CPU-only with deterministic stub scorers; no GPU or network is required
for unit tests.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import torch
from langchain_core.documents import Document
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

# Defaults mirror src/rag_showoff/config.py.
DEFAULT_RERANK_TOP_N = 5
DEFAULT_REFUSAL_THRESHOLD = 0.5


class Reranker(ABC):
    """Abstract scorer: given a query + passages, return relevance scores."""

    @abstractmethod
    def score(self, query: str, passages: list[str]) -> list[float]:
        """Return a relevance score in [0, 1] per passage (higher = better)."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        docs: list[Document],
        top_n: int = DEFAULT_RERANK_TOP_N,
    ) -> list[Document]:
        """Return the top_n docs reranked by relevance (descending score)."""


class StubReranker(Reranker):
    """Deterministic stub for tests: score = keyword-overlap ratio."""

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self._scores = scores or {}

    def score(self, query: str, passages: list[str]) -> list[float]:
        q_terms = set(query.lower().split())
        out: list[float] = []
        for p in passages:
            if p in self._scores:
                out.append(self._scores[p])
                continue
            p_terms = set(p.lower().split())
            if not p_terms:
                out.append(0.0)
            else:
                out.append(len(q_terms & p_terms) / max(len(p_terms), 1))
        return out

    def rerank(
        self,
        query: str,
        docs: list[Document],
        top_n: int = DEFAULT_RERANK_TOP_N,
    ) -> list[Document]:
        passages = [d.page_content for d in docs]
        scores = self.score(query, passages)
        scored = sorted(zip(scores, docs, strict=False), key=lambda t: t[0], reverse=True)
        return [d for _, d in scored[:top_n]]


class QwenReranker(Reranker):
    """Qwen3-Reranker-0.6B generative reranker (yes/no logit -> sigmoid score).

    Loads AutoModelForCausalLM + AutoTokenizer. Instruction-formats each
    (query, passage) pair per the model card, reads the yes/no logits at the
    last position, and converts to a [0, 1] probability via sigmoid.
    """

    INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-Reranker-0.6B",
        revision: str = "main",
        device: str | None = None,
        max_length: int = 8192,
        instruction: str = INSTRUCTION,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.max_length = max_length
        self.instruction = instruction

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        logger.info(f"Loading {model_id} (revision={revision}) on {device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, trust_remote_code=True, padding_side="left"
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)
        self.model.eval()

        self.token_true_id = self.tokenizer.convert_tokens_to_ids("yes")
        self.token_false_id = self.tokenizer.convert_tokens_to_ids("no")
        if self.token_true_id is None or self.token_false_id is None:
            raise ValueError("Tokenizer must contain 'yes' and 'no' tokens for Qwen3-Reranker")
        logger.info(
            f"Qwen3-Reranker loaded: true_id={self.token_true_id}, "
            f"false_id={self.token_false_id}, device={self.device}"
        )

    def _format_pair(self, query: str, passage: str) -> str:
        return f"<Instruct>: {self.instruction}\n<Query>: {query}\n<Document>: {passage}"

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []

        texts = [self._format_pair(query, p) for p in passages]
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            logits = self.model(**inputs).logits  # (batch, seq, vocab)
        last_logits = logits[:, -1, :]  # (batch, vocab)
        true_logits = last_logits[:, self.token_true_id]
        false_logits = last_logits[:, self.token_false_id]

        # sigmoid(true - false) = P(relevant)
        diff = true_logits - false_logits
        probs = 1.0 / (1.0 + torch.exp(-diff))
        return probs.detach().cpu().tolist()

    def rerank(
        self,
        query: str,
        docs: list[Document],
        top_n: int = DEFAULT_RERANK_TOP_N,
    ) -> list[Document]:
        if not docs:
            return []
        passages = [d.page_content for d in docs]
        scores = self.score(query, passages)
        scored = sorted(zip(scores, docs, strict=False), key=lambda t: t[0], reverse=True)
        return [d for _, d in scored[:top_n]]


class BGEM3Reranker(Reranker):
    """BAAI/bge-reranker-v2-m3 fallback via sentence-transformers CrossEncoder."""

    def __init__(
        self,
        model_id: str = "BAAI/bge-reranker-v2-m3",
        device: str | None = None,
    ) -> None:
        from sentence_transformers import CrossEncoder

        if device is None:
            device = "cuda" if _cuda_available() else "cpu"
        self.device = device
        logger.info(f"Loading {model_id} on {device} ...")
        self.model = CrossEncoder(model_id, device=device)
        logger.info(f"{model_id} loaded on {device}")

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        pairs = [[query, p] for p in passages]
        scores = self.model.predict(pairs, convert_to_numpy=True)
        return [float(s) for s in scores]

    def rerank(
        self,
        query: str,
        docs: list[Document],
        top_n: int = DEFAULT_RERANK_TOP_N,
    ) -> list[Document]:
        if not docs:
            return []
        passages = [d.page_content for d in docs]
        scores = self.score(query, passages)
        scored = sorted(zip(scores, docs, strict=False), key=lambda t: t[0], reverse=True)
        return [d for _, d in scored[:top_n]]


def _cuda_available() -> bool:
    try:
        return torch.cuda.is_available()
    except Exception:
        return False


def load_reranker(
    model_id: str | None = None,
    revision: str | None = None,
    device: str | None = None,
    prefer_qwen: bool = True,
) -> Reranker:
    """Factory: try Qwen3-Reranker-0.6B, fall back to bge-reranker-v2-m3."""
    if model_id is None:
        model_id = "Qwen/Qwen3-Reranker-0.6B"
    if revision is None:
        revision = "main"

    last_error: Exception | None = None
    if prefer_qwen:
        try:
            return QwenReranker(model_id=model_id, revision=revision, device=device)
        except Exception as exc:  # log and fall back
            logger.warning(f"Qwen3-Reranker failed to load ({exc}); falling back")
            last_error = exc

    try:
        return BGEM3Reranker(device=device)
    except Exception as exc:  # log and fall back
        logger.warning(f"BGEM3 fallback failed ({exc})")
        if last_error is not None:
            raise last_error from exc
        raise


def rerank_documents(
    reranker: Reranker,
    query: str,
    docs: list[Document],
    top_n: int = DEFAULT_RERANK_TOP_N,
    threshold: float = DEFAULT_REFUSAL_THRESHOLD,
) -> tuple[list[Document], list[float]]:
    """Rerank docs and optionally filter by refusal threshold.

    Returns (reranked_docs, scores). Docs below ``threshold`` are dropped;
    if all are dropped, returns the top doc anyway (so the pipeline can
    decide refusal) along with its score.
    """
    if not docs:
        return [], []

    reranked = reranker.rerank(query, docs, top_n=top_n)
    passages = [d.page_content for d in reranked]
    scores = reranker.score(query, passages)

    kept: list[Document] = []
    kept_scores: list[float] = []
    for doc, score in zip(reranked, scores, strict=False):
        if score >= threshold:
            kept.append(doc)
            kept_scores.append(score)

    if not kept and reranked:
        # Always return at least the top result so the caller can refuse.
        kept = [reranked[0]]
        kept_scores = [scores[0]]

    return kept, kept_scores
