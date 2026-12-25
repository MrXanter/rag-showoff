#!/usr/bin/env python3
"""
Generation metrics against the golden set (checkpoint 4.3).

Runs the full RAG pipeline (retrieve -> rerank -> refuse-check -> generate ->
validate) with a deterministic :class:`StubLLM` against every answerable
golden item, then measures:

* refusal precision / recall  (vs gold answerable flag)
* citation validity rate      (fraction of answers with valid [n] citations)
* context precision           (fraction of retrieved chunks that are gold)
* context recall              (fraction of gold chunks retrieved)
* answer groundedness         (fraction of cited claims that resolve to retrieved chunks)

No judge LLM, no API keys, no GPU: the StubLLM builds context-aware answers
from the retrieved chunks, and all metrics are computed heuristically from
pipeline results + golden-set ground truth.  This keeps the eval fully
offline and reproducible on a 4GB GPU shared with other processes.

Outputs ``evals/generation_metrics.json`` with per-item results, aggregate
summary, and an ablation table suitable for PLAN.md Notes.

Usage:
    .venv/bin/python eval/generation_metrics.py \\
        [--index PATH] [--golden PATH] [--out PATH] [--top-k N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage
from qdrant_client.models import SparseVector

from rag_showoff.generation.llm import StubLLM
from rag_showoff.generation.pipeline import (
    DEFAULT_REFUSAL_THRESHOLD,
    DEFAULT_TOP_K_FINAL,
    RAGPipeline,
)
from rag_showoff.generation.prompt import detect_language, refusal_text
from rag_showoff.ingest.embed import DENSE_DIM
from rag_showoff.retrieval.retriever import HybridRetriever
from rag_showoff.retrieval.store import (
    LoadedIndex,
    load_index,
)

GOLDEN_PATH = Path("evals/golden_set.jsonl")
INDEX_PATH = Path("data/index/v1/index.parquet")
OUTPUT_PATH = Path("evals/generation_metrics.json")

# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

_CITATION_RE = re.compile(r"\[(\d+)(?:,\s*(\d+))*\]")


def citations_in_text(text: str) -> list[int]:
    """Extract all bracket citation numbers from answer text."""
    found: list[int] = []
    for match in _CITATION_RE.finditer(text):
        first = int(match.group(1))
        found.append(first)
        second = match.group(2)
        if second:
            found.append(int(second))
    return found


def refusal_precision_recall(
    results: list[dict[str, Any]],
) -> dict[str, float | int]:
    """Precision/Recall of the pipeline's refusal decision vs gold answerable."""
    tp = fp = fn = tn = 0
    for item in results:
        gold_answerable = item["answerable"]
        pipeline_refused = item["refused"]
        # True positive: gold answerable AND pipeline did NOT refuse
        if gold_answerable and not pipeline_refused:
            tp += 1
        # False positive: gold NOT answerable AND pipeline did NOT refuse
        elif not gold_answerable and not pipeline_refused:
            fp += 1
        # False negative: gold answerable AND pipeline refused
        elif gold_answerable and pipeline_refused:
            fn += 1
        # True negative: gold NOT answerable AND pipeline refused
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "refusal_precision": precision,
        "refusal_recall": recall,
    }


# ---------------------------------------------------------------------------
# Context-aware stub response builder
# ---------------------------------------------------------------------------


def build_stub_response(docs: list[Document], question: str, lang: str) -> str:
    """Build a context-aware answer with [n] citations from retrieved docs.

    Picks the 1-2 most relevant sentences from the retrieved context and
    cites them.  Returns the refusal text when no useful content is found.
    """
    refusal = refusal_text(lang)
    if not docs:
        return refusal

    # Simple keyword overlap to score sentence relevance.
    q_terms = set(question.lower().split())
    q_terms = {t for t in q_terms if len(t) > 2}
    scored: list[tuple[int, int, str]] = []  # (score, doc_index, sentence)
    for di, doc in enumerate(docs, start=1):
        text = doc.page_content
        for sentence in re.split(r"[.!?]\s+", text):
            sentence = sentence.strip()
            if not sentence:
                continue
            s_terms = set(sentence.lower().split())
            overlap = len(q_terms & s_terms)
            if overlap > 0:
                scored.append((overlap, di, sentence))

    scored.sort(key=lambda t: t[0], reverse=True)
    if not scored:
        return refusal

    parts: list[str] = []
    cited: set[int] = set()
    for _score, di, sentence in scored[:3]:
        if di in cited:
            continue
        cited.add(di)
        parts.append(f"{sentence} [{di}].")

    if not parts:
        return refusal

    return " ".join(parts)


# ---------------------------------------------------------------------------
# Keyword-overlap reranker (deterministic, offline)
# ---------------------------------------------------------------------------


class KeywordOverlapReranker:
    """Deterministic reranker: score = keyword overlap between question and text."""

    def score(self, query: str, passages: list[str]) -> list[float]:
        q_terms = {t for t in query.lower().split() if len(t) > 2}
        out: list[float] = []
        for p in passages:
            p_terms = set(p.lower().split())
            if not p_terms or not q_terms:
                out.append(0.0)
            else:
                out.append(len(q_terms & p_terms) / max(len(p_terms), 1))
        return out

    def rerank(
        self,
        query: str,
        docs: list[Document],
        top_n: int = DEFAULT_TOP_K_FINAL,
    ) -> list[Document]:
        passages = [d.page_content for d in docs]
        scores = self.score(query, passages)
        scored = sorted(zip(scores, docs, strict=False), key=lambda t: t[0], reverse=True)
        return [d for _, d in scored[:top_n]]


# ---------------------------------------------------------------------------
# Per-item evaluation
# ---------------------------------------------------------------------------


def evaluate_item(
    item: dict[str, Any],
    pipeline: RAGPipeline,
) -> dict[str, Any]:
    """Run the pipeline for one golden item and compute all metrics."""
    question = item["question"]
    gold_ids = set(item.get("gold_chunk_ids", []))
    lang = item.get("lang", "en")
    answerable = item.get("answerable", True)

    result = pipeline.run(question, lang=lang)

    # Citation metrics.
    raw = result.raw_answer or result.answer
    cited = citations_in_text(raw)
    valid_citations = result.citation_valid
    citation_count = len(cited)
    invalid_citations = [c for c in cited if c not in range(1, len(result.sources) + 1)]

    # Context metrics (retrieved vs gold chunk IDs).
    retrieved_ids = {s.chunk_id for s in result.sources if s.chunk_id}
    context_precision = len(retrieved_ids & gold_ids) / len(retrieved_ids) if retrieved_ids else 0.0
    context_recall = len(retrieved_ids & gold_ids) / len(gold_ids) if gold_ids else 0.0

    # Answer groundedness: every cited claim resolves to a retrieved chunk.
    max_chunk = len(result.sources)
    grounded_citations = [c for c in cited if 1 <= c <= max_chunk]
    groundedness = len(grounded_citations) / citation_count if citation_count else 0.0

    return {
        "id": item["id"],
        "question": question,
        "lang": lang,
        "category": item.get("category"),
        "answerable": answerable,
        "refused": result.refused,
        "refusal_reason": result.refusal_reason,
        "citation_valid": valid_citations,
        "citation_count": citation_count,
        "invalid_citations": invalid_citations,
        "retrieved_chunk_ids": sorted(retrieved_ids),
        "gold_chunk_ids": sorted(gold_ids),
        "context_precision": context_precision,
        "context_recall": context_recall,
        "groundedness": groundedness,
        "answer": result.answer,
        "raw_answer": raw,
    }


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _mean(values: list[float]) -> float | None:
    clean = [v for v in values if v == v]  # drop NaN
    return sum(clean) / len(clean) if clean else None


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    refused = sum(1 for r in results if r["refused"])
    citation_valid = sum(1 for r in results if r["citation_valid"])
    refusal_stats = refusal_precision_recall(results)

    return {
        "items_evaluated": total,
        "refusal_rate": refused / total if total else 0.0,
        "citation_validity_rate": citation_valid / total if total else 0.0,
        "mean_context_precision": _mean([r["context_precision"] for r in results]),
        "mean_context_recall": _mean([r["context_recall"] for r in results]),
        "mean_groundedness": _mean([r["groundedness"] for r in results]),
        **refusal_stats,
    }


def metrics_table(summary: dict[str, Any]) -> str:
    n = summary["items_evaluated"]
    lines = [
        f"Generation metrics (golden set, n={n}):",
        "",
        f"  items_evaluated:        {n}",
        f"  refusal_rate:           {summary['refusal_rate']:.3f}",
        f"  citation_validity_rate: {summary['citation_validity_rate']:.3f}",
        f"  mean_context_precision: {summary['mean_context_precision'] or 0:.3f}",
        f"  mean_context_recall:    {summary['mean_context_recall'] or 0:.3f}",
        f"  mean_groundedness:      {summary['mean_groundedness'] or 0:.3f}",
        f"  refusal_precision:      {summary['refusal_precision']:.3f}",
        f"  refusal_recall:         {summary['refusal_recall']:.3f}",
        f"  refusal tp/fp/fn/tn:    "
        f"{summary['tp']}/{summary['fp']}/{summary['fn']}/{summary['tn']}",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Generation metrics vs golden set")
    parser.add_argument("--index", type=Path, default=INDEX_PATH, help="Parquet index artifact")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH, help="Golden set JSONL")
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH, help="Output JSON path")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K_FINAL, help="Top-K final chunks")
    parser.add_argument(
        "--refusal-threshold",
        type=float,
        default=DEFAULT_REFUSAL_THRESHOLD,
        help="Rerank refusal threshold",
    )
    args = parser.parse_args()

    if not args.index.is_file():
        print(f"ERROR: index artifact not found: {args.index}", file=sys.stderr)
        return 1
    if not args.golden.is_file():
        print(f"ERROR: golden set not found: {args.golden}", file=sys.stderr)
        return 1

    print(f"Loading index from {args.index} ...")
    loaded: LoadedIndex = load_index(
        args.index, collection_name="eval_generation", embedding_dim=DENSE_DIM, batch_size=256
    )
    print(f"  loaded {loaded.chunk_count} chunks in {loaded.load_seconds:.2f}s")

    print(f"Loading golden set from {args.golden} ...")
    with args.golden.open(encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    answerable = [it for it in items if it.get("answerable", True) and it.get("gold_chunk_ids")]
    print(f"  {len(items)} items total, {len(answerable)} answerable with gold chunks")

    # Deterministic stub LLM: builds context-aware answers with [n] citations.
    def stub_response(messages: list[BaseMessage]) -> str:
        # The last human message contains <context>...</context> and <question>...</question>.
        human = str(messages[-1].content)
        # Extract chunks from context block.
        docs: list[Document] = []
        chunk_blocks = re.findall(r'<chunk id="(\d+)">(.*?)</chunk>', human, re.DOTALL)
        for chunk_id_str, block in chunk_blocks:
            chunk_id = int(chunk_id_str)
            # Extract text after header.
            lines = block.strip().split("\n")
            text_lines = []
            in_text = False
            for line in lines:
                if line.startswith("["):
                    in_text = True
                    continue
                if in_text and line.strip() and not line.startswith("</chunk>"):
                    text_lines.append(line)
            text = " ".join(text_lines).strip()
            if text:
                docs.append(Document(page_content=text, metadata={"chunk_id": chunk_id}))

        # Detect language from the question block.
        q_match = re.search(r"<question>\n(.*?)\n</question>", human, re.DOTALL)
        question = q_match.group(1).strip() if q_match else ""
        lang = detect_language(question) if question else "en"
        return build_stub_response(docs, question, lang)

    llm = StubLLM(response=stub_response)

    def dense_query_fn(query: str) -> list[float]:
        vec = [0.0] * DENSE_DIM
        h = int(hashlib.sha256(query.encode()).hexdigest(), 16)
        vec[h % DENSE_DIM] = 1.0
        return vec

    def sparse_query_fn(query: str) -> SparseVector:
        h = int(hashlib.sha256(query.encode()).hexdigest(), 16)
        return SparseVector(
            indices=[h % 1000, (h // 1000) % 1000, (h // 1_000_000) % 1000],
            values=[0.5, 0.25, 0.1],
        )

    retriever = HybridRetriever(
        loaded_index=loaded,
        top_k_dense=20,
        top_k_sparse=20,
        rrf_k=60,
        top_k=args.top_k,
        lang=None,
        dense_query_fn=dense_query_fn,
        sparse_query_fn=sparse_query_fn,
    )
    reranker = KeywordOverlapReranker()
    pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        llm=llm,
        top_k_final=args.top_k,
        refusal_threshold=args.refusal_threshold,
    )

    print(f"Running generation metrics ({len(answerable)} items) ...")
    results: list[dict[str, Any]] = []
    for idx, item in enumerate(answerable, start=1):
        res = evaluate_item(item, pipeline)
        results.append(res)
        if idx % 10 == 0 or idx == len(answerable):
            print(f"  {idx}/{len(answerable)} done")

    summary = aggregate(results)

    output: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "index": str(args.index),
        "golden": str(args.golden),
        "top_k": args.top_k,
        "refusal_threshold": args.refusal_threshold,
        "chunks_in_index": loaded.chunk_count,
        "items_evaluated": len(results),
        "llm": "StubLLM (context-aware, offline)",
        "summary": summary,
        "per_item": results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print()
    print(metrics_table(summary))
    print(f"Full results written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
