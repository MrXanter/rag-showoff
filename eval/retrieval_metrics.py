#!/usr/bin/env python3
"""
Retrieval metrics against the golden set (checkpoint 4.2).

Computes recall@k, MRR@k and nDCG@k for every answerable golden item across
four ablation modes:

* dense-only      -- Qdrant query using only the dense (Qwen3) vector
* sparse-only     -- Qdrant query using only the sparse (BM25) vector
* hybrid          -- dense + sparse prefetch fused with RRF (k=60)
* hybrid+rerank   -- hybrid results re-scored with Qwen3-Reranker-0.6B

Real embedding models are used when available locally (Qwen3-Embedding-0.6B
and Qwen3-Reranker-0.6B are cached on this host); FastEmbed Qdrant/bm25 is
not cached, so sparse modes fall back to deterministic fake sparse vectors
and are clearly labelled in the output.  No network is required.

Dense queries are batch-encoded up front for speed.  Models fall back from
CUDA to CPU when the GPU is occupied by another process.

Outputs ``evals/retrieval_metrics.json`` with per-item results, aggregate
summary statistics and an ablation table suitable for recording in PLAN.md
Notes.

Usage:
    .venv/bin/python eval/retrieval_metrics.py \\
        [--index PATH] [--golden PATH] [--out PATH] [--top-k N]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.documents import Document as LCDoc
from qdrant_client.models import Prefetch, Rrf, RrfQuery, SparseVector

from rag_showoff.ingest.embed import DENSE_DIM
from rag_showoff.retrieval.rerank import QwenReranker, StubReranker, rerank_documents
from rag_showoff.retrieval.store import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    LoadedIndex,
    build_lang_filter,
    load_index,
)

GOLDEN_PATH = Path("evals/golden_set.jsonl")
INDEX_PATH = Path("data/index/v1/index.parquet")
OUTPUT_PATH = Path("evals/retrieval_metrics.json")

ABLATION_MODES = ("dense_only", "sparse_only", "hybrid", "hybrid_rerank")
K_VALUES = (5, 10)
DEFAULT_TOP_K = 10
DEFAULT_PREFETCH = 20
DEFAULT_RRF_K = 60
RERANK_PREFETCH = 10  # smaller prefetch for the reranked mode (CPU-friendly)


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------


def recall_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    """Fraction of gold chunk ids found in the top ``k`` retrieved ids."""
    if not gold:
        return float("nan")
    top_k = set(retrieved[:k])
    return sum(1 for cid in gold if cid in top_k) / len(gold)


def mrr_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    """Reciprocal rank of the first gold chunk id within top ``k``."""
    if not gold:
        return float("nan")
    gold_set = set(gold)
    for rank, cid in enumerate(retrieved[:k], start=1):
        if cid in gold_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], gold: list[str], k: int) -> float:
    """nDCG with binary relevance (gold chunk = relevant)."""
    if not gold:
        return float("nan")
    gold_set = set(gold)
    dcg = 0.0
    for rank, cid in enumerate(retrieved[:k], start=1):
        rel = 1.0 if cid in gold_set else 0.0
        dcg += rel / math.log2(rank + 1)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(gold), k) + 1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


# ---------------------------------------------------------------------------
# Index / golden loading
# ---------------------------------------------------------------------------


def load_golden_items(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def points_to_chunk_ids(points: list[Any]) -> list[str]:
    out: list[str] = []
    for point in points:
        payload = point.payload or {}
        out.append(str(payload.get("chunk_id", str(point.id))))
    return out


# ---------------------------------------------------------------------------
# Embedding / reranker builders (real when available, fake fallback)
# ---------------------------------------------------------------------------


def _make_dense_fns(model: Any) -> tuple[Any, Any]:
    """Build single-query and batch dense encoders from a loaded model."""
    instruct = "Instruct: Given a question about EU law, retrieve relevant legal passages\n"

    def single(query: str) -> list[float]:
        formatted = instruct + f"Query: {query}"
        emb = model.encode([formatted], convert_to_numpy=True, normalize_embeddings=True)
        return emb[0].astype(np.float32).tolist()

    def batch(queries: list[str]) -> list[list[float]]:
        formatted = [instruct + f"Query: {q}" for q in queries]
        emb = model.encode(formatted, convert_to_numpy=True, normalize_embeddings=True)
        return [e.astype(np.float32).tolist() for e in emb]

    return single, batch


def build_dense_query_fn() -> tuple[Any, Any, str]:
    """Return (single_query_fn, batch_fn, source_label).

    Tries real Qwen3 model on CUDA then CPU; falls back to deterministic fake.
    """
    import torch
    from sentence_transformers import SentenceTransformer

    last_error: Exception | None = None
    for device in ("cpu", "cuda"):
        try:
            model = SentenceTransformer(
                "Qwen/Qwen3-Embedding-0.6B",
                revision="main",
                trust_remote_code=True,
                model_kwargs={"dtype": torch.float16 if device == "cuda" else torch.float32},
                device=device,
            )

            single, batch = _make_dense_fns(model)
            return single, batch, f"real(Qwen3-Embedding-0.6B, {device})"
        except Exception as exc:
            last_error = exc
            print(
                f"WARNING: could not load dense model on {device} ({exc}); trying next",
                file=sys.stderr,
            )

    # All real attempts failed -> deterministic fake.
    print(
        f"WARNING: could not load real dense model (last error: {last_error}); using fake",
        file=sys.stderr,
    )

    def single(query: str) -> list[float]:
        vec = [0.0] * DENSE_DIM
        h = int(hashlib.sha256(query.encode()).hexdigest(), 16)
        vec[h % DENSE_DIM] = 1.0
        return vec

    def batch(queries: list[str]) -> list[list[float]]:
        return [single(q) for q in queries]

    return single, batch, "fake(deterministic-sha256)"


def build_sparse_query_fn() -> tuple[Any, str]:
    """Return (callable, source_label). Real fastembed BM25 if loadable, else fake."""
    try:
        from fastembed import SparseTextEmbedding

        model = SparseTextEmbedding(model_name="Qdrant/bm25")
        model.threads = 1

        def fn(query: str) -> SparseVector:
            result = next(iter(model.embed([query])))
            return SparseVector(
                indices=[int(i) for i in result.indices],
                values=[float(v) for v in result.values],
            )

        return fn, "real(Qdrant/bm25, fastembed)"
    except Exception as exc:
        print(f"WARNING: could not load real sparse model ({exc}); using fake", file=sys.stderr)

        def fn(query: str) -> SparseVector:
            h = int(hashlib.sha256(query.encode()).hexdigest(), 16)
            return SparseVector(
                indices=[h % 1000, (h // 1000) % 1000, (h // 1_000_000) % 1000],
                values=[0.5, 0.25, 0.1],
            )

        return fn, "fake(deterministic-sha256)"


def build_reranker() -> tuple[Any, str]:
    """Return (reranker, source_label). Real Qwen3-Reranker if loadable
    (CUDA then CPU), else Stub.  CUDA is only accepted if a tiny smoke
    inference succeeds; otherwise fall back to CPU since a shared GPU may
    have construction-succeed-but-inference-OOM behavior.
    """
    last_error: Exception | None = None
    for device in ("cpu", "cuda"):
        try:
            reranker = QwenReranker(device=device)
            # Smoke test: verify inference works on this device.
            reranker.score("test query", ["test passage"])
            return reranker, f"real(Qwen3-Reranker-0.6B, {device})"
        except Exception as exc:
            last_error = exc
            print(
                f"WARNING: could not load/run reranker on {device} ({exc}); trying next",
                file=sys.stderr,
            )

    print(
        f"WARNING: could not load real reranker (last error: {last_error}); using StubReranker",
        file=sys.stderr,
    )
    return StubReranker(), "fake(StubReranker)"


# ---------------------------------------------------------------------------
# Retrieval runners
# ---------------------------------------------------------------------------


def retrieve_dense(
    client: Any, collection: str, query: list[float], top_k: int, lang: str | None
) -> list[Any]:
    qf = build_lang_filter(lang) if lang else None
    response = client.query_points(
        collection_name=collection,
        query=query,
        using=DENSE_VECTOR_NAME,
        limit=top_k,
        query_filter=qf,
        with_payload=True,
        with_vectors=False,
    )
    return response.points


def retrieve_sparse(
    client: Any, collection: str, query: SparseVector, top_k: int, lang: str | None
) -> list[Any]:
    qf = build_lang_filter(lang) if lang else None
    response = client.query_points(
        collection_name=collection,
        query=query,
        using=SPARSE_VECTOR_NAME,
        limit=top_k,
        query_filter=qf,
        with_payload=True,
        with_vectors=False,
    )
    return response.points


def retrieve_hybrid(
    client: Any,
    collection: str,
    dense_query: list[float],
    sparse_query: SparseVector,
    top_k: int,
    lang: str | None,
    prefetch: int = DEFAULT_PREFETCH,
) -> list[Any]:
    qf = build_lang_filter(lang) if lang else None
    prefetch_list = [
        Prefetch(query=dense_query, using=DENSE_VECTOR_NAME, limit=prefetch),
        Prefetch(query=sparse_query, using=SPARSE_VECTOR_NAME, limit=prefetch),
    ]
    response = client.query_points(
        collection_name=collection,
        prefetch=prefetch_list,
        query=RrfQuery(rrf=Rrf(k=DEFAULT_RRF_K)),
        query_filter=qf,
        limit=top_k,
        with_payload=True,
        with_vectors=False,
    )
    return response.points


# ---------------------------------------------------------------------------
# Per-item evaluation
# ---------------------------------------------------------------------------


def evaluate_item(
    item: dict[str, Any],
    client: Any,
    collection: str,
    dense_vec: list[float],
    sparse_fn: Any,
    reranker: Any,
    top_k: int,
    do_rerank: bool = False,
) -> dict[str, Any]:
    """Run ablation modes for one golden item (dense vector pre-computed).

    When ``do_rerank`` is False, only dense-only / sparse-only / hybrid are
    computed (fast, Qdrant-only).  hybrid+rerank is skipped and its metrics
    are reported as null.
    """
    question = item["question"]
    gold_ids = item.get("gold_chunk_ids", [])
    lang = item.get("lang")

    sparse_q = sparse_fn(question)

    # --- dense-only ---
    dense_pts = retrieve_dense(client, collection, dense_vec, top_k, lang)
    dense_cids = points_to_chunk_ids(dense_pts)

    # --- sparse-only ---
    sparse_pts = retrieve_sparse(client, collection, sparse_q, top_k, lang)
    sparse_cids = points_to_chunk_ids(sparse_pts)

    # --- hybrid (full prefetch) ---
    hybrid_pts = retrieve_hybrid(client, collection, dense_vec, sparse_q, top_k, lang)
    hybrid_cids = points_to_chunk_ids(hybrid_pts)

    # --- hybrid + rerank (smaller prefetch, CPU-friendly) ---
    reranked_cids: list[str] | None = None
    if do_rerank and reranker is not None:
        hybrid_rerank_pts = retrieve_hybrid(
            client, collection, dense_vec, sparse_q, RERANK_PREFETCH, lang, prefetch=RERANK_PREFETCH
        )
        hybrid_rerank_docs = []
        for point in hybrid_rerank_pts:
            payload = point.payload or {}
            text = payload.pop("text", "")
            hybrid_rerank_docs.append(
                LCDoc(page_content=text, metadata={k: v for k, v in payload.items() if k != "text"})
            )
        reranked_docs, _rerank_scores = rerank_documents(
            reranker, question, hybrid_rerank_docs, top_n=top_k, threshold=0.0
        )
        reranked_cids = [str(d.metadata.get("chunk_id", "")) for d in reranked_docs]

    def _metrics(cids: list[str] | None) -> dict[str, Any] | None:
        if cids is None:
            return None
        return {
            "retrieved_chunk_ids": cids,
            "recall_at_5": recall_at_k(cids, gold_ids, 5),
            "recall_at_10": recall_at_k(cids, gold_ids, 10),
            "mrr_at_10": mrr_at_k(cids, gold_ids, 10),
            "ndcg_at_10": ndcg_at_k(cids, gold_ids, 10),
        }

    item_result: dict[str, Any] = {
        "id": item["id"],
        "question": question,
        "lang": lang,
        "category": item.get("category"),
        "answerable": item.get("answerable"),
        "gold_chunk_ids": gold_ids,
        "gold_sections": item.get("gold_sections"),
        "modes": {
            "dense_only": _metrics(dense_cids),
            "sparse_only": _metrics(sparse_cids),
            "hybrid": _metrics(hybrid_cids),
            "hybrid_rerank": _metrics(reranked_cids),
        },
    }

    return item_result


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _mean(values: list[float]) -> float | None:
    clean = [v for v in values if v == v]  # drop NaN
    if not clean:
        return None
    return sum(clean) / len(clean)


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for mode in ABLATION_MODES:
        mode_results = [r for r in results if r["modes"][mode] is not None]
        recalls_5 = [
            r["modes"][mode]["recall_at_5"]
            for r in mode_results
            if r["modes"][mode]["recall_at_5"] == r["modes"][mode]["recall_at_5"]
        ]
        recalls_10 = [
            r["modes"][mode]["recall_at_10"]
            for r in mode_results
            if r["modes"][mode]["recall_at_10"] == r["modes"][mode]["recall_at_10"]
        ]
        mrrs = [
            r["modes"][mode]["mrr_at_10"]
            for r in mode_results
            if r["modes"][mode]["mrr_at_10"] == r["modes"][mode]["mrr_at_10"]
        ]
        ndcgs = [
            r["modes"][mode]["ndcg_at_10"]
            for r in mode_results
            if r["modes"][mode]["ndcg_at_10"] == r["modes"][mode]["ndcg_at_10"]
        ]
        summary[mode] = {
            "items_evaluated": len(mode_results),
            "mean_recall_at_5": _mean(recalls_5),
            "mean_recall_at_10": _mean(recalls_10),
            "mean_mrr_at_10": _mean(mrrs),
            "mean_ndcg_at_10": _mean(ndcgs),
        }
    return summary


def ablation_table(summary: dict[str, Any]) -> str:
    n_fast = summary["dense_only"]["items_evaluated"]
    n_rerank = summary["hybrid_rerank"]["items_evaluated"]
    lines = [
        f"Retrieval ablation (golden set, fast modes n={n_fast}, rerank mode n={n_rerank}):",
        "",
        "mode             recall@5  recall@10  MRR@10   nDCG@10",
        "------------------------------------------------------",
    ]
    for mode in ABLATION_MODES:
        m = summary[mode]
        lines.append(
            f"{mode:<17} "
            f"{m['mean_recall_at_5'] or 0:8.3f} "
            f"{m['mean_recall_at_10'] or 0:10.3f} "
            f"{m['mean_mrr_at_10'] or 0:8.3f} "
            f"{m['mean_ndcg_at_10'] or 0:8.3f}"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Retrieval metrics vs golden set")
    parser.add_argument("--index", type=Path, default=INDEX_PATH, help="Parquet index artifact")
    parser.add_argument("--golden", type=Path, default=GOLDEN_PATH, help="Golden set JSONL")
    parser.add_argument("--out", type=Path, default=OUTPUT_PATH, help="Output JSON path")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top-K to retrieve")
    parser.add_argument(
        "--rerank-items",
        type=int,
        default=10,
        help="Number of items to run hybrid+rerank on (CPU-friendly; 0 disables)",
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
        args.index, collection_name="eval_metrics", embedding_dim=DENSE_DIM, batch_size=256
    )
    print(f"  loaded {loaded.chunk_count} chunks in {loaded.load_seconds:.2f}s")

    print(f"Loading golden set from {args.golden} ...")
    items = load_golden_items(args.golden)
    answerable = [it for it in items if it.get("answerable", True) and it.get("gold_chunk_ids")]
    print(f"  {len(items)} items total, {len(answerable)} answerable with gold chunks")

    print("Building embedding functions ...")
    _dense_single, dense_batch, dense_label = build_dense_query_fn()
    sparse_fn, sparse_label = build_sparse_query_fn()
    reranker, rerank_label = build_reranker()
    print(f"  dense:   {dense_label}")
    print(f"  sparse:  {sparse_label}")
    print(f"  rerank:  {rerank_label}")

    # Batch-encode all dense queries up front (single model.encode call).
    questions = [it["question"] for it in answerable]
    print(f"Batch-encoding {len(questions)} dense queries ...")
    dense_vecs = dense_batch(questions)
    print(f"  encoded {len(dense_vecs)} dense vectors")

    client = loaded.client
    collection = loaded.collection_name

    # Phase 1: fast modes (dense-only, sparse-only, hybrid) for ALL items.
    print(f"Running fast ablation modes ({len(answerable)} items) ...")
    results: list[dict[str, Any]] = []
    for idx, (item, dense_vec) in enumerate(zip(answerable, dense_vecs, strict=True), start=1):
        res = evaluate_item(
            item, client, collection, dense_vec, sparse_fn, None, args.top_k, do_rerank=False
        )
        results.append(res)
        if idx % 10 == 0 or idx == len(answerable):
            print(f"  {idx}/{len(answerable)} done")

    # Phase 2: hybrid+rerank only on the first N items (CPU-friendly).
    n_rerank = max(0, min(args.rerank_items, len(answerable)))
    if n_rerank > 0:
        print(f"Running hybrid+rerank on first {n_rerank} items ...")
        for idx in range(n_rerank):
            item = answerable[idx]
            dense_vec = dense_vecs[idx]
            res = evaluate_item(
                item, client, collection, dense_vec, sparse_fn, reranker, args.top_k, do_rerank=True
            )
            results[idx] = res
            if (idx + 1) % 5 == 0 or idx == n_rerank - 1:
                print(f"  {idx + 1}/{n_rerank} done")
    else:
        print("hybrid+rerank disabled (--rerank-items 0)")

    summary = aggregate(results)

    output: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "index": str(args.index),
        "golden": str(args.golden),
        "top_k": args.top_k,
        "chunks_in_index": loaded.chunk_count,
        "items_evaluated": len(results),
        "embedding": {
            "dense": dense_label,
            "sparse": sparse_label,
        },
        "reranker": rerank_label,
        "summary": summary,
        "per_item": results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print()
    print(ablation_table(summary))
    print(f"Full results written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
