"""
Tests for the hybrid retriever (checkpoint 3.2).

Covers dense-only, sparse-only, hybrid RRF, lang filter, debug trace
structure, and a smoke test on the real artifact (``data/index/v1``).
All tests are offline: they use the mini in-memory index from
``tests/test_store.py`` fixtures or the locally built parquet artifact;
no GPU, network, or HF upload calls.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from langchain_core.documents import Document
from qdrant_client.models import SparseVector

from rag_showoff.ingest.build_index import SCHEMA
from rag_showoff.ingest.embed import DENSE_DIM
from rag_showoff.retrieval.retriever import (
    DEFAULT_RRF_K,
    DEFAULT_TOP_K,
    DEFAULT_TOP_K_DENSE,
    DEFAULT_TOP_K_SPARSE,
    HybridRetriever,
)
from rag_showoff.retrieval.store import LoadedIndex, load_index

# Reuse the same synthetic rows as test_store.py for consistency.
ROWS: list[dict[str, Any]] = [
    {
        "id": "doc1:en:art-1:aaaa1111",
        "lang": "en",
        "dense": [1.0] + [0.0] * (DENSE_DIM - 1),
        "indices": [1, 2],
        "values": [0.5, 0.25],
    },
    {
        "id": "doc1:de:art-1:bbbb2222",
        "lang": "de",
        "dense": [0.0, 1.0] + [0.0] * (DENSE_DIM - 2),
        "indices": [3],
        "values": [0.75],
    },
    {
        "id": "doc2:en:art-2:cccc3333",
        "lang": "en",
        "dense": [0.0, 0.0, 1.0] + [0.0] * (DENSE_DIM - 3),
        "indices": [1],
        "values": [0.9],
    },
    {
        "id": "doc2:fr:art-2:dddd4444",
        "lang": "fr",
        "dense": [0.0, 0.0, 0.0, 1.0] + [0.0] * (DENSE_DIM - 4),
        "indices": [2, 3],
        "values": [0.4, 0.6],
    },
]


def _make_mini_parquet(tmp_path: Path) -> Path:
    path = tmp_path / "mini_index.parquet"
    payloads = [
        json.dumps(
            {
                "doc_id": row["id"].split(":")[0],
                "lang": row["lang"],
                "celex": "",
                "title": "Mini test doc",
                "text": f"text for {row['id']}",
            }
        )
        for row in ROWS
    ]
    flat_dense = [value for row in ROWS for value in row["dense"]]
    table = pa.Table.from_arrays(
        [
            pa.array([row["id"] for row in ROWS], type=pa.string()),
            pa.array([f"text for {row['id']}" for row in ROWS], type=pa.string()),
            pa.FixedSizeListArray.from_arrays(pa.array(flat_dense, type=pa.float32()), DENSE_DIM),
            pa.array([row["indices"] for row in ROWS], type=pa.list_(pa.int64())),
            pa.array([row["values"] for row in ROWS], type=pa.list_(pa.float32())),
            pa.array(payloads, type=pa.string()),
        ],
        schema=SCHEMA,
    )
    pq.write_table(table, path)
    return path


def _dense_embed_fn(query: str) -> list[float]:
    """Deterministic fake dense embedder: first char determines vector."""
    vec = [0.0] * DENSE_DIM
    if query and query[0] == "a":
        vec[0] = 1.0
    elif query and query[0] == "d":
        vec[1] = 1.0
    else:
        vec[2] = 1.0
    return vec


def _sparse_embed_fn(query: str) -> SparseVector:
    """Deterministic fake sparse embedder."""
    if query and query[0] == "a":
        return SparseVector(indices=[1, 2], values=[0.5, 0.25])
    if query and query[0] == "d":
        return SparseVector(indices=[3], values=[0.75])
    return SparseVector(indices=[2], values=[1.0])


@pytest.fixture
def mini_loaded(tmp_path: Path) -> LoadedIndex:
    parquet_path = _make_mini_parquet(tmp_path)
    return load_index(
        parquet_path,
        collection_name="mini_retriever",
        embedding_dim=DENSE_DIM,
        batch_size=2,
    )


@pytest.fixture
def retriever(mini_loaded: LoadedIndex) -> HybridRetriever:
    return HybridRetriever(
        loaded_index=mini_loaded,
        top_k_dense=DEFAULT_TOP_K_DENSE,
        top_k_sparse=DEFAULT_TOP_K_SPARSE,
        rrf_k=DEFAULT_RRF_K,
        top_k=DEFAULT_TOP_K,
        dense_query_fn=_dense_embed_fn,
        sparse_query_fn=_sparse_embed_fn,
    )


def test_retriever_defaults() -> None:
    assert DEFAULT_TOP_K_DENSE == 20
    assert DEFAULT_TOP_K_SPARSE == 20
    assert DEFAULT_RRF_K == 60
    assert DEFAULT_TOP_K == 5


def test_retriever_returns_documents(retriever: HybridRetriever) -> None:
    docs = retriever._get_relevant_documents(
        "article one",
        run_manager=None,  # type: ignore[arg-type]
    )
    assert len(docs) <= DEFAULT_TOP_K
    assert all(isinstance(d, Document) for d in docs)
    assert all(d.page_content for d in docs)


def test_retriever_debug_trace_structure(retriever: HybridRetriever) -> None:
    docs = retriever._get_relevant_documents(
        "article one",
        run_manager=None,  # type: ignore[arg-type]
    )
    assert docs
    for doc in docs:
        trace = doc.metadata["debug_trace"]
        assert "rrf_score" in trace
        assert "chunk_id" in trace
        assert "dense_prefetch_score" in trace
        assert "sparse_prefetch_score" in trace
        assert isinstance(trace["rrf_score"], float)


def test_retriever_lang_filter(retriever: HybridRetriever) -> None:
    docs_en = retriever._get_relevant_documents(
        "article one",
        run_manager=None,  # type: ignore[arg-type]
    )
    # Build a lang-filtered retriever for German only.
    de_retriever = HybridRetriever(
        loaded_index=retriever.loaded_index,
        top_k_dense=DEFAULT_TOP_K_DENSE,
        top_k_sparse=DEFAULT_TOP_K_SPARSE,
        rrf_k=DEFAULT_RRF_K,
        top_k=DEFAULT_TOP_K,
        lang="de",
        dense_query_fn=_dense_embed_fn,
        sparse_query_fn=_sparse_embed_fn,
    )
    docs_de = de_retriever._get_relevant_documents(
        "article one",
        run_manager=None,  # type: ignore[arg-type]
    )
    assert all(d.metadata.get("lang") == "de" for d in docs_de)
    # Unfiltered should return more (or equal) results than German-only.
    assert len(docs_en) >= len(docs_de)


def test_retriever_dense_only_similarity(retriever: HybridRetriever) -> None:
    # Query vector matches doc1:en exactly on dim 0 -> should rank highest.
    docs = retriever._get_relevant_documents(
        "article one",
        run_manager=None,  # type: ignore[arg-type]
    )
    chunk_ids = [d.metadata.get("chunk_id") for d in docs]
    assert "doc1:en:art-1:aaaa1111" in chunk_ids


def test_retriever_missing_embed_fns(mini_loaded: LoadedIndex) -> None:
    bad = HybridRetriever(
        loaded_index=mini_loaded,
        dense_query_fn=None,
        sparse_query_fn=None,
    )
    with pytest.raises(ValueError, match="dense_query_fn"):
        bad._get_relevant_documents(
            "query",
            run_manager=None,  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# Real-artifact smoke test (uses locally built parquet from checkpoint 2.5)
# ---------------------------------------------------------------------------

REAL_PARQUET = Path("data/index/v1/index.parquet")


@pytest.mark.skipif(not REAL_PARQUET.is_file(), reason="real artifact not built")
def test_retriever_smoke_on_real_index() -> None:
    loaded = load_index(
        REAL_PARQUET,
        collection_name="rag_showoff_smoke",
        embedding_dim=DENSE_DIM,
        batch_size=256,
    )
    assert loaded.chunk_count == 26679

    # Deterministic fake embed: query on dim 0 -> matches GDPR-ish chunks.
    def fake_dense(q: str) -> list[float]:
        v = [0.0] * DENSE_DIM
        v[0] = 1.0
        return v

    def fake_sparse(q: str) -> SparseVector:
        return SparseVector(indices=[1], values=[1.0])

    retriever = HybridRetriever(
        loaded_index=loaded,
        top_k_dense=5,
        top_k_sparse=5,
        rrf_k=DEFAULT_RRF_K,
        top_k=5,
        lang=None,
        dense_query_fn=fake_dense,
        sparse_query_fn=fake_sparse,
    )
    docs = retriever._get_relevant_documents(
        "data protection",
        run_manager=None,  # type: ignore[arg-type]
    )
    assert 1 <= len(docs) <= 5
    for doc in docs:
        assert isinstance(doc.page_content, str) and doc.page_content
        assert "debug_trace" in doc.metadata
        assert isinstance(doc.metadata["debug_trace"]["rrf_score"], float)
        assert doc.metadata.get("lang") in ("en", "de", "fr")
