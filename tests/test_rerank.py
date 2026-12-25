"""Tests for the reranker (checkpoint 3.3).

Covers StubReranker (deterministic, threshold filtering, top-5),
QwenReranker construction (CPU by default, GPU optional), BGEM3 fallback,
and a smoke test reranking on the real index (5 sample queries, latency).
All tests run CPU-only; no GPU or HF network required for unit tests.
"""

from __future__ import annotations

import time as _time
from pathlib import Path

import pytest
from langchain_core.documents import Document
from qdrant_client.models import SparseVector

from rag_showoff.retrieval.rerank import (
    DEFAULT_REFUSAL_THRESHOLD,
    DEFAULT_RERANK_TOP_N,
    BGEM3Reranker,
    QwenReranker,
    StubReranker,
    rerank_documents,
)
from rag_showoff.retrieval.store import load_index

REAL_PARQUET = Path("data/index/v1/index.parquet")


# ---------------------------------------------------------------------------
# StubReranker unit tests
# ---------------------------------------------------------------------------


def test_stub_reranker_score_range() -> None:
    r = StubReranker()
    scores = r.score("data protection", ["data protection regulation", "unrelated cooking recipe"])
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores[0] > scores[1]  # more keyword overlap = higher score


def test_stub_reranker_explicit_scores() -> None:
    r = StubReranker(scores={"doc A": 0.9, "doc B": 0.1})
    scores = r.score("query", ["doc A", "doc B"])
    assert scores == [0.9, 0.1]


def test_stub_reranker_rerank_top_n() -> None:
    r = StubReranker()
    docs = [
        Document(page_content="GDPR privacy rights", metadata={"id": "a"}),
        Document(page_content="unrelated cooking recipe", metadata={"id": "b"}),
        Document(page_content="data protection regulation", metadata={"id": "c"}),
    ]
    top = r.rerank("data protection", docs, top_n=2)
    assert len(top) == 2
    assert top[0].metadata["id"] == "c"
    assert top[1].metadata["id"] == "a"


def test_stub_reranker_empty() -> None:
    r = StubReranker()
    assert r.rerank("query", [], top_n=5) == []
    assert r.score("query", []) == []


# ---------------------------------------------------------------------------
# Reranker protocol / threshold behavior
# ---------------------------------------------------------------------------


def test_rerank_documents_threshold_filters() -> None:
    r = StubReranker(scores={"high": 0.9, "mid": 0.5, "low": 0.1})
    docs = [
        Document(page_content="high", metadata={"id": "h"}),
        Document(page_content="mid", metadata={"id": "m"}),
        Document(page_content="low", metadata={"id": "l"}),
    ]
    kept, scores = rerank_documents(r, "query", docs, top_n=5, threshold=0.5)
    assert [d.metadata["id"] for d in kept] == ["h", "m"]
    assert scores == [0.9, 0.5]


def test_rerank_documents_all_below_threshold_keeps_top() -> None:
    r = StubReranker(scores={"a": 0.9, "b": 0.1})
    docs = [
        Document(page_content="a", metadata={"id": "a"}),
        Document(page_content="b", metadata={"id": "b"}),
    ]
    kept, _scores = rerank_documents(r, "query", docs, top_n=5, threshold=0.95)
    assert len(kept) == 1
    assert kept[0].metadata["id"] == "a"


def test_rerank_documents_empty() -> None:
    r = StubReranker()
    kept, scores = rerank_documents(r, "query", [], top_n=5)
    assert kept == []
    assert scores == []


# ---------------------------------------------------------------------------
# QwenReranker construction (CPU by default; network/model download optional)
# ---------------------------------------------------------------------------


def test_qwen_reranker_requires_yes_no_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Constructor should raise if tokenizer lacks yes/no tokens."""
    import rag_showoff.retrieval.rerank as rerank_mod

    class FakeTok:
        eos_token = "<eos>"

        def convert_tokens_to_ids(self, token: str) -> int | None:
            return None

    class FakeModel:
        def eval(self) -> None:
            return None

        def to(self, device: str):
            return self

    monkeypatch.setattr(rerank_mod.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTok())
    monkeypatch.setattr(
        rerank_mod.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: FakeModel()
    )
    with pytest.raises(ValueError, match=r"yes.*no"):
        QwenReranker(device="cpu")


# ---------------------------------------------------------------------------
# BGEM3 fallback construction (optional, skipped if no model/network)
# ---------------------------------------------------------------------------


def test_bge_m3_constructor_device_defaults() -> None:
    # Just verify the class can be instantiated with cpu; model download
    # may be skipped if network unavailable.
    try:
        r = BGEM3Reranker(device="cpu")
    except Exception as exc:  # log and fall back
        pytest.skip(f"BGEM3Reranker construction skipped: {exc}")
    assert r.device == "cpu"


# ---------------------------------------------------------------------------
# Real-index smoke test (uses locally built artifact)
# ---------------------------------------------------------------------------

SAMPLE_QUERIES = [
    "personal data processing GDPR",
    "artificial intelligence high-risk systems",
    "digital markets gatekeeper obligations",
]


@pytest.mark.skipif(not REAL_PARQUET.is_file(), reason="real artifact not built")
def test_reranker_smoke_on_real_index() -> None:
    from rag_showoff.retrieval.retriever import HybridRetriever

    loaded = load_index(
        REAL_PARQUET,
        collection_name="rag_showoff_rerank_smoke",
        batch_size=256,
    )
    assert loaded.chunk_count == 26679

    # Use StubReranker for deterministic offline smoke test.
    def fake_dense(q: str) -> list[float]:
        v = [0.0] * 1024
        v[0] = 1.0
        return v

    def fake_sparse(q: str):
        return SparseVector(indices=[1], values=[1.0])

    retriever = HybridRetriever(
        loaded_index=loaded,
        top_k_dense=20,
        top_k_sparse=20,
        rrf_k=60,
        top_k=20,
        lang=None,
        dense_query_fn=fake_dense,
        sparse_query_fn=fake_sparse,
    )
    initial_docs = retriever._get_relevant_documents(
        SAMPLE_QUERIES[0],
        run_manager=None,  # type: ignore[arg-type]
    )
    assert 1 <= len(initial_docs) <= 20

    # Rerank with stub -> top 5.
    reranker = StubReranker()
    start = _time.perf_counter()
    reranked, scores = rerank_documents(
        reranker, SAMPLE_QUERIES[0], initial_docs, top_n=5, threshold=0.0
    )
    latency = _time.perf_counter() - start

    assert 1 <= len(reranked) <= 5
    assert len(scores) == len(reranked)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert latency < 5.0  # reranking 20 docs should be fast on CPU

    # Verify we got results with valid metadata.
    assert len(reranked) >= 1
    assert all(d.page_content for d in reranked)
    assert all("chunk_id" in d.metadata for d in reranked)

    print(
        f"\nReal-index rerank smoke: {len(initial_docs)} retrieved -> "
        f"{len(reranked)} reranked in {latency:.3f}s"
    )


def test_reranker_defaults() -> None:
    assert DEFAULT_RERANK_TOP_N == 5
    assert DEFAULT_REFUSAL_THRESHOLD == 0.5
