"""
Hybrid (dense + sparse) retriever over an in-memory Qdrant index.

Wraps :mod:`rag_showoff.retrieval.store` in a LangChain
:class:`langchain_core.retrievers.BaseRetriever`.  Each ``retrieve`` call:

1. embeds the query into a dense vector (``dense_query_fn``) and a sparse
   BM25 vector (``sparse_query_fn``);
2. runs dense + sparse prefetch (``top_k_dense`` / ``top_k_sparse`` each);
3. fuses with reciprocal rank fusion (``RrfQuery(rrf=Rrf(k=rrf_k))``);
4. applies an optional ``lang`` payload filter;
5. returns the top ``top_k`` :class:`langchain_core.documents.Document`s with
   the chunk payload in ``metadata`` and a debug trace under
   ``metadata["debug_trace"]``.

The embed functions are injected (not constructed here) so the retriever is
GPU-/network-free in tests.  The pipeline (3.4) wires them to the real
Qwen3-Embedding-0.6B + FastEmbed BM25 models.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any, ClassVar

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import Field
from qdrant_client.models import (
    Prefetch,
    Rrf,
    RrfQuery,
    SparseVector,
)

from rag_showoff.retrieval.store import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    LoadedIndex,
    build_lang_filter,
)

logger = logging.getLogger(__name__)

# Default retrieval parameters mirror ``src/rag_showoff/config.py``.
DEFAULT_TOP_K_DENSE = 20
DEFAULT_TOP_K_SPARSE = 20
DEFAULT_RRF_K = 60
DEFAULT_TOP_K = 5


class HybridRetriever(BaseRetriever):
    """LangChain retriever: dense + sparse prefetch fused with RRF."""

    loaded_index: LoadedIndex
    top_k_dense: int = Field(default=DEFAULT_TOP_K_DENSE, gt=0)
    top_k_sparse: int = Field(default=DEFAULT_TOP_K_SPARSE, gt=0)
    rrf_k: int = Field(default=DEFAULT_RRF_K, gt=0)
    top_k: int = Field(default=DEFAULT_TOP_K, gt=0)
    lang: str | None = None

    # Query embedding callables: str -> list[float] / SparseVector.
    # Injected at construction so tests can supply deterministic fakes.
    dense_query_fn: Callable[[str], list[float]] | None = None
    sparse_query_fn: Callable[[str], SparseVector] | None = None

    model_config: ClassVar = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        client = self.loaded_index.client
        collection = self.loaded_index.collection_name

        # --- 1. Embed query ------------------------------------------------
        if self.dense_query_fn is None:
            raise ValueError(
                "HybridRetriever.dense_query_fn is not set; "
                "provide a callable that embeds a query string to a dense "
                "vector."
            )
        if self.sparse_query_fn is None:
            raise ValueError(
                "HybridRetriever.sparse_query_fn is not set; "
                "provide a callable that embeds a query string to a "
                "sparse BM25 vector."
            )

        dense_query = self.dense_query_fn(query)
        sparse_query = self.sparse_query_fn(query)

        # --- 2. Prefetch (dense + sparse) + RRF fusion --------------------
        prefetch = [
            Prefetch(
                query=dense_query,
                using=DENSE_VECTOR_NAME,
                limit=self.top_k_dense,
            ),
            Prefetch(
                query=sparse_query,
                using=SPARSE_VECTOR_NAME,
                limit=self.top_k_sparse,
            ),
        ]
        query_filter = build_lang_filter(self.lang) if self.lang else None

        response = client.query_points(
            collection_name=collection,
            prefetch=prefetch,
            query=RrfQuery(rrf=Rrf(k=self.rrf_k)),
            query_filter=query_filter,
            limit=self.top_k,
            with_payload=True,
            with_vectors=False,
            with_prefetch_scores=True,
        )

        # --- 3. Build Documents + debug trace ----------------------------
        documents: list[Document] = []
        for point in response.points:
            payload = dict(point.payload or {})
            text = payload.pop("text", "")
            debug_trace: dict[str, Any] = {
                "rrf_score": point.score,
                "chunk_id": payload.get("chunk_id"),
                "dense_prefetch_score": None,
                "sparse_prefetch_score": None,
            }
            prefetch_results = point.prefetch or []
            for pf in prefetch_results:
                if pf is None:
                    continue
                if debug_trace["dense_prefetch_score"] is None:
                    debug_trace["dense_prefetch_score"] = pf.score
                else:
                    debug_trace["sparse_prefetch_score"] = pf.score

            documents.append(
                Document(
                    id=str(point.id),
                    page_content=text,
                    metadata={
                        **payload,
                        "debug_trace": debug_trace,
                    },
                )
            )

        logger.info(
            "retrieve query=%r lang=%s top_k=%d -> %d documents",
            query,
            self.lang,
            self.top_k,
            len(documents),
        )
        return documents
