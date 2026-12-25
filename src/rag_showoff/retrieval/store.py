"""In-memory Qdrant index loader.

Builds a :class:`QdrantClient` backed by ``":memory:"`` from the parquet
artifact written by :mod:`rag_showoff.ingest.build_index`.

The collection has two named vectors:

* ``dense`` -- 1024-dim Cosine vector (Qwen3-Embedding-0.6B).
* ``bm25`` -- sparse vector with Qdrant's ``Modifier.IDF`` enabled (BM25).

Note: Qdrant local in-memory mode brute-forces all points and logs a
performance warning above ~20k points. The production artifact has 26,679
chunks, which is slightly above that threshold but still loads in memory for
this demo; see the measured boot time in the checkpoint report.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.compute as pc  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    Modifier,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from rag_showoff.config import get_settings

logger = logging.getLogger(__name__)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"
DEFAULT_UPSERT_BATCH_SIZE = 256
DEFAULT_PARQUET_PATH = Path("data/index/v1/index.parquet")

_POINT_ID_NAMESPACE = uuid.NAMESPACE_URL


@dataclass(frozen=True)
class LoadedIndex:
    """Handle to an in-memory Qdrant collection loaded from parquet."""

    client: QdrantClient
    collection_name: str
    chunk_count: int
    load_seconds: float
    parquet_path: Path


def point_id_for(chunk_id: str) -> str:
    """Map an arbitrary chunk id to a deterministic Qdrant-compatible UUID."""
    return str(uuid.uuid5(_POINT_ID_NAMESPACE, f"rag_showoff:{chunk_id}"))


def build_lang_filter(lang: str | None) -> Filter | None:
    """Return a payload filter restricting results to ``lang`` (if given)."""
    if lang is None:
        return None
    return Filter(
        must=[FieldCondition(key="lang", match=MatchValue(value=lang))],
    )


def create_collection(
    client: QdrantClient,
    collection_name: str,
    embedding_dim: int = 1024,
) -> None:
    """Create the named-vector collection (dense Cosine + BM25 sparse)."""
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            DENSE_VECTOR_NAME: VectorParams(
                size=embedding_dim,
                distance=Distance.COSINE,
            ),
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: SparseVectorParams(
                index=SparseIndexParams(on_disk=False),
                modifier=Modifier.IDF,
            ),
        },
    )


def _dense_rows(batch: pa.RecordBatch, embedding_dim: int) -> list[list[float]]:
    """Extract dense vectors from an Arrow batch without per-element Python boxing."""
    flat = pc.list_flatten(batch.column("dense"))
    array = flat.to_numpy(zero_copy_only=False).astype("float32", copy=False)
    return cast(list[list[float]], array.reshape(batch.num_rows, embedding_dim).tolist())


def _points_from_batch(
    batch: pa.RecordBatch,
    embedding_dim: int,
) -> list[PointStruct]:
    ids = batch.column("id").to_pylist()
    dense = _dense_rows(batch, embedding_dim)
    sparse_indices = batch.column("sparse_indices").to_pylist()
    sparse_values = batch.column("sparse_values").to_pylist()
    payloads = batch.column("payload").to_pylist()

    points: list[PointStruct] = []
    for chunk_id, vector, indices, values, payload_json in zip(
        ids, dense, sparse_indices, sparse_values, payloads, strict=True
    ):
        payload: dict[str, Any] = json.loads(payload_json)
        payload.setdefault("chunk_id", chunk_id)
        points.append(
            PointStruct(
                id=point_id_for(str(chunk_id)),
                vector={
                    DENSE_VECTOR_NAME: vector,
                    SPARSE_VECTOR_NAME: SparseVector(
                        indices=[int(i) for i in indices],
                        values=[float(v) for v in values],
                    ),
                },
                payload=payload,
            )
        )
    return points


def load_index(
    parquet_path: Path = DEFAULT_PARQUET_PATH,
    *,
    collection_name: str | None = None,
    embedding_dim: int | None = None,
    batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    client: QdrantClient | None = None,
) -> LoadedIndex:
    """Load the parquet artifact into an in-memory Qdrant collection.

    ``collection_name`` defaults to ``Settings.qdrant_collection``; pass a
    pre-built ``client`` (e.g. for tests) or let the loader create
    ``QdrantClient(location=":memory:")``.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Parquet artifact not found: {parquet_path}")

    settings = get_settings()
    name = collection_name or settings.qdrant_collection
    dim = embedding_dim if embedding_dim is not None else settings.embedding_dim

    started = time.perf_counter()
    qdrant = client or QdrantClient(location=":memory:")

    if qdrant.collection_exists(name):
        qdrant.delete_collection(name)
    create_collection(qdrant, name, embedding_dim=dim)

    parquet = pq.ParquetFile(parquet_path)
    total = 0
    batches = parquet.iter_batches(
        batch_size=batch_size,
        columns=("id", "dense", "sparse_indices", "sparse_values", "payload"),
    )
    for batch in batches:
        points = _points_from_batch(batch, dim)
        qdrant.upsert(collection_name=name, points=points, wait=True)
        total += len(points)
        if total % (batch_size * 10) < batch_size:
            logger.info("Upserted %d chunks...", total)

    elapsed = time.perf_counter() - started
    logger.info("Loaded %d chunks into %s in %.2f s", total, name, elapsed)
    return LoadedIndex(
        client=qdrant,
        collection_name=name,
        chunk_count=total,
        load_seconds=elapsed,
        parquet_path=parquet_path,
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    parser = argparse.ArgumentParser(description="Benchmark in-memory Qdrant index load")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET_PATH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_UPSERT_BATCH_SIZE)
    args = parser.parse_args()

    loaded = load_index(args.parquet, batch_size=args.batch_size)
    print(
        json.dumps(
            {
                "collection": loaded.collection_name,
                "chunks": loaded.chunk_count,
                "load_seconds": round(loaded.load_seconds, 2),
                "parquet": str(loaded.parquet_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
