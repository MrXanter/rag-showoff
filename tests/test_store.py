import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from qdrant_client.models import Distance, Modifier, SparseVector

from rag_showoff.ingest.build_index import SCHEMA
from rag_showoff.ingest.embed import DENSE_DIM
from rag_showoff.retrieval.store import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    LoadedIndex,
    build_lang_filter,
    load_index,
    point_id_for,
)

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


@pytest.fixture(scope="module")
def mini_parquet(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("mini_index")
    path = directory / "index.parquet"
    payloads = [
        json.dumps(
            {
                "doc_id": row["id"].split(":")[0],
                "lang": row["lang"],
                "celex": "",
                "title": "Mini test doc",
            }
        )
        for row in ROWS
    ]
    flat_dense = [value for row in ROWS for value in row["dense"]]
    table = pa.Table.from_arrays(
        [
            pa.array([row["id"] for row in ROWS], type=pa.string()),
            pa.array([f"text for {row['id']}" for row in ROWS], type=pa.string()),
            pa.FixedSizeListArray.from_arrays(
                pa.array(flat_dense, type=pa.float32()),
                DENSE_DIM,
            ),
            pa.array([row["indices"] for row in ROWS], type=pa.list_(pa.int64())),
            pa.array([row["values"] for row in ROWS], type=pa.list_(pa.float32())),
            pa.array(payloads, type=pa.string()),
        ],
        schema=SCHEMA,
    )
    pq.write_table(table, path)
    return path


@pytest.fixture(scope="module")
def loaded(mini_parquet: Path) -> LoadedIndex:
    return load_index(
        mini_parquet,
        collection_name="mini_store",
        embedding_dim=DENSE_DIM,
        batch_size=2,
    )


def test_load_index_collection_config(loaded: LoadedIndex) -> None:
    assert loaded.chunk_count == len(ROWS)

    info = loaded.client.get_collection(loaded.collection_name)
    vectors = info.config.params.vectors
    assert isinstance(vectors, dict)
    dense = vectors[DENSE_VECTOR_NAME]
    assert dense.size == DENSE_DIM
    assert dense.distance == Distance.COSINE

    sparse_vectors = info.config.params.sparse_vectors
    assert sparse_vectors is not None
    sparse = sparse_vectors[SPARSE_VECTOR_NAME]
    assert sparse.modifier == Modifier.IDF


def test_dense_and_sparse_vectors_load(loaded: LoadedIndex) -> None:
    points, _ = loaded.client.scroll(
        loaded.collection_name,
        with_vectors=True,
        with_payload=True,
        limit=10,
    )
    by_chunk = {point.payload["chunk_id"]: point for point in points if point.payload}
    assert set(by_chunk) == {row["id"] for row in ROWS}
    for row in ROWS:
        assert by_chunk[row["id"]].id == point_id_for(row["id"])

    for row in ROWS:
        point = by_chunk[row["id"]]
        assert isinstance(point.vector, dict)
        dense = point.vector[DENSE_VECTOR_NAME]
        assert len(dense) == DENSE_DIM
        assert dense == pytest.approx(row["dense"])

        sparse = point.vector[SPARSE_VECTOR_NAME]
        assert isinstance(sparse, SparseVector)
        assert sparse.indices == row["indices"]
        assert sparse.values == pytest.approx(row["values"])

        assert point.payload is not None
        assert point.payload["lang"] == row["lang"]


def test_lang_filter_restricts_results(loaded: LoadedIndex) -> None:
    query = [0.0] * DENSE_DIM
    query[0] = 1.0

    result = loaded.client.query_points(
        loaded.collection_name,
        query=query,
        using=DENSE_VECTOR_NAME,
        query_filter=build_lang_filter("de"),
        limit=10,
    )
    assert [point.payload["lang"] for point in result.points if point.payload] == ["de"]
    assert [point.payload["chunk_id"] for point in result.points if point.payload] == [
        "doc1:de:art-1:bbbb2222"
    ]

    all_result = loaded.client.query_points(
        loaded.collection_name,
        query=query,
        using=DENSE_VECTOR_NAME,
        limit=10,
    )
    assert len(all_result.points) == len(ROWS)

    empty_result = loaded.client.query_points(
        loaded.collection_name,
        query=query,
        using=DENSE_VECTOR_NAME,
        query_filter=build_lang_filter("es"),
        limit=10,
    )
    assert empty_result.points == []


def test_lang_filter_none_returns_none() -> None:
    assert build_lang_filter(None) is None


def test_sparse_query_with_lang_filter(loaded: LoadedIndex) -> None:
    result = loaded.client.query_points(
        loaded.collection_name,
        query=SparseVector(indices=[1], values=[1.0]),
        using=SPARSE_VECTOR_NAME,
        query_filter=build_lang_filter("en"),
        limit=10,
    )
    chunk_ids = {point.payload["chunk_id"] for point in result.points if point.payload}
    assert "doc1:en:art-1:aaaa1111" in chunk_ids
    assert "doc2:en:art-2:cccc3333" in chunk_ids
    assert all(point.payload["lang"] == "en" for point in result.points if point.payload)


def test_load_index_missing_artifact(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_index(tmp_path / "missing.parquet")
