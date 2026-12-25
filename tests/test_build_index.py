import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest

from rag_showoff.ingest.build_index import MANIFEST_FILENAME, PARQUET_FILENAME
from rag_showoff.ingest.embed import DENSE_DIM, DENSE_MODEL, SPARSE_MODEL

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = PROJECT_ROOT / "data" / "index" / "v1"
PARQUET_PATH = ARTIFACT_DIR / PARQUET_FILENAME
MANIFEST_PATH = ARTIFACT_DIR / MANIFEST_FILENAME
EXPECTED_COLUMNS = (
    "id",
    "text",
    "dense",
    "sparse_indices",
    "sparse_values",
    "payload",
)
REQUIRED_MANIFEST_KEYS = {
    "artifact_version",
    "created_at",
    "git_sha",
    "corpus_sha256",
    "dense_model",
    "dense_revision",
    "sparse_model",
    "embedding_dim",
    "chunk_config",
    "counts",
    "files",
    "schema",
}
EXPECTED_TOTAL_CHUNKS = 26679


@pytest.fixture(scope="module")
def manifest() -> dict[str, Any]:
    assert MANIFEST_PATH.is_file(), f"Missing artifact manifest: {MANIFEST_PATH}"
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def parquet() -> pq.ParquetFile:
    assert PARQUET_PATH.is_file(), f"Missing parquet artifact: {PARQUET_PATH}"
    return pq.ParquetFile(PARQUET_PATH)


def test_manifest_schema(manifest: dict[str, Any]) -> None:
    assert manifest.keys() >= REQUIRED_MANIFEST_KEYS
    assert manifest["artifact_version"] == "v1"
    assert isinstance(manifest["created_at"], str)
    assert manifest["created_at"].endswith("Z")
    assert isinstance(manifest["git_sha"], str)
    assert manifest["git_sha"]
    assert isinstance(manifest["corpus_sha256"], str)
    assert len(manifest["corpus_sha256"]) == 64

    assert manifest["dense_model"] == DENSE_MODEL
    assert manifest["dense_revision"]
    assert manifest["sparse_model"] == SPARSE_MODEL
    assert manifest["embedding_dim"] == DENSE_DIM == 1024

    chunk_config = manifest["chunk_config"]
    assert chunk_config["target_tokens"] == 500
    assert chunk_config["min_tokens"] == 350
    assert chunk_config["max_tokens"] == 650
    assert chunk_config["overlap_ratio"] == pytest.approx(0.12)

    counts = manifest["counts"]
    assert counts["total_chunks"] == EXPECTED_TOTAL_CHUNKS
    assert counts["total_documents"] == 31
    assert counts["total_doc_languages"] == 93
    assert sum(doc["chunks"] for doc in counts["documents"]) == counts["total_chunks"]

    files = manifest["files"]
    assert files["parquet"]["filename"] == PARQUET_FILENAME
    assert files["parquet"]["sha256"]
    assert files["parquet"]["size_bytes"] > 0
    assert files["manifest"]["filename"] == MANIFEST_FILENAME

    schema = manifest["schema"]
    assert schema["columns"] == list(EXPECTED_COLUMNS)
    assert schema["dense"] == f"fixed_size_list<float32>[{DENSE_DIM}]"


def test_parquet_round_trip_shape(
    parquet: pq.ParquetFile,
    manifest: dict[str, Any],
) -> None:
    assert parquet.metadata is not None
    assert parquet.metadata.num_rows == manifest["counts"]["total_chunks"]
    assert parquet.metadata.num_rows == EXPECTED_TOTAL_CHUNKS

    schema = parquet.schema_arrow
    assert schema.names == list(EXPECTED_COLUMNS)

    fields = {field.name: field.type for field in schema}
    assert pa.types.is_string(fields["id"])
    assert pa.types.is_string(fields["text"])
    assert pa.types.is_string(fields["payload"])

    dense_type = fields["dense"]
    assert isinstance(dense_type, pa.FixedSizeListType)
    assert dense_type.list_size == DENSE_DIM == 1024
    assert pa.types.is_float32(dense_type.value_type)

    sparse_indices_type = fields["sparse_indices"]
    assert isinstance(sparse_indices_type, pa.ListType)
    assert pa.types.is_int64(sparse_indices_type.value_type)

    sparse_values_type = fields["sparse_values"]
    assert isinstance(sparse_values_type, pa.ListType)
    assert pa.types.is_float32(sparse_values_type.value_type)


def test_parquet_has_no_nulls_and_uniform_dense_dim(
    parquet: pq.ParquetFile,
    manifest: dict[str, Any],
) -> None:
    expected_rows = manifest["counts"]["total_chunks"]
    for column in EXPECTED_COLUMNS:
        array = parquet.read(columns=[column]).column(0)
        assert len(array) == expected_rows
        assert array.null_count == 0

        if column == "dense":
            assert isinstance(array.type, pa.FixedSizeListType)
            assert array.type.list_size == DENSE_DIM == 1024
            lengths = pc.list_value_length(array)
            assert lengths.null_count == 0
            assert pc.min(lengths).as_py() == DENSE_DIM
            assert pc.max(lengths).as_py() == DENSE_DIM
