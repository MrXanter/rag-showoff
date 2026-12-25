#!/usr/bin/env python3
"""
Build the offline index artifact (parquet + manifest) and publish it to the
Hugging Face Dataset repo.

Inputs:
- data/chunked/{doc_id}/{lang}.jsonl (structure-aware chunks)
- data/embedded/{doc_id}/{lang}_dense.npy (L2-normalized dense vectors)
- data/embedded/{doc_id}/{lang}_sparse.jsonl (BM25 sparse indices/values)
- data/corpus_manifest.yaml, data/embedded/embedding_manifest.json

Outputs:
- data/index/{artifact_version}/index.parquet
- data/index/{artifact_version}/manifest.json
- HF Dataset {index_repo_id}/{artifact_version}/ (parquet + manifest)
"""

import argparse
import hashlib
import json
import logging
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

from rag_showoff.config import get_settings
from rag_showoff.ingest.chunk import MAX_TOKENS, MIN_TOKENS, OVERLAP_RATIO, TARGET_TOKENS
from rag_showoff.ingest.embed import (
    DENSE_DIM,
    DENSE_MODEL,
    DENSE_REVISION,
    SPARSE_MODEL,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("build_index")

CHUNKED_DIR = Path("data/chunked")
EMBEDDED_DIR = Path("data/embedded")
CORPUS_MANIFEST_PATH = Path("data/corpus_manifest.yaml")
EMBED_MANIFEST_PATH = EMBEDDED_DIR / "embedding_manifest.json"
INDEX_ROOT = Path("data/index")

LANGUAGES = ("en", "de", "fr")
PARQUET_FILENAME = "index.parquet"
MANIFEST_FILENAME = "manifest.json"
WRITE_BATCH_SIZE = 256

SCHEMA = pa.schema(
    [
        ("id", pa.string()),
        ("text", pa.string()),
        ("dense", pa.list_(pa.float32(), DENSE_DIM)),
        ("sparse_indices", pa.list_(pa.int64())),
        ("sparse_values", pa.list_(pa.float32())),
        ("payload", pa.string()),
    ]
)


@dataclass
class BuiltArtifact:
    version: str
    directory: Path
    parquet_path: Path
    manifest_path: Path
    manifest: dict[str, Any]


def sha256_file(path: Path) -> str:
    """Compute SHA256 of a file."""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def get_git_sha() -> str:
    """Return the commit SHA (env first, then git)."""
    env_sha = os.environ.get("GITHUB_SHA") or os.environ.get("GIT_SHA")
    if env_sha:
        return env_sha.strip()
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def load_corpus_manifest() -> dict[str, Any]:
    with CORPUS_MANIFEST_PATH.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_revision(model_id: str, requested: str, token: str | None) -> str:
    """Resolve a model revision to its commit SHA (fall back to requested)."""
    try:
        info = HfApi(token=token).model_info(model_id, revision=requested)
        return str(info.sha or requested)
    except Exception as exc:
        logger.warning(f"Could not resolve revision for {model_id}@{requested}: {exc}")
        return requested


def make_payload(chunk: dict[str, Any], doc_theme: str) -> str:
    """Build the JSON payload stored per chunk."""
    metadata = chunk.get("metadata") or {}
    payload = {
        "doc_id": chunk["doc_id"],
        "celex": chunk.get("celex", ""),
        "lang": chunk.get("lang", ""),
        "lang_code": chunk.get("lang_code", ""),
        "title": chunk.get("title", ""),
        "section_path": chunk.get("section_path", ""),
        "section_title": chunk.get("section_title", ""),
        "page_start": chunk.get("page_start"),
        "page_end": chunk.get("page_end"),
        "source_url": chunk.get("source_url", ""),
        "chunk_index": chunk.get("chunk_index"),
        "total_chunks": chunk.get("total_chunks"),
        "token_count": chunk.get("token_count"),
        "char_count": chunk.get("char_count"),
        "text": chunk.get("text", ""),
        "theme": metadata.get("theme", doc_theme),
        "parser": metadata.get("parser", ""),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def write_batch(
    writer: pq.ParquetWriter,
    batch: list[tuple[str, str, np.ndarray, list[int], list[float], str]],
) -> None:
    """Write a batch of rows to the parquet writer."""
    ids = [row[0] for row in batch]
    texts = [row[1] for row in batch]
    dense_flat = np.stack([row[2] for row in batch]).astype(np.float32, copy=False).reshape(-1)
    sparse_indices = [row[3] for row in batch]
    sparse_values = [row[4] for row in batch]
    payloads = [row[5] for row in batch]

    table = pa.Table.from_arrays(
        [
            pa.array(ids, type=pa.string()),
            pa.array(texts, type=pa.string()),
            pa.FixedSizeListArray.from_arrays(pa.array(dense_flat, type=pa.float32()), DENSE_DIM),
            pa.array(sparse_indices, type=pa.list_(pa.int64())),
            pa.array(sparse_values, type=pa.list_(pa.float32())),
            pa.array(payloads, type=pa.string()),
        ],
        schema=SCHEMA,
    )
    writer.write_table(table)


def load_doc_language(
    doc_id: str, lang: str
) -> tuple[list[dict[str, Any]], np.ndarray, list[dict[str, Any]]] | None:
    """Load chunks, dense vectors, and sparse vectors for one doc-language."""
    chunk_path = CHUNKED_DIR / doc_id / f"{lang}.jsonl"
    if not chunk_path.exists():
        return None

    chunks = load_jsonl(chunk_path)
    if not chunks:
        return None

    dense_path = EMBEDDED_DIR / doc_id / f"{lang}_dense.npy"
    sparse_path = EMBEDDED_DIR / doc_id / f"{lang}_sparse.jsonl"
    if not dense_path.exists() or not sparse_path.exists():
        raise FileNotFoundError(
            f"Embeddings incomplete for {doc_id}/{lang}: "
            f"dense={dense_path.exists()}, sparse={sparse_path.exists()}"
        )

    dense = np.load(dense_path)
    if dense.ndim != 2 or dense.shape[1] != DENSE_DIM:
        raise ValueError(f"{dense_path}: expected (*, {DENSE_DIM}), got {dense.shape}")
    if dense.shape[0] != len(chunks):
        raise ValueError(f"{doc_id}/{lang}: {len(chunks)} chunks but {dense.shape[0]} dense rows")

    sparse = load_jsonl(sparse_path)
    if len(sparse) != len(chunks):
        raise ValueError(f"{doc_id}/{lang}: {len(chunks)} chunks but {len(sparse)} sparse rows")
    for idx, sparse_row in enumerate(sparse):
        if len(sparse_row.get("indices", [])) != len(sparse_row.get("values", [])):
            raise ValueError(f"{doc_id}/{lang}: sparse row {idx} length mismatch")

    return chunks, dense, sparse


def build_artifact(
    out_dir: Path,
    version: str,
    token: str | None = None,
) -> BuiltArtifact:
    """Build the parquet artifact and manifest in out_dir."""
    started = time.time()
    logger.info("=" * 60)
    logger.info(f"Building index artifact {version} -> {out_dir}")
    logger.info("=" * 60)

    corpus_manifest = load_corpus_manifest()
    corpus_sha256 = str(corpus_manifest["corpus_sha256"])
    documents = corpus_manifest["documents"]

    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = out_dir / PARQUET_FILENAME
    manifest_path = out_dir / MANIFEST_FILENAME

    total_chunks = 0
    total_doc_languages = 0
    by_language: dict[str, int] = {lang: 0 for lang in LANGUAGES}
    by_theme: dict[str, int] = {}
    doc_counts: list[dict[str, Any]] = []
    excluded_docs: list[dict[str, Any]] = []

    batch: list[tuple[str, str, np.ndarray, list[int], list[float], str]] = []
    with pq.ParquetWriter(parquet_path, SCHEMA) as writer:
        for doc in documents:
            doc_id = doc["doc_id"]
            doc_theme = doc.get("theme", "")
            lang_counts: dict[str, int] = {}
            doc_total = 0

            for lang in LANGUAGES:
                loaded = load_doc_language(doc_id, lang)
                if loaded is None:
                    continue

                chunks, dense, sparse = loaded
                for chunk, vector, sparse_row in zip(chunks, dense, sparse, strict=True):
                    indices = [int(i) for i in sparse_row["indices"]]
                    values = [float(v) for v in sparse_row["values"]]
                    batch.append(
                        (
                            str(chunk["chunk_id"]),
                            str(chunk["text"]),
                            np.asarray(vector, dtype=np.float32),
                            indices,
                            values,
                            make_payload(chunk, doc_theme),
                        )
                    )
                    if len(batch) >= WRITE_BATCH_SIZE:
                        write_batch(writer, batch)
                        batch = []

                n = len(chunks)
                lang_counts[lang] = n
                doc_total += n
                total_doc_languages += 1
                by_language[lang] = by_language.get(lang, 0) + n
                by_theme[doc_theme] = by_theme.get(doc_theme, 0) + n
                logger.info(f"  {doc_id}/{lang}: {n} chunks")

            if doc_total == 0:
                excluded_docs.append({"doc_id": doc_id, "theme": doc_theme, "reason": "no chunks"})
            else:
                doc_counts.append(
                    {
                        "doc_id": doc_id,
                        "theme": doc_theme,
                        "chunks": doc_total,
                        "languages": lang_counts,
                    }
                )
                total_chunks += doc_total

        if batch:
            write_batch(writer, batch)

    if total_chunks == 0:
        raise RuntimeError("No chunks found to build the artifact")

    parquet_sha256 = sha256_file(parquet_path)
    parquet_size = parquet_path.stat().st_size

    dense_revision = resolve_revision(DENSE_MODEL, DENSE_REVISION, token)
    sparse_revision = resolve_revision(SPARSE_MODEL, "main", token)

    embed_manifest_sha = sha256_file(EMBED_MANIFEST_PATH) if EMBED_MANIFEST_PATH.exists() else ""

    manifest: dict[str, Any] = {
        "artifact_version": version,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_sha": get_git_sha(),
        "corpus_sha256": corpus_sha256,
        "dense_model": DENSE_MODEL,
        "dense_revision": dense_revision,
        "dense_revision_requested": DENSE_REVISION,
        "sparse_model": SPARSE_MODEL,
        "sparse_revision": sparse_revision,
        "embedding_dim": DENSE_DIM,
        "chunk_config": {
            "chunker": "structure-aware (article/recital/section headings)",
            "tokenizer": DENSE_MODEL,
            "target_tokens": TARGET_TOKENS,
            "min_tokens": MIN_TOKENS,
            "max_tokens": MAX_TOKENS,
            "overlap_ratio": OVERLAP_RATIO,
        },
        "counts": {
            "total_chunks": total_chunks,
            "total_documents": len(doc_counts),
            "total_doc_languages": total_doc_languages,
            "by_language": by_language,
            "by_theme": by_theme,
            "documents": doc_counts,
            "excluded_documents": excluded_docs,
        },
        "files": {
            "parquet": {
                "filename": PARQUET_FILENAME,
                "sha256": parquet_sha256,
                "size_bytes": parquet_size,
            },
            "manifest": {"filename": MANIFEST_FILENAME},
        },
        "schema": {
            "columns": [field.name for field in SCHEMA],
            "dense": f"fixed_size_list<float32>[{DENSE_DIM}]",
            "sparse_indices": "list<int64>",
            "sparse_values": "list<float32>",
            "payload": "json string",
        },
        "source": {
            "embedding_manifest": "data/embedded/embedding_manifest.json",
            "embedding_manifest_sha256": embed_manifest_sha,
        },
        "build": {
            "duration_seconds": round(time.time() - started, 2),
        },
    }

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")

    logger.info("Build complete:")
    logger.info(f"  rows: {total_chunks}")
    logger.info(f"  documents: {len(doc_counts)} (excluded: {len(excluded_docs)})")
    logger.info(f"  parquet: {parquet_path} ({parquet_size} bytes)")
    logger.info(f"  parquet sha256: {parquet_sha256}")
    logger.info(f"  manifest: {manifest_path}")

    return BuiltArtifact(
        version=version,
        directory=out_dir,
        parquet_path=parquet_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def publish_artifact(
    artifact: BuiltArtifact,
    repo_id: str,
    token: str | None,
) -> None:
    """Publish the versioned artifact folder to the HF Dataset repo."""
    api = HfApi(token=token)
    logger.info(f"Publishing {artifact.version}/ to dataset {repo_id} ...")
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="dataset",
        folder_path=str(artifact.directory),
        path_in_repo=artifact.version,
        commit_message=f"Publish index artifact {artifact.version}",
        token=token,
    )
    logger.info(f"Uploaded: https://huggingface.co/datasets/{repo_id}/tree/main/{artifact.version}")


def verify_remote(
    artifact: BuiltArtifact,
    repo_id: str,
    token: str | None,
) -> dict[str, str]:
    """Download the uploaded files and verify SHA256 against local copies."""
    expected = {
        artifact.parquet_path.name: sha256_file(artifact.parquet_path),
        artifact.manifest_path.name: sha256_file(artifact.manifest_path),
    }
    verified: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, expected_sha in expected.items():
            remote_name = f"{artifact.version}/{name}"
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=remote_name,
                repo_type="dataset",
                revision="main",
                local_dir=tmp,
                token=token,
            )
            actual_sha = sha256_file(Path(downloaded))
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"Checksum mismatch for {remote_name}: local={expected_sha} remote={actual_sha}"
                )
            size = Path(downloaded).stat().st_size
            logger.info(f"  verified {remote_name}: sha256={actual_sha} size={size} bytes")
            verified[name] = actual_sha

    manifest_parquet_sha = artifact.manifest["files"]["parquet"]["sha256"]
    if manifest_parquet_sha != expected[PARQUET_FILENAME]:
        raise RuntimeError("Manifest parquet sha256 does not match local parquet")

    return verified


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and publish the index artifact")
    parser.add_argument(
        "--skip-upload",
        action="store_true",
        help="Build the local artifact without publishing to HF",
    )
    parser.add_argument("--version", default=None, help="Override INDEX_VERSION")
    args = parser.parse_args()

    settings = get_settings()
    version = args.version or settings.index_version
    repo_id = settings.index_repo_id
    token = os.environ.get("HF_TOKEN") or (
        settings.hf_token.get_secret_value() if settings.hf_token else None
    )
    token = token or None

    artifact = build_artifact(INDEX_ROOT / version, version, token=token)

    if args.skip_upload:
        logger.info("Skipping upload (--skip-upload)")
        return
    if token is None:
        logger.warning("HF_TOKEN not set; relying on cached huggingface_hub login")

    publish_artifact(artifact, repo_id, token)
    verified = verify_remote(artifact, repo_id, token)

    logger.info("=" * 60)
    logger.info("Publish + checksum verification complete")
    logger.info(f"  artifact_version: {artifact.version}")
    logger.info(f"  dataset: https://huggingface.co/datasets/{repo_id}")
    logger.info(f"  rows: {artifact.manifest['counts']['total_chunks']}")
    logger.info(f"  parquet size: {artifact.manifest['files']['parquet']['size_bytes']} bytes")
    logger.info(f"  parquet sha256: {verified[PARQUET_FILENAME]}")
    logger.info(f"  manifest sha256: {verified[MANIFEST_FILENAME]}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
