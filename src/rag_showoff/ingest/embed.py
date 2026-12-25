#!/usr/bin/env python3
"""
Embed chunks with Qwen3-Embedding-0.6B (dense) + BM25 (sparse) using transformers directly.

Outputs:
- data/embedded/{doc_id}/{lang}_dense.npy (float32, normalized, shape: n_chunks x 1024)
- data/embedded/{doc_id}/{lang}_sparse.jsonl (BM25 indices/values per chunk)
- data/embedded/embedding_manifest.json (metadata, counts, dims, model revision)
"""

import gc
import hashlib
import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("embed")

CHUNKED_DIR = Path("data/chunked")
EMBEDDED_DIR = Path("data/embedded")
MANIFEST_PATH = Path("data/corpus_manifest.yaml")
EMBED_MANIFEST_PATH = EMBEDDED_DIR / "embedding_manifest.json"

# Model config
DENSE_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DENSE_REVISION = "main"
DENSE_DIM = 1024
SPARSE_MODEL = "Qdrant/bm25"
BATCH_SIZE = 8  # Batch size for 4GB GPU (reduced from 16 due to OOM)


@dataclass
class EmbeddingManifest:
    created_at: str
    dense_model: str
    dense_revision: str
    dense_dim: int
    sparse_model: str
    total_chunks: int
    total_documents: int
    documents: list[dict[str, Any]]
    config: dict[str, Any]


def load_manifest() -> dict:
    with MANIFEST_PATH.open() as f:
        return yaml.safe_load(f)


def get_dense_model():
    """Load Qwen3 embedding model using SentenceTransformer."""
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError:
        logger.error("sentence-transformers not installed")
        raise

    logger.info(f"Loading {DENSE_MODEL} (revision: {DENSE_REVISION})...")
    model = SentenceTransformer(
        DENSE_MODEL,
        revision=DENSE_REVISION,
        trust_remote_code=True,
        model_kwargs={"dtype": torch.float16},
        device="cuda",
    )
    logger.info(f"Model loaded: {model.get_embedding_dimension()} dimensions on {model.device}")
    return model


def get_sparse_model():
    """Load BM25 model via FastEmbed."""
    try:
        from fastembed import SparseTextEmbedding
    except ImportError:
        logger.error("fastembed not installed")
        raise

    logger.info(f"Loading {SPARSE_MODEL}...")
    model = SparseTextEmbedding(model_name=SPARSE_MODEL)
    # Limit to 1 thread to reduce CPU usage
    model.threads = 1
    logger.info(f"Sparse model loaded (threads={model.threads})")
    return model


def load_chunks(doc_id: str, lang: str) -> list[dict]:
    """Load chunks from JSONL."""
    path = CHUNKED_DIR / doc_id / f"{lang}.jsonl"
    if not path.exists():
        return []

    chunks = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def write_batch_dense(embeddings: np.ndarray, out_dir: Path, batch_idx: int):
    """Write a single batch of dense embeddings to a separate file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    emb = embeddings.astype(np.float32)
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    emb = emb / norms
    batch_path = out_dir / f"batch_{batch_idx:05d}.npy"
    np.save(batch_path, emb)


def append_sparse(sparse_embeddings: list[dict], out_path: Path):
    """Append sparse embeddings to JSONL."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        for emb in sparse_embeddings:
            f.write(json.dumps(emb, ensure_ascii=False) + "\n")


def format_instruction(text: str) -> str:
    """Format text with Qwen3 instruction template."""
    return (
        f"Instruct: Given a question about EU law, retrieve relevant legal passages\nQuery: {text}"
    )


def embed_dense_batch(dense_model, texts: list[str]) -> np.ndarray:
    """Generate dense embeddings for a batch of texts."""
    embeddings = dense_model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings


def embed_sparse_batch(sparse_model, texts: list[str]) -> list[dict]:
    """Generate BM25 sparse embeddings for a batch."""
    sparse_results = list(sparse_model.embed(texts))
    sparse_embeddings = []
    for se in sparse_results:
        sparse_embeddings.append(
            {
                "indices": se.indices.tolist()
                if hasattr(se.indices, "tolist")
                else list(se.indices),
                "values": se.values.tolist() if hasattr(se.values, "tolist") else list(se.values),
            }
        )
    return sparse_embeddings


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA256 of file."""
    if not file_path.exists():
        return ""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def concatenate_batches(batch_dir: Path, final_path: Path) -> tuple[int, str]:
    """Concatenate all batch files into final array."""
    batch_files = sorted(batch_dir.glob("batch_*.npy"))
    if not batch_files:
        return 0, ""

    # Load and concatenate
    arrays = [np.load(f) for f in batch_files]
    combined = np.vstack(arrays)
    np.save(final_path, combined)

    # Compute hash
    hash_val = compute_file_hash(final_path)

    # Clean up batch files
    for f in batch_files:
        f.unlink()

    return len(combined), hash_val


def verify_existing_output(dense_final_path: Path, sparse_path: Path, expected_chunks: int) -> bool:
    """Check if output files exist and have the expected number of chunks."""
    if not dense_final_path.exists() or not sparse_path.exists():
        return False
    try:
        dense_arr = np.load(dense_final_path, mmap_mode="r")
        if dense_arr.shape[0] != expected_chunks or dense_arr.shape[1] != DENSE_DIM:
            return False
        # Quick sparse line count
        sparse_count = 0
        with sparse_path.open() as f:
            for _ in f:
                sparse_count += 1
        return sparse_count == expected_chunks
    except Exception:
        return False


def process_language(
    model,
    sparse_model,
    doc_id: str,
    lang: str,
    doc_info: dict,
) -> int:
    """Process a single language for a document. Returns number of chunks processed."""
    import torch

    chunks = load_chunks(doc_id, lang)
    if not chunks:
        logger.info(f"  {lang}: no chunks, skipping")
        doc_info["languages"][lang] = {"chunks": 0, "skipped": True}
        return 0

    n_chunks = len(chunks)

    dense_batch_dir = EMBEDDED_DIR / doc_id / f"{lang}_dense_batches"
    sparse_path = EMBEDDED_DIR / doc_id / f"{lang}_sparse.jsonl"
    dense_final_path = EMBEDDED_DIR / doc_id / f"{lang}_dense.npy"

    # Skip if already processed correctly
    if verify_existing_output(dense_final_path, sparse_path, n_chunks):
        logger.info(f"  {lang}: already embedded ({n_chunks} chunks), skipping")
        # Get existing hashes for manifest
        dense_hash = compute_file_hash(dense_final_path)
        sparse_hash = compute_file_hash(sparse_path)
        doc_info["languages"][lang] = {
            "chunks": n_chunks,
            "dense_shape": [n_chunks, DENSE_DIM],
            "dense_sha256": dense_hash,
            "sparse_sha256": sparse_hash,
        }
        return n_chunks

    logger.info(f"  {lang}: embedding {n_chunks} chunks in batches of {BATCH_SIZE}...")

    # Remove existing files to start fresh
    if dense_final_path.exists():
        dense_final_path.unlink()
    if sparse_path.exists():
        sparse_path.unlink()
    if dense_batch_dir.exists():
        shutil.rmtree(dense_batch_dir)

    total_processed = 0
    batch_idx = 0

    for batch_start in range(0, n_chunks, BATCH_SIZE):
        batch_end = min(batch_start + BATCH_SIZE, n_chunks)
        batch_chunks = chunks[batch_start:batch_end]
        batch_texts = [format_instruction(c["text"]) for c in batch_chunks]
        sparse_texts = [c["text"] for c in batch_chunks]

        # Dense
        dense_emb = embed_dense_batch(model, batch_texts)
        write_batch_dense(dense_emb, dense_batch_dir, batch_idx)

        # Sparse
        sparse_emb = embed_sparse_batch(sparse_model, sparse_texts)
        append_sparse(sparse_emb, sparse_path)

        total_processed += len(batch_chunks)
        batch_idx += 1

        # Progress
        total_batches = (n_chunks + BATCH_SIZE - 1) // BATCH_SIZE
        logger.info(f"    batch {batch_idx}/{total_batches} done ({total_processed}/{n_chunks})")

        # Free memory aggressively
        del dense_emb, sparse_emb, batch_texts, sparse_texts, batch_chunks
        gc.collect()
        torch.cuda.empty_cache()
        # Longer delay to let CPU cool (adjust as needed)
        time.sleep(0.5)

    # Concatenate dense batches
    logger.info(f"    concatenating {batch_idx} dense batches...")
    final_count, dense_hash = concatenate_batches(dense_batch_dir, dense_final_path)
    sparse_hash = compute_file_hash(sparse_path)

    # Clean up batch directory
    if dense_batch_dir.exists():
        shutil.rmtree(dense_batch_dir)

    doc_info["languages"][lang] = {
        "chunks": n_chunks,
        "dense_shape": [n_chunks, DENSE_DIM],
        "dense_sha256": dense_hash,
        "sparse_sha256": sparse_hash,
    }

    logger.info(f"    saved: dense {dense_final_path} ({final_count} chunks), sparse {sparse_path}")
    return n_chunks


def main():
    logger.info("=" * 60)
    logger.info("EU Legal Corpus Embedder (Dense + Sparse) - GPU Optimized")
    logger.info("=" * 60)

    # Lower process priority to reduce CPU contention
    try:
        import os

        os.nice(10)  # Only works on Unix
        logger.info("Process priority lowered (nice=10)")
    except Exception:
        pass

    import torch

    manifest = load_manifest()
    documents = manifest["documents"]

    # Load models once
    model = get_dense_model()
    sparse_model = get_sparse_model()

    # Verify dimensions
    test_emb = embed_dense_batch(model, ["test"])
    actual_dim = test_emb.shape[1]
    if actual_dim != DENSE_DIM:
        logger.warning(f"Expected dim {DENSE_DIM}, got {actual_dim}")

    EMBEDDED_DIR.mkdir(parents=True, exist_ok=True)

    embed_manifest = EmbeddingManifest(
        created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        dense_model=DENSE_MODEL,
        dense_revision=DENSE_REVISION,
        dense_dim=actual_dim,
        sparse_model=SPARSE_MODEL,
        total_chunks=0,
        total_documents=0,
        documents=[],
        config={
            "batch_size": BATCH_SIZE,
            "instruction_format": "Qwen3 retrieval",
            "normalization": "L2",
            "device": "cuda",
        },
    )

    total_chunks = 0
    total_docs_with_chunks = 0

    for i, doc in enumerate(documents, 1):
        doc_id = doc["doc_id"]
        logger.info(f"\n[{i}/{len(documents)}] {doc_id} ({doc['celex']}) [{doc['theme']}]")

        doc_info = {
            "doc_id": doc_id,
            "celex": doc["celex"],
            "theme": doc["theme"],
            "languages": {},
        }

        doc_chunks = 0
        for lang in ["en", "de", "fr"]:
            n = process_language(model, sparse_model, doc_id, lang, doc_info)
            doc_chunks += n

        if doc_chunks > 0:
            total_docs_with_chunks += 1
            total_chunks += doc_chunks
            embed_manifest.documents.append(doc_info)
        else:
            logger.warning(f"  No chunks embedded for {doc_id}")

        # Force garbage collection between documents
        gc.collect()
        torch.cuda.empty_cache()

    embed_manifest.total_chunks = total_chunks
    embed_manifest.total_documents = total_docs_with_chunks

    # Save embedding manifest
    with EMBED_MANIFEST_PATH.open("w") as f:
        json.dump(asdict(embed_manifest), f, indent=2, ensure_ascii=False)

    logger.info("\n" + "=" * 60)
    logger.info("Embedding Summary")
    logger.info("=" * 60)
    logger.info(f"Documents with embeddings: {total_docs_with_chunks}")
    logger.info(f"Total chunks embedded: {total_chunks}")
    logger.info(f"Dense dim: {actual_dim}")
    logger.info(f"Manifest: {EMBED_MANIFEST_PATH}")
    logger.info("✅ Embedding complete!")


if __name__ == "__main__":
    main()
