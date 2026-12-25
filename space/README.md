---
title: RAG Showoff — EU Legal Q&A (5.3)
emoji: 📋
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
short_description: Multilingual EU legal RAG Q&A with streaming citations
python_version: "3.12.12"
startup_duration_timeout: 1h
---

# RAG Showoff — EU Legal Q&A (Checkpoint 5.3)

A Hugging Face ZeroGPU Space that runs a multilingual grounded RAG Q&A demo
over EU legal and policy documents (GDPR, AI Act, etc.).

## Features

- **Chat** — streaming markdown answers with inline citations ([1], [2], …)
- **Sources** — expandable source chunks with rerank scores and links
- **Debug** — retrieval debug info (dense/sparse/rerank scores per candidate)
- **About** — architecture, eval numbers, limitations
- **Settings** — language (EN/DE/FR auto-detect), deep mode, top-k

## Stack

- **Embedding:** Qwen/Qwen3-Embedding-0.6B (1024-dim dense, CPU)
- **Sparse:** FastEmbed BM25 (CPU)
- **Vector store:** Qdrant in-memory (dense cosine + BM25 sparse, RRF fusion)
- **Reranker:** Qwen/Qwen3-Reranker-0.6B (GPU)
- **LLM:** Qwen/Qwen3.5-4B (4-bit nf4, GPU — selected by checkpoint 5.1 bake-off)
- **UI:** Gradio 6 + ZeroGPU

## Setup

1. Create a new Space on Hugging Face Hub with:
   - **SDK**: Gradio
   - **Hardware**: ZeroGPU (`zero-a10g`)
   - **Python version**: 3.12
   - **App file**: `app.py`

2. Add `HF_TOKEN` as a Space secret (Settings → Secrets → Repository secrets)
   with read access to the model repositories and the index dataset.

3. Push `app.py`, `requirements.txt`, and `README.md` to the Space.

4. Open the Space — the index + embedder load at boot; the LLM + reranker
   load on first GPU call.

## Evaluation baseline

| Metric | Value | Threshold | Status |
|--------|-------|-----------|--------|
| Citation validity rate | 1.000 | >= 0.95 | PASS |
| Mean groundedness | 0.806 | >= 0.70 | PASS |
| Refusal precision | 1.000 | >= 0.90 | PASS |

## Limitations

- ZeroGPU quota: ~5 min free per day per visitor
- GPU shared with embedder + reranker on the same T4
- Local Qdrant in-memory index (26,679 chunks)
