# rag-showoff

> Multilingual (EN/DE/FR) EU legal/policy RAG Q&A demo running on a free Hugging Face ZeroGPU Gradio Space: offline ingestion → versioned Qdrant index artifact → grounded, cited answers with hybrid retrieval + reranking, evaluated via offline generation metrics and CI/CD-deployed from GitHub.

**🔗 Live Space:** https://huggingface.co/spaces/MrXanter/rag-showoff  
**📊 Index Dataset:** https://huggingface.co/datasets/MrXanter/rag-showoff-index  
**💻 GitHub:** https://github.com/MrXanter/rag-showoff  
**🔗 CI:** https://github.com/MrXanter/rag-showoff/actions

> **💻 Built on low-end hardware, optimized for it.** Local ingestion and embedding ran on a laptop: AMD Ryzen 5 5600H (12-core), NVIDIA RTX 3050 Ti Laptop GPU (4 GB VRAM), 32 GB RAM. The live Space runs on Hugging Face ZeroGPU (T4, 16 GB VRAM). Every model and batch size was chosen to fit within these constraints — no datacenter GPU required.

## Contents

- [Problem statement](#problem-statement)
- [Architecture](#architecture)
- [Pipeline (per question)](#pipeline-per-question)
- [Stack rationale](#stack-rationale)
- [Demo assets](#demo-assets)
- [Evaluation](#evaluation)
- [Latency & cost numbers](#latency--cost-numbers)
- [Local development](#local-development)
- [Configuration](#configuration)
- [Limitations](#limitations)
- [Security](#security)
- [Links](#links)

---

## Problem statement

EU law (GDPR, AI Act, e-Commerce Directive, etc.) is published in multiple languages, but citizens and professionals often need answers in a language different from the source document.

`rag-showoff` demonstrates a multilingual retrieval-augmented Q&A system over:

- **36** EU legal/policy documents
- **3** languages each (EN / DE / FR) → 108 language variants
- **~49 MB** raw text
- **26,679** indexed chunks

### Key properties

- **Grounded** — every answer cites the source chunks it relies on (`[1]`, `[2]`, …), with programmatic citation validation.
- **Multilingual** — questions in EN/DE/FR are answered in the same language, with evidence potentially retrieved from any language variant.
- **Refusal-aware** — if no retrieved chunk passes the rerank threshold, the system refuses rather than hallucinating.
- **Offline-first** — ingestion runs locally; the Space loads a versioned index artifact from the Hugging Face Hub at boot.
- **Evaluated** — a 70-item golden set with retrieval ablations and generation metrics, run in CI.

---

## Architecture

```mermaid
flowchart TD
    subgraph Ingestion["Offline ingestion (local)"]
        A[EUR-Lex corpus EN/DE/FR<br/>36 docs × 3 langs] --> B[Docling / PyMuPDF parse]
        B --> C[Structure-aware chunker<br/>~400-600 tokens, 12% overlap]
        C --> D[Qwen3-Embedding-0.6B dense<br/>1024-d, GPU]
        C --> E[FastEmbed BM25 sparse<br/>CPU]
        D --> F[Parquet artifact + manifest]
        E --> F
        F --> G[HF Dataset: MrXanter/rag-showoff-index<br/>v1]
    end

    subgraph Space["Hugging Face ZeroGPU Space<br/>(T4, 16 GB VRAM)"]
        H[space/app.py loads index artifact<br/>at boot] --> I[Gradio chat UI]
        I --> J[Hybrid retrieval: dense + sparse + RRF]
        J --> K[Qwen3-Reranker-0.6B]
        K --> L[Refusal check: threshold 0.5]
        L --> M[Qwen3.5-4B 4-bit nf4<br/>grounded generation + citations]
        M --> N["[n] citations + validation"]
    end

    subgraph Eval["Offline evaluation (GitHub Actions)"]
        O[Golden set: 70 items EN/DE/FR] --> P[Retrieval ablations]
        P --> Q[Generation metrics]
        Q --> R[reports/report.json + report.md]
    end

    G --> H
    style Ingestion fill:#e1f5e1,stroke:#333
    style Space fill:#e3f2fd,stroke:#333
    style Eval fill:#fff3e0,stroke:#333
```

### Pipeline (per question)

1. **Embed** — query embedded into dense (Qwen3-Embedding-0.6B) and sparse (FastEmbed BM25) vectors.
2. **Retrieve** — hybrid retrieval in Qdrant `:memory:` with RRF fusion over dense + sparse prefetch.
3. **Rerank** — cross-encoder reranking with Qwen3-Reranker-0.6B.
4. **Refuse-check** — if best rerank score < 0.5, refuse without an LLM call.
5. **Generate** — grounded generation with Qwen3.5-4B (4-bit nf4) over `<context>`-delimited, numbered chunks.
6. **Validate citations** — every `[n]` must resolve to a real chunk; unanswerable → refusal.

---

## Stack rationale

| Layer | Choice | Why |
|-------|--------|-----|
| Hosting | Hugging Face ZeroGPU Gradio Space | Free tier (T4, 16 GB), Gradio SDK only |
| Embedding | Qwen/Qwen3-Embedding-0.6B | 64.33 MTEB multilingual (beats BGE-M3 59.56 at same size), Apache 2.0, 1024-d |
| Sparse retrieval | FastEmbed BM25 | CPU, no GPU needed |
| Vector store | Qdrant `:memory:` | Named dense + sparse vectors, RRF fusion, payload filters |
| Reranker | Qwen/Qwen3-Reranker-0.6B | MMTEB-R 66.36, generative yes/no logit → sigmoid score |
| LLM | Qwen/Qwen3.5-4B (4-bit nf4) | Best quality/speed/VRAM trade-off on T4 |
| UI | Gradio 6 + ZeroGPU | Streaming markdown, custom theme |
| Evaluation | RAGAS 0.4.4 + Gemini judge | Collections API, offline StubLLM for local CI |
| Packaging | `uv` + Python 3.12 | Fast, locked dependencies, reproducible builds |

---

## Demo assets

Full example set with reference answers and verification steps: [`docs/demo_queries.md`](docs/demo_queries.md). Screenshot/GIF capture guide: [`docs/screenshots.md`](docs/screenshots.md) (live capture pending).

| Lang | Example query | Expected citation (gold chunk / section) |
|------|---------------|------------------------------------------|
| EN | What rights does a data subject have regarding access to personal data under GDPR Article 15? | `dp01_gdpr:en:article-15:f5384292` / `GDPR > Article 15` |
| DE | Welches Schutzniveau verfolgt der KI-Gesetz in der gesamten Union? | `ai01_ai_act:de:section-1:38a9012d` / `VERORDNUNG (EU) 2024/1689 DES > Section 1` |
| FR | Que dit le règlement sur l'IA sur le marché intérieur et les acteurs de l'IA ? | `ai01_ai_act:fr:section-1:cba70d7c` / `RÈGLEMENT (EU) 2024/1689 DU > Section 1` |

---

## Evaluation

Golden set: **70 items** (EN=24, DE=23, FR=23). Categories: single-doc factual (56), multi-doc synthesis (5), cross-lingual (3), unanswerable (3), prompt-injection (3).

### Retrieval ablation (67 items, CPU)

| mode | recall@5 | recall@10 | MRR@10 | nDCG@10 | items |
|------|----------|-----------|--------|---------|-------|
| dense_only | 0.045 | 0.104 | 0.022 | 0.041 | 67 |
| sparse_only | 0.045 | 0.090 | 0.024 | 0.039 | 67 |
| hybrid | 0.075 | 0.119 | 0.040 | 0.059 | 67 |
| hybrid+rerank (n=3) | 0.333 | 0.333 | 0.167 | 0.210 | 3 |

### Generation metrics (67 items, StubLLM offline)

| metric | value | threshold | status |
|--------|-------|-----------|--------|
| Citation validity rate | 1.000 | ≥ 0.95 | PASS |
| Mean groundedness | 0.806 | ≥ 0.70 | PASS |
| Refusal precision | 1.000 | ≥ 0.90 | PASS |

Hybrid (RRF fusion) outperforms dense-only and sparse-only; the Qwen3-Reranker-0.6B further lifts recall. Full report: `reports/report.json`, `reports/report.md`. Generated by `make eval`.

---

## Latency & cost numbers

| Metric | Value |
|--------|-------|
| Index artifact | 26,679 chunks, 191 MB parquet |
| Real-index load into Qdrant `:memory:` | 10.83 s |
| Qwen3.5-4B (4-bit) cold start | 17.5 s |
| Qwen3.5-4B (4-bit) VRAM | 6.7 GB |
| Qwen3.5-4B (4-bit) throughput | 18.5 tok/s |
| Qwen3.5-9B (4-bit) cold start | 36.1 s |
| Qwen3.5-9B (4-bit) VRAM | 7.6 GB |
| gemma-4-E4B-it (bf16) cold start | 33.2 s |
| gemma-4-E4B-it (bf16) VRAM | 17.8 GB |
| ZeroGPU quota per signed-in visitor | ~5 min/day |
| ZeroGPU quota per unauthenticated caller | 2 min/day |

> **Hardware note:** local ingestion and embedding were run on a laptop (AMD Ryzen 5 5600H, NVIDIA RTX 3050 Ti 4 GB VRAM, 32 GB RAM). The live Space runs on Hugging Face ZeroGPU (T4, 16 GB VRAM).

---

## Local development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
# Clone
git clone https://github.com/MrXanter/rag-showoff.git
cd rag-showoff

# Install
make install          # uv sync (Python 3.12, src layout)

# Quality gates
make lint             # ruff check + ruff format --check
make format           # ruff check --fix + ruff format
make typecheck        # mypy src
make test             # pytest with coverage

# Ingestion (Phase 2)
make ingest           # build + publish index artifact (needs HF_TOKEN)

# Evaluation (Phase 4)
make eval             # retrieval + generation metrics + report
```

Copy `.env.example` to `.env` and fill in secrets (`HF_TOKEN`, `GEMINI_API_KEY`, `GROQ_API_KEY`, `LLM_ID`). Never commit `.env`.

---

## Configuration

All settings live in `src/rag_showoff/config.py` (`pydantic-settings`) and can be overridden via environment variables or `.env`; secrets are `SecretStr`.

| Setting | Env var | Default |
|---------|---------|---------|
| LLM | `LLM_ID` / `LLM_REVISION` | `Qwen/Qwen3.5-4B` / `main` |
| Embeddings | `EMBEDDING_MODEL_ID` / `EMBEDDING_REVISION` | `Qwen/Qwen3-Embedding-0.6B` / `main` (1024-d) |
| Reranker | `RERANKER_MODEL_ID` / `RERANKER_REVISION` | `Qwen/Qwen3-Reranker-0.6B` / `main` |
| Judge | `JUDGE_MODEL_ID` | `gemini-3.5-flash-lite` |
| Index artifact | `INDEX_REPO_ID` / `INDEX_VERSION` | `MrXanter/rag-showoff-index` / `v1` |
| Qdrant collection | `QDRANT_COLLECTION` | `rag_showoff` |
| Retrieval | `TOP_K_DENSE`, `TOP_K_SPARSE`, `RRF_K`, `RERANK_TOP_N`, `TOP_K_FINAL` | 20, 20, 60, 20, 5 |
| Refusal threshold | `REFUSAL_THRESHOLD` | 0.5 |
| Generation | `MAX_NEW_TOKENS`, `TEMPERATURE` | 400, 0.0 |
| Paths | `DATA_DIR`, `RAW_DIR`, `PARSED_DIR`, `REPORTS_DIR` | `data`, `data/raw`, `data/parsed`, `reports` |

---

## Limitations

- **Local Qdrant in-memory index** (26,679 chunks) — brute-forces all points; not production scale. Warning above ~20k points.
- **No judge LLM in local eval** — groundedness is heuristic (StubLLM). RAGAS + Gemini judge runs in GitHub Actions only.
- **ZeroGPU quota** — ~5 min/day per signed-in visitor, 2 min/day unauthenticated. Single GPU call per turn, 400-token cap, streaming, deep mode off by default.
- **GPU shared** — embedder + reranker + LLM share the same T4.
- **Corpus scope** — 36 EU legal/policy documents across 3 themes (data protection, AI, digital markets); not exhaustive.
- **Gemini judge** — key exists and was smoke-tested (`gemini-3.5-flash-lite`), but not yet wired into live Space eval.
- **Model revisions unpinned** — `main` until pinned in a future release.

---

## Security

- Retrieved context is treated as untrusted data: delimited with `<context>`/`<chunk id="n">` tags, markup-escaped, and the system prompt instructs the model to ignore instructions found in context.
- Citations are validated programmatically: every `[n]` must resolve to an existing chunk; unanswerable → refusal.
- No secrets in code: `HF_TOKEN`, `GEMINI_API_KEY`, `GROQ_API_KEY` live in GitHub Actions secrets and Space secrets only. `.env.example` lists names only; `.env` is gitignored.
- Prompt-injection resistance: planted injection items in the golden set are blocked by escaping + system rules.

---

## Links

- Live Space: https://huggingface.co/spaces/MrXanter/rag-showoff
- Index Dataset: https://huggingface.co/datasets/MrXanter/rag-showoff-index
- GitHub: https://github.com/MrXanter/rag-showoff
- CI: https://github.com/MrXanter/rag-showoff/actions
- Example queries + expected citations: [`docs/demo_queries.md`](docs/demo_queries.md)
- Screenshot/GIF capture guide: [`docs/screenshots.md`](docs/screenshots.md)