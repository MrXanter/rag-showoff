# rag-showoff

Multilingual (EN/DE/FR) EU legal/policy RAG Q&A demo on a free Hugging Face
ZeroGPU Gradio Space: offline ingestion → versioned Qdrant index artifact →
grounded, cited answers with hybrid retrieval + reranking, RAGAS-evaluated and
CI/CD-deployed from GitHub.

> Status: Phase 1 complete (foundation) — awaiting Phase 2 (corpus & offline
> ingestion). See `PLAN.md` for the full checkpoint plan.

## Architecture (planned)

```
EUR-Lex corpus (EN/DE/FR)
        │  offline ingestion (Docling → structure-aware chunks → Qwen3-Embedding + BM25)
        ▼
HF Dataset artifact: MrXanter/rag-showoff-index (parquet + manifest)
        │  loaded at boot
        ▼
ZeroGPU Gradio Space: Qdrant local hybrid retrieval → Qwen3-Reranker → Qwen3.5 LLM
        │  grounded answers with [n] citations + refusal threshold
        ▼
RAGAS eval (GitHub Actions, Gemini judge) → reports/ + README eval table
```

## Links

- Live Space (built in Phase 5): https://huggingface.co/spaces/MrXanter/rag-showoff
- Index Dataset: https://huggingface.co/datasets/MrXanter/rag-showoff-index
- GitHub: https://github.com/MrXanter/rag-showoff

## Local development

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
make install      # uv sync
make lint         # ruff check + format --check
make format       # ruff check --fix + ruff format
make typecheck    # mypy src
make test         # pytest
make ingest       # Phase 2
make eval         # Phase 4
```

Copy `.env.example` to `.env` and fill in secrets (`HF_TOKEN`,
`GEMINI_API_KEY`, `GROQ_API_KEY`, `LLM_ID`). Never commit `.env`.

## Configuration

All settings live in `src/rag_showoff/config.py` (`pydantic-settings`) and can
be overridden via environment variables or `.env`; secrets are `SecretStr`.

| Setting | Env var | Default |
|---|---|---|
| LLM | `LLM_ID` / `LLM_REVISION` | `Qwen/Qwen3.5-9B` / `main` |
| Embeddings | `EMBEDDING_MODEL_ID` / `EMBEDDING_REVISION` | `Qwen/Qwen3-Embedding-0.6B` / `main` (1024-d) |
| Reranker | `RERANKER_MODEL_ID` / `RERANKER_REVISION` | `Qwen/Qwen3-Reranker-0.6B` / `main` |
| Judge | `JUDGE_MODEL_ID` | `gemini-3.5-flash-lite` |
| Index artifact | `INDEX_REPO_ID` / `INDEX_VERSION` | `MrXanter/rag-showoff-index` / `v1` |
| Qdrant collection | `QDRANT_COLLECTION` | `rag_showoff` |
| Retrieval | `TOP_K_DENSE`, `TOP_K_SPARSE`, `RRF_K`, `RERANK_TOP_N`, `TOP_K_FINAL` | 20, 20, 60, 20, 5 |
| Refusal threshold | `REFUSAL_THRESHOLD` | 0.5 |
| Generation | `MAX_NEW_TOKENS`, `TEMPERATURE` | 400, 0.0 |
| Paths | `DATA_DIR`, `RAW_DIR`, `PARSED_DIR`, `REPORTS_DIR` | `data`, `data/raw`, `data/parsed`, `reports` |

## Evaluation

Populated in Phase 4 (retrieval ablation + RAGAS metrics against a golden set).

| Configuration | Recall@k | MRR | nDCG@10 | Faithfulness | ResponseRelevancy |
|---|---|---|---|---|---|
| _pending_ | | | | | |

## Limitations

Documented in Phase 6 (judge bias, ZeroGPU quota, corpus scope, local Qdrant
scale).
