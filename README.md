# rag-showoff

Multilingual (EN/DE/FR) EU legal/policy RAG Q&A demo on a free Hugging Face
ZeroGPU Gradio Space: offline ingestion → versioned Qdrant index artifact →
grounded, cited answers with hybrid retrieval + reranking, RAGAS-evaluated and
CI/CD-deployed from GitHub.

> Status: Phase 1 (foundation) — scaffolding. See `PLAN.md` for the full
> checkpoint plan.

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

## Evaluation

Populated in Phase 4 (retrieval ablation + RAGAS metrics against a golden set).

| Configuration | Recall@k | MRR | nDCG@10 | Faithfulness | ResponseRelevancy |
|---|---|---|---|---|---|
| _pending_ | | | | | |

## Limitations

Documented in Phase 6 (judge bias, ZeroGPU quota, corpus scope, local Qdrant
scale).
