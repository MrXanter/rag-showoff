# Verification & Testing Guide — rag-showoff v0.1.0

Use this document to confirm the project is complete and working. Every item below
can be checked locally or in your browser; nothing requires credentials from me.

## 1. Confirm repo state

```bash
cd /mnt/MySSD/RAG_showoff
git status               # nothing to commit, working tree clean
git log --oneline -5     # ends at 388d2a2 docs(plan): Phase 6 complete
git tag                  # lists v0.1.0
git show v0.1.0 --stat   # release commit contents
```

All 6 phases are marked `[x] COMPLETE` in `PLAN.md`; there is no `← CURRENT` marker left.

## 2. Run the local quality gates

```bash
make lint     # ruff check — should pass
make format   # ruff format --check — should pass
make typecheck # mypy src — clean (14 source files)
make test     # pytest — 69 passed
```

That is the full `make lint typecheck test` chain. If all four pass, the code is in
the verified state.

## 3. Audit for secrets

```bash
git grep -iE "sk-|AIza|hf_|github_pat|token\s*=\s*[^$\"]|secret\s*=\s*[^$\"]|password\s*=\s*[^$\"]" -- '*.py' '*.md' '*.yml' '*.yaml' '*.toml' '*.txt'
```

You should only see env-var *names* (`HF_TOKEN`, `GEMINI_API_KEY`, etc.) referenced as
`${{ secrets.* }}` in workflows, `os.environ.get("HF_TOKEN")` in code, `hf_test_token`
in tests, or documentation saying "never commit `.env`". No actual key values should
appear.

## 4. Test the live ZeroGPU Space

Open these in your browser:

- **Space app:** https://huggingface.co/spaces/MrXanter/rag-showoff
- **Index dataset:** https://huggingface.co/datasets/MrXanter/rag-showoff-index
- **GitHub repo:** https://github.com/MrXanter/rag-showoff

On the Space, try the three demo queries from `docs/demo_queries.md`:

| Language | Query | Expected citation |
|----------|-------|-------------------|
| EN | What rights does a data subject have regarding access to personal data under GDPR Article 15? | `dp01_gdpr:en:article-15:f5384292` |
| DE | Welches Schutzniveau verfolgt der KI-Gesetz in der gesamten Union? | `ai01_ai_act:de:section-1:38a9012d` |
| FR | Que dit le règlement sur l'IA sur le marché intérieur et les acteurs de l'IA ? | `ai01_ai_act:fr:section-1:cba70d7c` |

Each answer should cite the matching chunk `[1]` and the Sources panel should list
that chunk ID.

## 5. Review the docs

- `README.md` — full project README (architecture diagram, stack, eval table, limitations, local dev, security)
- `docs/demo_queries.md` — 3 example queries with expected citations
- `docs/screenshots.md` — screenshots/GIF capture guide (blocked from terminal; manual capture needed)

## 6. Fresh-clone sanity check (optional)

Confirm it works from scratch on another machine:

```bash
git clone https://github.com/MrXanter/rag-showoff.git /tmp/rag-showoff-check
cd /tmp/rag-showoff-check
make install   # uv sync (Python 3.12)
make lint
make typecheck
make test
```

## Remaining items that need *your* action

These are documented as open issues in `PLAN.md` Notes and `docs/screenshots.md` —
they need live Space access or GitHub web UI, which cannot be done from a terminal:

1. **Set repo topics/about** at https://github.com/MrXanter/rag-showoff/settings
2. **Manual live-Space verification** in EN/DE/FR (chat, citations, sources panel, debug tab)
3. **Prompt-injection test** with the planted injection item
4. **End-to-end rate-limit / OOM verification** on live Space
5. **Quota/query + latency** measurement over a 10-question run
6. **Screenshots/GIF** capture to `docs/` (needs browser rendering of the Gradio Space)

## Key numbers (for reference)

| Metric | Value |
|--------|-------|
| Qwen3.5-4B (4-bit nf4) cold start | 17.5s |
| Qwen3.5-4B VRAM | 6.7 GB |
| Qwen3.5-4B throughput | 18.5 tok/s |
| Qwen3-Embedding-0.6B dims | 1024 |
| Qdrant :memory: chunks | 26,679 |
| Index load time | 10.83s |
| Citation validity | 1.000 (≥0.95 PASS) |
| Mean groundedness | 0.806 (≥0.70 PASS) |
| Refusal precision | 1.000 (≥0.90 PASS) |
| Tests | 69 passed |

If items 1–6 all check out and the four `make` commands pass, the project is done.
