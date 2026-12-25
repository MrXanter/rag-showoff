# Screenshots and GIF capture guide

## Status: BLOCKED (live Space capture not possible from this environment)

Live screenshots/GIFs of the deployed ZeroGPU Gradio Space cannot be captured
from the development terminal because:

- The Space renders a Gradio app only in a real browser session, and the
  interactive answer path requires the live ZeroGPU worker (`@spaces.GPU`
  quota attached to a browser session / HF account).
- No browser/headless Chromium rendering pipeline is available in this
  environment, so the page cannot be painted into an image or recorded as a
  GIF.

The deployed Space itself is live and reachable (HTTP 200 at
https://huggingface.co/spaces/MrXanter/rag-showoff). This blocker affects only
asset capture, not the app.

## Planned assets (to add under `docs/screenshots/`)

| File | Content |
|------|---------|
| `docs/screenshots/chat-en.png` | EN answer for `gs-en-001` with inline `[1]` citation |
| `docs/screenshots/chat-de.png` | DE answer for `gs-de-015` with inline `[1]` citation |
| `docs/screenshots/chat-fr.png` | FR answer for `gs-fr-019` with inline `[1]` citation |
| `docs/screenshots/sources-panel.png` | Sources panel showing chunk IDs, sections, rerank scores |
| `docs/screenshots/debug-tab.png` | Debug tab with dense/sparse/RRF/rerank scores |
| `docs/screenshots/demo.gif` | Short (10–15 s) EN/DE/FR demo loop from the live Space |

## Manual capture checklist

Use the three queries and expected citations in
[`demo_queries.md`](./demo_queries.md).

1. Open https://huggingface.co/spaces/MrXanter/rag-showoff in a browser
   (sign in to get the full ZeroGPU daily quota).
2. Wait for the Space to finish booting (index artifact + models load).
3. Ask the EN query from `demo_queries.md` #1; confirm English answer, inline
   citation, and that the Sources panel includes
   `dp01_gdpr:en:article-15:f5384292`. Capture `chat-en.png` and
   `sources-panel.png`.
4. Ask the DE query (`gs-de-015`); confirm German answer and chunk
   `ai01_ai_act:de:section-1:38a9012d`. Capture `chat-de.png`.
5. Ask the FR query (`gs-fr-019`); confirm French answer and chunk
   `ai01_ai_act:fr:section-1:cba70d7c`. Capture `chat-fr.png`.
6. Open the Debug tab on one query and capture `debug-tab.png`.
7. Record a 10–15 s screen capture of the EN/DE/FR flow as `demo.gif`
   (screen-to-gif tool, ≤ 10 MB).
8. Replace this blocked notice with a short asset index and reference the
   images in `README.md`.

## Current non-live demo evidence

- Three example queries with exact expected chunk IDs/sections and reference
  answers: [`docs/demo_queries.md`](./demo_queries.md)
- Offline evaluation evidence: `evals/retrieval_metrics*.json`,
  `evals/generation_metrics.json`, `reports/report.md`
