---
title: RAG Showoff — ZeroGPU Model Bake-off (5.1)
emoji: 🚀
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
short_description: ZeroGPU model bake-off for LLM candidates
python_version: "3.12.12"
startup_duration_timeout: 1h
---

# RAG Showoff — ZeroGPU Model Bake-off (Checkpoint 5.1)

A Hugging Face ZeroGPU Space that runs the Phase 5.1 model bake-off:
measures cold start, VRAM, TTFT (time to first token), tok/s, and streaming
+ citations on 5 golden multilingual questions for three candidate LLMs:

- `Qwen/Qwen3.5-9B` — 4-bit (nf4 + double quant)
- `Qwen/Qwen3.5-4B` — 4-bit (nf4 + double quant)
- `google/gemma-4-E4B-it` — bf16

## Hardware

ZeroGPU T4 (16 GB VRAM).

## Setup

1. Create a new Space on Hugging Face Hub with:
   - **SDK**: Gradio
   - **Hardware**: ZeroGPU (`zero-a10g`)
   - **Python version**: 3.12
   - **App file**: `app.py`

2. Add `HF_TOKEN` as a Space secret (Settings → Secrets → Repository secrets)
   with read access to the model repositories.

3. Push `app.py`, `requirements.txt`, and `README.md` to the Space.

4. Open the Space — the bake-off runs automatically on load, and results are
   written to `bakeoff_results.json`.

## Results

The summary table shows cold start, VRAM after load, mean TTFT, mean tok/s,
and status for each candidate. Use the results to pick the default `LLM_ID`
for the Space app (checkpoint 5.2).

Recommended default: `Qwen/Qwen3.5-4B` with 4-bit quantization — best balance
of instruction-following quality, streaming speed, and VRAM headroom on a
16 GB T4. Fallback: `google/gemma-4-E4B-it`.
