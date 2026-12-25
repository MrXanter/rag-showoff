# sdk: gradio
# sdk_version: 5.16.0
# python_version: 3.12.12
# app_file: app.py
# title: RAG Showoff — ZeroGPU Model Bake-off (5.1)
# hardware: zero-gpu

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import gradio as gr

# `spaces` must be imported before torch/transformers on ZeroGPU.
try:
    import spaces  # must come before torch/transformers on ZeroGPU
except ImportError:
    spaces = None  # type: ignore[assignment]

SPACES_AVAILABLE = spaces is not None

import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
    TextIteratorStreamer,
)

# ──────────────────────────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────────────────────────

BNB_4BIT_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

CANDIDATES: list[dict[str, Any]] = [
    {
        "model_id": "Qwen/Qwen3.5-9B",
        "loader": "automodel_for_image_text_to_text",
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "use_quantization": True,
    },
    {
        "model_id": "Qwen/Qwen3.5-4B",
        "loader": "automodel_for_image_text_to_text",
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "use_quantization": True,
    },
    {
        "model_id": "google/gemma-4-E4B-it",
        "loader": "automodel_for_causal_lm",
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "use_quantization": False,
    },
]

GOLDEN_QUESTIONS = [
    {
        "id": "gs-en-001",
        "question": (
            "What rights does a data subject have regarding access to "
            "personal data under GDPR Article 15?"
        ),
        "lang": "en",
    },
    {
        "id": "gs-en-005",
        "question": "Why does the AI Act seek to prevent diverging national rules?",
        "lang": "en",
    },
    {
        "id": "gs-de-015",
        "question": "Welches Schutzniveau verfolgt der KI-Gesetz in der gesamten Union?",
        "lang": "de",
    },
    {
        "id": "gs-fr-019",
        "question": (
            "Que dit le règlement sur l'IA sur le marché intérieur et les acteurs de l'IA ?"
        ),
        "lang": "fr",
    },
    {
        "id": "gs-en-018",
        "question": "What does GDPR Article 15 let a data subject obtain confirmation about?",
        "lang": "en",
    },
]

OUTPUT_PATH = Path("bakeoff_results.json")
HF_TOKEN_ENV = "HF_TOKEN"


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────


def vram_used_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.memory_allocated(0) / 1e9


def vram_total_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1e9


def stream_generate(
    model: Any,
    tokenizer: Any,
    question: str,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Stream-generate an answer and measure TTFT + tok/s."""
    prompt = (
        "Answer the question using only the provided context. "
        "Cite sources as [1], [2], ...\n\n"
        f"Question: {question}\nAnswer:"
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    gen_kwargs = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )

    generated: list[str] = []
    first_token_time: float | None = None
    start = time.perf_counter()

    thread = threading.Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()

    for new_text in streamer:
        if first_token_time is None:
            first_token_time = time.perf_counter()
        generated.append(new_text)

    thread.join()
    total_time = time.perf_counter() - start
    full_text = "".join(generated)

    num_tokens = len(tokenizer(full_text).input_ids) if full_text else 0
    if first_token_time is not None:
        ttft = first_token_time - start
        gen_time = total_time - ttft
        tok_s = num_tokens / gen_time if gen_time > 0 else 0.0
    else:
        ttft = 0.0
        tok_s = 0.0

    return {
        "first_token_s": round(ttft, 4),
        "tokens_per_second": round(tok_s, 2),
        "generated_text": full_text,
        "num_tokens": num_tokens,
        "total_time_s": round(total_time, 4),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Bake-off (runs under @spaces.GPU)
# ──────────────────────────────────────────────────────────────────────────────

if SPACES_AVAILABLE:

    @spaces.GPU(duration=600)
    def run_bakeoff() -> str:
        """Load each candidate model, measure cold start / TTFT / tok/s / VRAM,
        run 5 golden questions, write space/bakeoff_results.json, return a
        markdown summary table."""
        import os

        token = os.environ.get(HF_TOKEN_ENV)
        if not token:
            return (
                "❌ `HF_TOKEN` secret not set on this Space. Add it in Space "
                "Settings → Secrets and redeploy."
            )

        results: list[dict[str, Any]] = []

        for candidate in CANDIDATES:
            model_id = candidate["model_id"]
            revision = candidate.get("revision", "main")
            loader = candidate["loader"]
            dtype = candidate["dtype"]
            attn = candidate["attn_implementation"]
            use_quant = candidate.get("use_quantization", False)

            result: dict[str, Any] = {
                "model_id": model_id,
                "revision": revision,
                "loader": loader,
                "quantization": "4-bit (nf4)" if use_quant else "bf16",
                "status": "failed",
                "error": None,
                "cold_start_s": None,
                "vram_after_load_gb": None,
                "vram_total_gb": round(vram_total_gb(), 2),
                "questions": [],
            }

            torch.cuda.empty_cache()
            load_start = time.perf_counter()

            try:
                if loader == "automodel_for_image_text_to_text":
                    processor = AutoProcessor.from_pretrained(
                        model_id,
                        revision=revision,
                        trust_remote_code=True,
                        token=token,
                    )
                    load_kwargs: dict[str, Any] = dict(
                        revision=revision,
                        trust_remote_code=True,
                        attn_implementation=attn,
                        device_map="auto",
                        token=token,
                    )
                    if use_quant:
                        load_kwargs["quantization_config"] = BNB_4BIT_CONFIG
                    else:
                        load_kwargs["torch_dtype"] = dtype
                    model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
                    tokenizer = processor.tokenizer
                else:
                    tokenizer = AutoTokenizer.from_pretrained(
                        model_id,
                        revision=revision,
                        trust_remote_code=True,
                        token=token,
                    )
                    load_kwargs = dict(
                        revision=revision,
                        trust_remote_code=True,
                        attn_implementation=attn,
                        device_map="auto",
                        token=token,
                    )
                    if use_quant:
                        load_kwargs["quantization_config"] = BNB_4BIT_CONFIG
                    else:
                        load_kwargs["torch_dtype"] = dtype
                    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

                model.eval()

            except Exception as exc:
                result["error"] = str(exc)
                results.append(result)
                continue

            cold_start = time.perf_counter() - load_start
            result["cold_start_s"] = round(cold_start, 3)
            result["vram_after_load_gb"] = round(vram_used_gb(), 3)
            result["status"] = "loaded"

            for q in GOLDEN_QUESTIONS:
                try:
                    gen = stream_generate(model, tokenizer, q["question"])
                    q_result = {
                        "id": q["id"],
                        "lang": q["lang"],
                        "ttft_s": gen["first_token_s"],
                        "tok_s": gen["tokens_per_second"],
                        "num_tokens": gen["num_tokens"],
                        "total_time_s": gen["total_time_s"],
                        "has_citations": "[" in gen["generated_text"]
                        and "]" in gen["generated_text"],
                        "answer": gen["generated_text"][:200],
                    }
                except Exception as exc:
                    q_result = {"id": q["id"], "lang": q["lang"], "error": str(exc)}
                result["questions"].append(q_result)

            successful = [q for q in result["questions"] if "error" not in q]
            if successful:
                result["mean_ttft_s"] = round(
                    sum(q["ttft_s"] for q in successful) / len(successful), 4
                )
                result["mean_tok_s"] = round(
                    sum(q["tok_s"] for q in successful) / len(successful), 2
                )
                result["questions_with_citations"] = sum(
                    1 for q in successful if q.get("has_citations")
                )

            results.append(result)

        # Write JSON results.
        output: dict[str, Any] = {
            "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "vram_total_gb": round(vram_total_gb(), 2),
            "spaces_available": SPACES_AVAILABLE,
            "candidates": results,
        }
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with OUTPUT_PATH.open("w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        # Build markdown summary.
        lines: list[str] = []
        lines.append("# ZeroGPU Model Bake-off Results (5.1)")
        lines.append("")
        lines.append(f"Generated at: {output['generated_at']}")
        lines.append(f"GPU: {output['gpu']}")
        lines.append(f"VRAM total: {output['vram_total_gb']} GB")
        lines.append("")
        lines.append("| model | quantization | cold start (s) | VRAM after load (GB) |")
        lines.append("| mean TTFT (s) | mean tok/s | status |")
        lines.append("|-------|--------------|----------------|----------------------|")
        lines.append("|---------------|------------|--------|")
        for res in results:
            lines.append(
                f"| {res['model_id']} | {res['quantization']} | "
                f"{res['cold_start_s']} | {res['vram_after_load_gb']} | "
                f"{res.get('mean_ttft_s', '-')} | "
                f"{res.get('mean_tok_s', '-')} | {res['status']} |"
            )
        lines.append("")
        lines.append("Full results written to `space/bakeoff_results.json`.")

        return "\n".join(lines)

else:

    def run_bakeoff() -> str:
        return (
            "❌ This Space must run on ZeroGPU (hardware: `zero-gpu`). "
            "`gradio.spaces` is not available in this environment."
        )


# ──────────────────────────────────────────────────────────────────────────────
# Gradio UI
# ──────────────────────────────────────────────────────────────────────────────

with gr.Blocks(title="RAG Showoff — ZeroGPU Model Bake-off") as demo:
    gr.Markdown("# ZeroGPU Model Bake-off (Checkpoint 5.1)")
    gr.Markdown(
        "Loads each candidate LLM on a ZeroGPU T4 (16 GB VRAM) and measures: "
        "cold start, VRAM after load, TTFT, tok/s, and streaming + citations "
        "on 5 golden questions. Qwen3.5-9B and Qwen3.5-4B use 4-bit (nf4) "
        "quantization; gemma-4-E4B-it uses bf16."
    )

    with gr.Row():
        run_btn = gr.Button("Run Bake-off", variant="primary")
        status = gr.Textbox(label="Status", interactive=False, lines=3)

    results_md = gr.Markdown()

    run_btn.click(fn=run_bakeoff, inputs=None, outputs=[results_md])

    # Auto-run on load.
    demo.load(fn=run_bakeoff, inputs=None, outputs=[results_md])

if __name__ == "__main__":
    demo.launch()
