#!/usr/bin/env python3
"""
ZeroGPU model bake-off (checkpoint 5.1).

Minimal test Space that loads each candidate LLM and measures:
  * cold start (model load time)
  * VRAM usage after load
  * TTFT (time to first token) on a streaming generation
  * tok/s (tokens per second)
  * streaming + citations on 5 golden questions

Designed to run on a Hugging Face ZeroGPU Space (T4, 16GB VRAM).  When run
outside ZeroGPU (e.g. locally), it reports the environment as unsupported and
exits with a clear message instead of failing mysteriously.

Candidates (all with 4-bit quantization where beneficial):
  * Qwen/Qwen3.5-9B        (AutoModelForImageTextToText + AutoProcessor, 4-bit)
  * Qwen/Qwen3.5-4B        (same, 4-bit)
  * google/gemma-4-E4B-it  (AutoModelForCausalLM + AutoTokenizer, bf16)

Usage on ZeroGPU:
    python space/model_bakeoff.py
"""

from __future__ import annotations

import json
import sys
import time
from datetime import UTC, datetime
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    BitsAndBytesConfig,
)

try:
    import bitsandbytes  # noqa: F401  (availability flag for 4-bit)

    BITSANDBYTES_AVAILABLE = True
except ImportError:  # pragma: no cover - local dev only
    BITSANDBYTES_AVAILABLE = False

SPACES_AVAILABLE = find_spec("spaces") is not None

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

# 4-bit quantization config (NF4 + double quant) used for larger models.
BNB_4BIT_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

# Candidate models for the ZeroGPU bake-off.
# ``use_quantization`` enables 4-bit loading via bitsandbytes -- essential for
# models that would not fit in fp16/bf16 on a 16GB T4 alongside the embedder
# and reranker.
CANDIDATES: list[dict[str, Any]] = [
    {
        "model_id": "Qwen/Qwen3.5-9B",
        "revision": "main",
        "loader": "automodel_for_image_text_to_text",
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "use_quantization": True,
    },
    {
        "model_id": "Qwen/Qwen3.5-4B",
        "revision": "main",
        "loader": "automodel_for_image_text_to_text",
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "use_quantization": True,
    },
    {
        "model_id": "google/gemma-4-E4B-it",
        "revision": "main",
        "loader": "automodel_for_causal_lm",
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "use_quantization": False,
    },
]

OUTPUT_PATH = Path("space/bakeoff_results.json")


def gpu_available() -> bool:
    return torch.cuda.is_available()


def vram_used_gb() -> float:
    if not gpu_available():
        return 0.0
    return torch.cuda.memory_allocated(0) / 1e9


def vram_total_gb() -> float:
    if not gpu_available():
        return 0.0
    return torch.cuda.get_device_properties(0).total_memory / 1e9


def stream_generate(
    model: Any,
    tokenizer: Any,
    question: str,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    """Stream-generate an answer and measure TTFT + tok/s.

    Returns a dict with: first_token_s, tokens_per_second, generated_text,
    num_tokens, chunk_count.
    """
    import threading

    from transformers import TextIteratorStreamer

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


def bake_off_one(candidate: dict[str, Any]) -> dict[str, Any]:
    """Load one candidate model and run the bake-off."""
    model_id = candidate["model_id"]
    revision = candidate["revision"]
    loader = candidate["loader"]
    dtype = candidate["dtype"]
    attn = candidate["attn_implementation"]
    use_quant = candidate.get("use_quantization", False) and BITSANDBYTES_AVAILABLE

    result: dict[str, Any] = {
        "model_id": model_id,
        "revision": revision,
        "loader": loader,
        "quantization": "4-bit (nf4)" if use_quant else "bf16",
        "status": "failed",
        "error": None,
        "cold_start_s": None,
        "vram_after_load_gb": None,
        "vram_total_gb": vram_total_gb(),
        "questions": [],
    }

    if not gpu_available():
        result["error"] = "CUDA not available (not on ZeroGPU or no GPU)"
        return result

    if use_quant and not BITSANDBYTES_AVAILABLE:
        result["error"] = "bitsandbytes not available; cannot load in 4-bit"
        return result

    torch.cuda.empty_cache()
    load_start = time.perf_counter()

    try:
        if loader == "automodel_for_image_text_to_text":
            processor = AutoProcessor.from_pretrained(
                model_id, revision=revision, trust_remote_code=True
            )
            load_kwargs: dict[str, Any] = dict(
                revision=revision,
                trust_remote_code=True,
                attn_implementation=attn,
                device_map="auto",
            )
            if use_quant:
                load_kwargs["quantization_config"] = BNB_4BIT_CONFIG
            else:
                load_kwargs["torch_dtype"] = dtype
            model = AutoModelForImageTextToText.from_pretrained(model_id, **load_kwargs)
            tokenizer = processor.tokenizer
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                model_id, revision=revision, trust_remote_code=True
            )
            load_kwargs = dict(
                revision=revision,
                trust_remote_code=True,
                attn_implementation=attn,
                device_map="auto",
            )
            if use_quant:
                load_kwargs["quantization_config"] = BNB_4BIT_CONFIG
            else:
                load_kwargs["torch_dtype"] = dtype
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)

        model.eval()

    except Exception as exc:
        result["error"] = str(exc)
        return result

    cold_start = time.perf_counter() - load_start
    result["cold_start_s"] = round(cold_start, 3)
    result["vram_after_load_gb"] = round(vram_used_gb(), 3)
    result["status"] = "loaded"

    # Run on 5 golden questions.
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
                "has_citations": "[" in gen["generated_text"] and "]" in gen["generated_text"],
                "answer": gen["generated_text"][:200],
            }
        except Exception as exc:
            q_result = {
                "id": q["id"],
                "lang": q["lang"],
                "error": str(exc),
            }
        result["questions"].append(q_result)

    # Aggregate streaming stats.
    successful = [q for q in result["questions"] if "error" not in q]
    if successful:
        result["mean_ttft_s"] = round(sum(q["ttft_s"] for q in successful) / len(successful), 4)
        result["mean_tok_s"] = round(sum(q["tok_s"] for q in successful) / len(successful), 2)
        result["questions_with_citations"] = sum(1 for q in successful if q.get("has_citations"))

    return result


def main() -> int:
    if not SPACES_AVAILABLE:
        print(
            "ERROR: `gradio spaces` package not available — this bake-off is designed "
            "to run on a Hugging Face ZeroGPU Space. Run it there, or install the "
            "spaces package for local testing.",
            file=sys.stderr,
        )
        return 1

    if not gpu_available():
        print(
            "ERROR: CUDA GPU not available — cannot run model bake-off without a GPU.",
            file=sys.stderr,
        )
        return 1

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM total: {vram_total_gb():.2f} GB")
    print(f"bitsandbytes available: {BITSANDBYTES_AVAILABLE}")
    print(f"Candidates: {len(CANDIDATES)}")
    print()

    results: list[dict[str, Any]] = []
    for candidate in CANDIDATES:
        print(f"Loading {candidate['model_id']} ({candidate.get('quantization', 'bf16')}) ...")
        res = bake_off_one(candidate)
        results.append(res)
        if res["status"] == "loaded":
            print(
                f"  loaded in {res['cold_start_s']}s, "
                f"VRAM {res['vram_after_load_gb']} GB / {vram_total_gb():.2f} GB"
            )
            if "mean_ttft_s" in res:
                print(f"  mean TTFT {res['mean_ttft_s']}s, mean {res['mean_tok_s']} tok/s")
        else:
            print(f"  FAILED: {res['error']}")
        print()

    # Summary table.
    print("=" * 70)
    print("MODEL BAKE-OFF SUMMARY")
    print("=" * 70)
    print(
        f"{'model':<28} {'quant':>10} {'cold_start':>10} "
        f"{'vram_gb':>8} {'ttft_s':>8} {'tok/s':>8} {'status':>8}"
    )
    print("-" * 70)
    for res in results:
        print(
            f"{res['model_id']:<28} "
            f"{res['quantization']:>10} "
            f"{res['cold_start_s']!s:>10} "
            f"{res['vram_after_load_gb']!s:>8} "
            f"{res.get('mean_ttft_s', '-')!s:>8} "
            f"{res.get('mean_tok_s', '-')!s:>8} "
            f"{res['status']:>8}"
        )

    output: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "gpu": torch.cuda.get_device_name(0) if gpu_available() else None,
        "vram_total_gb": round(vram_total_gb(), 2),
        "bitsandbytes_available": BITSANDBYTES_AVAILABLE,
        "spaces_available": SPACES_AVAILABLE,
        "candidates": results,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"\nFull results written to {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
