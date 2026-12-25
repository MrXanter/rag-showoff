#!/usr/bin/env python3
"""
Evaluation report generator (checkpoint 4.4).

Combines retrieval metrics (``evals/retrieval_metrics_rerank.json``) and
generation metrics (``evals/generation_metrics.json``) into a single
markdown + JSON report in ``reports/``.  Optionally computes delta vs
``reports/baseline.json`` when a baseline exists.

``make eval`` runs this module.

Usage:
    .venv/bin/python -m rag_showoff.eval.report \\
        [--retrieval PATH] [--generation PATH] [--baseline PATH] \\
        [--out-json PATH] [--out-md PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

RETRIEVAL_DEFAULT = Path("evals/retrieval_metrics_rerank.json")
GENERATION_DEFAULT = Path("evals/generation_metrics.json")
BASELINE_DEFAULT = Path("reports/baseline.json")
OUT_JSON_DEFAULT = Path("reports/report.json")
OUT_MD_DEFAULT = Path("reports/report.md")

# Advisory thresholds (fail the eval CI when breached in CI mode).
ADVISORY: dict[str, float] = {
    "citation_validity_rate": 0.95,
    "mean_groundedness": 0.70,
    "refusal_precision": 0.90,
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        print(f"WARNING: {path} not found; skipping", file=sys.stderr)
        return None
    with path.open(encoding="utf-8") as f:
        return cast(dict[str, Any], json.load(f))


def _summary_block(title: str, summary: dict[str, Any]) -> list[str]:
    lines: list[str] = [f"## {title}", ""]
    for key, value in summary.items():
        if key in ("items_evaluated",):
            lines.append(f"- **{key}**: {value}")
        elif isinstance(value, float):
            lines.append(f"- **{key}**: {value:.3f}")
        elif isinstance(value, int):
            lines.append(f"- **{key}**: {value}")
        else:
            lines.append(f"- **{key}**: {value}")
    lines.append("")
    return lines


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def build_report(
    retrieval: dict[str, Any] | None,
    generation: dict[str, Any] | None,
    baseline: dict[str, Any] | None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
        "retrieval": retrieval.get("summary") if retrieval else None,
        "retrieval_modes": retrieval.get("embedding") if retrieval else None,
        "reranker": retrieval.get("reranker") if retrieval else None,
        "generation": generation.get("summary") if generation else None,
        "llm": generation.get("llm") if generation else None,
        "baseline": baseline.get("summary") if baseline else None,
        "deltas": {},
        "thresholds": ADVISORY,
        "threshold_status": {},
    }

    # Deltas vs baseline.
    if baseline and generation:
        gen_cur = generation.get("summary", {})
        gen_base = baseline.get("summary", {})
        for key in (
            "citation_validity_rate",
            "mean_groundedness",
            "refusal_precision",
            "refusal_recall",
        ):
            cur = gen_cur.get(key)
            base = gen_base.get(key)
            if cur is not None and base is not None and base != 0:
                report["deltas"][key] = round(cur - base, 4)

    # Threshold status.
    if generation:
        gen_summary = generation.get("summary", {})
        for key, threshold in ADVISORY.items():
            value = gen_summary.get(key)
            if value is not None:
                report["threshold_status"][key] = {
                    "value": round(value, 4),
                    "threshold": threshold,
                    "pass": value >= threshold,
                }

    return report


def report_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# RAG Evaluation Report",
        "",
        f"Generated: {report['generated_at']}",
        "",
    ]

    # Retrieval section.
    if report["retrieval"]:
        lines += [
            "## Retrieval ablation",
            "",
            "| mode | recall@5 | recall@10 | MRR@10 | nDCG@10 | items |",
            "|------|----------|-----------|--------|---------|-------|",
        ]
        for mode in ("dense_only", "sparse_only", "hybrid", "hybrid_rerank"):
            m = report["retrieval"].get(mode, {})
            lines.append(
                f"| {mode} | {m.get('mean_recall_at_5', 0) or 0:.3f} | "
                f"{m.get('mean_recall_at_10', 0) or 0:.3f} | "
                f"{m.get('mean_mrr_at_10', 0) or 0:.3f} | "
                f"{m.get('mean_ndcg_at_10', 0) or 0:.3f} | "
                f"{m.get('items_evaluated', 0)} |"
            )
        lines.append("")
        if report["retrieval_modes"]:
            lines.append(f"- **Dense model**: {report['retrieval_modes'].get('dense', 'n/a')}")
            lines.append(f"- **Sparse model**: {report['retrieval_modes'].get('sparse', 'n/a')}")
        if report["reranker"]:
            lines.append(f"- **Reranker**: {report['reranker']}")
        lines.append("")

    # Generation section.
    if report["generation"]:
        lines += _summary_block("Generation metrics", report["generation"])
        lines.append("- **LLM**: " + str(report["llm"]))
        lines.append("")

    # Deltas vs baseline.
    if report["deltas"]:
        lines += ["## Delta vs baseline", ""]
        lines.append("| metric | baseline | current | delta |")
        lines.append("|--------|----------|---------|-------|")
        gen = report["generation"] or {}
        base = report["baseline"] or {}
        for key, delta in report["deltas"].items():
            cur = gen.get(key)
            bs = base.get(key)
            lines.append(
                f"| {key} | {bs if bs is not None else 'n/a'} | "
                f"{cur if cur is not None else 'n/a'} | {delta:+.4f} |"
            )
        lines.append("")

    # Threshold status.
    if report["threshold_status"]:
        all_pass = all(s["pass"] for s in report["threshold_status"].values())
        lines += ["## Advisory thresholds", ""]
        lines.append(f"Overall: {'PASS' if all_pass else 'FAIL'}")
        lines.append("")
        lines.append("| metric | value | threshold | status |")
        lines.append("|--------|-------|-----------|--------|")
        for key, status in report["threshold_status"].items():
            lines.append(
                f"| {key} | {status['value']:.3f} | "
                f"{status['threshold']:.3f} | "
                f"{'PASS' if status['pass'] else 'FAIL'} |"
            )
        lines.append("")

    lines += [
        "---",
        "",
        "Generated by `eval/report.py` (checkpoint 4.4).",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Build evaluation report")
    parser.add_argument("--retrieval", type=Path, default=RETRIEVAL_DEFAULT)
    parser.add_argument("--generation", type=Path, default=GENERATION_DEFAULT)
    parser.add_argument("--baseline", type=Path, default=BASELINE_DEFAULT)
    parser.add_argument("--out-json", type=Path, default=OUT_JSON_DEFAULT)
    parser.add_argument("--out-md", type=Path, default=OUT_MD_DEFAULT)
    args = parser.parse_args()

    retrieval = _load_json(args.retrieval)
    generation = _load_json(args.generation)
    baseline = _load_json(args.baseline)

    report = build_report(retrieval, generation, baseline)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    with args.out_json.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    md = report_markdown(report)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    with args.out_md.open("w", encoding="utf-8") as f:
        f.write(md)

    # Print threshold status for CI visibility.
    if report["threshold_status"]:
        failures = [k for k, s in report["threshold_status"].items() if not s["pass"]]
        if failures:
            print(
                "ADVISORY THRESHOLD FAILURES: " + ", ".join(failures),
                file=sys.stderr,
            )
            return 1

    print(f"Report written to {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
