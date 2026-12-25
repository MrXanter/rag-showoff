"""Independent validation of evals/golden_set.jsonl (checkpoint 4.1).

Checks:
- JSONL parses, one JSON object per line
- Required fields present with correct types
- lang in {en,de,fr}; category in allowed set
- answerable is bool; reference_answer non-empty str
- gold_chunk_ids is a list of str; every id exists in the index
- gold_sections is a list of str
- unanswerable items have no gold chunks
- Prints lang/category distribution table
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

GOLDEN = Path("evals/golden_set.jsonl")
INDEX = Path("data/index/v1/index.parquet")

LANGUAGES = {"en", "de", "fr"}
CATEGORIES = {
    "single-doc factual",
    "multi-doc synthesis",
    "cross-lingual",
    "unanswerable",
    "prompt-injection",
}
REQUIRED_FIELDS = {
    "id": str,
    "question": str,
    "lang": str,
    "category": str,
    "answerable": bool,
    "reference_answer": str,
    "gold_chunk_ids": list,
    "gold_sections": list,
}


def load_index_ids() -> set[str]:
    ids: set[str] = set()
    pf = pq.ParquetFile(INDEX)
    for batch in pf.iter_batches(batch_size=4000, columns=["id"]):
        for i in range(batch.num_rows):
            ids.add(batch.column("id")[i].as_py())
    return ids


def main() -> int:
    index_ids = load_index_ids()
    print(f"Index chunk IDs loaded: {len(index_ids)}")

    errors: list[str] = []
    items: list[dict] = []
    with GOLDEN.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"L{lineno}: invalid JSON: {exc}")
                continue
            items.append(obj)

    print(f"Items parsed: {len(items)}")

    if not (60 <= len(items) <= 90):
        errors.append(f"item count {len(items)} outside 60-90 range")

    for i, obj in enumerate(items):
        prefix = f"item[{i}] id={obj.get('id')!r}"
        # Field presence & types
        for field, typ in REQUIRED_FIELDS.items():
            if field not in obj:
                errors.append(f"{prefix}: missing field {field}")
                continue
            if not isinstance(obj[field], typ):
                errors.append(
                    f"{prefix}: field {field} is {type(obj[field]).__name__}, expected {typ.__name__}"
                )
        # lang
        if obj.get("lang") not in LANGUAGES:
            errors.append(f"{prefix}: invalid lang {obj.get('lang')!r}")
        # category
        if obj.get("category") not in CATEGORIES:
            errors.append(f"{prefix}: invalid category {obj.get('category')!r}")
        # answerable
        if not isinstance(obj.get("answerable"), bool):
            errors.append(f"{prefix}: answerable must be bool")
        # reference_answer non-empty
        if not isinstance(obj.get("reference_answer"), str) or not obj["reference_answer"].strip():
            errors.append(f"{prefix}: reference_answer must be non-empty string")
        # gold_chunk_ids exist in index & are str
        gids = obj.get("gold_chunk_ids")
        if isinstance(gids, list):
            for gid in gids:
                if not isinstance(gid, str):
                    errors.append(f"{prefix}: gold_chunk_ids entry not str: {gid!r}")
                elif gid not in index_ids:
                    errors.append(f"{prefix}: gold chunk id NOT in index: {gid}")
        # gold_sections list of str
        gsecs = obj.get("gold_sections")
        if isinstance(gsecs, list):
            for gs in gsecs:
                if not isinstance(gs, str):
                    errors.append(f"{prefix}: gold_sections entry not str: {gs!r}")
        # unanswerable => no gold chunks
        if obj.get("answerable") is False and isinstance(gids, list) and len(gids) > 0:
            errors.append(f"{prefix}: unanswerable item has {len(gids)} gold chunks")
        # id unique check done below

    # id uniqueness
    ids = [o["id"] for o in items if isinstance(o.get("id"), str)]
    dupes = [i for i, c in Counter(ids).items() if c > 1]
    if dupes:
        errors.append(f"duplicate ids: {dupes}")

    # Distribution
    counts = Counter((o["lang"], o["category"]) for o in items)
    print("\nLang / Category distribution:")
    cats = sorted(CATEGORIES)
    header = "lang   | " + " | ".join(c[:10].ljust(10) for c in cats) + " | total"
    print(header)
    print("-" * len(header))
    grand = 0
    for lang in sorted(LANGUAGES):
        row = [f"{lang:<6}|"]
        rt = 0
        for c in cats:
            n = counts[(lang, c)]
            rt += n
            row.append(f"{n!s:<11}|")
        grand += rt
        row.append(f" {rt}")
        print(" ".join(row))
    print(f"{'TOTAL':<6}|", end=" ")
    for c in cats:
        n = sum(counts[(l, c)] for l in sorted(LANGUAGES))
        print(f"{n!s:<11}|", end=" ")
    print(f" {grand}")
    print(f"\nUnanswerable items: {sum(1 for o in items if o.get('answerable') is False)}")
    print(f"Answerable items:   {sum(1 for o in items if o.get('answerable') is True)}")

    if errors:
        print(f"\nVALIDATION FAILED: {len(errors)} error(s)")
        for e in errors[:40]:
            print("  -", e)
        return 1
    print("\nVALIDATION PASSED: all gold chunk IDs exist in index; schema valid.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
