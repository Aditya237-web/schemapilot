"""Export failed predictions for manual review and summarize labeled error types."""

import argparse
from collections import Counter
import csv
import random
from pathlib import Path

from src.config import RESULTS_DIR, SEED, ensure_directories

ERROR_SHEET_FIELDS = [
    "index",
    "question",
    "schema",
    "gold_sql",
    "pred_sql",
    "verdict",
    "error_type",
    "notes",
]


def _load_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def export_error_sheet(model: str, sample: int | None = None) -> None:
    pred_path = RESULTS_DIR / f"predictions_{model}.csv"
    rows = _load_csv(pred_path)
    failures = [row for row in rows if row.get("verdict") in ("mismatch", "invalid_sql")]

    if sample is not None and sample < len(failures):
        rng = random.Random(SEED)
        failures = rng.sample(failures, sample)

    out_rows = [
        {
            "index": row["index"],
            "question": row["question"],
            "schema": row["schema"],
            "gold_sql": row["gold_sql"],
            "pred_sql": row["pred_sql"],
            "verdict": row["verdict"],
            "error_type": "",
            "notes": "",
        }
        for row in failures
    ]

    sheet_path = RESULTS_DIR / f"error_sheet_{model}.csv"
    with sheet_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ERROR_SHEET_FIELDS)
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"Total failures : {len([r for r in rows if r.get('verdict') in ('mismatch', 'invalid_sql')])}")
    print(f"Exported rows  : {len(out_rows)}")
    print(f"Error sheet    : {sheet_path}")


def summarize_error_sheet(model: str) -> None:
    sheet_path = RESULTS_DIR / f"error_sheet_{model}.csv"
    rows = _load_csv(sheet_path)
    if not rows:
        print(f"No rows found in {sheet_path}.")
        return

    counts = Counter((row.get("error_type") or "").strip() or "(unlabeled)" for row in rows)
    total = len(rows)
    print(f"Error summary ({model}, {total} rows):")
    for label, count in counts.most_common():
        pct = (count / total) * 100
        print(f"  {label}: {count} ({pct:.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export or summarize prediction errors.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--sample", type=int, default=None)
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    if args.summarize:
        summarize_error_sheet(args.model)
    else:
        export_error_sheet(args.model, sample=args.sample)


if __name__ == "__main__":
    main()
