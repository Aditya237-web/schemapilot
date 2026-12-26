"""Evaluate text-to-SQL models on the test set and log metrics to results.csv."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

from src.config import (
    ADAPTER_RUN1_DIR,
    BASE_MODEL_NAME,
    RESULTS_CSV,
    RESULTS_DIR,
    SEED,
    SYSTEM_PROMPT,
    TEACHER_MODEL_NAME,
    TEST_PATH,
    TRAIN_PATH,
    USER_PROMPT_TEMPLATE,
    detect_hardware,
    ensure_directories,
    set_seed,
)
from src.data import format_inference_prompt
from src.infer import generate_sql, load_model
from src.sqlite_exec import exec_accuracy_for_example, normalized_exact_match

MODEL_SPECS = {
    "base3b": (BASE_MODEL_NAME, "none"),
    "qwen7b": (TEACHER_MODEL_NAME, "4bit"),
    "finetuned3b": (BASE_MODEL_NAME, "none"),
}


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_fewshot_prompt(example: dict, shots: list[dict], tokenizer) -> str:
    """Format a prompt with fixed training-set demonstrations using the shared template."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for shot in shots:
        messages.append(
            {
                "role": "user",
                "content": USER_PROMPT_TEMPLATE.format(
                    context=shot["context"],
                    question=shot["question"],
                ),
            }
        )
        messages.append({"role": "assistant", "content": shot["answer"]})

    messages.append(
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(
                context=example["context"],
                question=example["question"],
            ),
        }
    )
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def _load_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save_predictions(rows: list[dict], path: Path) -> None:
    fieldnames = [
        "index",
        "model",
        "mode",
        "hardware",
        "question",
        "schema",
        "gold_sql",
        "pred_sql",
        "verdict",
        "verdict_strict",
        "exact_match",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def append_results_row(row: dict, path: Path) -> None:
    fieldnames = [
        "model",
        "mode",
        "exec_acc",
        "exec_acc_strict",
        "invalid_rate",
        "exact_match",
        "n_evaluated",
        "n_skipped_gold_empty",
        "n_skipped_schema",
        "hardware",
        "date",
    ]
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_header = reader.fieldnames or []
            existing_rows = list(reader) if existing_header != fieldnames else None
        if existing_rows is not None:
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                for old_row in existing_rows:
                    writer.writerow({k: old_row.get(k, "") for k in fieldnames})

    file_exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def score_and_log(
    items: list[dict],
    predictions: list[str],
    model_label: str,
    mode: str,
    hardware_name: str,
) -> None:
    pred_records = []
    n_match = 0
    n_match_strict = 0
    n_evaluated_strict = 0
    n_invalid = 0
    n_exact = 0
    n_skipped_gold_empty = 0
    n_skipped_schema = 0

    for idx, (row, pred_sql) in enumerate(zip(items, predictions)):
        schema = row["schema"]
        gold_sql = row["gold_sql"]
        verdict = exec_accuracy_for_example(schema, gold_sql, pred_sql, case_insensitive=True)
        verdict_strict = exec_accuracy_for_example(schema, gold_sql, pred_sql, case_insensitive=False)
        em = normalized_exact_match(pred_sql, gold_sql, schema=schema)

        if verdict == "gold_empty":
            n_skipped_gold_empty += 1
        elif verdict == "schema_error":
            n_skipped_schema += 1
        else:
            if verdict == "match":
                n_match += 1
            elif verdict == "invalid_sql":
                n_invalid += 1
            if em:
                n_exact += 1

        if verdict_strict not in ("gold_empty", "schema_error"):
            n_evaluated_strict += 1
            if verdict_strict == "match":
                n_match_strict += 1

        pred_records.append(
            {
                "index": row.get("index", idx),
                "model": model_label,
                "mode": mode,
                "hardware": hardware_name,
                "question": row["question"],
                "schema": schema,
                "gold_sql": gold_sql,
                "pred_sql": pred_sql,
                "verdict": verdict,
                "verdict_strict": verdict_strict,
                "exact_match": em,
            }
        )

    n_evaluated = len(items) - n_skipped_gold_empty - n_skipped_schema
    if n_evaluated == 0:
        raise RuntimeError("All test examples were skipped.")

    exec_acc = round(n_match / n_evaluated, 4)
    exec_acc_strict = round(n_match_strict / n_evaluated_strict, 4) if n_evaluated_strict else 0.0
    invalid_rate = round(n_invalid / n_evaluated, 4)
    exact_match = round(n_exact / n_evaluated, 4)

    pred_path = RESULTS_DIR / f"predictions_{model_label}.csv"
    save_predictions(pred_records, pred_path)

    summary_row = {
        "model": model_label,
        "mode": mode,
        "exec_acc": exec_acc,
        "exec_acc_strict": exec_acc_strict,
        "invalid_rate": invalid_rate,
        "exact_match": exact_match,
        "n_evaluated": n_evaluated,
        "n_skipped_gold_empty": n_skipped_gold_empty,
        "n_skipped_schema": n_skipped_schema,
        "hardware": hardware_name,
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    append_results_row(summary_row, RESULTS_CSV)

    print(f"Model            : {model_label} ({mode})")
    print(f"Hardware         : {hardware_name}")
    print(
        f"Evaluated        : {n_evaluated} "
        f"(skipped gold_empty: {n_skipped_gold_empty}, schema_error: {n_skipped_schema})"
    )
    print(f"Exec acc         : {exec_acc:.4f}")
    print(f"Exec acc strict  : {exec_acc_strict:.4f}")
    print(f"Invalid rate     : {invalid_rate:.4f}")
    print(f"Exact match      : {exact_match:.4f}")
    print(f"Predictions      : {pred_path}")
    print(f"Results CSV      : {RESULTS_CSV}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a SchemaPilot model on test.jsonl.")
    parser.add_argument("--model", required=True, choices=list(MODEL_SPECS.keys()))
    parser.add_argument("--mode", default=None, choices=["zeroshot", "fewshot", "finetuned"])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--adapter_path", type=Path, default=None)
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--hardware", type=str, default=None)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    set_seed(SEED)
    hw = detect_hardware()

    if args.rescore:
        pred_path = RESULTS_DIR / f"predictions_{args.model}.csv"
        rows = _load_csv(pred_path)
        if args.max_samples is not None:
            rows = rows[: args.max_samples]
        if not rows:
            raise RuntimeError(f"No rows found in {pred_path}.")
        mode = args.mode or rows[0].get("mode") or "zeroshot"
        hardware_name = args.hardware or rows[0].get("hardware") or hw["hardware_name"]
        predictions = [row["pred_sql"] for row in rows]
        score_and_log(rows, predictions, args.model, mode, hardware_name)
        return

    if args.merge and args.model != "finetuned3b":
        raise ValueError("--merge is only supported for finetuned3b.")

    mode = args.mode or (
        ("finetuned-merged" if args.merge else "finetuned")
        if args.model == "finetuned3b"
        else "zeroshot"
    )
    model_name, quant = MODEL_SPECS[args.model]
    adapter_path = args.adapter_path
    if args.model == "finetuned3b" and adapter_path is None:
        adapter_path = ADAPTER_RUN1_DIR

    test_rows = _load_jsonl(TEST_PATH)
    if args.max_samples is not None:
        test_rows = test_rows[: args.max_samples]

    model, tokenizer = load_model(
        model_name, quant=quant, adapter_path=adapter_path, merge=args.merge
    )

    if mode == "fewshot":
        train_rows = _load_jsonl(TRAIN_PATH)
        shots = train_rows[:3]
        prompts = [build_fewshot_prompt(row, shots, tokenizer) for row in test_rows]
    else:
        prompts = [format_inference_prompt(row, tokenizer) for row in test_rows]

    predictions = generate_sql(model, tokenizer, prompts, batch_size=args.batch_size)
    items = [
        {
            "index": idx,
            "question": row["question"],
            "schema": row["context"],
            "gold_sql": row["answer"],
        }
        for idx, row in enumerate(test_rows)
    ]
    score_and_log(items, predictions, args.model, mode, hw["hardware_name"])


if __name__ == "__main__":
    main()
