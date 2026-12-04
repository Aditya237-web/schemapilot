"""Evaluate text-to-SQL models on the test set and log metrics to results.csv."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

from src.config import (
    ADAPTERS_DIR,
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


def save_predictions(rows: list[dict], path: Path) -> None:
    fieldnames = [
        "index",
        "model",
        "mode",
        "question",
        "schema",
        "gold_sql",
        "pred_sql",
        "verdict",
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
        "invalid_rate",
        "exact_match",
        "n_evaluated",
        "n_skipped_gold_empty",
        "n_skipped_schema",
        "hardware",
        "date",
    ]
    file_exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a SchemaPilot model on test.jsonl.")
    parser.add_argument("--model", required=True, choices=list(MODEL_SPECS.keys()))
    parser.add_argument("--mode", default="zeroshot", choices=["zeroshot", "fewshot"])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--adapter_path", type=Path, default=None)
    args = parser.parse_args()

    ensure_directories()
    set_seed(SEED)
    hw = detect_hardware()

    model_name, quant = MODEL_SPECS[args.model]
    adapter_path = args.adapter_path
    if args.model == "finetuned3b" and adapter_path is None:
        adapter_path = ADAPTERS_DIR / "qwen2.5-3b-qlora"

    test_rows = _load_jsonl(TEST_PATH)
    if args.max_samples is not None:
        test_rows = test_rows[: args.max_samples]

    model, tokenizer = load_model(model_name, quant=quant, adapter_path=adapter_path)

    if args.mode == "fewshot":
        train_rows = _load_jsonl(TRAIN_PATH)
        shots = train_rows[:3]
        prompts = [build_fewshot_prompt(row, shots, tokenizer) for row in test_rows]
    else:
        prompts = [format_inference_prompt(row, tokenizer) for row in test_rows]

    predictions = generate_sql(model, tokenizer, prompts, batch_size=args.batch_size)

    pred_records = []
    n_match = 0
    n_invalid = 0
    n_exact = 0
    n_skipped_gold_empty = 0
    n_skipped_schema = 0

    for idx, (row, pred_sql) in enumerate(zip(test_rows, predictions)):
        verdict = exec_accuracy_for_example(row["context"], row["answer"], pred_sql)
        em = normalized_exact_match(pred_sql, row["answer"])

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

        pred_records.append(
            {
                "index": idx,
                "model": args.model,
                "mode": args.mode,
                "question": row["question"],
                "schema": row["context"],
                "gold_sql": row["answer"],
                "pred_sql": pred_sql,
                "verdict": verdict,
                "exact_match": em,
            }
        )

    n_evaluated = len(test_rows) - n_skipped_gold_empty - n_skipped_schema
    if n_evaluated == 0:
        raise RuntimeError("All test examples were skipped.")

    exec_acc = round(n_match / n_evaluated, 4)
    invalid_rate = round(n_invalid / n_evaluated, 4)
    exact_match = round(n_exact / n_evaluated, 4)

    pred_path = RESULTS_DIR / f"predictions_{args.model}.csv"
    save_predictions(pred_records, pred_path)

    summary_row = {
        "model": args.model,
        "mode": args.mode,
        "exec_acc": exec_acc,
        "invalid_rate": invalid_rate,
        "exact_match": exact_match,
        "n_evaluated": n_evaluated,
        "n_skipped_gold_empty": n_skipped_gold_empty,
        "n_skipped_schema": n_skipped_schema,
        "hardware": hw["hardware_name"],
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    append_results_row(summary_row, RESULTS_CSV)

    print(f"Model        : {args.model} ({args.mode})")
    print(f"Hardware     : {hw['hardware_name']}")
    print(
        f"Evaluated    : {n_evaluated} "
        f"(skipped gold_empty: {n_skipped_gold_empty}, schema_error: {n_skipped_schema})"
    )
    print(f"Exec acc     : {exec_acc:.4f}")
    print(f"Invalid rate : {invalid_rate:.4f}")
    print(f"Exact match  : {exact_match:.4f}")
    print(f"Predictions  : {pred_path}")
    print(f"Results CSV  : {RESULTS_CSV}")


if __name__ == "__main__":
    main()
