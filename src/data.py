"""Dataset loading, deduplication, splitting, and Qwen chat-template formatting."""

import argparse
import json
import random
from pathlib import Path

from datasets import load_dataset
from transformers import AutoTokenizer

from src.config import (
    BASE_MODEL_NAME,
    DATASET_NAME,
    SEED,
    SYSTEM_PROMPT,
    TEST_PATH,
    TEST_SIZE,
    TRAIN_PATH,
    TRAIN_SIZE,
    USER_PROMPT_TEMPLATE,
    VAL_PATH,
    VAL_SIZE,
    ensure_directories,
    set_seed,
)


def _normalize_pair(question: str, context: str) -> tuple[str, str]:
    return (" ".join(question.lower().split()), " ".join(context.lower().split()))


def build_messages(example: dict, include_answer: bool = True) -> list[dict]:
    """Build chat messages using the shared system prompt and schema/question template."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": USER_PROMPT_TEMPLATE.format(
                context=example["context"],
                question=example["question"],
            ),
        },
    ]
    if include_answer:
        messages.append({"role": "assistant", "content": example["answer"]})
    return messages


def format_training_text(example: dict, tokenizer) -> str:
    """Apply the Qwen chat template with the gold SQL answer for SFT training."""
    messages = build_messages(example, include_answer=True)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )


def format_inference_prompt(example: dict, tokenizer) -> str:
    """Apply the Qwen chat template without the answer for SQL generation."""
    messages = build_messages(example, include_answer=False)
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def save_jsonl(rows: list[dict], path: Path) -> None:
    """Write dataset examples to a JSONL file."""
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_splits(
    train_size: int = TRAIN_SIZE,
    val_size: int = VAL_SIZE,
    test_size: int = TEST_SIZE,
    max_samples: int | None = None,
    seed: int = SEED,
) -> tuple[list[dict], list[dict], list[dict]]:
    """Load, clean, dedupe, split without leakage, and save train/val/test JSONL files."""
    ensure_directories()
    set_seed(seed)

    raw_dataset = load_dataset(DATASET_NAME, split="train")
    if max_samples is not None:
        raw_dataset = raw_dataset.select(range(min(max_samples, len(raw_dataset))))

    cleaned_rows = []
    removed_empty = 0
    removed_exact_dupes = 0
    seen_exact = set()

    for row in raw_dataset:
        question = (row.get("question") or "").strip()
        context = (row.get("context") or "").strip()
        answer = (row.get("answer") or "").strip()

        if not question or not context or not answer:
            removed_empty += 1
            continue

        exact_key = (question, context, answer)
        if exact_key in seen_exact:
            removed_exact_dupes += 1
            continue

        seen_exact.add(exact_key)
        cleaned_rows.append(
            {"question": question, "context": context, "answer": answer}
        )

    rng = random.Random(seed)
    rng.shuffle(cleaned_rows)

    # Scale eval splits down only during tiny --max_samples smoke tests.
    effective_test_size = test_size
    effective_val_size = val_size
    if max_samples is not None and len(cleaned_rows) < test_size + val_size + 1:
        effective_test_size = min(test_size, max(1, len(cleaned_rows) // 5))
        effective_val_size = min(val_size, max(1, len(cleaned_rows) // 10))

    # Dedupe by (question, schema) across test and val so no pair repeats across eval splits.
    test_rows = []
    val_rows = []
    eval_pairs = set()
    remaining_rows = []

    for row in cleaned_rows:
        pair_key = _normalize_pair(row["question"], row["context"])
        if len(test_rows) < effective_test_size:
            if pair_key not in eval_pairs:
                eval_pairs.add(pair_key)
                test_rows.append(row)
                continue
        elif len(val_rows) < effective_val_size:
            if pair_key not in eval_pairs:
                eval_pairs.add(pair_key)
                val_rows.append(row)
                continue
        remaining_rows.append(row)

    # Drop any training row whose (question, schema) pair appears in test or val.
    train_pool = []
    removed_leakage = 0
    for row in remaining_rows:
        pair_key = _normalize_pair(row["question"], row["context"])
        if pair_key in eval_pairs:
            removed_leakage += 1
            continue
        train_pool.append(row)

    train_rows = train_pool[:train_size]

    print(f"Removed empty/invalid rows   : {removed_empty}")
    print(f"Removed exact duplicates     : {removed_exact_dupes}")
    print(f"Removed train/eval overlap   : {removed_leakage}")
    print(
        f"Total removed                : "
        f"{removed_empty + removed_exact_dupes + removed_leakage}"
    )

    save_jsonl(train_rows, TRAIN_PATH)
    save_jsonl(val_rows, VAL_PATH)
    save_jsonl(test_rows, TEST_PATH)

    return train_rows, val_rows, test_rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SchemaPilot dataset splits.")
    parser.add_argument("--train_size", type=int, default=TRAIN_SIZE)
    parser.add_argument("--val_size", type=int, default=VAL_SIZE)
    parser.add_argument("--test_size", type=int, default=TEST_SIZE)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    train_rows, val_rows, test_rows = prepare_splits(
        train_size=args.train_size,
        val_size=args.val_size,
        test_size=args.test_size,
        max_samples=args.max_samples,
    )

    print(f"\nSplit sizes -> train: {len(train_rows)}, val: {len(val_rows)}, test: {len(test_rows)}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME)
    formatted_train = [format_training_text(row, tokenizer) for row in train_rows]

    if formatted_train:
        token_counts = [len(tokenizer.encode(text, add_special_tokens=False)) for text in formatted_train]
        avg_tokens = sum(token_counts) / len(token_counts)
        print(f"Average training token length: {avg_tokens:.2f}")
    else:
        print("Average training token length: N/A (0 training rows)")

    print("\nFormatted examples:")
    for idx, row in enumerate(train_rows[:3], start=1):
        print(f"\n[Example {idx} - Training Text]")
        print(format_training_text(row, tokenizer))
        print(f"[Example {idx} - Inference Prompt]")
        print(format_inference_prompt(row, tokenizer))


if __name__ == "__main__":
    main()
