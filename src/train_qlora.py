"""Unsloth QLoRA fine-tuning for Qwen2.5-3B-Instruct."""

import argparse
import csv
import json
import os
from pathlib import Path

from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from src.config import (
    ADAPTER_RUN1_DIR,
    ADAPTERS_DIR,
    BASE_MODEL_NAME,
    BF16,
    EVAL_STEPS,
    FP16,
    GRADIENT_ACCUMULATION_STEPS,
    HF_HUB_REPO_ID,
    LEARNING_RATE,
    LOGGING_STEPS,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGET_MODULES,
    MAX_SEQ_LENGTH,
    NUM_TRAIN_EPOCHS,
    OPTIM,
    PER_DEVICE_TRAIN_BATCH_SIZE,
    RESULTS_DIR,
    SAVE_STEPS,
    SAVE_TOTAL_LIMIT,
    SEED,
    TRAIN_LOG_CSV,
    TRAIN_PATH,
    VAL_PATH,
    detect_hardware,
    ensure_directories,
    set_seed,
)
from src.data import format_training_text


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _print_token_length_stats(texts: list[str], tokenizer) -> None:
    lengths = sorted(len(tokenizer.encode(t, add_special_tokens=False)) for t in texts)
    p99_idx = min(len(lengths) - 1, int(0.99 * (len(lengths) - 1)))
    p99_len = lengths[p99_idx]
    max_len = lengths[-1]
    can_lower = max_len <= 512
    print(f"Training token length -> p99: {p99_len}, max: {max_len}")
    print(f"Safe to lower MAX_SEQ_LENGTH to 512: {can_lower} (p99 <= 512: {p99_len <= 512})")


def _save_train_log(log_history: list[dict], path: Path) -> None:
    fieldnames = ["step", "epoch", "train_loss", "eval_loss", "learning_rate"]
    rows = []
    for entry in log_history:
        if "loss" not in entry and "eval_loss" not in entry:
            continue
        rows.append(
            {
                "step": entry.get("step", ""),
                "epoch": entry.get("epoch", ""),
                "train_loss": entry.get("loss", ""),
                "eval_loss": entry.get("eval_loss", ""),
                "learning_rate": entry.get("learning_rate", ""),
            }
        )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Qwen2.5-3B-Instruct with QLoRA.")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    ensure_directories()
    set_seed(SEED)
    hw = detect_hardware()
    if hw["device"] != "cuda":
        raise RuntimeError("QLoRA training with Unsloth requires a CUDA GPU.")

    train_rows = _load_jsonl(TRAIN_PATH)
    val_rows = _load_jsonl(VAL_PATH)
    if args.max_samples is not None:
        train_rows = train_rows[: args.max_samples]
        val_rows = val_rows[: min(len(val_rows), args.max_samples)]

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=BASE_MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )

    train_texts = [format_training_text(row, tokenizer) for row in train_rows]
    val_texts = [format_training_text(row, tokenizer) for row in val_rows]
    _print_token_length_stats(train_texts, tokenizer)

    model = FastLanguageModel.get_peft_model(
        model,
        r=LORA_R,
        target_modules=LORA_TARGET_MODULES,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )

    train_ds = Dataset.from_dict({"text": train_texts})
    val_ds = Dataset.from_dict({"text": val_texts})

    is_smoke = args.max_samples is not None
    output_dir = ADAPTERS_DIR / "smoke_test" if is_smoke else ADAPTER_RUN1_DIR
    log_path = RESULTS_DIR / "train_log_smoke.csv" if is_smoke else TRAIN_LOG_CSV
    output_dir.mkdir(parents=True, exist_ok=True)

    hf_token = os.environ.get("HF_TOKEN")
    push_to_hub = bool(hf_token) and not is_smoke

    sft_args = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        num_train_epochs=NUM_TRAIN_EPOCHS,
        optim=OPTIM,
        fp16=FP16,
        bf16=BF16,
        logging_steps=LOGGING_STEPS,
        eval_strategy="steps",
        eval_steps=EVAL_STEPS,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        save_total_limit=SAVE_TOTAL_LIMIT,
        seed=SEED,
        report_to="none",
        push_to_hub=push_to_hub,
        hub_model_id=HF_HUB_REPO_ID if push_to_hub else None,
        hub_private_repo=True,
        hub_strategy="checkpoint",
        hub_token=hf_token if push_to_hub else None,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        dataset_text_field="text",
        max_seq_length=MAX_SEQ_LENGTH,
        args=sft_args,
    )
    trainer = train_on_responses_only(
        trainer,
        instruction_part="<|im_start|>user\n",
        response_part="<|im_start|>assistant\n",
    )

    trainer.train(resume_from_checkpoint=args.resume)

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    _save_train_log(trainer.state.log_history, log_path)

    if push_to_hub:
        trainer.push_to_hub()

    print(f"Adapter saved : {output_dir}")
    print(f"Train log     : {log_path}")


if __name__ == "__main__":
    main()
