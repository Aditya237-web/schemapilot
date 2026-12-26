"""Inference speed, peak GPU memory, and token cost benchmarks."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
import time

import torch

from src.config import (
    ADAPTER_RUN1_DIR,
    DO_SAMPLE,
    GPU_PRICE_PER_HOUR_USD,
    MAX_SEQ_LENGTH,
    RESULTS_DIR,
    SEED,
    TEST_PATH,
    detect_hardware,
    ensure_directories,
    set_seed,
)
from src.data import format_inference_prompt
from src.evaluate import MODEL_SPECS
from src.infer import load_model

BENCHMARK_CSV = RESULTS_DIR / "benchmark.csv"
BENCHMARK_MAX_NEW_TOKENS = 128
BENCHMARK_N_PROMPTS = 50
BENCHMARK_WARMUP = 3
BENCHMARK_REPEATS = 3


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _append_benchmark_row(row: dict, path: Path) -> None:
    fieldnames = [
        "model",
        "mode",
        "precision",
        "tokens_per_sec",
        "tokens_per_sec_std",
        "avg_output_tokens",
        "p50_ms",
        "p95_ms",
        "peak_mem_mb",
        "model_size_mb",
        "cost_per_1k_queries_usd",
        "cost_per_1m_tokens_usd",
        "price_per_hour_usd",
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
    parser = argparse.ArgumentParser(description="Benchmark SchemaPilot inference speed and memory.")
    parser.add_argument("--model", required=True, choices=list(MODEL_SPECS.keys()))
    parser.add_argument("--adapter_path", type=Path, default=None)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    if args.merge and args.model != "finetuned3b":
        raise ValueError("--merge is only supported for finetuned3b.")

    ensure_directories()
    set_seed(SEED)
    hw = detect_hardware()
    if hw["device"] != "cuda":
        raise RuntimeError("Benchmarking requires a CUDA GPU.")

    model_name, quant = MODEL_SPECS[args.model]
    adapter_path = args.adapter_path
    if args.model == "finetuned3b" and adapter_path is None:
        adapter_path = ADAPTER_RUN1_DIR

    mode = ("finetuned-merged" if args.merge else "finetuned") if args.model == "finetuned3b" else "zeroshot"
    precision = "4bit" if quant == "4bit" else "fp16"

    test_rows = _load_jsonl(TEST_PATH)[:BENCHMARK_N_PROMPTS]
    if not test_rows:
        raise RuntimeError(f"No prompts found in {TEST_PATH}.")

    model, tokenizer = load_model(
        model_name, quant=quant, adapter_path=adapter_path, merge=args.merge
    )
    input_device = next(model.parameters()).device

    encoded_prompts = [
        tokenizer(
            format_inference_prompt(row, tokenizer),
            return_tensors="pt",
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
        ).to(input_device)
        for row in test_rows
    ]

    with torch.no_grad():
        for i in range(BENCHMARK_WARMUP):
            inp = encoded_prompts[i % len(encoded_prompts)]
            model.generate(
                **inp,
                do_sample=DO_SAMPLE,
                max_new_tokens=BENCHMARK_MAX_NEW_TOKENS,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    tps_runs = []
    latencies_ms = []
    total_tokens = 0
    total_seconds = 0.0

    with torch.no_grad():
        for _ in range(BENCHMARK_REPEATS):
            run_tokens = 0
            run_seconds = 0.0
            for inp in encoded_prompts:
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                outputs = model.generate(
                    **inp,
                    do_sample=DO_SAMPLE,
                    max_new_tokens=BENCHMARK_MAX_NEW_TOKENS,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
                torch.cuda.synchronize()
                t1 = time.perf_counter()

                elapsed = t1 - t0
                gen_tokens = int(outputs.shape[1] - inp["input_ids"].shape[1])
                run_tokens += gen_tokens
                run_seconds += elapsed
                latencies_ms.append(elapsed * 1000.0)

            tps_runs.append(run_tokens / run_seconds)
            total_tokens += run_tokens
            total_seconds += run_seconds

    tokens_per_sec = statistics.mean(tps_runs)
    tokens_per_sec_std = statistics.stdev(tps_runs) if len(tps_runs) > 1 else 0.0
    avg_output_tokens = total_tokens / len(latencies_ms)

    sorted_lat = sorted(latencies_ms)
    p50_ms = statistics.median(sorted_lat)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * (len(sorted_lat) - 1)))
    p95_ms = sorted_lat[p95_idx]

    peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    model_size_mb = model.get_memory_footprint() / (1024 ** 2)

    seconds_per_query = total_seconds / len(latencies_ms)
    cost_per_1k_queries_usd = (GPU_PRICE_PER_HOUR_USD / 3600.0) * seconds_per_query * 1000.0
    cost_per_1m_tokens_usd = (GPU_PRICE_PER_HOUR_USD / 3600.0) / tokens_per_sec * 1_000_000.0

    row = {
        "model": args.model,
        "mode": mode,
        "precision": precision,
        "tokens_per_sec": round(tokens_per_sec, 2),
        "tokens_per_sec_std": round(tokens_per_sec_std, 2),
        "avg_output_tokens": round(avg_output_tokens, 2),
        "p50_ms": round(p50_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "peak_mem_mb": round(peak_mem_mb, 2),
        "model_size_mb": round(model_size_mb, 2),
        "cost_per_1k_queries_usd": round(cost_per_1k_queries_usd, 6),
        "cost_per_1m_tokens_usd": round(cost_per_1m_tokens_usd, 6),
        "price_per_hour_usd": GPU_PRICE_PER_HOUR_USD,
        "hardware": hw["hardware_name"],
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    _append_benchmark_row(row, BENCHMARK_CSV)

    print(f"Model                  : {args.model} ({mode}, {precision})")
    print(f"Hardware               : {hw['hardware_name']}")
    print(f"Tokens/sec             : {row['tokens_per_sec']} +- {row['tokens_per_sec_std']}")
    print(f"Avg output tokens      : {row['avg_output_tokens']}")
    print(f"Latency p50 / p95 (ms) : {row['p50_ms']} / {row['p95_ms']}")
    print(f"Peak GPU memory (MB)   : {row['peak_mem_mb']}")
    print(f"Model size (MB)        : {row['model_size_mb']}")
    print(f"Price/hr (USD)         : {row['price_per_hour_usd']}")
    print(f"Cost / 1k queries ($)  : {row['cost_per_1k_queries_usd']}")
    print(f"Cost / 1M tokens ($)   : {row['cost_per_1m_tokens_usd']}")
    print(f"Benchmark CSV          : {BENCHMARK_CSV}")


if __name__ == "__main__":
    main()
