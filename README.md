# SchemaPilot

Fine-tuning `Qwen/Qwen2.5-3B-Instruct` with QLoRA for text-to-SQL and comparing it with the untuned model and a larger zero-shot model on execution accuracy.

## Method

- **Dataset:** `b-mc2/sql-create-context`, split with a fixed seed into 8,000 train, 200 validation, and 500 test examples. The average formatted training example is 98.18 tokens, the longest training example is 152 tokens, and the longest test prompt is 108 tokens, so nothing is truncated at `MAX_SEQ_LENGTH = 512`.
- **Leakage check:** No test question appears in training; 10 of 500 test examples share a schema with a training example.
- **Evaluation:** Each predicted query and gold query are executed on a generated in-memory SQLite database and the returned rows are compared. Text values are compared case-insensitively (main score), and a case-sensitive strict score is reported alongside it because the dataset's gold values carry casing that the question does not specify. Of 500 test examples, 483 are scored; 15 are skipped because the gold query returns no rows and 2 because the schema cannot be created in SQLite.
- **Training:** QLoRA with Unsloth and TRL (`SFTTrainer`), LoRA `r=16`, `alpha=16`, learning rate `2e-4`, 1 epoch, per-device batch size 2 with gradient accumulation 4, max sequence length 512, on a Kaggle Tesla T4.
- **Inference:** All models are evaluated with greedy decoding, the same prompt template, `max_new_tokens=256`, and batch size 8. The base and fine-tuned 3B models are loaded in `fp16` (the adapter was trained on a 4-bit base); `Qwen2.5-7B-Instruct` is loaded in 4-bit.

## Results

| model | exec_acc | exec_acc_strict | invalid_rate | exact_match |
| --- | --- | --- | --- | --- |
| base3b | 0.7453 | 0.4617 | 0.0228 | 0.3188 |
| qwen7b | 0.7909 | 0.5673 | 0.0186 | 0.4224 |
| finetuned3b | 0.8903 | 0.8799 | 0.0000 | 0.7971 |
| finetuned3b (merged) | 0.8903 | 0.8778 | 0.0000 | 0.7950 |

All models were scored on the same 483 test queries (15 skipped because the gold query returns no rows, 2 because the schema cannot be created in SQLite) on a Kaggle Tesla T4. exec_acc compares text values case-insensitively; exec_acc_strict is case-sensitive.

## Benchmark

| model | mode | precision | tokens_per_sec | p50_ms | peak_mem_mb | cost_per_1k_queries_usd |
| --- | --- | --- | --- | --- | --- | --- |
| base3b | zeroshot | fp16 | 19.90 | 1551.22 | 5905.58 | 0.232636 |
| qwen7b | zeroshot | 4bit | 14.36 | 2016.11 | 5465.86 | 0.307113 |
| finetuned3b | finetuned | fp16 | 10.24 | 2428.67 | 6026.21 | 0.355712 |
| finetuned3b | finetuned-merged | fp16 | 19.50 | 1261.89 | 5905.58 | 0.186711 |

Cost estimates use an assumed price of $0.526 per hour for one NVIDIA T4 (AWS `g4dn.xlarge` on-demand, `us-east-1`, checked 26 December 2026) and assume a fully busy GPU. Benchmarks ran with batch size 1 across 50 prompts with 3 repeats on a Kaggle T4; the 7B model is loaded in 4-bit while the 3B models are `fp16`. The unmerged adapter was slower, and merging it restored speed with unchanged case-insensitive accuracy.

## Error analysis

Manual review of `results/error_sheet_finetuned3b_labeled.csv` across 53 failures:

| error_type | count |
| --- | --- |
| altered literal | 14 |
| COUNT vs plain select | 14 |
| wrong aggregate | 12 |
| gold label questionable | 4 |
| harness limitation | 3 |
| multi-table join | 2 |
| extra or missing condition | 2 |
| wrong column | 1 |
| wrong condition | 1 |

Many aggregate and `COUNT` differences come from questions that do not state which aggregate the gold query uses. These error categories reflect my own judgment.

## Limitations

- Single training run with one random seed.
- The test set comes from the same dataset as the training data and is in-distribution.
- The execution check uses synthetic in-memory data rather than a real database.
- The LoRA adapter was trained on a 4-bit base model and evaluated on an `fp16` base model.

## Setup

Local CPU setup and data/harness verification:

```bash
python -m venv .venv
# Activate .venv, then:
pip install -r requirements.txt
python -m src.data
python -m src.sqlite_exec
```

Training and GPU evaluation ran on Kaggle T4 using `requirements-kaggle.txt`.

## Status

**Done:**
- Data preparation
- Execution harness
- Baselines
- Fine-tuning
- Evaluation
- Error analysis
- Speed, memory, and cost benchmark

**Not done:**
- SQL guardrails
- RAG schema linking
- API
- Demo
