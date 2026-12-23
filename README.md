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

**Not done:**
- Speed, memory, and cost benchmark
- SQL guardrails
- RAG schema linking
- API
- Demo
