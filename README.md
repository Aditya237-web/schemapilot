# SchemaPilot

Text-to-SQL project fine-tuning `Qwen/Qwen2.5-3B-Instruct` with QLoRA (Unsloth + TRL) and comparing against 3B baseline and 7B 4-bit models.

## Method
Fixed-seed splits (8,000 train / 200 validation / 500 test). The average formatted training example is 98.18 tokens (Qwen2.5 tokenizer, including the chat template). I checked for leakage between train and test: no test question appears in training, and 10 of 500 test examples share a schema with a training example. All reported numbers come from results/results.csv.