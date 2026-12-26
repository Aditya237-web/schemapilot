"""Model loading and greedy SQL generation."""

from pathlib import Path
import re

import sqlparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from src.config import DO_SAMPLE, MAX_NEW_TOKENS, MAX_SEQ_LENGTH, detect_hardware


def load_model(
    name: str,
    quant: str = "none",
    adapter_path: str | Path | None = None,
    merge: bool = False,
):
    """Load a causal LM and tokenizer with optional 4-bit quantization and LoRA adapter."""
    hw = detect_hardware()
    device = hw["device"]

    tokenizer = AutoTokenizer.from_pretrained(name)
    # Left-padding keeps batch prompt lengths aligned for decoder-only generation.
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if quant == "4bit":
        if device != "cuda":
            raise RuntimeError("4-bit bitsandbytes quantization requires a CUDA GPU.")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            name,
            quantization_config=bnb_config,
            device_map="auto",
        )
    elif quant == "none":
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            name,
            torch_dtype=dtype,
            device_map="auto" if device == "cuda" else None,
        )
    else:
        raise ValueError(f"Unsupported quant mode: {quant}")

    if adapter_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
        if merge:
            model = model.merge_and_unload()

    if not DO_SAMPLE:
        # Clear sampling defaults in generation_config so greedy decoding runs without warnings.
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None

    model.eval()
    return model, tokenizer


def extract_sql(text: str) -> str:
    """Strip markdown code fences, prose explanations, and trailing text to isolate one SQL query."""
    cleaned = text.strip()
    if not cleaned:
        return ""

    fence_match = re.search(r"```(?:sql|sqlite)?\s*\n?(.*?)```", cleaned, re.IGNORECASE | re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        # Handle truncated code blocks where the closing ``` was cut off by max_new_tokens.
        cleaned = re.sub(r"^```(?:sql|sqlite)?\s*\n?", "", cleaned, flags=re.IGNORECASE).strip()

    keyword_match = re.search(r"\b(SELECT|WITH|INSERT|UPDATE|DELETE)\b", cleaned, re.IGNORECASE)
    if keyword_match and keyword_match.start() > 0:
        cleaned = cleaned[keyword_match.start():].strip()

    statements = [stmt.strip() for stmt in sqlparse.split(cleaned) if stmt.strip()]
    if not statements:
        return ""

    first_stmt = statements[0]
    if ";" not in first_stmt:
        # Without a semicolon, trailing prose typically starts after a blank line.
        first_stmt = re.split(r"\n\s*\n", first_stmt, maxsplit=1)[0].strip()

    return first_stmt


def generate_sql(
    model,
    tokenizer,
    prompts: list[str],
    batch_size: int = 8,
) -> list[str]:
    """Generate one SQL query per prompt using greedy decoding."""
    input_device = next(model.parameters()).device
    predictions = []

    for start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[start : start + batch_size]
        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_SEQ_LENGTH,
        ).to(input_device)

        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                do_sample=DO_SAMPLE,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        generated_tokens = outputs[:, prompt_len:]
        decoded = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        predictions.extend(extract_sql(text) for text in decoded)

    return predictions
