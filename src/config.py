"""Project paths, model constants, QLoRA settings, and hardware detection."""

import os
import platform
import random
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
ADAPTERS_DIR = PROJECT_ROOT / "adapters"
RESULTS_DIR = PROJECT_ROOT / "results"
RESULTS_CSV = RESULTS_DIR / "results.csv"
TESTS_DIR = PROJECT_ROOT / "tests"
SANITY_CASES_PATH = TESTS_DIR / "sanity_cases.json"
DEMO_DIR = PROJECT_ROOT / "demo"
SAMPLE_DB_PATH = DEMO_DIR / "sample.db"

SEED = 42
DATASET_NAME = "b-mc2/sql-create-context"
BASE_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"
TEACHER_MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

TRAIN_SIZE = 8000
VAL_SIZE = 200
TEST_SIZE = 500
TRAIN_PATH = DATA_DIR / "train.jsonl"
VAL_PATH = DATA_DIR / "val.jsonl"
TEST_PATH = DATA_DIR / "test.jsonl"

SYSTEM_PROMPT = (
    "You are a SQL expert. Given a schema and a question, return only one SQL query."
)
USER_PROMPT_TEMPLATE = "Schema:\n{context}\n\nQuestion:\n{question}"

MAX_SEQ_LENGTH = 512
MAX_NEW_TOKENS = 256
DO_SAMPLE = False  # Greedy decoding for reproducible comparisons.

# Cloud GPU hourly rate in USD (0.0 for Kaggle free tier).
GPU_PRICE_PER_HOUR_USD = 0.526

LORA_R = 16
LORA_ALPHA = 16
LORA_DROPOUT = 0.0
LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

ADAPTER_RUN1_DIR = ADAPTERS_DIR / "run1"
TRAIN_LOG_CSV = RESULTS_DIR / "train_log.csv"
HF_HUB_REPO_ID = "adi070/schemapilot-qwen2.5-3b-qlora"

LEARNING_RATE = 2e-4
NUM_TRAIN_EPOCHS = 1
PER_DEVICE_TRAIN_BATCH_SIZE = 2
GRADIENT_ACCUMULATION_STEPS = 4
OPTIM = "adamw_8bit"
FP16 = True
BF16 = False
LOGGING_STEPS = 10
EVAL_STEPS = 200
SAVE_STEPS = 200
SAVE_TOTAL_LIMIT = 2

# Laptop GPUs below this threshold fall back to CPU.
MIN_VRAM_GIB = 4.0


def ensure_directories() -> None:
    """Create project directories if missing."""
    for folder in (DATA_DIR, MODELS_DIR, ADAPTERS_DIR, RESULTS_DIR, TESTS_DIR, DEMO_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Fix Python and PyTorch random seeds."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_hardware() -> dict:
    """Return usable compute device ('cuda' or 'cpu'), hardware label, VRAM in GiB, and Kaggle flag."""
    is_kaggle = Path("/kaggle/working").exists()

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gib = props.total_memory / (1024 ** 3)
        gpu_name = props.name

        if vram_gib >= MIN_VRAM_GIB:
            return {
                "device": "cuda",
                "hardware_name": f"{gpu_name} ({vram_gib:.1f} GiB VRAM)",
                "vram_gib": round(vram_gib, 2),
                "is_kaggle": is_kaggle,
            }

        cpu_name = platform.processor() or platform.machine()
        return {
            "device": "cpu",
            "hardware_name": f"CPU ({cpu_name}) [ignored GPU: {gpu_name} {vram_gib:.2f} GiB]",
            "vram_gib": round(vram_gib, 2),
            "is_kaggle": is_kaggle,
        }

    cpu_name = platform.processor() or platform.machine()
    return {
        "device": "cpu",
        "hardware_name": f"CPU ({cpu_name}, {os.cpu_count()} cores)",
        "vram_gib": 0.0,
        "is_kaggle": is_kaggle,
    }


if __name__ == "__main__":
    ensure_directories()
    set_seed(SEED)
    hw = detect_hardware()
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Results CSV  : {RESULTS_CSV}")
    print(f"Kaggle env   : {hw['is_kaggle']}")
    print(f"Selected dev : {hw['device']}")
    print(f"Hardware name: {hw['hardware_name']}")
