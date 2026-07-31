"""
PFE 2026 Research v2 — Shared Configuration
"""
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent
DATA_DIR     = BASE_DIR / "data"
STATE_DIR    = BASE_DIR / "state"
RESULTS_DIR  = BASE_DIR
LOGS_DIR     = BASE_DIR / "logs"

for d in [DATA_DIR, STATE_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ── Model Zoo ──────────────────────────────────────────────────────────────────
MODEL_CHOICES = {
    "arabert":       "aubmindlab/bert-base-arabertv2",
    "camelbert-msa": "CAMeL-Lab/bert-base-arabic-camelbert-mix",
    "camelbert-ca":  "CAMeL-Lab/bert-base-arabic-camelbert-ca",
    "camelbert-mix": "CAMeL-Lab/bert-base-arabic-camelbert-mix",
}

# ── Dataset temperature configs ────────────────────────────────────────────────
DATASET_TEMPS = {
    "low":    {"file": "dataset_temp_low.jsonl",    "temp": 0.1,  "top_p": 0.5},
    "medium": {"file": "dataset_temp_medium.jsonl", "temp": 0.7,  "top_p": 0.9},
    "high":   {"file": "dataset_temp_high.jsonl",   "temp": 1.5,  "top_p": 1.0},
}

TEMP_KEYS = ["low", "medium", "high"]

# ── LoRA configs (shared across all LoRA experiments) ─────────────────────────
LORA_CONFIGS = [
    {
        "name": "lora_r8",
        "r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.1,
        "target_modules": ["query", "value"],
        "lr": 1e-4,
        "wd": 0.1,
    },
    {
        "name": "lora_r16",
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.1,
        "target_modules": ["query", "value"],
        "lr": 1e-4,
        "wd": 0.1,
    },
]

LORA_EPOCHS = 3

# ── Training defaults ──────────────────────────────────────────────────────────
SEED              = 42
SEEDS             = [42, 123, 456]
MAX_LEN           = 128
NUM_LABELS        = 2
BATCH_SIZE_TRAIN  = 32
BATCH_SIZE_EVAL   = 64
WARMUP_RATIO      = 0.1
EARLY_STOP_PATIENCE = 3
LOGGING_STEPS     = 50
DATALOADER_NUM_WORKERS = 0

# ── Split ratios ───────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# ── Distortion taxonomy ────────────────────────────────────────────────────────
DISTORTION_TYPES = [
    "fabrication", "exaggeration", "false_attribution",
    "transition_overuse", "formal_intro",
    "misleading_simplification", "false_causation"
]

# ── XAI ────────────────────────────────────────────────────────────────────────
XAI_SAMPLE_PER_TEMP   = 17
XAI_NUM_LIME_FEATURES = 10
XAI_NUM_LIME_SAMPLES  = 500
XAI_STABILITY_RUNS    = 5
XAI_AOPC_STEPS        = 20
XAI_BACKGROUND_SHAP   = 50
XAI_IG_STEPS          = 50
XAI_SEED_VALUES       = [42, 123, 456, 789, 1111]
