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

# Primary models for the experiments
PRIMARY_MODELS = ["arabert", "camelbert-msa"]

# ── Dataset temperature configs ────────────────────────────────────────────────
DATASET_TEMPS = {
    "low":    {"file": "dataset_temp_low.jsonl",    "temp": 0.1,  "top_p": 0.5},
    "medium": {"file": "dataset_temp_medium.jsonl", "temp": 0.7,  "top_p": 0.9},
    "high":   {"file": "dataset_temp_high.jsonl",   "temp": 1.5,  "top_p": 1.0},
}

TEMP_KEYS = ["low", "medium", "high"]

# ── Tuning grid ────────────────────────────────────────────────────────────────
TUNING_GRID = [
    {"name": "default",    "lr": 2e-5, "wd": 0.01, "dropout": 0.1, "freeze": 0},
    {"name": "lower_lr",   "lr": 1e-5, "wd": 0.01, "dropout": 0.1, "freeze": 0},
    {"name": "strong_reg", "lr": 2e-5, "wd": 0.1,  "dropout": 0.3, "freeze": 0},
    {"name": "best_reg",   "lr": 1e-5, "wd": 0.1,  "dropout": 0.3, "freeze": 2},
]

# ── Training defaults ──────────────────────────────────────────────────────────
SEED              = 42
MAX_LEN           = 128
MIN_SENTENCE_WORDS = 10
NUM_LABELS        = 2
BATCH_SIZE_TRAIN  = 16
BATCH_SIZE_EVAL   = 32
NUM_EPOCHS        = 10
WARMUP_RATIO      = 0.1
EARLY_STOP_PATIENCE = 3
LOGGING_STEPS     = 50

# ── Split ratios ───────────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

# ── Distortion taxonomy (same 7 types) ─────────────────────────────────────────
DISTORTION_TYPES = [
    "fabrication", "exaggeration", "false_attribution",
    "transition_overuse", "formal_intro",
    "misleading_simplification", "false_causation"
]

# ── Ollama ─────────────────────────────────────────────────────────────────────
OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:7b-instruct-q4_K_M"

# ── XAI ────────────────────────────────────────────────────────────────────────
XAI_SAMPLE_PER_TEMP   = 40
XAI_SAMPLE_PER_TYPE   = 5
XAI_NUM_LIME_FEATURES = 10
XAI_NUM_LIME_SAMPLES  = 500
XAI_STABILITY_RUNS    = 5
XAI_AOPC_STEPS        = 20
