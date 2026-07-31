"""
Pre-flight environment validation.
Run BEFORE starting any experiment to catch issues early.
"""
import os, sys, json, shutil, subprocess, importlib
import torch
import requests
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import (
    DATA_DIR, STATE_DIR, RESULTS_DIR, LOGS_DIR,
    MODEL_CHOICES, PRIMARY_MODELS, DATASET_TEMPS,
    OLLAMA_URL, OLLAMA_MODEL,
)


def check(label, condition, fix_hint=""):
    status = "OK" if condition else "FAIL"
    icon = "  [OK]" if condition else "  [FAIL]"
    print(f"{icon} {label}")
    if not condition and fix_hint:
        print(f"       Fix: {fix_hint}")
    return condition


def main():
    print("=" * 60)
    print("  Environment Validation")
    print("=" * 60)
    all_ok = True

    # ── 1. Directory structure ──
    print("\n--- Directories ---")
    all_ok &= check("Project root exists", Path(__file__).parent.parent.exists())
    all_ok &= check("data/ exists", DATA_DIR.exists())
    all_ok &= check("state/ exists", STATE_DIR.exists())
    all_ok &= check("results/ exists", RESULTS_DIR.exists())
    all_ok &= check("logs/ exists", LOGS_DIR.exists())

    # ── 2. Python + packages ──
    print("\n--- Python Environment ---")
    all_ok &= check(f"Python {sys.version_info.major}.{sys.version_info.minor}",
                     sys.version_info >= (3, 9))

    for pkg in ["torch", "transformers", "datasets", "sklearn", "numpy", "pandas", "requests", "tqdm"]:
        try:
            importlib.import_module(pkg)
            all_ok &= check(f"Package: {pkg}", True)
        except ImportError:
            all_ok &= check(f"Package: {pkg}", False, f"pip install {pkg}")

    # ── 3. CUDA / GPU ──
    print("\n--- GPU ---")
    cuda_ok = torch.cuda.is_available()
    # Not fatal for now since training is on CPU anyway
    check("CUDA available", cuda_ok, "Install CUDA toolkit or run on CPU (slow)")
    if cuda_ok:
        free_mem = torch.cuda.get_device_properties(0).total_memory / 1e9
        all_ok &= check(f"GPU: {torch.cuda.get_device_name(0)} ({free_mem:.1f} GB)",
                         free_mem >= 4, "Need at least 4GB VRAM for training")
        if free_mem < 8:
            print("       Warning: < 8GB VRAM — set BATCH_SIZE=8 in config.py")

    # ── 4. Disk space ──
    print("\n--- Disk Space ---")
    usage = shutil.disk_usage(str(DATA_DIR.parent))
    free_gb = usage.free / 1e9
    all_ok &= check(f"Free disk: {free_gb:.1f} GB", free_gb > 10,
                     "Need at least 10GB free")

    # ── 5. Atomic write test ──
    print("\n--- Crash Recovery (atomic writes) ---")
    test_file = STATE_DIR / ".atomic_write_test"
    try:
        tmp = test_file.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text("test", encoding="utf-8")
        tmp.replace(test_file)
        ok = test_file.exists()
        test_file.unlink(missing_ok=True)
        all_ok &= check("Atomic write works", ok)
    except Exception as e:
        all_ok &= check(f"Atomic write: FAIL ({e})", False,
                         "Check filesystem permissions")

    # ── 6. HuggingFace models ──
    print("\n--- Model Download (pre-cache) ---")
    for key in PRIMARY_MODELS:
        hf_name = MODEL_CHOICES[key]
        try:
            print(f"  Checking {key} ({hf_name})...")
            tokenizer = AutoTokenizer.from_pretrained(hf_name)
            # Only check if folder exists, don't load model to save RAM during validation
            all_ok &= check(f"Model: {key}", os.path.exists(hf_name))
        except Exception as e:
            all_ok &= check(f"Model: {key}", False, f"Check models/ directory: {e}")

    # ── 7. Ollama ──
    print("\n--- Ollama ---")
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=5)
        models_available = [m["name"] for m in r.json().get("models", [])]
        # Check if model name starts with Qwen
        model_found = any("qwen" in m.lower() for m in models_available)
        all_ok &= check(f"Ollama running (Qwen found)", model_found,
                         f"ollama pull {OLLAMA_MODEL}")
    except requests.ConnectionError:
        all_ok &= check("Ollama running", False, "Start Ollama first")

    # ── 8. Data ──
    print("\n--- Data ---")
    human_path = DATA_DIR / "dataset_human.jsonl"
    all_ok &= check(f"Base Human data: {human_path.name}", human_path.exists(),
                     "Run src/preprocess_raw.py first")

    for key, cfg in DATASET_TEMPS.items():
        path = DATA_DIR / cfg["file"]
        exists = path.exists()
        if exists:
            size_mb = path.stat().st_size / 1e6
            check(f"Dataset {key}: {cfg['file']} ({size_mb:.1f} MB)", True)
        else:
             print(f"  [WAIT] Dataset {key}: {cfg['file']} (Missing - will be generated)")

    # ── Summary ──
    print("\n" + "=" * 60)
    if all_ok:
        print("  ENVIRONMENT READY.")
    else:
        print("  ENVIRONMENT NOT READY — fix the issues above.")
    print("=" * 60)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
