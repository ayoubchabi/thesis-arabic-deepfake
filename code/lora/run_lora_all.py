"""
Orchestrator: Run all 12 LoRA experiments sequentially with crash recovery.

Experiments:
  3 temps × 2 ranks × 2 variants (standard LoRA, SMART LoRA) = 12 total

Usage:
    python run_lora_all.py
"""
import sys, os, subprocess, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_safe import log_experiment

EXPERIMENTS = [
    {
        "name": "standard_loara_low",
        "cmd": [sys.executable, "experiment_lora.py", "--model", "arabert", "--temps", "low"],
        "desc": "Standard LoRA: low temp (r=8, r=16)",
    },
    {
        "name": "standard_loara_medium",
        "cmd": [sys.executable, "experiment_lora.py", "--model", "arabert", "--temps", "medium"],
        "desc": "Standard LoRA: medium temp (r=8, r=16)",
    },
    {
        "name": "standard_loara_high",
        "cmd": [sys.executable, "experiment_lora.py", "--model", "arabert", "--temps", "high"],
        "desc": "Standard LoRA: high temp (r=8, r=16)",
    },
    {
        "name": "smart_lora_low",
        "cmd": [sys.executable, "experiment_lora_smart.py", "--model", "arabert", "--temps", "low"],
        "desc": "SMART LoRA: low temp (r=8, r=16)",
    },
    {
        "name": "smart_lora_medium",
        "cmd": [sys.executable, "experiment_lora_smart.py", "--model", "arabert", "--temps", "medium"],
        "desc": "SMART LoRA: medium temp (r=8, r=16)",
    },
    {
        "name": "smart_lora_high",
        "cmd": [sys.executable, "experiment_lora_smart.py", "--model", "arabert", "--temps", "high"],
        "desc": "SMART LoRA: high temp (r=8, r=16)",
    },
]


def main():
    print("=" * 70)
    print("  Running all 12 LoRA experiments (standard + SMART)")
    print("  Device: GPU if available, else CPU")
    print("  Crash recovery: re-run to skip completed experiments")
    print("=" * 70)

    for exp in EXPERIMENTS:
        print(f"\n{'#'*70}")
        print(f"  [{exp['name']}] {exp['desc']}")
        print(f"{'#'*70}")

        start = time.time()
        result = subprocess.run(exp["cmd"], capture_output=False)
        elapsed = time.time() - start

        if result.returncode == 0:
            log_experiment("run_lora_all", "completed", f"{exp['name']} in {elapsed/60:.1f}min")
            print(f"\n  [DONE] {exp['name']} — {elapsed/60:.1f} minutes")
        else:
            log_experiment("run_lora_all", "crashed", f"{exp['name']} after {elapsed/60:.1f}min")
            print(f"\n  [CRASH] {exp['name']} — see log for details")
            print(f"  Fix the error and re-run. Already-completed experiments will be skipped.")
            return

    print(f"\n{'='*70}")
    print(f"  All 12 LoRA experiments completed successfully!")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
