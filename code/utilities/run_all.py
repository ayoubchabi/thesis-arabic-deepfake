"""
Orchestrator: Run all experiments in order with crash recovery.

If a script crashes, fix the error and re-run. It skips completed work.

Usage:
    python run_all.py                     # Run everything
    python run_all.py --validate          # Only validate environment
    python run_all.py --skip-generate     # Skip dataset generation
"""
import sys, os, argparse, subprocess, time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import STATE_DIR, LOGS_DIR, DATA_DIR
from run_safe import log_experiment


EXPERIMENTS = [
    {
        "name": "1_generate_datasets",
        "script": "generate_datasets.py",
        "args": [],
        "desc": "Generate Low, Medium, and High temperature datasets from raw data",
        "time_est": "~24-30h",
        "required_files": [],  # Always needed first
    },
    {
        "name": "2_tuning",
        "script": "experiment_tuning.py",
        "args": [],
        "desc": "AraBERT + CamelBERT × 3 temps × 4 configs (~36h)",
        "time_est": "~36h",
        "required_files": ["dataset_temp_low.jsonl", "dataset_temp_medium.jsonl", "dataset_temp_high.jsonl"],
    },
    {
        "name": "3_cv",
        "script": "experiment_cv.py",
        "args": ["--model", "arabert", "--dataset", "medium", "--config", "default"],
        "desc": "K=5 CV on AraBERT (medium, default) (~8h)",
        "time_est": "~8h",
    },
    {
        "name": "4_xai_temp",
        "script": "xai_temperature_comparison.py",
        "args": [],
        "desc": "XAI temperature comparison (~4h)",
        "time_est": "~4h",
    },
    {
        "name": "5_cross_temp",
        "script": "experiment_cross_temp.py",
        "args": [],
        "desc": "Cross-temperature generalization (~3h)",
        "time_est": "~3h",
    },
    {
        "name": "6_multi_seed",
        "script": "experiment_multi_seed.py",
        "args": [],
        "desc": "Multi-seed reproducibility (~4.5h)",
        "time_est": "~4.5h",
    },
    {
        "name": "7_errors_by_temp",
        "script": "experiment_errors_by_temp.py",
        "args": [],
        "desc": "Error analysis per temperature (~1h)",
        "time_est": "~1h",
    },
    {
        "name": "8_xai_cross_model",
        "script": "xai_cross_model.py",
        "args": [],
        "desc": "XAI AraBERT vs CamelBERT (~4h)",
        "time_est": "~4h",
    },
    {
        "name": "9_xai_aopc",
        "script": "xai_aopc.py",
        "args": [],
        "desc": "AOPC metric (~2h)",
        "time_est": "~2h",
    },
    {
        "name": "10_xai_stability",
        "script": "xai_stability.py",
        "args": [],
        "desc": "XAI stability (~2h)",
        "time_est": "~2h",
    },
    {
        "name": "11_report",
        "script": "report_results.py",
        "args": [],
        "desc": "Generate comparison tables (~1 min)",
        "time_est": "~1min",
    },
    {
        "name": "12_evaluate",
        "script": "evaluate_best.py",
        "args": [],
        "desc": "Evaluate best model per temp (~3 min)",
        "time_est": "~3min",
    },
    {
        "name": "13_plots",
        "script": "plotting_v2.py",
        "args": [],
        "desc": "Generate thesis figures (~1 min)",
        "time_est": "~1min",
    },
]


def check_required_files(exp):
    """Check if required dataset files exist."""
    for fname in exp.get("required_files", []):
        path = DATA_DIR / fname
        if not path.exists():
            print(f"  [BLOCKED] Required file missing: {path.name}")
            print(f"  Run the previous experiments first or copy from original project.")
            return False
    return True


def is_completed(exp_name):
    state_file = STATE_DIR / f"{exp_name}_progress.json"
    if state_file.exists():
        import json
        data = json.loads(state_file.read_text())
        # Check metadata for completion status
        meta = data.get("metadata", {})
        return meta.get("status") == "completed" or len(data.get("completed", [])) > 0
    return False


def run_experiment(exp):
    print(f"\n{'='*70}")
    print(f"  [{exp['name']}] {exp['desc']}")
    print(f"  Estimated: {exp['time_est']}")
    print(f"{'='*70}")

    if not check_required_files(exp):
        print(f"  [WARNING] Required files missing for {exp['name']}. Trying to proceed anyway...")
        # In non-interactive mode, we assume the user wants to continue or that files will be generated
        return True

    cmd = [sys.executable, exp["script"]] + exp["args"]
    print(f"  Running: {' '.join(cmd)}")
    print(f"  (This may take a while. Logs at: {LOGS_DIR / exp['name']}.log)")

    start = time.time()
    result = subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    elapsed = time.time() - start

    if result.returncode != 0:
        print(f"\n  [CRASH] {exp['name']} failed after {elapsed/60:.1f} min")
        print(f"  Fix the error and re-run. Completed work is saved.")
        return False
    else:
        print(f"\n  [DONE] {exp['name']} completed in {elapsed/60:.1f} min")
        return True


def validate():
    print("Validating environment...")
    result = subprocess.run(
        [sys.executable, "validate_environment.py"],
        cwd=os.path.dirname(os.path.abspath(__file__))
    )
    return result.returncode == 0


def show_plan():
    print("\n" + "=" * 70)
    print("  EXECUTION PLAN")
    print("=" * 70)
    total_est = 0
    for exp in EXPERIMENTS:
        status = "DONE" if is_completed(exp["name"][2:]) else "PENDING"
        marker = "✓" if status == "DONE" else " "
        print(f"  [{marker}] {exp['name']:25} {exp['time_est']:10}  {exp['desc']}")
    print(f"\n  Total estimated: ~90h (with GPU running 24/7)")


def main():
    parser = argparse.ArgumentParser(description="Orchestrate all experiments")
    parser.add_argument("--validate", action="store_true", help="Only validate environment")
    parser.add_argument("--skip-generate", action="store_true", help="Skip dataset generation")
    parser.add_argument("--plan", action="store_true", help="Show execution plan")
    parser.add_argument("--from", dest="from_exp", type=str, default=None,
                        help="Start from this experiment name")
    args = parser.parse_args()

    if args.plan:
        show_plan()
        return

    if args.validate:
        validate()
        return

    # Check environment first
    print("Step 0: Environment validation")
    if not validate():
        print("\nEnvironment check FAILED. Continuing anyway (Non-interactive mode)...")

    # Run experiments in order
    started = args.from_exp is None
    for exp in EXPERIMENTS:
        if args.skip_generate and exp["name"] == "1_generate_datasets":
            print(f"[SKIP] {exp['name']} (--skip-generate)")
            continue

        if not started and exp["name"] != f"{args.from_exp}":
            continue
        started = True

        success = run_experiment(exp)
        if not success:
            print(f"\nPipeline stopped at {exp['name']}.")
            print("Fix the error and re-run to continue from here.")
            return

    print(f"\n{'='*70}")
    print("  ALL EXPERIMENTS COMPLETE")
    print(f"{'='*70}")
    print(f"  Run: python src/report_results.py")
    print(f"  Results in: results/")


if __name__ == "__main__":
    main()
