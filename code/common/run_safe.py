"""
Crash Recovery Layer — atomic state management for all experiments.

Every experiment script uses this module to save progress after each unit of work.
If the machine restarts mid-run, re-running the script resumes from the last checkpoint.

Pattern:
    state = SafeState("experiment_name")
    state.load()
    for item in items:
        if item.id in state.completed:
            continue
        ... do work ...
        state.mark_completed(item.id)
        state.save()
"""
import json, os, time, sys, traceback
from pathlib import Path
from typing import Optional

from config import STATE_DIR, LOGS_DIR


class SafeState:
    """Atomic state checkpoint for crash recovery."""

    def __init__(self, name: str):
        self.name = name
        self.path = STATE_DIR / f"{name}_progress.json"
        self.completed: list = []
        self.current: Optional[str] = None
        self.metadata: dict = {}
        self._start_time: float = 0.0

    def load(self):
        if self.path.exists():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.completed = data.get("completed", [])
            self.current = data.get("current")
            self.metadata = data.get("metadata", {})
            print(f"  [state] Loaded {self.name}: {len(self.completed)} units done, current={self.current}")
        else:
            print(f"  [state] Fresh start: {self.name}")
    def clear(self):
        """Reset the state and delete the checkpoint file."""
        self.completed = []
        self.current = None
        self.metadata = {}
        if self.path.exists():
            self.path.unlink()
        print(f"  [state] Cleared {self.name}")


    def mark_completed(self, item_id: str):
        if item_id not in self.completed:
            self.completed.append(item_id)

    def save(self):
        data = {
            "completed": self.completed,
            "current": self.current,
            "metadata": self.metadata,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        # Atomic write: .tmp → rename
        tmp = self.path.with_suffix(f".tmp.{os.getpid()}")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        
        # Retry loop for Windows file locking issues (WinError 5)
        for attempt in range(10):
            try:
                tmp.replace(self.path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.5)

    def is_done(self, item_id: str) -> bool:
        return item_id in self.completed


class ExperimentResult:
    """Holds results for one experiment run, append-only."""

    def __init__(self, csv_path: Path):
        self.csv_path = csv_path
        self.rows = []
        self._header_written = False

    def append(self, **kwargs):
        row = {k: v for k, v in kwargs.items()}
        self.rows.append(row)

    def save(self):
        import pandas as pd
        df = pd.DataFrame(self.rows)
        if not df.empty:
            df.to_csv(self.csv_path, index=False, encoding="utf-8-sig")
            print(f"  [results] Saved {len(df)} rows to {self.csv_path}")


def log_experiment(name: str, status: str, message: str = ""):
    """Append a timestamped log entry."""
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOGS_DIR / f"{name}.log"
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    entry = f"[{timestamp}] {status.upper()}: {message}\n"
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(entry)


def atomic_run(func, name: str, *args, **kwargs):
    """Wrapper: run a function with crash-safe logging."""
    log_experiment(name, "started", f"pid={os.getpid()}")
    try:
        result = func(*args, **kwargs)
        log_experiment(name, "completed", "success")
        return result
    except Exception as e:
        tb = traceback.format_exc()
        log_experiment(name, "crashed", f"{e}\n{tb[-2000:]}")
        print(f"\n[CRASH] {name}: {e}")
        print(f"[RECOVERY] Fix the error and re-run. Progress is saved.\n")
        raise
