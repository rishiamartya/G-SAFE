"""Persistent terminal and machine-readable progress for processing steps."""
import json
import sys
from datetime import datetime
from pathlib import Path
from time import monotonic
from zoneinfo import ZoneInfo

from tqdm import tqdm


class _LoggedStream:
    def __init__(self, terminal, log):
        self.terminal = terminal
        self.log = log

    def write(self, value):
        self.terminal.write(value)
        self.terminal.flush()
        self.log.write(value)
        self.log.flush()
        return len(value)

    def flush(self):
        self.terminal.flush()
        self.log.flush()


class ProcessingProgress:
    def __init__(self, directory: Path, step: str, task: str, total: int | None, status_file: str = "progress.json"):
        self.directory = directory
        self.step = step
        self.task_name = task
        self.total = total
        self.status_file = status_file
        self.zone = ZoneInfo("Asia/Kolkata")
        self.counts = {"successful_records": 0, "failed_records": 0, "cached_records": 0}
        self.current = None
        self.year = None
        self.retries = 0
        self.latest_error = None

    def __enter__(self):
        self.started = datetime.now(self.zone)
        self.timer = monotonic()
        self.status = "running"
        log_directory = self.directory / "logs"
        log_directory.mkdir(parents=True, exist_ok=True)
        suffix = self.started.strftime("%Y%m%dT%H%M%S%f%z")
        self.log_path = log_directory / f"{self.step}_{suffix}.log"
        self.log = self.log_path.open("a")
        self.original_stdout = sys.stdout
        sys.stdout = _LoggedStream(self.original_stdout, self.log)
        self.bar = tqdm(total=self.total, desc=f"STEP {self.step} | {self.task_name}", unit="record")
        print(f"[LOG] {self.log_path}")
        self._save()
        return self

    def _save(self):
        elapsed = monotonic() - self.timer
        completed = sum(self.counts.values())
        remaining = max(self.total - completed, 0) if self.total is not None else None
        data = {
            "step": self.step.split("_", 1)[0],
            "substep": self.step,
            "task": self.task_name,
            "status": self.status,
            "start_time": self.started.isoformat(),
            "last_updated": datetime.now(self.zone).isoformat(),
            "completed_records": completed,
            "total_records": self.total,
            "remaining_records": remaining,
            "completion_pct": 100 * completed / self.total if self.total else None,
            "elapsed_seconds": elapsed,
            "estimated_remaining_seconds": elapsed * remaining / completed if completed and remaining is not None else None,
            "records_per_second": completed / elapsed if elapsed else None,
            **self.counts,
            "current_year": self.year,
            "current_dataset_or_acquisition": self.current,
            "retry_count": self.retries,
            "latest_error": self.latest_error,
            "log": str(self.log_path.relative_to(self.directory)),
        }
        path = self.directory / self.status_file
        temporary = path.with_suffix(f".{self.started.timestamp()}.tmp")
        temporary.write_text(json.dumps(data, indent=2) + "\n")
        temporary.replace(path)
        self.bar.set_postfix(
            year=self.year, remaining=remaining, success=self.counts["successful_records"],
            failed=self.counts["failed_records"], cached=self.counts["cached_records"], retry=self.retries,
            refresh=False,
        )

    def task(self, name, current=None, year=None):
        self.task_name = name
        self.current = current
        self.year = year
        self._save()

    def record(self, outcome, error=None):
        self.counts[f"{outcome}_records"] += 1
        if error:
            self.latest_error = str(error)
        self._save()
        self.bar.update(1)

    def retry(self, error):
        self.retries += 1
        self.latest_error = str(error)
        self._save()

    def __exit__(self, exc_type, error, traceback):
        if error:
            self.status = "failed"
            self.latest_error = str(error)
            print(f"[FAILED] STEP {self.step} | {error}")
        else:
            self.status = "complete"
        try:
            self._save()
        finally:
            self.bar.close()
            sys.stdout = self.original_stdout
            self.log.close()
        return False
