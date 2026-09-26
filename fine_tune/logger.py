"""Lightweight local logger that replaces WandB.

Writes:
  - metrics.csv   : one row per logged step (easy to plot / grep)
  - metrics.jsonl : same data as JSON lines
  - run_meta.json : run configuration + final summary (written at start and end)
"""
from __future__ import annotations

import csv
import json
import os
import time
from typing import Dict, Optional


class LocalLogger:
    def __init__(self, output_dir: str, run_meta: Optional[Dict] = None):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.csv_path = os.path.join(output_dir, "metrics.csv")
        self.jsonl_path = os.path.join(output_dir, "metrics.jsonl")
        self.meta_path = os.path.join(output_dir, "run_meta.json")
        self._csv_header_written = os.path.exists(self.csv_path)
        self._start = time.time()
        self.meta = dict(run_meta or {})
        self.meta["status"] = "running"
        self.meta["start_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self._flush_meta()

    def log(self, row: Dict) -> None:
        row = dict(row)
        row.setdefault("wall_time_s", round(time.time() - self._start, 2))
        with open(self.jsonl_path, "a") as f:
            f.write(json.dumps(row) + "\n")
        write_header = not self._csv_header_written
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
                self._csv_header_written = True
            writer.writerow(row)

    def finish(self, summary: Optional[Dict] = None, status: str = "completed") -> None:
        self.meta["status"] = status
        self.meta["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        self.meta["duration_s"] = round(time.time() - self._start, 2)
        if summary:
            self.meta["summary"] = summary
        self._flush_meta()

    def update_meta(self, values: Dict) -> None:
        self.meta.update(values)
        self._flush_meta()

    def _flush_meta(self) -> None:
        with open(self.meta_path, "w") as f:
            json.dump(self.meta, f, indent=2)
