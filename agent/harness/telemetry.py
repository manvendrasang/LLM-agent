"""Run telemetry: context, model, tool and validation measurements.

Nothing here decides how a task is executed. It records what happened so a
prompt or retrieval change can be compared against a baseline instead of being
judged by one impressive demo. Records live in the harness SQLite file.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from agent.db import open_connection, transaction, utc_now


class Metrics:
    """Mutable counters for one run; cheap to emit into events."""

    def __init__(self) -> None:
        self.values: dict[str, float] = {}

    def add(self, name: str, value: float = 1.0) -> None:
        self.values[name] = self.values.get(name, 0.0) + value

    def set(self, name: str, value: float) -> None:
        self.values[name] = value

    @contextmanager
    def timer(self, name: str) -> Iterator[None]:
        started = time.perf_counter()
        try:
            yield
        finally:
            self.add(f"{name}_ms", (time.perf_counter() - started) * 1000.0)

    def as_dict(self) -> dict[str, float]:
        return {key: round(value, 3) for key, value in sorted(self.values.items())}


class MetricsStore:
    """Persist one metric blob per run, alongside the memory database."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return open_connection(self.db_path)

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            with transaction(connection) as db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS run_metrics ("
                    "run_id TEXT PRIMARY KEY, metrics TEXT NOT NULL, "
                    "created_at TEXT NOT NULL)"
                )
        finally:
            connection.close()

    def save(self, run_id: str, metrics: dict) -> None:
        connection = self._connect()
        try:
            with transaction(connection) as db:
                db.execute(
                    "INSERT OR REPLACE INTO run_metrics (run_id, metrics, created_at) "
                    "VALUES (?, ?, ?)",
                    (run_id, json.dumps(metrics, sort_keys=True), utc_now()),
                )
        finally:
            connection.close()

    def get(self, run_id: str) -> dict | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT metrics FROM run_metrics WHERE run_id = ?", (run_id,)
            ).fetchone()
        finally:
            connection.close()
        return json.loads(row["metrics"]) if row else None
