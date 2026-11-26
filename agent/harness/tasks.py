"""Persistent task lifecycle, checkpoints and restart recovery.

A run is a durable task record, not just a function call. The record moves
through the states in the architecture document, stores its plan, budget,
context references and last checkpoint, and carries a version used for
optimistic writes. A process that dies leaves a task in a non-terminal state;
``TaskManager.recover`` marks those as interrupted instead of silently
pretending they completed.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from agent.db import open_connection, transaction, utc_now

RECEIVED = "received"
CLASSIFIED = "classified"
PLANNED = "planned"
CONTEXT_BUILDING = "context_building"
READY = "ready"
EXECUTING = "executing"
WAITING = "waiting"
VALIDATING = "validating"
COMPLETED = "completed"
FAILED = "failed"
INTERRUPTED = "interrupted"

ACTIVE = (RECEIVED, CLASSIFIED, PLANNED, CONTEXT_BUILDING, READY, EXECUTING, WAITING, VALIDATING)
TERMINAL = (COMPLETED, FAILED, INTERRUPTED)

_TRANSITIONS: dict[str, set[str]] = {
    RECEIVED: {CLASSIFIED, FAILED, INTERRUPTED},
    CLASSIFIED: {PLANNED, FAILED, INTERRUPTED},
    PLANNED: {CONTEXT_BUILDING, EXECUTING, FAILED, INTERRUPTED},
    CONTEXT_BUILDING: {READY, EXECUTING, FAILED, INTERRUPTED},
    READY: {EXECUTING, FAILED, INTERRUPTED},
    EXECUTING: {VALIDATING, WAITING, FAILED, INTERRUPTED},
    WAITING: {EXECUTING, FAILED, INTERRUPTED},
    VALIDATING: {COMPLETED, EXECUTING, FAILED, INTERRUPTED},
    COMPLETED: set(),
    FAILED: set(),
    INTERRUPTED: set(),
}


@dataclass(frozen=True)
class TaskRecord:
    task_id: str
    goal: str
    status: str
    priority: int
    dependencies: tuple[str, ...]
    plan: tuple[dict, ...]
    context_refs: tuple[str, ...]
    budget: dict
    checkpoint: dict
    result: str
    error: str
    created_at: str
    updated_at: str
    version: int


class TaskManager:
    """SQLite-backed task records with transition validation and checkpoints."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return open_connection(self.db_path)

    def _initialize(self) -> None:
        connection = self._connect()
        try:
            with transaction(connection) as db:
                db.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS tasks (
                        task_id TEXT PRIMARY KEY,
                        goal TEXT NOT NULL,
                        status TEXT NOT NULL,
                        priority INTEGER NOT NULL DEFAULT 0,
                        dependencies TEXT NOT NULL,
                        plan TEXT NOT NULL,
                        context_refs TEXT NOT NULL,
                        budget TEXT NOT NULL,
                        checkpoint TEXT NOT NULL,
                        result TEXT NOT NULL DEFAULT '',
                        error TEXT NOT NULL DEFAULT '',
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        version INTEGER NOT NULL DEFAULT 1
                    );
                    CREATE TABLE IF NOT EXISTS task_events (
                        event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        task_id TEXT NOT NULL,
                        status TEXT NOT NULL,
                        detail TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS tasks_status
                        ON tasks(status, updated_at);
                    """
                )
        finally:
            connection.close()

    def create(
        self,
        goal: str,
        *,
        task_id: str | None = None,
        priority: int = 0,
        dependencies: Sequence[str] = (),
        budget: dict | None = None,
    ) -> TaskRecord:
        goal = goal.strip()
        if not goal:
            raise ValueError("goal must be non-empty")
        task_id = task_id or uuid.uuid4().hex
        now = utc_now()
        connection = self._connect()
        try:
            with transaction(connection) as db:
                db.execute(
                    "INSERT INTO tasks (task_id, goal, status, priority, "
                    "dependencies, plan, context_refs, budget, checkpoint, "
                    "result, error, created_at, updated_at, version) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '', '', ?, ?, 1)",
                    (
                        task_id,
                        goal,
                        RECEIVED,
                        priority,
                        json.dumps(list(dependencies)),
                        "[]",
                        "[]",
                        json.dumps(budget or {}),
                        "{}",
                        now,
                        now,
                    ),
                )
                db.execute(
                    "INSERT INTO task_events (task_id, status, detail, created_at) "
                    "VALUES (?, ?, ?, ?)",
                    (task_id, RECEIVED, "created", now),
                )
        finally:
            connection.close()
        return self.get(task_id)

    def get(self, task_id: str) -> TaskRecord:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            raise KeyError(f"task not found: {task_id}")
        return self._record(row)

    def transition(
        self,
        task_id: str,
        status: str,
        *,
        expected_version: int | None = None,
        plan: Sequence[dict] | None = None,
        checkpoint: dict | None = None,
        context_refs: Sequence[str] | None = None,
        result: str | None = None,
        error: str = "",
        detail: str = "",
    ) -> TaskRecord:
        if status not in _TRANSITIONS:
            raise ValueError(f"unknown task status: {status}")
        current = self.get(task_id)
        if expected_version is not None and expected_version != current.version:
            raise RuntimeError(
                f"task {task_id} changed: expected version "
                f"{expected_version}, found {current.version}"
            )
        allowed = _TRANSITIONS[current.status]
        if status not in allowed and status != current.status:
            raise ValueError(
                f"cannot move task {task_id} from {current.status} to {status}"
            )

        def write(version: int) -> None:
            connection = self._connect()
            try:
                with transaction(connection) as db:
                    changed = db.execute(
                        "UPDATE tasks SET status = ?, plan = COALESCE(?, plan), "
                        "checkpoint = COALESCE(?, checkpoint), "
                        "context_refs = COALESCE(?, context_refs), "
                        "result = COALESCE(?, result), error = ?, updated_at = ?, "
                        "version = ? WHERE task_id = ? AND version = ?",
                        (
                            status,
                            None if plan is None else json.dumps(list(plan), default=str),
                            None if checkpoint is None else json.dumps(checkpoint, default=str),
                            None if context_refs is None else json.dumps(list(context_refs)),
                            result,
                            error,
                            utc_now(),
                            current.version + 1,
                            task_id,
                            current.version,
                        ),
                    ).rowcount
                    if not changed:
                        raise RuntimeError(
                            f"task {task_id} changed while writing {status}"
                        )
                    db.execute(
                        "INSERT INTO task_events (task_id, status, detail, created_at) "
                        "VALUES (?, ?, ?, ?)",
                        (task_id, status, detail or status, utc_now()),
                    )
            finally:
                connection.close()

        write(current.version + 1)
        return self.get(task_id)

    def save_checkpoint(
        self, task_id: str, checkpoint: dict, *, status: str | None = None
    ) -> TaskRecord:
        current = self.get(task_id)
        return self.transition(
            task_id,
            status or current.status,
            checkpoint=checkpoint,
            detail="checkpoint",
        )

    def finish(
        self,
        task_id: str,
        *,
        success: bool,
        result: str,
        error: str = "",
    ) -> TaskRecord:
        return self.transition(
            task_id,
            COMPLETED if success else FAILED,
            result=result,
            error=error,
            detail="finished" if success else "failed",
        )

    def recover(self) -> list[TaskRecord]:
        """Mark tasks left active by a previous process as interrupted."""
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT task_id, status FROM tasks WHERE status IN "
                f"({','.join('?' for _ in ACTIVE)}) ORDER BY updated_at",
                ACTIVE,
            ).fetchall()
        finally:
            connection.close()
        recovered: list[TaskRecord] = []
        for row in rows:
            try:
                recovered.append(
                    self.transition(
                        row["task_id"],
                        INTERRUPTED,
                        error="process restarted before the task finished",
                        detail=f"recovered from {row['status']}",
                    )
                )
            except (ValueError, RuntimeError):
                continue
        return recovered

    def recent(self, limit: int = 20) -> list[TaskRecord]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT * FROM tasks ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        finally:
            connection.close()
        return [self._record(row) for row in rows]

    @staticmethod
    def _record(row: sqlite3.Row) -> TaskRecord:
        return TaskRecord(
            task_id=row["task_id"],
            goal=row["goal"],
            status=row["status"],
            priority=row["priority"],
            dependencies=tuple(json.loads(row["dependencies"])),
            plan=tuple(json.loads(row["plan"])),
            context_refs=tuple(json.loads(row["context_refs"])),
            budget=json.loads(row["budget"]),
            checkpoint=json.loads(row["checkpoint"]),
            result=row["result"],
            error=row["error"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            version=row["version"],
        )

