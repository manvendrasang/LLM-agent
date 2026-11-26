"""Four memory layers over one SQLite file.

- working: this run's step state, so an interrupted harness can resume;
- episodic: one row per finished task, with its plan, outcome and success;
- semantic: statements learned about the project or the user's domain;
- procedural: workflows that worked, with success/failure counts.

Retrieval is BM25-ish term overlap rather than embeddings: the project is
stdlib-only, and on a few hundred short memories a keyword score is honest and
fast. Every layer is inspectable with plain SQL.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from agent.db import open_connection, transaction, utc_now
from agent.harness.context import ContextItem

_WORD = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    """a an and are as at be been but by can could do does for from had has
    have how i if in into is it its may me more most my no not of on or our
    should so than that the their them then there these they this those to
    was we were what when where which who why will with would you your""".split()
)


def terms(text: str) -> list[str]:
    return [
        word for word in _WORD.findall(text.lower()) if word not in _STOP and len(word) > 2
    ]


def _overlap(query: Sequence[str], text: str) -> float:
    wanted = set(query)
    if not wanted:
        return 0.0
    return len(wanted & set(terms(text))) / len(wanted)


@dataclass(frozen=True)
class Episode:
    episode_id: str
    goal: str
    intent: str
    outcome: str
    success: bool
    created_at: str


@dataclass(frozen=True)
class Fact:
    fact_id: int
    subject: str
    statement: str
    source: str
    confidence: float


@dataclass(frozen=True)
class Procedure:
    procedure_id: int
    name: str
    intent: str
    steps: tuple[str, ...]
    successes: int
    failures: int


class MemoryStore:
    """SQL access to all four layers; safe to open from a CLI and the UI."""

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
                    CREATE TABLE IF NOT EXISTS episodes (
                        episode_id TEXT PRIMARY KEY,
                        goal TEXT NOT NULL,
                        intent TEXT NOT NULL,
                        plan TEXT NOT NULL,
                        outcome TEXT NOT NULL,
                        success INTEGER NOT NULL,
                        tokens INTEGER NOT NULL DEFAULT 0,
                        duration_ms REAL NOT NULL DEFAULT 0,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS facts (
                        fact_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        subject TEXT NOT NULL,
                        statement TEXT NOT NULL,
                        source TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        created_at TEXT NOT NULL,
                        UNIQUE(subject, statement)
                    );
                    CREATE TABLE IF NOT EXISTS procedures (
                        procedure_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        name TEXT NOT NULL UNIQUE,
                        intent TEXT NOT NULL,
                        steps TEXT NOT NULL,
                        successes INTEGER NOT NULL DEFAULT 0,
                        failures INTEGER NOT NULL DEFAULT 0,
                        updated_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS evaluations (
                        episode_id TEXT PRIMARY KEY REFERENCES episodes(episode_id),
                        task_completed INTEGER NOT NULL,
                        plan_followed INTEGER NOT NULL,
                        tool_calls_successful INTEGER NOT NULL,
                        tests_passed INTEGER,
                        factual_accuracy REAL,
                        citations_verified INTEGER,
                        errors TEXT NOT NULL,
                        opportunities TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS working (
                        run_id TEXT NOT NULL,
                        step_index INTEGER NOT NULL,
                        state TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        PRIMARY KEY (run_id, step_index)
                    );
                    CREATE TABLE IF NOT EXISTS memory_versions (
                        version_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        fact_id INTEGER NOT NULL,
                        statement TEXT NOT NULL,
                        source TEXT NOT NULL,
                        confidence REAL NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    CREATE INDEX IF NOT EXISTS memory_versions_fact
                        ON memory_versions(fact_id, version_id);
                    """
                )
        finally:
            connection.close()

    # -- episodic ------------------------------------------------------

    def record_episode(
        self,
        episode_id: str,
        *,
        goal: str,
        intent: str,
        plan: Sequence[dict],
        outcome: str,
        success: bool,
        tokens: int = 0,
        duration_ms: float = 0.0,
    ) -> Episode:
        created = utc_now()
        connection = self._connect()
        try:
            with transaction(connection) as db:
                db.execute(
                    "INSERT OR REPLACE INTO episodes (episode_id, goal, intent, "
                    "plan, outcome, success, tokens, duration_ms, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        episode_id,
                        goal,
                        intent,
                        json.dumps(list(plan), ensure_ascii=False),
                        outcome,
                        int(success),
                        tokens,
                        duration_ms,
                        created,
                    ),
                )
        finally:
            connection.close()
        return Episode(episode_id, goal, intent, outcome, success, created)

    def recent_episodes(self, limit: int = 10) -> list[Episode]:
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT episode_id, goal, intent, outcome, success, created_at "
                "FROM episodes ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        finally:
            connection.close()
        return [
            Episode(
                row["episode_id"],
                row["goal"],
                row["intent"],
                row["outcome"],
                bool(row["success"]),
                row["created_at"],
            )
            for row in rows
        ]

    def search_episodes(self, query: str, limit: int = 3) -> list[Episode]:
        wanted = terms(query)
        if not wanted:
            return []
        scored = []
        for episode in self.recent_episodes(limit=200):
            score = _overlap(
                wanted, f"{episode.goal} {episode.outcome} {episode.intent}"
            )
            if score >= 0.25:
                scored.append((score, episode))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [episode for _, episode in scored[:limit]]

    def recall(self, query: str, limit: int = 3) -> str:
        """A compact prompt block from the three long-term layers."""
        facts = self.search_facts(query, limit=limit)
        procedures = self.suggest_procedure(query, limit=2)
        episodes = self.search_episodes(query, limit=limit)
        parts: list[str] = []
        if episodes:
            parts.append("Previous related tasks:")
            for episode in episodes:
                outcome = episode.outcome.strip().replace("\n", " ")
                parts.append(
                    f"- [{ 'ok' if episode.success else 'failed' }] "
                    f"{episode.goal}: {outcome[:180]}"
                )
        if facts:
            parts.append("Known facts:")
            parts.extend(f"- {fact.statement} ({fact.source})" for fact in facts)
        if procedures:
            parts.append("Workflows that worked before:")
            for procedure in procedures:
                parts.append(
                    f"- {procedure.name}: {'; '.join(procedure.steps[:6])}"
                )
        return "\n".join(parts)

    # -- semantic ------------------------------------------------------

    def remember(
        self,
        subject: str,
        statement: str,
        *,
        source: str = "harness",
        confidence: float = 0.6,
    ) -> Fact:
        if not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        subject = subject.strip()
        statement = statement.strip()
        if not subject or not statement:
            raise ValueError("subject and statement must be non-empty")
        connection = self._connect()
        try:
            with transaction(connection) as db:
                db.execute(
                    "INSERT INTO facts (subject, statement, source, confidence, "
                    "created_at) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(subject, statement) DO UPDATE SET "
                    "confidence = MAX(confidence, excluded.confidence)",
                    (subject, statement, source, confidence, utc_now()),
                )
                row = db.execute(
                    "SELECT fact_id, subject, statement, source, confidence "
                    "FROM facts WHERE subject = ? AND statement = ?",
                    (subject, statement),
                ).fetchone()
                db.execute(
                    "INSERT INTO memory_versions (fact_id, statement, source, "
                    "confidence, created_at) VALUES (?, ?, ?, ?, ?)",
                    (row["fact_id"], statement, source, confidence, utc_now()),
                )
        finally:
            connection.close()
        return Fact(
            row["fact_id"],
            row["subject"],
            row["statement"],
            row["source"],
            row["confidence"],
        )

    def provenance(self, fact_id: int) -> list[dict]:
        """Every accepted version of a fact, oldest first."""
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT statement, source, confidence, created_at "
                "FROM memory_versions WHERE fact_id = ? ORDER BY version_id",
                (fact_id,),
            ).fetchall()
        finally:
            connection.close()
        return [dict(row) for row in rows]

    def recall_items(self, query: str, limit: int = 3) -> list[ContextItem]:
        """Long-term memories as ranked context items with references."""
        items: list[ContextItem] = []
        for fact in self.search_facts(query, limit=limit):
            score = _overlap(terms(query), f"{fact.subject} {fact.statement}")
            items.append(
                ContextItem(
                    "memory",
                    fact.statement,
                    score=score,
                    reference=f"fact:{fact.fact_id} ({fact.source})",
                    authority=0.55 + 0.35 * fact.confidence,
                )
            )
        for episode in self.search_episodes(query, limit=limit):
            score = _overlap(terms(query), f"{episode.goal} {episode.outcome}")
            items.append(
                ContextItem(
                    "memory",
                    f"{episode.goal}: {episode.outcome[:240]}",
                    score=score,
                    reference=f"episode:{episode.episode_id}",
                    authority=0.7 if episode.success else 0.35,
                )
            )
        for procedure in self.suggest_procedure(query, limit=2):
            score = _overlap(terms(query), f"{procedure.name} {' '.join(procedure.steps)}")
            items.append(
                ContextItem(
                    "memory",
                    f"{procedure.name}: {'; '.join(procedure.steps[:8])}",
                    score=score,
                    reference=f"procedure:{procedure.procedure_id}",
                    authority=0.6,
                )
            )
        return items

    def search_facts(self, query: str, limit: int = 3) -> list[Fact]:
        wanted = terms(query)
        if not wanted:
            return []
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT fact_id, subject, statement, source, confidence "
                "FROM facts ORDER BY confidence DESC, fact_id DESC"
            ).fetchall()
        finally:
            connection.close()
        scored = []
        for row in rows:
            score = _overlap(wanted, f"{row['subject']} {row['statement']}")
            if score >= 0.25:
                scored.append((score, row))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            Fact(
                row["fact_id"],
                row["subject"],
                row["statement"],
                row["source"],
                row["confidence"],
            )
            for _, row in scored[:limit]
        ]

    # -- procedural ----------------------------------------------------

    def learn_procedure(
        self, name: str, intent: str, steps: Sequence[str]
    ) -> Procedure:
        name = name.strip()
        steps = tuple(step.strip() for step in steps if step.strip())
        if not name or not steps:
            raise ValueError("a procedure needs a name and steps")
        connection = self._connect()
        try:
            with transaction(connection) as db:
                db.execute(
                    "INSERT INTO procedures (name, intent, steps, successes, "
                    "failures, updated_at) VALUES (?, ?, ?, 0, 0, ?) "
                    "ON CONFLICT(name) DO UPDATE SET steps = excluded.steps, "
                    "intent = excluded.intent, updated_at = excluded.updated_at",
                    (name, intent, json.dumps(list(steps)), utc_now()),
                )
                row = db.execute(
                    "SELECT procedure_id, name, intent, steps, successes, "
                    "failures FROM procedures WHERE name = ?",
                    (name,),
                ).fetchone()
        finally:
            connection.close()
        return self._procedure(row)

    def note_procedure(self, name: str, *, success: bool) -> None:
        column = "successes" if success else "failures"
        connection = self._connect()
        try:
            with transaction(connection) as db:
                db.execute(
                    f"UPDATE procedures SET {column} = {column} + 1, "
                    "updated_at = ? WHERE name = ?",
                    (utc_now(), name),
                )
        finally:
            connection.close()

    def suggest_procedure(self, query: str, limit: int = 2) -> list[Procedure]:
        wanted = terms(query)
        connection = self._connect()
        try:
            rows = connection.execute(
                "SELECT procedure_id, name, intent, steps, successes, failures "
                "FROM procedures ORDER BY successes - failures DESC, procedure_id DESC"
            ).fetchall()
        finally:
            connection.close()
        scored = []
        for row in rows:
            procedure = self._procedure(row)
            text = f"{procedure.name} {procedure.intent} {' '.join(procedure.steps)}"
            score = _overlap(wanted, text)
            if score >= 0.3 and procedure.successes:
                scored.append((score, procedure))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [procedure for _, procedure in scored[:limit]]

    @staticmethod
    def _procedure(row: sqlite3.Row) -> Procedure:
        return Procedure(
            row["procedure_id"],
            row["name"],
            row["intent"],
            tuple(json.loads(row["steps"])),
            row["successes"],
            row["failures"],
        )

    # -- working -------------------------------------------------------

    def save_working(self, run_id: str, step_index: int, state: dict) -> None:
        connection = self._connect()
        try:
            with transaction(connection) as db:
                db.execute(
                    "INSERT OR REPLACE INTO working (run_id, step_index, state, "
                    "updated_at) VALUES (?, ?, ?, ?)",
                    (run_id, step_index, json.dumps(state, default=str), utc_now()),
                )
        finally:
            connection.close()

    def load_working(self, run_id: str) -> dict | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT state FROM working WHERE run_id = ? "
                "ORDER BY step_index DESC LIMIT 1",
                (run_id,),
            ).fetchone()
        finally:
            connection.close()
        return json.loads(row["state"]) if row else None

    def clear_working(self, run_id: str) -> None:
        connection = self._connect()
        try:
            with transaction(connection) as db:
                db.execute("DELETE FROM working WHERE run_id = ?", (run_id,))
        finally:
            connection.close()

    # -- evaluations ---------------------------------------------------

    def record_evaluation(self, episode_id: str, evaluation: dict) -> None:
        connection = self._connect()
        try:
            with transaction(connection) as db:
                db.execute(
                    "INSERT OR REPLACE INTO evaluations (episode_id, "
                    "task_completed, plan_followed, tool_calls_successful, "
                    "tests_passed, factual_accuracy, citations_verified, "
                    "errors, opportunities, created_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        episode_id,
                        int(bool(evaluation["task_completed"])),
                        int(bool(evaluation["plan_followed"])),
                        int(bool(evaluation["tool_calls_successful"])),
                        None
                        if evaluation.get("tests_passed") is None
                        else int(bool(evaluation["tests_passed"])),
                        evaluation.get("factual_accuracy"),
                        None
                        if evaluation.get("citations_verified") is None
                        else int(bool(evaluation["citations_verified"])),
                        json.dumps(evaluation.get("errors", [])),
                        json.dumps(evaluation.get("improvement_opportunities", [])),
                        utc_now(),
                    ),
                )
        finally:
            connection.close()

    def evaluation(self, episode_id: str) -> dict | None:
        connection = self._connect()
        try:
            row = connection.execute(
                "SELECT * FROM evaluations WHERE episode_id = ?", (episode_id,)
            ).fetchone()
        finally:
            connection.close()
        if row is None:
            return None
        return {
            "task_completed": bool(row["task_completed"]),
            "plan_followed": bool(row["plan_followed"]),
            "tool_calls_successful": bool(row["tool_calls_successful"]),
            "tests_passed": None
            if row["tests_passed"] is None
            else bool(row["tests_passed"]),
            "factual_accuracy": row["factual_accuracy"],
            "citations_verified": None
            if row["citations_verified"] is None
            else bool(row["citations_verified"]),
            "errors": json.loads(row["errors"]),
            "improvement_opportunities": json.loads(row["opportunities"]),
        }
