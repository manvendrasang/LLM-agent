"""Inspect, export, back up and prune the SQLite files.

Sessions, tasks and eval runs are the only durable state the project has, and
until now there was no way to see what a file holds, copy it somewhere safe, or
delete a year of chat turns without ``rm``. Every command takes ``--db`` and
works on a plain file, so it also covers a database copied from another machine.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

from agent.migrations import schema_version


def _open_readonly(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise ValueError(f"database not found: {path}")
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def _tables(connection: sqlite3.Connection) -> list[str]:
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    return [row["name"] for row in rows]


def status(path: Path) -> dict:
    connection = _open_readonly(path)
    try:
        tables = {
            name: connection.execute(f'SELECT count(*) FROM "{name}"').fetchone()[0]
            for name in _tables(connection)
        }
        version = schema_version(connection)
    finally:
        connection.close()
    return {
        "db": str(path),
        "bytes": path.stat().st_size,
        "schema_version": version,
        "tables": tables,
    }


def export(path: Path, out: Path) -> int:
    """Write every row of every table as one JSON object per line."""
    connection = _open_readonly(path)
    written = 0
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with out.open("w", encoding="utf-8") as handle:
            for table in _tables(connection):
                for row in connection.execute(f'SELECT * FROM "{table}"'):
                    handle.write(
                        json.dumps(
                            {"table": table, "row": dict(row)},
                            ensure_ascii=False,
                            default=str,
                        )
                        + "\n"
                    )
                    written += 1
    finally:
        connection.close()
    return written


def backup(path: Path, out: Path) -> None:
    """A consistent copy via SQLite's own backup API, safe while in use."""
    if not path.is_file():
        raise ValueError(f"database not found: {path}")
    out.parent.mkdir(parents=True, exist_ok=True)
    source = sqlite3.connect(path, timeout=10.0)
    try:
        target = sqlite3.connect(out)
        try:
            source.backup(target)
        finally:
            target.close()
    finally:
        source.close()


def _cutoff(days: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()


def prune(path: Path, *, days: int, dry_run: bool = False) -> dict[str, int]:
    """Delete finished tasks and messages older than ``days``.

    Only terminal tasks are removed: a ``queued`` or ``running`` row is a task
    someone may still resume.
    """
    if days < 0:
        raise ValueError("days must not be negative")
    connection = sqlite3.connect(path, timeout=10.0)
    removed: dict[str, int] = {}
    try:
        cutoff = _cutoff(days)
        task_where = (
            "updated_at < ? AND status IN ('completed', 'failed')"
        )
        specs = {
            "tasks": (
                f"SELECT count(*) FROM tasks WHERE {task_where}",
                f"DELETE FROM tasks WHERE {task_where}",
            ),
            "messages": (
                "SELECT count(*) FROM messages WHERE created_at < ?",
                "DELETE FROM messages WHERE created_at < ?",
            ),
        }
        for table, (count_sql, delete_sql) in specs.items():
            exists = connection.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                (table,),
            ).fetchone()
            if exists is None:
                continue
            if dry_run:
                count = connection.execute(
                    count_sql, (cutoff,)
                ).fetchone()[0]
            else:
                count = connection.execute(delete_sql, (cutoff,)).rowcount
            removed[table] = int(max(count, 0))
        if not dry_run:
            connection.commit()
    finally:
        connection.close()
    return removed


def vacuum(path: Path) -> None:
    connection = sqlite3.connect(path, timeout=30.0)
    try:
        connection.execute("VACUUM")
    finally:
        connection.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent.maintenance",
        description="Inspect and maintain the project's SQLite files.",
    )
    parser.add_argument(
        "command", choices=["status", "export", "backup", "prune", "vacuum"]
    )
    parser.add_argument("--db", required=True, metavar="PATH")
    parser.add_argument("--out", default=None, metavar="PATH")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    path = Path(args.db)
    try:
        if args.command == "status":
            print(json.dumps(status(path), indent=2))
        elif args.command == "export":
            if not args.out:
                print("error: export needs --out FILE", file=sys.stderr)
                return 2
            written = export(path, Path(args.out))
            print(f"exported {written} rows to {args.out}")
        elif args.command == "backup":
            if not args.out:
                print("error: backup needs --out FILE", file=sys.stderr)
                return 2
            backup(path, Path(args.out))
            print(f"backed up {path} to {args.out}")
        elif args.command == "prune":
            removed = prune(path, days=args.days, dry_run=args.dry_run)
            verb = "would remove" if args.dry_run else "removed"
            detail = ", ".join(f"{n} {t}" for t, n in removed.items()) or "nothing"
            print(f"{verb} (older than {args.days} days): {detail}")
        else:
            vacuum(path)
            print(f"vacuumed {path}")
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
