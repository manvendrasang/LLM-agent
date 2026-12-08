"""Reproducibility records for benchmark runs.

A benchmark number is only comparable when the thing that produced it is
described: which commit, whether the tree was dirty, which dataset, which index
revision and whether retrieval was on at all, which model, and at what decoding
settings. This module collects that provenance once, in one shape, so every
suite writes the same record and two records can be diffed field by field.

Nothing here talks to a model or changes a measurement; it only records what a
run was. The records are plain JSON so a reader does not need this project to
interpret one.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from agent.providers import DEFAULT_CAPABILITIES, capabilities_for

SCHEMA_VERSION = 1

# "qwen2.5-coder-3b-instruct-q4_k_m" -> "q4_k_m". llama-server names a served
# model after the file it loaded, so the quantization is usually in the name;
# when it is not, the field is null rather than guessed.
_QUANTIZATION = re.compile(
    r"(?:^|[-_.])((?:i?q\d(?:_[a-z0-9]{1,3})+)|(?:bf16|f16|f32))(?:$|[-_.])",
    re.IGNORECASE,
)


def parse_quantization(model: str | None) -> str | None:
    """The quantization named in a served model id, or None."""
    if not model:
        return None
    match = _QUANTIZATION.search(model)
    return match.group(1).lower() if match else None


def _git(args: Sequence[str], root: str | Path) -> str:
    return _git_raw(args, root).strip()


def _git_raw(args: Sequence[str], root: str | Path) -> str:
    """Git output with its leading whitespace intact.

    ``status --porcelain`` starts every line with two status columns, and one
    of them is often a space; stripping the output would shift the path by one
    character.
    """
    return subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        check=True,
        text=True,
    ).stdout


def git_state(root: str | Path = ".") -> dict[str, Any]:
    """Commit, branch and dirty state of ``root``; usable outside a repo."""
    record: dict[str, Any] = {
        "root": str(Path(root).resolve()),
        "available": False,
        "commit": None,
        "branch": None,
        "dirty": None,
        "changed_files": [],
    }
    try:
        commit = _git(["rev-parse", "HEAD"], root)
        branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], root)
        status = _git_raw(["status", "--porcelain"], root)
    except (OSError, subprocess.CalledProcessError):
        return record

    changed = [line[3:].strip() for line in status.splitlines() if line.strip()]
    record.update(
        available=True,
        commit=commit,
        branch=branch,
        dirty=bool(changed),
        changed_files=changed,
    )
    return record


def file_version(path: str | Path) -> dict[str, Any]:
    """Content identity of a dataset (or any file), so a score names its data."""
    target = Path(path)
    record: dict[str, Any] = {"path": str(target), "exists": target.is_file()}
    if not target.is_file():
        return record
    digest = hashlib.sha256()
    size = 0
    try:
        with target.open("rb") as handle:
            for block in iter(lambda: handle.read(65536), b""):
                digest.update(block)
                size += len(block)
    except OSError as exc:
        record.update(exists=False, error=str(exc))
        return record
    record.update(sha256=digest.hexdigest(), bytes=size)
    return record


def index_record(
    db_path: str | Path | None,
    *,
    repo_revision: str | None = None,
) -> dict[str, Any]:
    """What index a run retrieved from, and whether it still matches the tree.

    ``repo_revision`` is injected by the caller so a test does not need a
    repository; left as None it is read from the current directory.
    """
    if db_path is None:
        return {"enabled": False}
    path = Path(db_path)
    record: dict[str, Any] = {
        "enabled": True,
        "path": str(path),
        "available": path.is_file(),
        "revision": None,
        "chunks": None,
        "symbols": None,
        "root": None,
        "repo_revision": None,
        "stale": None,
    }
    if not path.is_file():
        return record

    try:
        connection = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
        try:
            meta = dict(
                connection.execute("SELECT key, value FROM index_meta").fetchall()
            )
        finally:
            connection.close()
    except sqlite3.Error:
        record["available"] = False
        return record

    record["revision"] = meta.get("commit") or None
    record["root"] = meta.get("root") or None
    for key in ("chunks", "symbols"):
        value = meta.get(key)
        try:
            record[key] = int(value) if value is not None else None
        except (TypeError, ValueError):
            record[key] = None

    head = repo_revision if repo_revision is not None else git_state(".")["commit"]
    record["repo_revision"] = head
    record["stale"] = bool(record["revision"] and head and record["revision"] != head)
    return record


def index_label(index: Mapping[str, Any]) -> str:
    """One line naming the index and its revision, for a run header."""
    if not index.get("enabled"):
        return "index: none (retrieval disabled, unindexed run)"
    revision = index.get("revision")
    short = revision[:8] if isinstance(revision, str) else "unknown"
    stale = " STALE" if index.get("stale") else ""
    return f"index: {index.get('path')} at {short}{stale}"


def _entry_source(client: Any) -> Any:
    """The callable that lists served models, on a client or its provider."""
    probe = getattr(client, "model_entries", None)
    if callable(probe):
        return probe
    inner = getattr(client, "client", None)
    probe = getattr(inner, "model_entries", None)
    return probe if callable(probe) else None


def _served_entry(client: Any, model: str) -> Any:
    """The host's own entry for ``model``, or None when it cannot be read."""
    probe = _entry_source(client)
    if probe is None or not model:
        return None
    try:
        entries = probe(timeout=2.0)
    except Exception:  # noqa: BLE001 - provenance must never fail a run
        return None
    for entry in entries or ():
        if getattr(entry, "id", None) == model:
            return entry
    return None


def model_record(client: Any) -> dict[str, Any]:
    """Who answered: id, endpoint, quantization and declared limits.

    The id is only known after the first request when no model is pinned, so
    callers record this again once the run has made one.
    """
    model = str(getattr(client, "model", "") or "")
    capabilities = capabilities_for(model) if model else DEFAULT_CAPABILITIES
    entry = _served_entry(client, model)
    served_window = getattr(entry, "context_window", None)
    # A file name usually carries the quantization; an alias usually does not,
    # which is why the host's own report is preferred when it has one.
    quantization = parse_quantization(model) or getattr(
        entry, "quantization", None
    )
    return {
        "id": model or None,
        "base_url": getattr(client, "base_url", None) or None,
        "family": capabilities.family,
        "quantization": quantization,
        "declared_context_window": capabilities.context_window,
        "served_context_window": served_window,
        "declared_max_output_tokens": capabilities.max_output_tokens,
    }


def decoding_record(
    *,
    temperature: float,
    seed: int | None,
    max_tokens: int,
    context_tokens: int | None = None,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """The sampling and budget settings a run actually asked for."""
    return {
        "temperature": temperature,
        "seed": seed,
        "max_tokens": max_tokens,
        "context_tokens": context_tokens,
        "max_steps": max_steps,
    }


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_record(
    *,
    suite: str,
    dataset: str | Path,
    cases: Sequence[Mapping[str, Any]],
    decoding: Mapping[str, Any],
    model: Mapping[str, Any],
    index: Mapping[str, Any] | None = None,
    aggregate: Mapping[str, Any] | None = None,
    executions: int | None = None,
    repo_root: str | Path = ".",
    notes: str | None = None,
) -> dict[str, Any]:
    """One complete run: provenance, aggregate metrics and every case.

    ``executions`` defaults to the number of case rows, which is the count of
    repeated runs; ``unique_cases`` is the number of distinct case ids, so a
    repeat-3 run reads as 3 executions over N tasks rather than 3N tasks.
    """
    rows = [dict(case) for case in cases]
    unique = list(dict.fromkeys(str(row.get("id", "")) for row in rows))
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "suite": suite,
        "generated_at": _timestamp(),
        "repository": git_state(repo_root),
        "dataset": {
            **file_version(dataset),
            "unique_cases": len(unique),
        },
        "unique_cases": len(unique),
        "executions": len(rows) if executions is None else executions,
        "decoding": dict(decoding),
        "model": dict(model),
        "index": dict(index) if index is not None else {"enabled": False},
        "aggregate": dict(aggregate or {}),
        "cases": rows,
    }
    if notes:
        record["notes"] = notes
    return record


def write_record(path: str | Path, record: Mapping[str, Any]) -> Path:
    """Write a record as UTF-8 JSON, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(record, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return target
