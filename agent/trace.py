"""A run trace: one JSONL file, one event per thing that took time.

The per-turn log line answers "how long did that take". It cannot answer "where
did the six seconds go when the agent failed", because the tool calls and the
model calls are separate lines in different formats, and nothing survives the
process. A trace is the same information as structured events in one file:

    {"ts": "...", "kind": "tool_call", "tool": "read_file", "ok": true,
     "duration_ms": 1.2, "target": "agent/chat.py"}

Prompt and file bodies are never recorded — only names, targets and lengths —
so a trace can be attached to a bug report. ``summarize`` turns a trace into
counts and p50/p95 per event kind, which is what makes it a metric instead of a
log.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Sequence

from agent.db import utc_now


class Tracer:
    """Append structured events to one JSONL file."""

    def __init__(
        self,
        path: str | Path,
        *,
        clock=utc_now,
        timer=time.perf_counter,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._clock = clock
        self._timer = timer

    def event(self, kind: str, **fields: Any) -> None:
        if not isinstance(kind, str) or not kind:
            raise ValueError("kind must be a non-empty string")
        entry = {"ts": self._clock(), "kind": kind}
        entry.update(fields)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")

    @contextmanager
    def span(self, kind: str, **fields: Any) -> Iterator[None]:
        started = self._timer()
        try:
            yield
        except Exception as exc:
            self.event(
                kind,
                ok=False,
                error=type(exc).__name__,
                duration_ms=(self._timer() - started) * 1000.0,
                **fields,
            )
            raise
        self.event(
            kind,
            ok=True,
            duration_ms=(self._timer() - started) * 1000.0,
            **fields,
        )


def _percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def summarize(path: str | Path) -> dict[str, Any]:
    """Counts per event kind, failures, and duration percentiles."""
    counts: dict[str, int] = {}
    durations: dict[str, list[float]] = {}
    failures: list[dict[str, Any]] = []
    total = 0

    with Path(path).open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                failures.append({"line": number, "error": "invalid JSON"})
                continue
            if not isinstance(entry, dict) or "kind" not in entry:
                failures.append({"line": number, "error": "not a trace event"})
                continue
            total += 1
            kind = str(entry["kind"])
            counts[kind] = counts.get(kind, 0) + 1
            duration = entry.get("duration_ms")
            if isinstance(duration, (int, float)) and not isinstance(duration, bool):
                durations.setdefault(kind, []).append(float(duration))
            if entry.get("ok") is False:
                failures.append(entry)

    percentiles = {
        kind: {
            "count": len(values),
            "p50_ms": _percentile(values, 0.5),
            "p95_ms": _percentile(values, 0.95),
            "total_ms": sum(values),
        }
        for kind, values in durations.items()
    }
    return {
        "path": str(path),
        "events": total,
        "counts": counts,
        "timings": percentiles,
        "failures": failures,
    }


def format_summary(summary: dict[str, Any]) -> str:
    lines = [f"trace {summary['path']}: {summary['events']} events"]
    for kind, count in sorted(summary["counts"].items()):
        timing = summary["timings"].get(kind)
        if timing:
            lines.append(
                f"  {kind:<16} {count:>4}  p50 {timing['p50_ms']:8.1f} ms  "
                f"p95 {timing['p95_ms']:8.1f} ms  total {timing['total_ms'] / 1000:7.1f} s"
            )
        else:
            lines.append(f"  {kind:<16} {count:>4}")
    failures = summary["failures"]
    lines.append(f"  failures {len(failures)}")
    for failure in failures[:10]:
        label = failure.get("kind") or failure.get("line")
        detail = failure.get("error") or failure.get("tool") or ""
        lines.append(f"    - {label}: {detail}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent.trace",
        description="Summarise a JSONL trace written by the agent or the API.",
    )
    parser.add_argument("path", help="trace file")
    parser.add_argument("--json", action="store_true", help="print the raw summary")
    args = parser.parse_args(argv)

    try:
        summary = summarize(args.path)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(format_summary(summary))
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
