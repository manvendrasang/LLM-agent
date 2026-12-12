"""Per-model-call telemetry for one harness run.

A run makes three kinds of model call: a specialist step, the final synthesis,
and a repair. This module records what each call asked for and what came back,
so a protocol change can be measured instead of judged from one answer.

A field the server did not report is ``None``, never ``0``: "the host did not
say" and "the host said zero" are different facts, and a benchmark that merges
them reports a token saving that never happened.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

JSON_FORMAT = "json"
PROSE_FORMAT = "prose"


@dataclass
class ModelCall:
    call_id: str
    stage: str
    requested_format: str
    actual_format: str = "unavailable"
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    max_tokens: int | None = None
    finish_reason: str | None = None
    wall_ms: float = 0.0
    protocol: str = "n/a"
    recovery: str = "none"
    truncated: bool = False
    continuation: bool = False
    repair: bool = False

    def as_dict(self) -> dict:
        return {
            "call_id": self.call_id,
            "stage": self.stage,
            "requested_format": self.requested_format,
            "actual_format": self.actual_format,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "max_tokens": self.max_tokens,
            "finish_reason": self.finish_reason,
            "wall_ms": round(self.wall_ms, 3),
            "protocol": self.protocol,
            "recovery": self.recovery,
            "truncated": self.truncated,
            "continuation": self.continuation,
            "repair": self.repair,
        }


def _format_of(text: str) -> str:
    stripped = (text or "").strip()
    if not stripped:
        return "empty"
    if stripped.startswith("{"):
        try:
            json.loads(stripped)
        except (ValueError, json.JSONDecodeError):
            return "json-invalid"
        return JSON_FORMAT
    return PROSE_FORMAT


class CallLog:
    """Every model call of one run, in order."""

    def __init__(self) -> None:
        self._calls: list[ModelCall] = []
        self._counter = 0

    def reset(self) -> None:
        """Start a new run on the same harness."""
        self._calls.clear()
        self._counter = 0

    def add(
        self,
        *,
        stage: str,
        requested_format: str,
        response,
        max_tokens: int | None,
        wall_ms: float,
        repair: bool = False,
    ) -> ModelCall:
        self._counter += 1
        text = getattr(response, "text", "") or ""
        finish = getattr(response, "finish_reason", None)
        call = ModelCall(
            call_id=f"C{self._counter}",
            stage=stage,
            requested_format=requested_format,
            actual_format=_format_of(text),
            prompt_tokens=getattr(response, "prompt_tokens", None),
            completion_tokens=getattr(response, "completion_tokens", None),
            max_tokens=max_tokens,
            finish_reason=finish if isinstance(finish, str) else None,
            wall_ms=wall_ms,
            truncated=finish == "length",
            repair=repair,
        )
        self._calls.append(call)
        return call

    def annotate_last(self, *, stage: str | None = None, **fields) -> None:
        """Attach a parse result to the most recent call of a stage."""
        for call in reversed(self._calls):
            if stage is not None and call.stage != stage:
                continue
            for key, value in fields.items():
                if hasattr(call, key):
                    setattr(call, key, value)
            return

    def annotate(self, call_id: str, **fields) -> None:
        for call in self._calls:
            if call.call_id != call_id:
                continue
            for key, value in fields.items():
                if hasattr(call, key):
                    setattr(call, key, value)
            return

    @property
    def records(self) -> tuple[ModelCall, ...]:
        return tuple(self._calls)

    def as_dicts(self) -> list[dict]:
        return [call.as_dict() for call in self._calls]

    def summary(self) -> dict:
        prompt = [c.prompt_tokens for c in self._calls if c.prompt_tokens is not None]
        completion = [
            c.completion_tokens for c in self._calls if c.completion_tokens is not None
        ]
        return {
            "calls": len(self._calls),
            "by_stage": _count(call.stage for call in self._calls),
            "requested_format": _count(call.requested_format for call in self._calls),
            "actual_format": _count(call.actual_format for call in self._calls),
            "protocol": _count(call.protocol for call in self._calls),
            "recovery": _count(call.recovery for call in self._calls),
            "prompt_tokens": sum(prompt) if prompt else None,
            "completion_tokens": sum(completion) if completion else None,
            "tokens_unavailable": sum(
                1
                for call in self._calls
                if call.prompt_tokens is None or call.completion_tokens is None
            ),
            "truncated_calls": sum(1 for call in self._calls if call.truncated),
            "continuations": sum(1 for call in self._calls if call.continuation),
            "repairs": sum(1 for call in self._calls if call.repair),
            "wall_ms": round(sum(call.wall_ms for call in self._calls), 3),
        }


def _count(values) -> dict:
    counts: dict[str, int] = {}
    for value in values:
        key = str(value)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


class TimedCall:
    """Context manager that records one call around a router invocation."""

    def __init__(self, log: CallLog, *, stage: str, requested_format: str,
                 max_tokens: int | None, repair: bool = False) -> None:
        self.log = log
        self.stage = stage
        self.requested_format = requested_format
        self.max_tokens = max_tokens
        self.repair = repair
        self.call: ModelCall | None = None
        self._started = 0.0

    def __enter__(self) -> "TimedCall":
        self._started = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            return False
        return False

    def record(self, response) -> ModelCall:
        self.call = self.log.add(
            stage=self.stage,
            requested_format=self.requested_format,
            response=response,
            max_tokens=self.max_tokens,
            wall_ms=(time.perf_counter() - self._started) * 1000.0,
            repair=self.repair,
        )
        return self.call
