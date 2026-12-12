"""Robust parsing of the harness's one-object JSON protocol.

The model is asked for exactly one JSON object per turn. Small models do not
always comply: they wrap the object in a Markdown fence, add a reasoning
paragraph, emit two competing objects, or stop mid-string when the token budget
runs out. This module separates a recoverable formatting defect from an
ambiguous or unsafe instruction.

The rule that matters: a tool call is executed only when exactly one complete,
valid protocol object was found. A truncated object, two competing objects, or
plain prose where structured output is required is reported as invalid with a
reason. It is never repaired into an action.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)
_REASONING_BLOCK = re.compile(
    r"<(?:think|thinking|reasoning)>(.*?)</(?:think|thinking|reasoning)>",
    re.S | re.I,
)
_REASONING_LINE = re.compile(r"(?im)^\s*(?:thinking|reasoning|thought)\s*:\s*.*$")
_PROTOCOL_KEY = re.compile(r'"(?:tool|final|findings|arguments|name)"\s*:')
_PROTOCOL_FIELDS = ("tool", "final", "findings", "name")


@dataclass(frozen=True)
class ProtocolResult:
    """One parsed reply, with the recovery that produced it."""

    kind: str  # "tool" | "final" | "findings" | "invalid"
    tool: str | None = None
    arguments: dict = field(default_factory=dict)
    text: str = ""
    findings: tuple[dict, ...] = ()
    reason: str = ""
    recovered: str = "none"  # none | fence | balanced | reasoning | prose | truncated | ambiguous
    truncated: bool = False
    ambiguous: bool = False
    object_count: int = 0

    @property
    def ok(self) -> bool:
        return self.kind != "invalid"


def strip_reasoning(text: str) -> tuple[str, bool]:
    """Remove a reasoning block or a ``Thinking:`` line from a reply."""
    if not isinstance(text, str):
        return "", False
    removed = False

    def drop(_match: re.Match) -> str:
        nonlocal removed
        removed = True
        return ""

    clean = _REASONING_BLOCK.sub(drop, text)
    kept: list[str] = []
    for line in clean.splitlines():
        if _REASONING_LINE.match(line):
            removed = True
            continue
        kept.append(line)
    return "\n".join(kept), removed


def _object_end(text: str, start: int) -> int | None:
    """Index of the closing brace of the object at ``start``, or None."""
    depth = 0
    in_string = False
    escaped = False
    for position in range(start, len(text)):
        char = text[position]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return position
    return None


def _scan_objects(text: str) -> list[tuple[int, int | None]]:
    """Every top-level ``{...}`` span, with ``None`` for an unterminated one."""
    spans: list[tuple[int, int | None]] = []
    index = 0
    while True:
        start = text.find("{", index)
        if start == -1:
            break
        end = _object_end(text, start)
        spans.append((start, end))
        if end is None:
            break
        index = end + 1
    return spans


def _looks_truncated(text: str) -> bool:
    """A reply that started an object and stopped before closing it."""
    stripped = text.strip()
    if not stripped.startswith("{"):
        return False
    if _object_end(stripped, 0) is not None:
        return False
    return bool(_PROTOCOL_KEY.search(stripped)) or stripped.endswith(
        ("\\", ":", ",", '"')
    )


def _is_protocol(data: dict) -> bool:
    return any(key in data for key in _PROTOCOL_FIELDS)


def _invalid(reason: str, **kwargs) -> ProtocolResult:
    return ProtocolResult("invalid", reason=reason, **kwargs)


def _build(data: dict, recovered: str) -> ProtocolResult:
    if "findings" in data:
        findings = data["findings"]
        if not isinstance(findings, list) or not all(
            isinstance(item, dict) for item in findings
        ):
            return _invalid("'findings' must be a list of JSON objects", recovered=recovered)
        summary = data.get("summary", "")
        if not isinstance(summary, str):
            summary = ""
        return ProtocolResult(
            "findings",
            findings=tuple(dict(item) for item in findings),
            text=summary.strip(),
            recovered=recovered,
        )
    if "final" in data:
        final = data["final"]
        if not isinstance(final, str) or not final.strip():
            return _invalid("'final' must be a non-empty string", recovered=recovered)
        return ProtocolResult("final", text=final.strip(), recovered=recovered)
    if "tool" in data:
        tool = data["tool"]
        arguments = data.get("arguments", {})
        if not isinstance(tool, str) or not tool.strip():
            return _invalid("'tool' must be a non-empty string", recovered=recovered)
        if not isinstance(arguments, dict):
            return _invalid("'arguments' must be a JSON object", recovered=recovered)
        return ProtocolResult(
            "tool",
            tool=tool.strip(),
            arguments=dict(arguments),
            recovered=recovered,
        )
    if "name" in data:
        # The shape a model trained on native tools emits when the host
        # templates the tools but does not parse the reply.
        name = data["name"]
        arguments = data.get("arguments", {})
        if (
            isinstance(name, str)
            and name.strip()
            and isinstance(arguments, dict)
        ):
            return ProtocolResult(
                "tool",
                tool=name.strip(),
                arguments=dict(arguments),
                recovered=recovered,
            )
    return _invalid(
        "JSON object needs a 'tool', 'final' or 'findings' key",
        recovered=recovered,
    )


def parse_protocol(
    reply: str, *, require_structured: bool = False
) -> ProtocolResult:
    """Read one protocol object from a model reply.

    ``require_structured`` is for an intermediate step, where plain prose is a
    protocol failure. The final synthesis stage leaves it off: there the
    deliverable is prose, and a JSON object is the defect.
    """
    if not isinstance(reply, str):
        return _invalid("reply is not text")
    clean, reasoning = strip_reasoning(reply)
    stripped = clean.strip()
    if not stripped:
        return _invalid(
            "the reply is empty",
            recovered="reasoning" if reasoning else "none",
        )

    candidates: list[tuple[str, str]] = []
    for match in _FENCE.finditer(stripped):
        body = match.group(2).strip()
        if body:
            candidates.append((body, "fence"))
    for start, end in _scan_objects(stripped):
        if end is None:
            candidates.append((stripped[start:], "truncated"))
        else:
            candidates.append((stripped[start : end + 1], "balanced"))
    candidates.append((stripped, "whole"))

    parsed: list[tuple[dict, str]] = []
    truncated = False
    for text, source in candidates:
        try:
            data = json.loads(text)
        except (ValueError, json.JSONDecodeError):
            if source == "truncated":
                truncated = True
            continue
        if isinstance(data, dict):
            parsed.append((data, source))

    # The same object found twice (fence and balanced scan) is one object.
    distinct: dict[str, tuple[dict, str]] = {}
    for data, source in parsed:
        key = json.dumps(data, sort_keys=True, default=str)
        if key not in distinct:
            distinct[key] = (data, source)

    protocol = [
        (data, source) for data, source in distinct.values() if _is_protocol(data)
    ]
    if len(protocol) > 1:
        return _invalid(
            "the reply contains more than one competing protocol object",
            recovered="ambiguous",
            ambiguous=True,
            object_count=len(protocol),
        )
    if not protocol:
        if truncated or _looks_truncated(stripped):
            return _invalid(
                "the reply is a truncated JSON object",
                recovered="truncated",
                truncated=True,
            )
        if parsed:
            # A bare object with no protocol key is a malformed action. An
            # object embedded in prose is an example, and the prose is the
            # answer.
            whole = any(source == "whole" for _data, source in parsed)
            if whole or require_structured:
                return _invalid(
                    "JSON object needs a 'tool', 'final' or 'findings' key",
                    recovered="balanced",
                )
            return ProtocolResult("final", text=stripped, recovered="prose")
        if _PROTOCOL_KEY.search(stripped):
            return _invalid(
                "the tool call is not valid JSON (check quoting and escaping)"
            )
        if require_structured:
            return _invalid(
                "plain text where a JSON object is required", recovered="prose"
            )
        return ProtocolResult("final", text=stripped, recovered="prose")

    data, source = protocol[0]
    if reasoning and source in ("whole", "balanced"):
        source = "reasoning"
    return _build(data, source)


def strip_protocol_leak(text: str) -> str:
    """Remove a step-protocol object that leaked into a prose deliverable.

    A synthesis reply is prose. If the model wrapped it in ``{"final": ...}``
    or emitted the object beside the prose, the prose is what the user asked
    for; the object is machine input and must not reach the answer.
    """
    if not isinstance(text, str) or not text.strip():
        return text if isinstance(text, str) else ""
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except (ValueError, json.JSONDecodeError):
            data = None
        if isinstance(data, dict):
            # Only the step-protocol key is unwrapped. An ordinary JSON
            # deliverable (``{"summary": ...}``) is what the user asked for
            # and must survive unchanged.
            value = data.get("final")
            if isinstance(value, str) and value.strip():
                return value.strip()
    cleaned = text
    for match in list(_FENCE.finditer(cleaned)):
        body = match.group(2).strip()
        try:
            data = json.loads(body)
        except (ValueError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and _is_protocol(data):
            cleaned = cleaned[: match.start()] + cleaned[match.end() :]
    for start, end in reversed(_scan_objects(cleaned)):
        if end is None:
            continue
        try:
            data = json.loads(cleaned[start : end + 1])
        except (ValueError, json.JSONDecodeError):
            continue
        if isinstance(data, dict) and _is_protocol(data):
            cleaned = cleaned[:start] + cleaned[end + 1 :]
    return cleaned.strip() or stripped


def merge_continuation(base: str, extra: str) -> str:
    """Join a continued reply without repeating paragraphs already present."""
    base = (base or "").rstrip()
    extra = (extra or "").strip()
    if not base:
        return extra
    if not extra:
        return base
    if base.endswith(extra):
        return base
    if extra.startswith(base):
        return extra
    seen = {
        " ".join(paragraph.split())
        for paragraph in re.split(r"\n\s*\n", base)
        if paragraph.strip()
    }
    kept: list[str] = []
    for paragraph in re.split(r"\n\s*\n", extra):
        key = " ".join(paragraph.split())
        if not key or key in seen:
            continue
        seen.add(key)
        kept.append(paragraph.strip())
    if not kept:
        return base
    return base + "\n\n" + "\n\n".join(kept)
