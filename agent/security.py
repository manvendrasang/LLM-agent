"""Tool permissions, filesystem scope and an audit trail.

``agent.tools`` confines paths to one root and commands to a program allowlist.
That is a guard rail against accidents, not a permission model: it cannot say
"this run may read but not write", and it leaves no record of what was done.
This module adds the two pieces a caller needs to hand the loop a repository it
does not fully trust:

- ``Policy`` — read-only runs, write globs, and extra command programs, checked
  per call instead of per module.
- ``AuditLog`` — one JSON line per tool call: timestamp, tool, target, outcome,
  duration. Arguments are summarised (a path, a command, a content length), so a
  secret in a file body never lands in the log.

None of this is a sandbox. An allowed ``python3 -c`` still runs with the user's
privileges; the point is that the decision is explicit, recorded and reversible
without reading the agent's source.
"""

from __future__ import annotations

import fnmatch
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agent.db import utc_now


class PolicyError(PermissionError):
    """A tool call the policy does not allow; the message goes to the model."""


@dataclass(frozen=True)
class Policy:
    read_only: bool = False
    write_globs: tuple[str, ...] = ("**", "**/*")
    deny_globs: tuple[str, ...] = ()
    extra_programs: tuple[str, ...] = ()
    max_write_chars: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.read_only, bool):
            raise ValueError("read_only must be a boolean")
        for name in ("write_globs", "deny_globs", "extra_programs"):
            value = getattr(self, name)
            if not isinstance(value, tuple) or not all(
                isinstance(item, str) and item for item in value
            ):
                raise ValueError(f"{name} must be a tuple of non-empty strings")
        if self.max_write_chars is not None and self.max_write_chars < 1:
            raise ValueError("max_write_chars must be positive")

    def _matches(self, relative: str, globs: tuple[str, ...]) -> bool:
        return any(fnmatch.fnmatch(relative, pattern) for pattern in globs)

    def check_read(self, relative: str) -> None:
        if self._matches(relative, self.deny_globs):
            raise PolicyError(f"reading {relative!r} is denied by policy")

    def check_write(self, relative: str) -> None:
        if self.read_only:
            raise PolicyError("this run is read-only; writing is not allowed")
        if self._matches(relative, self.deny_globs):
            raise PolicyError(f"writing {relative!r} is denied by policy")
        if not self._matches(relative, self.write_globs):
            raise PolicyError(
                f"writing {relative!r} is outside the allowed paths "
                f"({', '.join(self.write_globs)})"
            )

    def check_command(self, program: str) -> None:
        if self.read_only and program != "git":
            raise PolicyError(
                f"this run is read-only; running {program!r} is not allowed"
            )
        # The base allowlist lives in agent.tools, which also admits anything in
        # ``extra_programs``; this method only has to say no.


@dataclass
class AuditLog:
    """Append-only JSONL record of every tool call in a run."""

    path: Path
    clock: Callable[[], str] = utc_now

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(
        self,
        tool: str,
        *,
        ok: bool,
        target: str = "",
        duration_ms: float = 0.0,
        detail: str = "",
    ) -> None:
        entry = {
            "ts": self.clock(),
            "tool": tool,
            "ok": ok,
            "target": target[:500],
            "duration_ms": round(duration_ms, 1),
        }
        if detail:
            entry["detail"] = detail[:500]
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
