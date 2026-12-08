"""Recorded writes for one agent run: a diff to read and a revert to undo.

``Workspace.write_file`` replaces a file with no memory of what was there. That
is the right shape for a tool and the wrong one for a person watching a 3B model
edit their repository, so this module keeps one JSON ledger per run: the path,
the content before and after. The ledger is written next to the tool call, so a
crash still leaves enough to diff and to undo.

Nothing here is a version control system: a ledger covers the files the agent
wrote in one run, and reverting restores exactly those.
"""

from __future__ import annotations

import difflib
import json
from pathlib import Path
from typing import Any


class ChangeError(ValueError):
    """A ledger that cannot be read, or a revert that cannot be applied."""


def unified_diff(path: str, before: str | None, after: str) -> str:
    """A readable ``git diff``-style preview of one write."""
    old = [] if before is None else before.splitlines(keepends=True)
    new = after.splitlines(keepends=True)
    return "".join(
        difflib.unified_diff(
            old,
            new,
            fromfile=f"a/{path}" if before is not None else "/dev/null",
            tofile=f"b/{path}",
        )
    )


class ChangeLog:
    """One JSON file per run, listing every write it made."""

    def __init__(
        self, directory: str | Path, task_id: str, *, root: str | Path | None = None
    ) -> None:
        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError("task_id must be a non-empty string")
        if "/" in task_id or "\\" in task_id or task_id.startswith("."):
            raise ValueError("task_id must be a plain identifier")
        self.directory = Path(directory)
        self.task_id = task_id
        self.root = str(Path(root).resolve()) if root is not None else None
        self.path = self.directory / f"{task_id}.json"

    # -- reading -------------------------------------------------------

    def entries(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ChangeError(f"cannot read the change log {self.path}: {exc}") from exc
        changes = raw.get("changes") if isinstance(raw, dict) else None
        if not isinstance(changes, list):
            raise ChangeError(f"{self.path} is not an agent change log")
        return [
            entry
            for entry in changes
            if isinstance(entry, dict)
            and isinstance(entry.get("path"), str)
            and (entry.get("before") is None or isinstance(entry.get("before"), str))
            and isinstance(entry.get("after"), str)
        ]

    def logged_root(self) -> str | None:
        """The workspace the run was given, as recorded, or None."""
        if self.root is not None:
            return self.root
        if not self.path.is_file():
            return None
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        root = raw.get("root") if isinstance(raw, dict) else None
        return root if isinstance(root, str) and root else None

    def diff(self) -> str:
        """Every change in the run, newest write per file last."""
        return "\n".join(
            unified_diff(entry["path"], entry["before"], entry["after"])
            for entry in self.entries()
        )

    # -- writing -------------------------------------------------------

    def record(self, path: str, before: str | None, after: str) -> None:
        if not isinstance(path, str) or not path:
            raise ChangeError("path must be a non-empty string")
        if not isinstance(after, str):
            raise ChangeError("after must be a string")
        if before is not None and not isinstance(before, str):
            raise ChangeError("before must be a string or None")
        changes = self.entries()
        changes.append({"path": path, "before": before, "after": after})
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(
                    {
                        "task_id": self.task_id,
                        "root": self.root,
                        "changes": changes,
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            temporary.replace(self.path)
        except OSError as exc:
            raise ChangeError(f"cannot write the change log {self.path}: {exc}") from exc

    # -- undo ----------------------------------------------------------

    def revert(self, root: str | Path | None = None) -> list[str]:
        """Put every recorded file back, newest write first.

        Returns the paths restored, relative to ``root``. A file created by the
        run is removed; one that existed is rewritten with its old content.
        """
        chosen = root if root is not None else self.logged_root()
        if not chosen:
            raise ChangeError("the run did not record a workspace to revert")
        root_path = Path(chosen).resolve()
        restored: list[str] = []
        try:
            for entry in reversed(self.entries()):
                target = (root_path / entry["path"]).resolve()
                if target != root_path and root_path not in target.parents:
                    raise ChangeError(
                        f"refusing to revert outside the workspace: {entry['path']}"
                    )
                if entry["before"] is None:
                    if target.exists():
                        target.unlink()
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(entry["before"], encoding="utf-8")
                restored.append(entry["path"])
            if self.path.exists():
                self.path.unlink()
        except OSError as exc:
            raise ChangeError(f"revert failed: {exc}") from exc
        return restored
