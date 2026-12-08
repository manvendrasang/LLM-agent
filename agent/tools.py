"""Tools a coding agent may call on this repository.

The workspace is a directory plus a short list of operations: read, write, list,
search and run an allowlisted command. Everything is confined twice — a path
must resolve inside the workspace (symlinks included), and a command's first
word must be on the allowlist — because a retrieved file or a model reply is
untrusted input, not a licence to touch the machine.

This is a guard rail, not a sandbox: an allowed ``python3 -c`` can still do
anything the user can. The allowlist exists to stop the ordinary failure (the
model deciding to clean up, install something or reach the network), and the
approval boundary for anything stronger belongs above this module.
"""

from __future__ import annotations

import re
import shlex
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from agent import documents
from agent.security import AuditLog, Policy, PolicyError

MAX_READ_LINES = 400
MAX_OUTPUT_CHARS = 8000
MAX_WRITE_CHARS = 200_000
MAX_LISTED_FILES = 200
MAX_SEARCH_RESULTS = 60
DEFAULT_TIMEOUT_SECONDS = 60.0

# Directories whose contents are generated, vendored or enormous. Excluding
# them keeps a listing useful and a search fast; the model can still name one
# explicitly when it really means it.
IGNORED_DIRECTORIES = frozenset(
    {
        ".git",
        ".freebuff",
        ".ipynb_checkpoints",
        ".mypy_cache",
        ".pytest_cache",
        "__pycache__",
        "cuda",
        "data",
        "logs",
        "models",
        "state",
    }
)

# First word of a command. No shell is involved, so a metacharacter is just an
# argument; the allowlist is what decides reach.
ALLOWED_PROGRAMS = frozenset({"python", "python3", "git", "make"})
ALLOWED_GIT_SUBCOMMANDS = frozenset(
    {"status", "diff", "log", "show", "rev-parse", "ls-files"}
)
ALLOWED_MAKE_TARGETS = frozenset({"test", "eval-offline"})

# Test and check runners for other ecosystems. Running the project's own suite
# is the loop's job, so these need no extra permission, but the shape is
# checked: `npm test` is the suite, `npm install` runs arbitrary scripts and
# `cargo fmt` rewrites files outside the write path, so both stay out.
ALLOWED_TEST_PROGRAMS = frozenset(
    {"cargo", "go", "node", "npm", "pnpm", "pytest", "yarn"}
)
TEST_SUBCOMMANDS = {
    "cargo": frozenset({"test", "check", "build", "clippy"}),
    "go": frozenset({"test", "build", "vet"}),
}


def test_command_allowed(argv: list[str]) -> bool:
    """Whether an argv runs a project's tests/checks rather than a script."""
    program = Path(argv[0]).name
    rest = argv[1:]
    if program == "pytest":
        return True
    if program in {"python", "python3"}:
        # Already allowed as python3; named here so the predicate answers the
        # same question for both spellings of a test run.
        return (
            len(rest) > 1
            and rest[0] == "-m"
            and rest[1] in {"pytest", "unittest", "tox", "nox"}
        )
    if program == "node":
        return bool(rest) and rest[0] == "--test"
    if program in {"npm", "pnpm", "yarn"}:
        if rest[:1] == ["test"]:
            return True
        return (
            len(rest) > 1
            and rest[0] == "run"
            and (rest[1] == "test" or rest[1].startswith("test:"))
        )
    names = TEST_SUBCOMMANDS.get(program)
    # Skip flags, so `cargo --color never test` still counts as a test run.
    return bool(names) and any(
        token in names for token in rest if not token.startswith("-")
    )

BINARY_SUFFIXES = frozenset(
    {
        ".bin", ".db", ".gguf", ".jpg", ".jpeg", ".png", ".gif", ".webp",
        ".zip", ".gz", ".bz2", ".xz", ".pdf", ".so", ".pyc", ".pt", ".pth",
    }
)


class ToolError(ValueError):
    """A tool call that cannot be honoured; the message goes back to the model."""


@dataclass(frozen=True)
class ToolResult:
    ok: bool
    output: str
    name: str = ""
    arguments: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict

    def prompt_line(self) -> str:
        args = ", ".join(
            f"{key}: {value.get('type', 'any')}"
            for key, value in self.parameters.get("properties", {}).items()
        )
        required = ", ".join(self.parameters.get("required", []))
        suffix = f" (required: {required})" if required else ""
        return f"- {self.name}({args}){suffix}: {self.description}"


def _spec(
    name: str,
    description: str,
    properties: dict,
    required: tuple[str, ...] = (),
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=description,
        parameters={
            "type": "object",
            "properties": properties,
            "required": list(required),
        },
    )


TOOL_SPECS: tuple[ToolSpec, ...] = (
    _spec(
        "read_file",
        "Read a text file, with line numbers. Read before editing.",
        {
            "path": {"type": "string"},
            "start": {"type": "integer"},
            "end": {"type": "integer"},
        },
        ("path",),
    ),
    _spec(
        "write_file",
        "Replace a file with new content. Parent directories are created.",
        {"path": {"type": "string"}, "content": {"type": "string"}},
        ("path", "content"),
    ),
    _spec(
        "list_files",
        "List files under the workspace, skipping generated directories.",
        {"pattern": {"type": "string"}},
    ),
    _spec(
        "search",
        "Search file contents with a regular expression; returns path:line: text.",
        {
            "pattern": {"type": "string"},
            "glob": {"type": "string"},
        },
        ("pattern",),
    ),
    _spec(
        "run_command",
        "Run the project's tests (make test, pytest, npm test, cargo test, go "
        "test), python3, or a read-only git command. No shell; output is "
        "captured.",
        {
            "command": {"type": "string"},
            "timeout": {"type": "number"},
        },
        ("command",),
    ),
)

SEARCH_REPO_SPEC = _spec(
    "search_repo",
    "Ask the repository index a question; returns ranked excerpts.",
    {"query": {"type": "string"}},
    ("query",),
)


def format_tools(specs: tuple[ToolSpec, ...] = TOOL_SPECS) -> str:
    return "\n".join(spec.prompt_line() for spec in specs)


def tool_schemas(specs: tuple[ToolSpec, ...] = TOOL_SPECS) -> list[dict]:
    """The specs in the OpenAI/ChatCompletions ``tools`` shape."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in specs
    ]


class Workspace:
    """A directory the agent may read, write and run commands in."""

    def __init__(
        self,
        root: str | Path,
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_output_chars: int = MAX_OUTPUT_CHARS,
        policy: Policy | None = None,
        audit: AuditLog | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if max_output_chars < 1:
            raise ValueError("max_output_chars must be positive")
        if policy is not None and not isinstance(policy, Policy):
            raise ValueError("policy must be a Policy or None")
        if audit is not None and not isinstance(audit, AuditLog):
            raise ValueError("audit must be an AuditLog or None")
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ValueError(f"workspace root is not a directory: {root}")
        self.timeout_seconds = timeout_seconds
        self.max_output_chars = max_output_chars
        self.policy = policy
        self.audit = audit

    # -- paths ---------------------------------------------------------

    def _resolve(self, path: object) -> Path:
        if not isinstance(path, str) or not path.strip():
            raise ToolError("path must be a non-empty string")
        raw = Path(path)
        target = (raw if raw.is_absolute() else self.root / raw).resolve()
        if target != self.root and self.root not in target.parents:
            raise ToolError(
                f"path escapes the workspace: {path!r} is outside {self.root}"
            )
        return target

    def _relative(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def _ignored(self, path: Path) -> bool:
        return any(part in IGNORED_DIRECTORIES for part in path.parts)

    def _check_read(self, path: Path) -> None:
        if self.policy is not None:
            try:
                self.policy.check_read(self._relative(path))
            except PolicyError as exc:
                raise ToolError(str(exc)) from exc

    def _audit(
        self,
        tool: str,
        ok: bool,
        target: str,
        started: float,
        detail: str = "",
    ) -> None:
        if self.audit is None:
            return
        self.audit.record(
            tool,
            ok=ok,
            target=target,
            duration_ms=(time.perf_counter() - started) * 1000.0,
            detail=detail,
        )

    # -- reading -------------------------------------------------------

    def read_file(
        self,
        path: str,
        start: object = None,
        end: object = None,
    ) -> ToolResult:
        target = self._resolve(path)
        self._check_read(target)
        if not target.is_file():
            raise ToolError(f"not a file: {path}")
        if documents.is_rich_document(target.name):
            # PDF, DOCX, ODT, XLSX, EPUB, RTF… decoded instead of refused.
            try:
                text = documents.extract_text(target)
            except documents.DocumentError as exc:
                raise ToolError(str(exc)) from exc
        elif target.suffix.lower() in BINARY_SUFFIXES:
            raise ToolError(f"refusing to read a binary file: {path}")
        else:
            try:
                text = target.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                raise ToolError(f"cannot read {path}: {exc}") from exc

        lines = text.splitlines()
        first = _line_number(start, 1, "start")
        last = _line_number(end, len(lines), "end")
        if first > last:
            raise ToolError(f"start line {first} is after end line {last}")
        last = min(last, first + MAX_READ_LINES - 1, len(lines))
        shown = lines[first - 1:last]
        body = "\n".join(
            f"{number:>4}  {line}"
            for number, line in enumerate(shown, start=first)
        )
        header = f"{self._relative(target)} lines {first}-{last} of {len(lines)}"
        return ToolResult(True, _clip(f"{header}\n{body}", self.max_output_chars))

    def list_files(self, pattern: str = "**/*") -> ToolResult:
        if not isinstance(pattern, str) or not pattern.strip():
            raise ToolError("pattern must be a non-empty string")
        try:
            matches = sorted(self.root.glob(pattern))
        except (OSError, ValueError) as exc:
            raise ToolError(f"bad glob {pattern!r}: {exc}") from exc

        files: list[str] = []
        for path in matches:
            if len(files) >= MAX_LISTED_FILES:
                break
            if not path.is_file() or self._ignored(path.relative_to(self.root)):
                continue
            suffix = path.suffix.lower()
            if suffix in BINARY_SUFFIXES and not documents.is_rich_document(
                path.name
            ):
                continue
            self._check_read(path)
            files.append(self._relative(path.resolve()))
        if not files:
            return ToolResult(True, f"no files match {pattern!r}")
        return ToolResult(True, "\n".join(files))

    def search(
        self,
        pattern: str,
        glob: str = "**/*",
    ) -> ToolResult:
        if not isinstance(pattern, str) or not pattern:
            raise ToolError("pattern must be a non-empty string")
        try:
            expression = re.compile(pattern)
        except re.error as exc:
            raise ToolError(f"bad regular expression {pattern!r}: {exc}") from exc

        hits: list[str] = []
        for path in sorted(self.root.glob(glob or "**/*")):
            if len(hits) >= MAX_SEARCH_RESULTS:
                break
            if not path.is_file() or self._ignored(path.relative_to(self.root)):
                continue
            if path.suffix.lower() in BINARY_SUFFIXES:
                continue
            try:
                self._check_read(path)
            except ToolError:
                continue
            try:
                if path.stat().st_size > 1_000_000:
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for number, line in enumerate(text.splitlines(), start=1):
                if expression.search(line):
                    hits.append(
                        f"{self._relative(path.resolve())}:{number}: "
                        f"{line.strip()[:200]}"
                    )
                    if len(hits) >= MAX_SEARCH_RESULTS:
                        break
        if not hits:
            return ToolResult(True, f"no match for {pattern!r}")
        return ToolResult(True, _clip("\n".join(hits), self.max_output_chars))

    # -- writing -------------------------------------------------------

    def write_file(self, path: str, content: str) -> ToolResult:
        if not isinstance(content, str):
            raise ToolError("content must be a string")
        if len(content) > MAX_WRITE_CHARS:
            raise ToolError(
                f"content is {len(content)} characters; the limit is "
                f"{MAX_WRITE_CHARS}"
            )
        target = self._resolve(path)
        if target == self.root or target.is_dir():
            raise ToolError(f"not a file path: {path}")
        if self.policy is not None:
            try:
                self.policy.check_write(self._relative(target))
            except PolicyError as exc:
                raise ToolError(str(exc)) from exc
        limit = MAX_WRITE_CHARS
        if self.policy is not None and self.policy.max_write_chars:
            limit = min(limit, self.policy.max_write_chars)
        if len(content) > limit:
            raise ToolError(
                f"content is {len(content)} characters; the limit is {limit}"
            )
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            existed = target.exists()
            target.write_text(content, encoding="utf-8")
        except OSError as exc:
            raise ToolError(f"cannot write {path}: {exc}") from exc
        verb = "rewrote" if existed else "created"
        return ToolResult(
            True,
            f"{verb} {self._relative(target)} "
            f"({len(content.splitlines())} lines, {len(content)} chars)",
        )

    # -- commands ------------------------------------------------------

    def run_command(
        self,
        command: str,
        timeout: object = None,
    ) -> ToolResult:
        if not isinstance(command, str) or not command.strip():
            raise ToolError("command must be a non-empty string")
        try:
            argv = shlex.split(command)
        except ValueError as exc:
            raise ToolError(f"cannot parse command: {exc}") from exc
        if not argv:
            raise ToolError("command must not be empty")

        program = Path(argv[0]).name
        # The base allowlist is the floor; a policy may widen it per run, and a
        # test runner is accepted in its test/check shape only.
        extra = self.policy.extra_programs if self.policy is not None else ()
        if (
            program not in ALLOWED_PROGRAMS
            and program not in extra
            and not test_command_allowed(argv)
        ):
            raise ToolError(
                f"{program!r} is not allowlisted; allowed: "
                f"{', '.join(sorted(ALLOWED_PROGRAMS | ALLOWED_TEST_PROGRAMS | set(extra)))}"
                " (test/check runs of pytest, npm/pnpm/yarn, cargo and go are "
                "accepted). Add another program with --allow-program."
            )
        if self.policy is not None:
            try:
                self.policy.check_command(program)
            except PolicyError as exc:
                raise ToolError(str(exc)) from exc
        if program == "git":
            if len(argv) < 2 or argv[1] not in ALLOWED_GIT_SUBCOMMANDS:
                raise ToolError(
                    "git subcommand must be one of: "
                    + ", ".join(sorted(ALLOWED_GIT_SUBCOMMANDS))
                )
        if program == "make":
            targets = [item for item in argv[1:] if not item.startswith("-")]
            if not targets or any(t not in ALLOWED_MAKE_TARGETS for t in targets):
                raise ToolError(
                    "make target must be one of: "
                    + ", ".join(sorted(ALLOWED_MAKE_TARGETS))
                )
            if "eval-offline" in targets or "test" in targets:
                for flag in ("-f", "-C"):
                    if flag in argv:
                        raise ToolError(f"make {flag} is not allowed")

        seconds = self.timeout_seconds
        if timeout is not None:
            if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
                raise ToolError("timeout must be a number of seconds")
            if not 0 < float(timeout) <= 600:
                raise ToolError("timeout must be between 0 and 600 seconds")
            seconds = float(timeout)

        try:
            completed = subprocess.run(
                argv,
                cwd=self.root,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=seconds,
            )
        except subprocess.TimeoutExpired:
            raise ToolError(f"command timed out after {seconds:g}s: {command}")
        except OSError as exc:
            raise ToolError(f"cannot run {program}: {exc}") from exc

        output = (completed.stdout + completed.stderr).strip()
        label = f"exit {completed.returncode}"
        body = f"{label}\n{output}" if output else label
        return ToolResult(
            completed.returncode == 0,
            _clip(body, self.max_output_chars),
            "run_command",
            {"command": command},
        )

    # -- dispatch ------------------------------------------------------

    def call(self, name: str, arguments: dict) -> ToolResult:
        """Run one tool by name; unknown names and bad arguments are errors."""
        if not isinstance(arguments, dict):
            raise ToolError("arguments must be a JSON object")
        handlers: dict[str, Callable[..., ToolResult]] = {
            "read_file": self.read_file,
            "write_file": self.write_file,
            "list_files": self.list_files,
            "search": self.search,
            "run_command": self.run_command,
        }
        handler = handlers.get(name)
        if handler is None:
            raise ToolError(
                f"unknown tool {name!r}; available: {', '.join(sorted(handlers))}"
            )
        allowed = {
            "read_file": {"path", "start", "end"},
            "write_file": {"path", "content"},
            "list_files": {"pattern"},
            "search": {"pattern", "glob"},
            "run_command": {"command", "timeout"},
        }[name]
        extra = set(arguments) - allowed
        if extra:
            raise ToolError(
                f"unknown arguments for {name}: {sorted(extra)}; allowed: "
                f"{sorted(allowed)}"
            )

        started = time.perf_counter()
        target = _audit_target(name, arguments)
        try:
            result = handler(**arguments)
        except ToolError as exc:
            self._audit(name, False, target, started, str(exc))
            raise
        self._audit(name, result.ok, target, started)
        return result


def _audit_target(name: str, arguments: dict) -> str:
    """What the audit line records: a path, a command, a pattern or a length."""
    for key in ("path", "query", "command", "pattern"):
        value = arguments.get(key)
        if isinstance(value, str) and value:
            return value
    content = arguments.get("content")
    if isinstance(content, str):
        return f"<{len(content)} chars>"
    return ""


def _line_number(value: object, default: int, label: str) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ToolError(f"{label} must be a positive integer line number")
    return value


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[{len(text) - limit} characters truncated]"
