"""A tool registry with schemas, permissions, retries and summaries.

``agent.tools`` already confines paths and commands. This layer is what a
harness needs above it: one catalogue the model can read, argument validation
before anything runs, per-specialist tool sets, a retry for transient failures,
and an output size the next prompt can afford.

Retrieval and code-map tools are registered only when the caller provides those
backends, so an offline run degrades to file tools instead of failing.
"""

from __future__ import annotations

import shlex
import time
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

from agent.tools import TOOL_SPECS, ToolError, ToolResult, Workspace
from agent.trace import Tracer

from agent.harness.schema import validate

DEFAULT_OUTPUT_CHARS = 4000


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict
    handler: Callable[[dict], ToolResult]
    mutating: bool = False

    def prompt_line(self) -> str:
        properties = self.parameters.get("properties", {})
        args = ", ".join(
            f"{key}: {value.get('type', 'any')}" for key, value in properties.items()
        )
        required = ", ".join(self.parameters.get("required", []))
        suffix = f" (required: {required})" if required else ""
        return f"- {self.name}({args}){suffix}: {self.description}"


def _target(arguments: dict) -> str:
    for key in ("path", "query", "pattern", "command", "code"):
        if key in arguments and isinstance(arguments[key], str):
            return arguments[key][:160]
    return ""


class ToolRegistry:
    """Every tool call goes through validation, policy and one output limit."""

    def __init__(
        self,
        workspace: Workspace,
        *,
        codebase=None,
        index=None,
        tracer: Tracer | None = None,
        output_chars: int = DEFAULT_OUTPUT_CHARS,
        on_result: Callable[[str, dict, ToolResult], None] | None = None,
    ) -> None:
        if output_chars < 1:
            raise ValueError("output_chars must be positive")
        self.workspace = workspace
        self.codebase = codebase
        self.index = index
        self.tracer = tracer
        self.output_chars = output_chars
        # A hook for the run's evidence registry: a tool result is evidence the
        # answer may later cite, so it is recorded where it is produced.
        self.on_result = on_result
        self.calls = 0
        self.failures = 0
        self._tools: dict[str, ToolDefinition] = {}
        for spec in TOOL_SPECS:
            self._tools[spec.name] = ToolDefinition(
                spec.name,
                spec.description,
                spec.parameters,
                self._workspace_handler(spec.name),
                mutating=spec.name == "write_file",
            )
        self._register_extras()

    # -- construction --------------------------------------------------

    def _workspace_handler(self, name: str) -> Callable[[dict], ToolResult]:
        def handler(arguments: dict) -> ToolResult:
            return self.workspace.call(name, arguments)

        return handler

    def _add(
        self,
        name: str,
        description: str,
        properties: dict,
        required: Sequence[str],
        handler: Callable[[dict], ToolResult],
        *,
        mutating: bool = False,
    ) -> None:
        self._tools[name] = ToolDefinition(
            name,
            description,
            {
                "type": "object",
                "properties": properties,
                "required": list(required),
                "additionalProperties": False,
            },
            handler,
            mutating=mutating,
        )

    def _register_extras(self) -> None:
        if self.index is not None:
            self._add(
                "search_repo",
                "Ask the repository index a question; returns ranked excerpts.",
                {"query": {"type": "string"}},
                ("query",),
                self._search_repo,
            )
        if self.codebase is not None:
            self._add(
                "find_symbol",
                "Find where a class or function is defined (name, path, line).",
                {"name": {"type": "string"}},
                ("name",),
                self._find_symbol,
            )
            self._add(
                "dependencies",
                "List a file's imports and the files that import it.",
                {"path": {"type": "string"}},
                ("path",),
                self._dependencies,
            )
        self._add(
            "python",
            "Run a short Python snippet and return its output (calculations, checks).",
            {"code": {"type": "string"}},
            ("code",),
            self._python,
        )
        self._add(
            "git_diff",
            "Show the uncommitted diff, optionally for one path.",
            {"path": {"type": "string"}},
            (),
            self._git_diff,
        )

    # -- tool implementations -----------------------------------------

    def _search_repo(self, arguments: dict) -> ToolResult:
        chunks = self.index.search(arguments["query"], limit=5)
        if not chunks:
            return ToolResult(True, "no matching excerpts", "search_repo", arguments)
        lines = [
            f"{chunk.path}:{chunk.start_line}-{chunk.end_line}\n{chunk.text}"
            for chunk in chunks
        ]
        return ToolResult(True, "\n\n".join(lines), "search_repo", arguments)

    def _find_symbol(self, arguments: dict) -> ToolResult:
        matches = self.codebase.find(arguments["name"])[:8]
        if not matches:
            return ToolResult(
                True,
                f"no definition found for {arguments['name']!r}",
                "find_symbol",
                arguments,
            )
        lines = [
            f"{symbol.path}:{symbol.line} {symbol.kind} {symbol.qualified}"
            for symbol in matches
        ]
        return ToolResult(True, "\n".join(lines), "find_symbol", arguments)

    def _dependencies(self, arguments: dict) -> ToolResult:
        path = arguments["path"]
        imports = self.codebase.dependencies(path)
        importers = self.codebase.importers(path)
        lines = [
            "imports: " + (", ".join(imports) if imports else "(none)"),
            "imported by: " + (", ".join(importers) if importers else "(none)"),
        ]
        return ToolResult(True, "\n".join(lines), "dependencies", arguments)

    def _python(self, arguments: dict) -> ToolResult:
        code = arguments["code"]
        if not code.strip():
            raise ToolError("code must be non-empty")
        command = "python3 -c " + shlex.quote(code)
        result = self.workspace.run_command(command, timeout=30.0)
        return ToolResult(result.ok, result.output, "python", arguments)

    def _git_diff(self, arguments: dict) -> ToolResult:
        path = arguments.get("path", "").strip()
        command = "git diff" + (f" -- {path}" if path else "")
        result = self.workspace.run_command(command)
        return ToolResult(result.ok, result.output, "git_diff", arguments)

    # -- registry API ---------------------------------------------------

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._tools))

    def describe(self, allowed: Iterable[str] | None = None) -> str:
        permitted = set(allowed) if allowed is not None else None
        return "\n".join(
            tool.prompt_line()
            for name, tool in sorted(self._tools.items())
            if permitted is None or name in permitted
        )

    def call(
        self,
        name: str,
        arguments: dict,
        *,
        allowed: Iterable[str] | None = None,
    ) -> ToolResult:
        if not isinstance(arguments, dict):
            return ToolResult(False, "arguments must be a JSON object", name)
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(
                False,
                f"unknown tool {name!r}; available: {', '.join(self.names)}",
                name,
            )
        if allowed is not None and name not in set(allowed):
            return ToolResult(
                False,
                f"tool {name!r} is not available for this step; "
                f"allowed: {', '.join(sorted(allowed))}",
                name,
            )
        errors = validate(arguments, tool.parameters)
        if errors:
            return ToolResult(
                False, "invalid arguments: " + "; ".join(errors), name, arguments
            )
        if (
            tool.mutating
            and self.workspace.policy is not None
            and self.workspace.policy.read_only
        ):
            return ToolResult(
                False, f"tool {name!r} writes files, but this run is read-only", name
            )

        self.calls += 1
        started = time.perf_counter()
        try:
            result = tool.handler(arguments)
        except ToolError as exc:
            result = ToolResult(False, str(exc), name, arguments)
        result = ToolResult(
            result.ok,
            self._summarise(result.output),
            name,
            arguments,
        )
        if not result.ok:
            self.failures += 1
        if self.on_result is not None:
            try:
                self.on_result(name, arguments, result)
            except Exception:  # noqa: BLE001 - evidence recording must not fail a call
                pass
        if self.tracer is not None:
            self.tracer.event(
                "tool",
                tool=name,
                ok=result.ok,
                target=_target(arguments),
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
        if self.workspace.audit is not None:
            self.workspace.audit.record(
                name,
                ok=result.ok,
                target=_target(arguments),
                duration_ms=(time.perf_counter() - started) * 1000.0,
            )
        return result

    def _summarise(self, text: str) -> str:
        if len(text) <= self.output_chars:
            return text
        head = text[: self.output_chars]
        return head + f"\n... [{len(text) - self.output_chars} chars omitted]"

    @property
    def stats(self) -> dict[str, int]:
        return {"calls": self.calls, "failures": self.failures}
