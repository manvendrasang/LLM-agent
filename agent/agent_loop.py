"""A small coding loop: one JSON action per turn, tools in between.

The protocol has two lanes. A host that supports native tool calling gets the
tool schemas in the request and answers with ``tool_calls``; a host that does
not (or a small model that ignores the lane) answers with one JSON object in
prose, which ``parse_action`` reads. Both end in the same tool dispatch, so the
loop stays testable without a server and works with either server build.

The loop is also the answer to a small context window: instead of pasting the
repository into the prompt, the model asks for the file it needs and the
observed output is the only thing that grows the transcript.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from agent.config import flag as config_flag
from agent.config import load_config
from agent.config import string_list as config_strings
from agent.llm_client import LLMClientError, LocalLLMClient
from agent.providers import add_provider_argument, provider_from_args
from agent.reliability import (
    CancellationToken,
    CancelledError,
    Deadline,
    DeadlineExceeded,
    RetryPolicy,
    RetryingClient,
)
from agent.security import AuditLog, Policy
from agent.task_store import TaskStore
from agent.trace import Tracer
from agent.tools import (
    SEARCH_REPO_SPEC,
    TOOL_SPECS,
    ToolError,
    ToolResult,
    Workspace,
    format_tools,
    tool_schemas,
)

DEFAULT_MAX_STEPS = 8
DEFAULT_OBSERVATION_CHARS = 4000
DEFAULT_MAX_CONTEXT_CHARS = 24_000

# A task that names a file is asking about that file: an answer written without
# opening anything is a guess, and this model guesses confidently.
FILE_MENTION = re.compile(
    r"\b[\w./-]+\.(?:py|pyi|js|jsx|ts|tsx|json|md|rst|txt|toml|ini|cfg|yaml|yml|"
    r"sh|go|rs|java|kt|c|cc|cpp|h|hpp|sql|html|css)\b"
)
# Claims that a test run happened, matched only to check that one did.
TEST_CLAIM = re.compile(
    r"\b(?:all\s+)?tests?\s+(?:now\s+)?(?:pass(?:ed|es)?|succeed(?:ed|s)?|"
    r"are\s+green)\b|\bran\s+(?:the\s+)?tests?\b|\btest\s+suite\s+"
    r"pass(?:ed|es)?\b",
    re.IGNORECASE,
)
# Text that meant to be a tool call, even when it failed to parse as JSON.
TOOL_KEY = re.compile(r'"(?:tool|arguments)"\s*:')

# The line of a failing command worth leading with.
ERROR_LINE = re.compile(r"\b[A-Za-z_][\w.]*(?:Error|Exception)\b|\bERROR:|\bFAILED\b")
TEST_COMMAND = re.compile(
    r"\b(?:pytest|unittest|tox|nox|npm\s+(?:run\s+)?test|yarn\s+test|"
    r"go\s+test|cargo\s+test|make\s+(?:test|check))\b",
    re.IGNORECASE,
)
# Claims that a change was made. A small model narrates the edit it meant to
# make, and without this the loop reads that story as a finished task.
EDIT_CLAIM = re.compile(
    r"\b(?:I|we)\s+(?:have\s+|just\s+)?(?:added|implemented|created|wrote|edited|"
    r"updated|modified|changed|removed|renamed|fixed|patched)\b"
    r"|\b(?:has|have)\s+been\s+(?:added|implemented|created|updated|modified|"
    r"fixed)\b"
    r"|(?:^|[.!?]\s+)(?:added|updated|fixed|implemented|created|wrote|modified|"
    r"removed|renamed|changed|patched)\b",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """\
You are a coding agent working inside one repository. You change code by
calling tools, not by describing changes.

Reply with exactly one JSON object and nothing else.

To use a tool:
{"tool": "read_file", "arguments": {"path": "path/to/file.py"}}

When the task is done:
{"final": "what you changed and why, in a sentence or two"}

Rules:
- Read a file before you rewrite it; never invent file contents.
- After editing code, run the tests with run_command.
- If a tool fails, read its error and adjust; do not repeat the same call.
- Keep every reply to one JSON object.

Tools:
{tools}
"""


@dataclass(frozen=True)
class AgentStep:
    index: int
    kind: str  # "tool", "invalid", "final"
    tool: str | None
    arguments: dict
    ok: bool
    output: str
    reply: str


@dataclass(frozen=True)
class AgentResult:
    answer: str
    steps: tuple[AgentStep, ...]
    completed: bool
    verified: bool | None = None
    verify_output: str = ""
    total_ms: float = 0.0
    tokens: int = 0

    @property
    def tools_used(self) -> tuple[str, ...]:
        return tuple(
            step.tool for step in self.steps if step.kind == "tool" and step.tool
        )


@dataclass(frozen=True)
class Action:
    kind: str  # "tool", "final", "invalid"
    tool: str | None = None
    arguments: dict = field(default_factory=dict)
    text: str = ""
    reason: str = ""


def _balanced_object(text: str) -> str | None:
    """The first complete top-level ``{...}`` in ``text``, braces in strings safe."""
    start = text.find("{")
    while start != -1:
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
                    return text[start:position + 1]
        start = text.find("{", start + 1)
    return None


def parse_action(reply: str) -> Action:
    """Read one action from a model reply, tolerating fences and chatter."""
    if not isinstance(reply, str):
        return Action("invalid", reason="reply is not text")

    stripped = reply.strip()
    candidates: list[str] = []
    if "```" in stripped:
        for block in stripped.split("```")[1::2]:
            body = block.split("\n", 1)
            fenced = body[1] if len(body) == 2 else ""
            if fenced.strip():
                candidates.append(fenced.strip())
    balanced = _balanced_object(stripped)
    if balanced:
        candidates.append(balanced)
    candidates.append(stripped)

    object_seen = False
    for candidate in candidates:
        try:
            data: Any = json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        object_seen = True
        if "final" in data:
            final = data["final"]
            if isinstance(final, str) and final.strip():
                return Action("final", text=final.strip())
            return Action("invalid", reason="'final' must be a non-empty string")
        if "tool" in data:
            tool = data["tool"]
            arguments = data.get("arguments", {})
            if not isinstance(tool, str) or not tool.strip():
                return Action("invalid", reason="'tool' must be a non-empty string")
            if not isinstance(arguments, dict):
                return Action(
                    "invalid", reason="'arguments' must be a JSON object"
                )
            return Action("tool", tool=tool.strip(), arguments=dict(arguments))
        if "name" in data:
            # The shape a model trained on native tools emits when the host
            # templates the tools but does not parse the reply: a function name
            # and its arguments, without the "tool" key this protocol uses.
            name = data["name"]
            arguments = data.get("arguments", {})
            if (
                isinstance(name, str)
                and name.strip()
                and isinstance(arguments, dict)
            ):
                return Action("tool", tool=name.strip(), arguments=dict(arguments))

    if object_seen:
        return Action(
            "invalid", reason="JSON object needs a 'tool' or a 'final' key"
        )
    if TOOL_KEY.search(stripped):
        # A tool call that did not parse is not an answer. Treating it as one
        # ended runs with a write that was never made; say what is wrong and
        # let the model retry with valid JSON.
        return Action(
            "invalid",
            reason="the tool call is not valid JSON (check quoting and escaping)",
        )
    # Plain prose is a final answer: the model ignored the protocol, but
    # failing the run over formatting would be worse than reading it.
    return Action("final", text=stripped)


def _accepts_tools(client: Any) -> bool:
    """Whether this client can be asked for native tool calls."""
    try:
        parameters = inspect.signature(client.chat).parameters
    except (TypeError, ValueError):
        return False
    return "tools" in parameters


def _observation(label: str, result: ToolResult, limit: int) -> str:
    status = "ok" if result.ok else "error"
    return f"{label} -> {status}\n{_clip(result.output, limit)}"


def _first_error_line(output: str) -> str:
    """The line a human would read first: an error, else the first content."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in lines:
        if ERROR_LINE.search(line):
            return line
    return lines[0] if lines else "(no output)"


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n...[{len(text) - limit} characters truncated]"


def _step_payload(step: AgentStep) -> dict[str, Any]:
    return {
        "index": step.index,
        "kind": step.kind,
        "tool": step.tool,
        "arguments": step.arguments,
        "ok": step.ok,
        "output": step.output,
        "reply": step.reply,
    }


def _step_from_payload(raw: object) -> AgentStep | None:
    if not isinstance(raw, dict):
        return None
    try:
        index = raw["index"]
        kind = raw["kind"]
        ok = raw["ok"]
        if isinstance(index, bool) or not isinstance(index, int):
            return None
        if not isinstance(kind, str) or not isinstance(ok, bool):
            return None
        arguments = raw.get("arguments", {})
        if not isinstance(arguments, dict):
            return None
        tool = raw.get("tool")
        if tool is not None and not isinstance(tool, str):
            return None
        return AgentStep(
            index=index,
            kind=kind,
            tool=tool,
            arguments=arguments,
            ok=ok,
            output=str(raw.get("output", "")),
            reply=str(raw.get("reply", "")),
        )
    except (KeyError, TypeError, ValueError):
        return None


def _steps_from(raw: object) -> tuple[AgentStep, ...]:
    if not isinstance(raw, list):
        return ()
    steps = [_step_from_payload(item) for item in raw]
    return tuple(step for step in steps if step is not None)


def _messages_from(raw: object) -> list[dict[str, Any]] | None:
    """A checkpoint transcript, or None when it is not usable."""
    if not isinstance(raw, list) or len(raw) < 2:
        return None
    messages: list[dict[str, Any]] = []
    for message in raw:
        if not isinstance(message, dict):
            return None
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "user", "assistant", "tool"} or not isinstance(
            content, str
        ):
            return None
        restored: dict[str, Any] = {"role": role, "content": content}
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            restored["tool_calls"] = calls
        call_id = message.get("tool_call_id")
        if isinstance(call_id, str):
            restored["tool_call_id"] = call_id
        messages.append(restored)
    return messages


class CodingAgent:
    """Drive a model through tool calls until it answers or runs out of steps."""

    def __init__(
        self,
        workspace: Workspace,
        client: LocalLLMClient,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int | None = 42,
        system_prompt: str = SYSTEM_PROMPT,
        observation_chars: int = DEFAULT_OBSERVATION_CHARS,
        max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS,
        verify: str | None = None,
        verify_attempts: int = 1,
        retriever: Any | None = None,
        retrieval_limit: int = 4,
        store: TaskStore | None = None,
        task_id: str | None = None,
        trace: Tracer | None = None,
        deadline: Deadline | None = None,
        cancel: CancellationToken | None = None,
        tool_runner: Callable[[str, dict], ToolResult] | None = None,
        answer_checks: Sequence[Callable[..., str | None]] | None = None,
        on_step: Callable[[AgentStep], None] | None = None,
        observation_format: Callable[[str, ToolResult], str] | None = None,
        final_nudge: str | None = None,
        max_invalid: int | None = None,
    ) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        if observation_chars < 1 or max_context_chars < 1:
            raise ValueError("observation and context limits must be positive")
        if verify_attempts < 0:
            raise ValueError("verify_attempts must not be negative")
        if verify is not None and not verify.strip():
            raise ValueError("verify must be a non-empty command or None")

        self.workspace = workspace
        self.client = client
        self.max_steps = max_steps
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.system_prompt = system_prompt
        self.observation_chars = observation_chars
        self.max_context_chars = max_context_chars
        self.verify = verify
        self.verify_attempts = verify_attempts
        self.retriever = retriever
        self.retrieval_limit = retrieval_limit
        if (store is None) != (task_id is None):
            raise ValueError("store and task_id must be given together")
        self.store = store
        self.task_id = task_id
        if trace is not None and not isinstance(trace, Tracer):
            raise ValueError("trace must be a Tracer or None")
        self.trace = trace
        self.deadline = deadline
        self.cancel = cancel
        # Extension points: the harness runs this same loop for one specialist
        # step, with its own tool registry, prompt and answer checks.
        if tool_runner is not None and not callable(tool_runner):
            raise ValueError("tool_runner must be callable or None")
        if on_step is not None and not callable(on_step):
            raise ValueError("on_step must be callable or None")
        if observation_format is not None and not callable(observation_format):
            raise ValueError("observation_format must be callable or None")
        if final_nudge is not None and (not isinstance(final_nudge, str) or not final_nudge.strip()):
            raise ValueError("final_nudge must be a non-empty string or None")
        if max_invalid is not None and (isinstance(max_invalid, bool) or not isinstance(max_invalid, int) or max_invalid < 1):
            raise ValueError("max_invalid must be a positive integer or None")
        self.tool_runner = tool_runner
        self.answer_checks = tuple(
            self.ANSWER_CHECKS if answer_checks is None else answer_checks
        )
        self.on_step = on_step
        self.observation_format = observation_format
        self.final_nudge = final_nudge
        self.max_invalid = max_invalid
        # A native ``tool_calls`` reply is used when the host can be asked for
        # one; an answer in prose falls back to the JSON text protocol.
        self.native_tools = _accepts_tools(client)

    # -- prompt --------------------------------------------------------

    def _system(self) -> str:
        specs = TOOL_SPECS
        if self.retriever is not None:
            specs = specs + (SEARCH_REPO_SPEC,)
        # ``str.replace`` rather than ``format``: the protocol in the prompt is
        # full of JSON braces, and a custom prompt must not have to escape them.
        return self.system_prompt.replace("{tools}", format_tools(specs))

    def _tool_payload(self) -> list[dict[str, Any]]:
        specs = TOOL_SPECS
        if self.retriever is not None:
            specs = specs + (SEARCH_REPO_SPEC,)
        return tool_schemas(specs)

    def _trim(self, messages: list[dict[str, Any]]) -> None:
        """Drop the oldest observation pairs before the transcript overflows.

        Without this the loop walks into the same context ceiling the chat
        client had to solve, and every later request fails at once.
        """
        # messages[0] is the system prompt and messages[1] the task; every
        # later message belongs to one (assistant, observation) pair. Drop the
        # oldest pair whole — cutting single messages left a dangling
        # assistant turn and, once, deleted the task itself.
        while (
            sum(len(message["content"]) for message in messages)
            > self.max_context_chars
            and len(messages) > 5
        ):
            del messages[2:4]

    # -- tools ---------------------------------------------------------

    def _call_tool(self, name: str, arguments: dict) -> ToolResult:
        if self.tool_runner is not None:
            # Delegated dispatch: the harness routes through its registry so a
            # specialist's tool allowlist, argument validation and tracing all
            # still apply.
            try:
                return self.tool_runner(name, arguments)
            except ToolError as exc:
                return ToolResult(False, str(exc), name, arguments)
        if name == "search_repo":
            if self.retriever is None:
                return ToolResult(False, "no repository index is configured")
            query = arguments.get("query")
            if not isinstance(query, str) or not query.strip():
                return ToolResult(False, "query must be a non-empty string")
            try:
                chunks = self.retriever.search(
                    query, limit=self.retrieval_limit
                )
            except Exception as exc:  # noqa: BLE001 - a broken index is an observation
                return ToolResult(False, f"index unavailable: {exc}")
            if not chunks:
                return ToolResult(True, "no excerpts passed the relevance gate")
            body = "\n\n".join(
                f"{chunk.path}:{chunk.start_line}-{chunk.end_line}\n{chunk.text}"
                for chunk in chunks
            )
            return ToolResult(
                True, _clip(body, self.workspace.max_output_chars), "search_repo",
                {"query": query},
            )
        try:
            return self.workspace.call(name, arguments)
        except ToolError as exc:
            return ToolResult(False, str(exc), name, arguments)

    # -- answer guards -------------------------------------------------

    @staticmethod
    def _named_files(task: str) -> tuple[str, ...]:
        """File names the task itself mentions, in order, without duplicates."""
        return tuple(dict.fromkeys(FILE_MENTION.findall(task)))

    @staticmethod
    def _test_run(steps: Sequence[AgentStep]) -> AgentStep | None:
        """The last test command this run actually executed, if any."""
        for step in reversed(list(steps)):
            if step.kind != "tool" or step.tool != "run_command":
                continue
            command = step.arguments.get("command")
            if isinstance(command, str) and TEST_COMMAND.search(command):
                return step
        return None

    @staticmethod
    def _written_paths(steps: Sequence[AgentStep]) -> frozenset[str]:
        """Files this run actually wrote, as the answer would name them."""
        return frozenset(
            path.removeprefix("./")
            for step in steps
            if step.kind == "tool" and step.ok and step.tool == "write_file"
            for path in (step.arguments.get("path"),)
            if isinstance(path, str)
        )

    def _unopened_files(
        self, answer: str, task: str, steps: Sequence[AgentStep]
    ) -> str | None:
        """An answer about a named file, written without opening anything."""
        if any(step.kind == "tool" and step.ok for step in steps):
            return None
        # Only files that are actually there: a task that names a file to
        # create is not asking anyone to read it first.
        named = tuple(
            name
            for name in self._named_files(task)
            if (self.workspace.root / name).is_file()
        )
        if not named:
            return None
        return (
            "You answered without calling a tool, but the task names "
            f"{', '.join(named)}. Read it with read_file first, then "
            'reply with {"final": "..."}.'
        )

    def _unsupported_edit(
        self, answer: str, task: str, steps: Sequence[AgentStep]
    ) -> str | None:
        """An answer claiming a change that no write to that file produced."""
        if not EDIT_CLAIM.search(answer):
            return None
        written = self._written_paths(steps)
        claimed = tuple(
            dict.fromkeys(
                name.removeprefix("./") for name in self._named_files(answer)
            )
        )
        if not claimed:
            # The claim names nothing, so any write is evidence enough.
            if written:
                return None
            return (
                "Your answer says a file was changed, but no write_file call "
                "succeeded in this session. Nothing has been edited yet: make "
                'the change with write_file, then reply with {"final": "..."}.'
            )
        if any(name in written for name in claimed):
            return None
        return (
            "Your answer says " + ", ".join(claimed) + " was changed, but "
            "write_file never updated "
            + ("it" if len(claimed) == 1 else "any of them")
            + ". A write to another file is not that edit: change "
            + ", ".join(claimed)
            + ', then reply with {"final": "..."}.'
        )

    def _unsupported_test_claim(
        self, answer: str, task: str, steps: Sequence[AgentStep]
    ) -> str | None:
        """An answer reporting tests that were not run, or that failed."""
        if self.verify is not None:
            # Verification runs the tests for real and names the first error
            # when they fail, which is a better correction than refusing the
            # answer: refusing it left the model repeating the same claim until
            # the run ran out of turns, without ever seeing what broke.
            return None
        if not TEST_CLAIM.search(answer):
            return None
        run = self._test_run(steps)
        if run is None:
            return (
                "Your answer reports a test run, but no test command was "
                "run in this session. Run one with run_command, or remove "
                'the claim and reply with {"final": "..."}.'
            )
        if not run.ok:
            return (
                "Your answer reports passing tests, but the last test "
                f"command failed:\n{_clip(run.output, 600)}\n"
                "Fix the cause, or drop the claim and say what actually "
                'happened, then reply with {"final": "..."}.'
            )
        return None

    # One table of checks, run in order; the first objection is what the model
    # is told. Adding a guard means adding a method and one entry here.
    ANSWER_CHECKS = (_unopened_files, _unsupported_edit, _unsupported_test_claim)

    def _answer_objection(
        self, answer: str, task: str, steps: Sequence[AgentStep]
    ) -> str | None:
        """The first reason this final answer cannot be taken yet, or None."""
        for check in self.answer_checks:
            objection = check(self, answer, task, steps)
            if objection is not None:
                return objection
        return None

    # -- loop ----------------------------------------------------------

    def _step_seen(self, step: AgentStep) -> None:
        """Tell an observer about one step as it happens, never after the fact."""
        if self.on_step is not None:
            try:
                self.on_step(step)
            except Exception:  # noqa: BLE001 - a broken viewer must not stop a run
                pass

    def _checkpoint(
        self,
        messages: Sequence[dict[str, Any]],
        steps: Sequence[AgentStep],
        *,
        stage: str,
        answer: str = "",
        verified: bool | None = None,
        verify_output: str = "",
        attempts: int = 0,
        completed: bool = False,
    ) -> None:
        if self.store is None:
            return
        self.store.save_checkpoint(
            self.task_id,
            {
                "stage": stage,
                "messages": list(messages),
                "steps": [_step_payload(step) for step in steps],
                "answer": answer,
                "verified": verified,
                "verify_output": verify_output,
                "attempts": attempts,
                "completed": completed,
            },
        )

    def run(self, task: str | None = None) -> AgentResult:
        if task is not None and (not isinstance(task, str) or not task.strip()):
            raise ValueError("task must be a non-empty string")
        if self.store is None and task is None:
            raise ValueError("task must be a non-empty string")

        started = time.perf_counter()
        messages: list[dict[str, Any]] | None = None
        steps: list[AgentStep] = []
        answer = ""
        completed = False
        verified: bool | None = None
        verify_output = ""
        attempts = self.verify_attempts
        # A corrected reply is a turn, not a step. Each step buys one extra
        # reply, so a model that keeps answering without doing the work ends
        # unfinished instead of being taken at its word, and the run always
        # terminates without capping how often a correction may be given.
        max_turns = 2 * self.max_steps
        turns = 0
        tokens = 0
        invalid = 0
        nudged = False
        # Offer native tools on the first turn, and keep offering them only if
        # the host answered with a tool call: a host that templates the schemas
        # into the prompt but answers in prose is following the text protocol,
        # and a second copy of the tools only confuses it.
        native_offered = self.native_tools
        # Successful identical calls since the last write. A write clears it:
        # after an edit, reading the same file again is the point, not a loop.
        ran: dict[tuple[str, str], int] = {}

        if self.store is not None:
            record = self.store.get_task(self.task_id)
            if record is None:
                raise KeyError(f"task not found: {self.task_id}")
            saved = record.checkpoint if isinstance(record.checkpoint, dict) else {}
            task = record.description if task is None else task.strip()

            if saved.get("stage") == "done":
                # A finished task is returned as stored: re-running it would
                # redo work the checkpoint already records.
                return AgentResult(
                    answer=str(saved.get("answer", "")),
                    steps=_steps_from(saved.get("steps")),
                    completed=bool(saved.get("completed")),
                    verified=(
                        saved.get("verified")
                        if isinstance(saved.get("verified"), bool)
                        else None
                    ),
                    verify_output=str(saved.get("verify_output", "")),
                    total_ms=(time.perf_counter() - started) * 1000.0,
                )

            resumed = _messages_from(saved.get("messages"))
            if resumed is not None:
                # Resume mid-loop: the transcript, the steps already taken and
                # the verification attempts left are what an interrupted run
                # would otherwise lose.
                messages = resumed
                steps = list(_steps_from(saved.get("steps")))
                saved_attempts = saved.get("attempts")
                if isinstance(saved_attempts, int) and not isinstance(
                    saved_attempts, bool
                ):
                    attempts = max(saved_attempts, 0)

            self.store.update_status(self.task_id, "running")

        assert task is not None
        if messages is None:
            messages = [
                {"role": "system", "content": self._system()},
                {"role": "user", "content": task.strip()},
            ]

        if self.trace is not None:
            self.trace.event("run_start", task_chars=len(task), max_steps=self.max_steps)

        while len(steps) < self.max_steps and turns < max_turns:
            turns += 1
            index = len(steps)
            try:
                if self.cancel is not None:
                    self.cancel.check()
                if self.deadline is not None:
                    self.deadline.check()
                # The harness counts model turns, not tool calls, and asks for
                # a final answer on the last one. Say it once, right before the
                # model would otherwise call another tool.
                if (
                    self.final_nudge
                    and not nudged
                    and len(steps) == self.max_steps - 1
                ):
                    messages.append({"role": "user", "content": self.final_nudge})
                    nudged = True
                span = (
                    self.trace.span("model_call", index=index)
                    if self.trace is not None
                    else nullcontext()
                )
                with span:
                    native: dict[str, Any] = {}
                    if native_offered:
                        native = {
                            "tools": self._tool_payload(),
                            "tool_choice": "auto",
                        }
                    response = self.client.chat(
                        messages,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        seed=self.seed,
                        **native,
                    )
            except (CancelledError, DeadlineExceeded):
                # Caller-initiated stop: keep the checkpoint so the run can be
                # resumed, then let the caller see why it stopped.
                if self.store is not None:
                    self._checkpoint(messages, steps, stage="loop", attempts=attempts)
                    self.store.update_status(
                        self.task_id, "failed", error="cancelled"
                    )
                raise
            except LLMClientError as exc:
                if self.store is not None:
                    # A stored run reports the failure like TaskRunner does; the
                    # checkpoint is already written, so calling run() again
                    # resumes at the step that never finished. The failed
                    # request is not a step: it consumed nothing the model
                    # produced, so the resume re-issues it at the same index.
                    self._checkpoint(messages, steps, stage="loop", attempts=attempts)
                    self.store.update_status(
                        self.task_id, "failed", error=str(exc)
                    )
                    raise
                steps.append(
                    AgentStep(index, "invalid", None, {}, False, str(exc), "")
                )
                break

            tokens += int(getattr(response, "prompt_tokens", 0) or 0)
            tokens += int(getattr(response, "completion_tokens", 0) or 0)
            # Scripted clients and a text-only host may not carry the field at
            # all; an absent one is the same as an empty reply.
            tool_calls = tuple(getattr(response, "tool_calls", ()) or ())
            if native_offered and not tool_calls:
                native_offered = False

            if tool_calls:
                # A native tool-calling host answered in the wire format: run
                # every call it asked for, then send each result back keyed by
                # its id, which is what the chat template expects.
                messages.append(
                    {
                        "role": "assistant",
                        "content": response.text or "",
                        "tool_calls": [
                            {
                                "id": call.id,
                                "type": "function",
                                "function": {
                                    "name": call.name,
                                    "arguments": json.dumps(call.arguments),
                                },
                            }
                            for call in response.tool_calls
                        ],
                    }
                )
                for call in tool_calls:
                    result = self._call_tool(call.name, call.arguments)
                    step = AgentStep(
                        len(steps),
                        "tool",
                        call.name,
                        call.arguments,
                        result.ok,
                        _clip(result.output, self.observation_chars),
                        response.text,
                    )
                    steps.append(step)
                    self._step_seen(step)
                    if result.ok and call.name == "write_file":
                        ran.clear()
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": _clip(
                                result.output, self.observation_chars
                            ),
                        }
                    )
                    if len(steps) >= self.max_steps:
                        break
                self._trim(messages)
                self._checkpoint(messages, steps, stage="loop", attempts=attempts)
                continue

            action = parse_action(response.text)
            if action.kind == "tool":
                assert action.tool is not None
                signature = (
                    action.tool,
                    json.dumps(action.arguments, sort_keys=True, default=str),
                )
                if signature in ran:
                    # The same call, with nothing changed in between: its
                    # answer is already in the transcript, and a small model
                    # will otherwise read or test the same thing until the step
                    # limit hits. This is a turn, not a step, so the turn budget
                    # is what stops a model that will not stop asking.
                    messages.append(
                        {"role": "assistant", "content": response.text}
                    )
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"You already called {action.tool} with these "
                                "arguments and nothing has changed since. Its "
                                "output is in the transcript above: act on it, "
                                "or, if the work is done, reply now with "
                                '{"final": "..."} instead of repeating the call.'
                            ),
                        }
                    )
                    self._trim(messages)
                    self._checkpoint(
                        messages, steps, stage="loop", attempts=attempts
                    )
                    continue
                tool_span = (
                    self.trace.span("tool_call", tool=action.tool)
                    if self.trace is not None
                    else nullcontext()
                )
                with tool_span:
                    result = self._call_tool(action.tool, action.arguments)
                step = AgentStep(
                    index,
                    "tool",
                    action.tool,
                    action.arguments,
                    result.ok,
                    _clip(result.output, self.observation_chars),
                    response.text,
                )
                steps.append(step)
                self._step_seen(step)
                if result.ok and action.tool == "write_file":
                    ran.clear()
                if result.ok:
                    ran[signature] = index
                messages.append(
                    {"role": "assistant", "content": response.text}
                )
                observation = (
                    self.observation_format(action.tool, result)
                    if self.observation_format is not None
                    else _observation(action.tool, result, self.observation_chars)
                )
                messages.append({"role": "user", "content": observation})
                self._trim(messages)
                self._checkpoint(messages, steps, stage="loop", attempts=attempts)
                continue

            if action.kind == "invalid":
                invalid += 1
                bad = AgentStep(
                    index, "invalid", None, {}, False, action.reason,
                    response.text,
                )
                steps.append(bad)
                self._step_seen(bad)
                messages.append(
                    {"role": "assistant", "content": response.text}
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "That reply was not a valid action: "
                            f"{action.reason}. Reply with one JSON object, "
                            "with double-quoted strings and escaped newlines."
                        ),
                    }
                )
                self._trim(messages)
                self._checkpoint(messages, steps, stage="loop", attempts=attempts)
                if self.max_invalid is not None and invalid >= self.max_invalid:
                    break
                continue

            answer = action.text
            objection = self._answer_objection(answer, task, steps)
            if objection is not None:
                # Not an answer yet: say what is missing and give the model
                # another turn. The turn budget, not a cap on corrections,
                # keeps this terminating; a model that keeps insisting ends
                # the run unfinished rather than being believed.
                messages.append({"role": "assistant", "content": response.text})
                messages.append({"role": "user", "content": objection})
                self._trim(messages)
                self._checkpoint(messages, steps, stage="loop", attempts=attempts)
                continue
            final_step = AgentStep(
                index, "final", None, {}, True, action.text, response.text
            )
            steps.append(final_step)
            self._step_seen(final_step)
            if self.verify is None:
                completed = True
                break

            outcome = self._call_tool(
                "run_command", {"command": self.verify}
            )
            verify_output = outcome.output
            if self.trace is not None:
                self.trace.event("verify", ok=outcome.ok, command=self.verify)
            if outcome.ok:
                verified = True
                completed = True
                break
            verified = False
            if attempts <= 0:
                break
            attempts -= 1
            wrote = any(
                step.kind == "tool" and step.ok and step.tool == "write_file"
                for step in steps
            )
            if wrote:
                origin = (
                    "A file was written this session, but the change does not "
                    "pass verification."
                )
            else:
                origin = (
                    "No file has been changed in this session: the task is "
                    "still unimplemented, so no answer about the code can be "
                    "right yet."
                )
            messages.append({"role": "assistant", "content": response.text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Verification failed with `{self.verify}`.\n"
                        f"First error: {_first_error_line(outcome.output)}\n"
                        f"{origin}\n"
                        "Fix the cause with write_file, then reply with a "
                        "final JSON object."
                    ),
                }
            )
            self._trim(messages)
            self._checkpoint(
                messages, steps, stage="loop", attempts=attempts
            )

        result = AgentResult(
            answer=answer,
            steps=tuple(steps),
            completed=completed,
            verified=verified,
            verify_output=verify_output,
            total_ms=(time.perf_counter() - started) * 1000.0,
            tokens=tokens,
        )
        if self.store is not None:
            # Only a completed run is final. A run that stopped at the step
            # limit, or with verification attempts left, stays at stage "loop"
            # so calling run() again continues it instead of replaying a dead
            # end from its checkpoint.
            self._checkpoint(
                messages,
                steps,
                stage="done" if completed else "loop",
                answer=answer,
                verified=verified,
                verify_output=verify_output,
                attempts=attempts,
                completed=completed,
            )
            if completed:
                self.store.update_status(self.task_id, "completed", result=answer)
            else:
                if verified is False:
                    reason = f"verification failed: {self.verify}"
                elif len(steps) >= self.max_steps:
                    reason = f"step limit reached ({self.max_steps})"
                elif turns >= max_turns:
                    reason = f"turn limit reached ({max_turns})"
                else:
                    reason = "no final answer"
                self.store.update_status(self.task_id, "failed", error=reason)
        if self.trace is not None:
            self.trace.event(
                "run_end",
                completed=completed,
                steps=len(steps),
                tools=len(result.tools_used),
                total_ms=round(result.total_ms, 1),
            )
        return result


def _parse_args(
    argv: Sequence[str] | None, config: dict[str, Any] | None = None
) -> argparse.Namespace:
    config = config or {}
    parser = argparse.ArgumentParser(
        prog="python -m agent.agent_loop",
        description="Let the local model edit a repository through tools.",
    )
    parser.add_argument(
        "--config", default=None, metavar="PATH",
        help="JSON defaults file (default: $LLM_AGENT_CONFIG or ./agent.json)",
    )
    parser.add_argument(
        "task",
        nargs="?",
        help="what the agent should do (omitted when resuming with --task-id)",
    )
    parser.add_argument(
        "--root", default=config.get("root", "."), help="workspace directory"
    )
    parser.add_argument("--base-url", default=config.get("base_url"))
    parser.add_argument("--model", default=config.get("model"))
    parser.add_argument("--timeout", type=float, default=config.get("timeout", 120.0))
    add_provider_argument(parser, config.get("provider", "local"))
    parser.add_argument(
        "--max-steps", type=int,
        default=config.get("max_steps", DEFAULT_MAX_STEPS),
    )
    parser.add_argument("--max-tokens", type=int, default=config.get("max_tokens", 512))
    parser.add_argument(
        "--temperature", type=float, default=config.get("temperature", 0.0)
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--verify",
        default=config.get("verify"),
        metavar="COMMAND",
        help="command run after the final answer; a failure is fed back "
        "(e.g. 'make test')",
    )
    parser.add_argument(
        "--verify-attempts", type=int, default=1, metavar="N",
        help="how many times a failed verification is fed back (default 1)",
    )
    parser.add_argument(
        "--repo-index", default=None, metavar="DB",
        help="expose search_repo over this index",
    )
    parser.add_argument("--retrieval-limit", type=int, default=4)
    parser.add_argument(
        "--trace", default=config.get("trace"), metavar="PATH",
        help="write a JSONL trace of model calls, tools and verification",
    )
    parser.add_argument(
        "--retries", type=int, default=0, metavar="N",
        help="extra attempts per model call (default 0: never retry)",
    )
    parser.add_argument(
        "--deadline", type=float, default=None, metavar="SECONDS",
        help="stop the run after this many seconds",
    )
    parser.add_argument(
        "--audit", default=config.get("audit"), metavar="PATH",
        help="append one JSON line per tool call",
    )
    parser.add_argument(
        "--read-only", action="store_true",
        default=bool(config.get("read_only", False)),
        help="refuse writes and non-git commands",
    )
    parser.add_argument(
        "--allow-write", action="append", metavar="GLOB",
        default=list(config_strings(config, "allow_write")) or None,
        help="only allow writes matching this glob (repeatable)",
    )
    parser.add_argument(
        "--deny", action="append", metavar="GLOB",
        default=list(config_strings(config, "deny")) or None,
        help="refuse paths matching this glob (repeatable)",
    )
    parser.add_argument(
        "--allow-program", action="append", metavar="NAME",
        default=list(config_strings(config, "allow_programs")) or None,
        help="also allow this command program (repeatable)",
    )
    parser.add_argument(
        "--db", default=config.get("db"), metavar="PATH",
        help="task store database; the run is checkpointed and resumable",
    )
    parser.add_argument(
        "--task-id", default=None,
        help="resume this stored task (created from the task text if omitted)",
    )
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    *,
    client: LocalLLMClient | None = None,
) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        config = load_config(config_flag(raw_argv))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args = _parse_args(argv, config)
    if client is None:
        client = provider_from_args(args)

    try:
        if args.retries < 0:
            raise ValueError("--retries must not be negative")
        policy = Policy(
            read_only=args.read_only,
            write_globs=(
                tuple(args.allow_write)
                if args.allow_write
                else Policy().write_globs
            ),
            deny_globs=tuple(args.deny or ()),
            extra_programs=tuple(args.allow_program or ()),
        )
        workspace = Workspace(
            args.root,
            policy=policy,
            audit=AuditLog(args.audit) if args.audit else None,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    deadline = None
    if args.deadline is not None:
        try:
            deadline = Deadline(args.deadline)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    if args.retries:
        client = RetryingClient(
            client, RetryPolicy(max_attempts=args.retries + 1), deadline=deadline
        )

    retriever = None
    if args.repo_index is not None:
        from agent.repo_index import IndexUnavailableError, open_index

        try:
            retriever = open_index(args.repo_index)
        except IndexUnavailableError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    store = None
    task_id = None
    if args.db is not None:
        store = TaskStore(args.db)
        if args.task_id is not None:
            record = store.get_task(args.task_id)
            if record is None:
                print(f"error: no task with id {args.task_id}", file=sys.stderr)
                return 2
            task_id = record.task_id
        else:
            if not args.task:
                print(
                    "error: a task description is required to create a task",
                    file=sys.stderr,
                )
                return 2
            task_id = store.create_task(args.task).task_id
    elif args.task is None:
        print("error: a task description is required", file=sys.stderr)
        return 2

    try:
        agent = CodingAgent(
            workspace,
            client,
            max_steps=args.max_steps,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            seed=args.seed,
            verify=args.verify,
            verify_attempts=args.verify_attempts,
            retriever=retriever,
            retrieval_limit=args.retrieval_limit,
            store=store,
            task_id=task_id,
            trace=Tracer(args.trace) if args.trace else None,
            deadline=deadline,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        result = agent.run(args.task)
    except (LLMClientError, CancelledError, DeadlineExceeded) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if task_id is not None:
            print(
                f"checkpoint kept; resume with: --db ... --task-id {task_id}",
                file=sys.stderr,
            )
        return 1
    for step in result.steps:
        if step.kind == "tool":
            mark = "ok" if step.ok else "error"
            print(
                f"[{step.index}] {step.tool}({json.dumps(step.arguments)}) "
                f"-> {mark} ({len(step.output)} chars)"
            )
        elif step.kind == "invalid":
            print(f"[{step.index}] invalid reply: {step.output}")
    print()
    print(result.answer or "(no final answer)")
    if args.verify is not None:
        state = "passed" if result.verified else "failed"
        print(f"\nverification {state}: {args.verify}")
    print(
        f"\nsteps={len(result.steps)} tools={len(result.tools_used)} "
        f"completed={result.completed} total_ms={result.total_ms:.0f}"
    )
    if task_id is not None:
        print(f"task_id={task_id}")
    return 0 if result.completed else 1


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
