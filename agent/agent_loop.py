"""A small coding loop: one JSON action per turn, tools in between.

The protocol is deliberately not OpenAI tool-calling. A 3B local model follows
an explicit "reply with one JSON object" instruction more reliably than it emits
a valid tool_calls block, and a text protocol keeps the transcript testable
without a server. Each turn the model either calls a tool or declares a final
answer; the observation is appended and the loop continues until one of them
ends it, ``max_steps`` runs out, or verification fails too often.

The loop is also the answer to a small context window: instead of pasting the
repository into the prompt, the model asks for the file it needs and the
observed output is the only thing that grows the transcript.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Sequence

from agent.llm_client import LLMClientError, LocalLLMClient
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
)

DEFAULT_MAX_STEPS = 8
DEFAULT_OBSERVATION_CHARS = 4000
DEFAULT_MAX_CONTEXT_CHARS = 24_000

SYSTEM_PROMPT = """\
You are a coding agent working inside one repository. You change code by
calling tools, not by describing changes.

Reply with exactly one JSON object and nothing else.

To use a tool:
{"tool": "read_file", "arguments": {"path": "agent/chat.py"}}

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

    if object_seen:
        return Action(
            "invalid", reason="JSON object needs a 'tool' or a 'final' key"
        )
    # Plain prose is a final answer: the model ignored the protocol, but
    # failing the run over formatting would be worse than reading it.
    return Action("final", text=stripped)


def _observation(label: str, result: ToolResult, limit: int) -> str:
    status = "ok" if result.ok else "error"
    return f"{label} -> {status}\n{_clip(result.output, limit)}"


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


def _messages_from(raw: object) -> list[dict[str, str]] | None:
    """A checkpoint transcript, or None when it is not usable."""
    if not isinstance(raw, list) or len(raw) < 2:
        return None
    messages: list[dict[str, str]] = []
    for message in raw:
        if not isinstance(message, dict):
            return None
        role = message.get("role")
        content = message.get("content")
        if role not in {"system", "user", "assistant"} or not isinstance(content, str):
            return None
        messages.append({"role": role, "content": content})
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

    # -- prompt --------------------------------------------------------

    def _system(self) -> str:
        specs = TOOL_SPECS
        if self.retriever is not None:
            specs = specs + (SEARCH_REPO_SPEC,)
        # ``str.replace`` rather than ``format``: the protocol in the prompt is
        # full of JSON braces, and a custom prompt must not have to escape them.
        return self.system_prompt.replace("{tools}", format_tools(specs))

    def _trim(self, messages: list[dict[str, str]]) -> None:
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

    # -- loop ----------------------------------------------------------

    def _checkpoint(
        self,
        messages: Sequence[dict[str, str]],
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
        messages: list[dict[str, str]] | None = None
        steps: list[AgentStep] = []
        answer = ""
        completed = False
        verified: bool | None = None
        verify_output = ""
        attempts = self.verify_attempts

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

        for index in range(len(steps), self.max_steps):
            try:
                if self.cancel is not None:
                    self.cancel.check()
                if self.deadline is not None:
                    self.deadline.check()
                span = (
                    self.trace.span("model_call", index=index)
                    if self.trace is not None
                    else nullcontext()
                )
                with span:
                    response = self.client.chat(
                        messages,
                        temperature=self.temperature,
                        max_tokens=self.max_tokens,
                        seed=self.seed,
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

            action = parse_action(response.text)
            if action.kind == "tool":
                assert action.tool is not None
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
                messages.append(
                    {"role": "assistant", "content": response.text}
                )
                messages.append(
                    {
                        "role": "user",
                        "content": _observation(
                            action.tool, result, self.observation_chars
                        ),
                    }
                )
                self._trim(messages)
                self._checkpoint(messages, steps, stage="loop", attempts=attempts)
                continue

            if action.kind == "invalid":
                steps.append(
                    AgentStep(
                        index, "invalid", None, {}, False, action.reason,
                        response.text,
                    )
                )
                messages.append(
                    {"role": "assistant", "content": response.text}
                )
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "That reply was not a valid action: "
                            f"{action.reason}. Reply with one JSON object."
                        ),
                    }
                )
                self._trim(messages)
                self._checkpoint(messages, steps, stage="loop", attempts=attempts)
                continue

            answer = action.text
            steps.append(
                AgentStep(index, "final", None, {}, True, action.text, response.text)
            )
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
            messages.append({"role": "assistant", "content": response.text})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Verification failed with `{self.verify}`:\n"
                        f"{_clip(outcome.output, self.observation_chars)}\n"
                        "Fix the cause, then reply with a final JSON object."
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


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m agent.agent_loop",
        description="Let the local model edit a repository through tools.",
    )
    parser.add_argument(
        "task",
        nargs="?",
        help="what the agent should do (omitted when resuming with --task-id)",
    )
    parser.add_argument("--root", default=".", help="workspace directory")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-steps", type=int, default=DEFAULT_MAX_STEPS)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--verify",
        default=None,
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
        "--trace", default=None, metavar="PATH",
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
        "--audit", default=None, metavar="PATH",
        help="append one JSON line per tool call",
    )
    parser.add_argument(
        "--read-only", action="store_true",
        help="refuse writes and non-git commands",
    )
    parser.add_argument(
        "--allow-write", action="append", default=None, metavar="GLOB",
        help="only allow writes matching this glob (repeatable)",
    )
    parser.add_argument(
        "--deny", action="append", default=None, metavar="GLOB",
        help="refuse paths matching this glob (repeatable)",
    )
    parser.add_argument(
        "--db", default=None, metavar="PATH",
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
    args = _parse_args(argv)
    if client is None:
        client = LocalLLMClient(
            base_url=args.base_url,
            model=args.model,
            timeout_seconds=args.timeout,
        )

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
