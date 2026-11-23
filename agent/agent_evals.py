"""Scripted, offline evals for the coding loop.

The live suite measures the model against a running server. This one measures
the harness: a canned model reply sequence drives real tools in a temporary
workspace, and the checks assert what happened on disk and in the transcript.
That makes tool use, error recovery and the verification pass testable in CI
without a GPU, and it pins the behaviour that must not drift when the prompt or
the tool protocol changes.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from agent.agent_loop import CodingAgent
from agent.llm_client import LLMResponse
from agent.tools import Workspace

DEFAULT_CASES_PATH = "evals/agent_cases.json"

CASE_FIELDS = {
    "id",
    "task",
    "files",
    "replies",
    "max_steps",
    "verify",
    "expect_files",
    "expect_tools",
    "expect_failed_tools",
    "expect_answer_contains",
    "expect_completed",
    "expect_verified",
}


class ScriptedClient:
    """One canned reply per request; no network, no model."""

    def __init__(self, replies: Sequence[str], *, default: str | None = None):
        self.replies = list(replies)
        self.default = default or (self.replies[-1] if self.replies else "{}")
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages, *, temperature=0.0, max_tokens=256, seed=None):
        self.calls.append([dict(message) for message in messages])
        index = len(self.calls) - 1
        text = self.replies[index] if index < len(self.replies) else self.default
        return LLMResponse(
            text=text,
            model="scripted",
            prompt_tokens=None,
            completion_tokens=None,
            total_tokens=None,
            latency_seconds=0.0,
        )


@dataclass(frozen=True)
class AgentCase:
    id: str
    task: str
    files: dict[str, str]
    replies: tuple[str, ...]
    max_steps: int = 8
    verify: str | None = None
    expect_files: dict[str, str] = None  # type: ignore[assignment]
    expect_tools: tuple[str, ...] = ()
    expect_failed_tools: tuple[str, ...] = ()
    expect_answer_contains: tuple[str, ...] = ()
    expect_completed: bool = True
    expect_verified: bool | None = None

    def __post_init__(self):
        if self.expect_files is None:
            object.__setattr__(self, "expect_files", {})


@dataclass(frozen=True)
class CaseOutcome:
    case: AgentCase
    failures: tuple[str, ...]
    tools: tuple[str, ...]
    completed: bool
    verified: bool | None

    @property
    def passed(self) -> bool:
        return not self.failures


def _strings(raw: dict, key: str, case_id: str) -> tuple[str, ...]:
    value = raw.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"case {case_id!r}: {key} must be a list of strings")
    return tuple(value)


def _string_map(raw: dict, key: str, case_id: str) -> dict[str, str]:
    value = raw.get(key, {})
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        raise ValueError(f"case {case_id!r}: {key} must be a string map")
    return dict(value)


def parse_case(raw: object) -> AgentCase:
    if not isinstance(raw, dict):
        raise ValueError("each agent case must be a JSON object")
    unknown = set(raw) - CASE_FIELDS
    if unknown:
        raise ValueError(f"unknown agent case fields: {sorted(unknown)}")

    case_id = raw.get("id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("each agent case needs a non-empty 'id'")
    task = raw.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError(f"case {case_id!r}: task must be a non-empty string")
    replies = raw.get("replies")
    if not isinstance(replies, list) or not replies or not all(
        isinstance(reply, str) for reply in replies
    ):
        raise ValueError(f"case {case_id!r}: replies must be a non-empty list")
    max_steps = raw.get("max_steps", 8)
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError(f"case {case_id!r}: max_steps must be a positive integer")
    verify = raw.get("verify")
    if verify is not None and (not isinstance(verify, str) or not verify.strip()):
        raise ValueError(f"case {case_id!r}: verify must be a command or omitted")
    completed = raw.get("expect_completed", True)
    if not isinstance(completed, bool):
        raise ValueError(f"case {case_id!r}: expect_completed must be a boolean")
    verified = raw.get("expect_verified")
    if verified is not None and not isinstance(verified, bool):
        raise ValueError(f"case {case_id!r}: expect_verified must be a boolean")

    return AgentCase(
        id=case_id,
        task=task,
        files=_string_map(raw, "files", case_id),
        replies=tuple(replies),
        max_steps=max_steps,
        verify=verify,
        expect_files=_string_map(raw, "expect_files", case_id),
        expect_tools=_strings(raw, "expect_tools", case_id),
        expect_failed_tools=_strings(raw, "expect_failed_tools", case_id),
        expect_answer_contains=_strings(raw, "expect_answer_contains", case_id),
        expect_completed=completed,
        expect_verified=verified,
    )


def load_cases(path: str | Path) -> list[AgentCase]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("cases")
    if not isinstance(raw, list) or not raw:
        raise ValueError("case file must contain a non-empty list of cases")
    cases = [parse_case(item) for item in raw]
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate agent case id")
    return cases


def run_case(case: AgentCase) -> CaseOutcome:
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        for name, content in case.files.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        client = ScriptedClient(case.replies)
        agent = CodingAgent(
            Workspace(root),
            client,
            max_steps=case.max_steps,
            verify=case.verify,
        )
        result = agent.run(case.task)

        if result.completed != case.expect_completed:
            failures.append(
                f"completed={result.completed}, expected {case.expect_completed}"
            )
        if case.expect_verified is not None and result.verified != case.expect_verified:
            failures.append(
                f"verified={result.verified}, expected {case.expect_verified}"
            )
        for tool in case.expect_tools:
            if tool not in result.tools_used:
                failures.append(f"tool {tool!r} was not used")
        for tool in case.expect_failed_tools:
            failed = [
                step for step in result.steps
                if step.kind == "tool" and step.tool == tool and not step.ok
            ]
            if not failed:
                failures.append(f"tool {tool!r} never failed as expected")
        for name, needle in case.expect_files.items():
            target = root / name
            if not target.exists():
                failures.append(f"expected file {name!r} was not written")
            elif needle not in target.read_text(encoding="utf-8"):
                failures.append(f"{name!r} does not contain {needle!r}")
        for needle in case.expect_answer_contains:
            if needle.lower() not in result.answer.lower():
                failures.append(f"answer is missing {needle!r}")

    return CaseOutcome(
        case=case,
        failures=tuple(failures),
        tools=result.tools_used,
        completed=result.completed,
        verified=result.verified,
    )


def format_outcomes(outcomes: Sequence[CaseOutcome]) -> str:
    lines: list[str] = []
    for outcome in outcomes:
        mark = "PASS" if outcome.passed else "FAIL"
        lines.append(f"{mark}  {outcome.case.id:<28} {', '.join(outcome.tools) or '-'}")
        for failure in outcome.failures:
            lines.append(f"      - {failure}")
    passed = sum(1 for outcome in outcomes if outcome.passed)
    lines.append("")
    lines.append(f"agent cases {len(outcomes)} | passed {passed} | "
                 f"failed {len(outcomes) - passed}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent.agent_evals",
        description="Run the offline, scripted coding-agent cases.",
    )
    parser.add_argument("--cases", default=DEFAULT_CASES_PATH)
    parser.add_argument("--only", default=None, metavar="ID")
    args = parser.parse_args(argv)

    try:
        cases = load_cases(args.cases)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.only is not None:
        cases = [case for case in cases if case.id == args.only]
        if not cases:
            print(f"error: no agent case with id {args.only!r}", file=sys.stderr)
            return 2

    outcomes = [run_case(case) for case in cases]
    print(format_outcomes(outcomes))
    return 0 if all(outcome.passed for outcome in outcomes) else 1


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
