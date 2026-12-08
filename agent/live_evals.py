"""Live evals: a few real tasks handed to the real model.

The offline suite (``agent.agent_evals``) proves the harness works with canned
replies. This one answers the other question — does the loop actually get work
done with the model that ships with the project? Each case seeds a throwaway
workspace with a small repository, runs ``CodingAgent`` against a live
``llama-server``, and then checks the outcome the way a user would: do the tests
pass, is the right edit on disk, does the answer contain the fact.

Four cases is deliberately small. It is a smoke test of the loop end to end, not
a benchmark: every run prints pass rate, steps, tool calls and wall time, so the
numbers are comparable across models and prompt changes.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from agent.agent_loop import CodingAgent
from agent.benchmark import (
    build_record,
    decoding_record,
    file_version,
    git_state,
    model_record,
    write_record,
)
from agent.llm_client import LLMClientError, LocalLLMClient
from agent.providers import add_provider_argument, provider_from_args
from agent.tools import Workspace

DEFAULT_CASES_PATH = "evals/agent_live_cases.json"
DEFAULT_MAX_TOKENS = 384

CASE_FIELDS = {
    "id",
    "task",
    "files",
    "max_steps",
    "verify",
    "expect_files",
    "expect_answer_contains",
    "expect_completed",
    "expect_verified",
}


@dataclass(frozen=True)
class LiveCase:
    id: str
    task: str
    files: dict[str, str]
    max_steps: int = 8
    verify: str | None = None
    expect_files: dict[str, str] = None  # type: ignore[assignment]
    expect_answer_contains: tuple[str, ...] = ()
    expect_completed: bool = True
    expect_verified: bool | None = None

    def __post_init__(self) -> None:
        if self.expect_files is None:
            object.__setattr__(self, "expect_files", {})


@dataclass(frozen=True)
class LiveOutcome:
    case: LiveCase
    failures: tuple[str, ...]
    steps: int
    tools: tuple[str, ...]
    completed: bool
    verified: bool | None
    wall_ms: float
    answer: str
    # The step budget the run had, so the report shows how much headroom was
    # left rather than only what was spent.
    budget: int = 0
    # The decoding settings this case actually ran at, recorded per case so a
    # record can never disagree with the run that produced it.
    temperature: float = 0.0
    seed: int | None = None
    max_tokens: int = DEFAULT_MAX_TOKENS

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


def parse_case(raw: object) -> LiveCase:
    if not isinstance(raw, dict):
        raise ValueError("each live case must be a JSON object")
    unknown = set(raw) - CASE_FIELDS
    if unknown:
        raise ValueError(f"unknown live case fields: {sorted(unknown)}")

    case_id = raw.get("id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("each live case needs a non-empty 'id'")
    task = raw.get("task")
    if not isinstance(task, str) or not task.strip():
        raise ValueError(f"case {case_id!r}: task must be a non-empty string")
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

    return LiveCase(
        id=case_id,
        task=task,
        files=_string_map(raw, "files", case_id),
        max_steps=max_steps,
        verify=verify,
        expect_files=_string_map(raw, "expect_files", case_id),
        expect_answer_contains=_strings(raw, "expect_answer_contains", case_id),
        expect_completed=completed,
        expect_verified=verified,
    )


def load_cases(path: str | Path) -> list[LiveCase]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = raw.get("cases")
    if not isinstance(raw, list) or not raw:
        raise ValueError("case file must contain a non-empty list of cases")
    cases = [parse_case(item) for item in raw]
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate live case id")
    return cases


def run_case(
    case: LiveCase,
    client: Any,
    *,
    max_steps: int | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    temperature: float = 0.0,
    seed: int | None = 42,
) -> LiveOutcome:
    """Run one case against ``client`` and check the workspace it leaves."""
    failures: list[str] = []
    started = time.perf_counter()
    with tempfile.TemporaryDirectory() as temp_dir:
        root = Path(temp_dir)
        for name, content in case.files.items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")

        budget = case.max_steps if max_steps is None else max_steps
        agent = CodingAgent(
            Workspace(root),
            client,
            max_steps=budget,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            verify=case.verify,
        )
        result = agent.run(case.task)
        wall_ms = (time.perf_counter() - started) * 1000.0

        if result.completed != case.expect_completed:
            failures.append(
                f"completed={result.completed}, expected {case.expect_completed}"
            )
        if case.expect_verified is not None and result.verified != case.expect_verified:
            failures.append(
                f"verified={result.verified}, expected {case.expect_verified}"
            )
        for name, needle in case.expect_files.items():
            target = root / name
            if not target.exists():
                failures.append(f"expected file {name!r} was not written")
            elif needle not in target.read_text(encoding="utf-8"):
                failures.append(f"{name!r} does not contain {needle!r}")
        for needle in case.expect_answer_contains:
            if needle.lower() not in result.answer.lower():
                failures.append(f"answer is missing {needle!r}")

    return LiveOutcome(
        case=case,
        failures=tuple(failures),
        steps=len(result.steps),
        tools=result.tools_used,
        completed=result.completed,
        verified=result.verified,
        wall_ms=wall_ms,
        answer=result.answer,
        budget=budget,
        temperature=temperature,
        seed=seed,
        max_tokens=max_tokens,
    )


def format_outcomes(outcomes: Sequence[LiveOutcome]) -> str:
    lines: list[str] = []
    for outcome in outcomes:
        mark = "PASS" if outcome.passed else "FAIL"
        tools = ", ".join(outcome.tools) or "-"
        budget = f"/{outcome.budget}" if outcome.budget else ""
        lines.append(
            f"{mark}  {outcome.case.id:<24} steps={outcome.steps}{budget} "
            f"tools={len(outcome.tools)} {outcome.wall_ms / 1000:5.1f}s  {tools}"
        )
        for failure in outcome.failures:
            lines.append(f"      - {failure}")
        if not outcome.passed:
            flat = " ".join(outcome.answer.split())
            lines.append(f"      answer: {flat[:400]}")

    passed = sum(1 for outcome in outcomes if outcome.passed)
    total = len(outcomes)
    steps = statistics.fmean([outcome.steps for outcome in outcomes])
    tools = statistics.fmean([len(outcome.tools) for outcome in outcomes])
    p50 = statistics.median([outcome.wall_ms for outcome in outcomes])
    wall = sum(outcome.wall_ms for outcome in outcomes)
    lines.append("")
    lines.append(
        f"live agent cases {total} | passed {passed} "
        f"({passed / total * 100:.0f}%) | failed {total - passed}"
    )
    lines.append(
        f"steps mean {steps:.1f} | tool calls mean {tools:.1f} | "
        f"p50 {p50 / 1000:.1f} s | wall {wall / 1000:.1f} s"
    )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent.live_evals",
        description="Run a few real coding tasks against a running model.",
    )
    parser.add_argument("--cases", default=DEFAULT_CASES_PATH)
    parser.add_argument("--only", default=None, metavar="ID")
    parser.add_argument(
        "--max-steps", type=int, default=None,
        help="override the per-case step limit",
    )
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument(
        "--repeat", type=int, default=1, metavar="N",
        help="run every case N times, for a stability read (default 1)",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.0,
        help="sampling temperature sent with every request (default 0.0)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help=(
            "sampling seed sent with every request, so two runs are "
            "directly comparable (default: 42)"
        ),
    )
    parser.add_argument(
        "--results", default=None, metavar="PATH",
        help=(
            "write a machine-readable run record (provenance, per-case rows "
            "and aggregates) to this JSON file"
        ),
    )
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--timeout", type=float, default=180.0)
    add_provider_argument(parser)
    args = parser.parse_args(argv)

    try:
        cases = load_cases(args.cases)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.only is not None:
        cases = [case for case in cases if case.id == args.only]
        if not cases:
            print(f"error: no live case with id {args.only!r}", file=sys.stderr)
            return 2

    if args.repeat < 1:
        print("error: --repeat must be at least 1", file=sys.stderr)
        return 2

    client = provider_from_args(args)
    try:
        # A server that is not there fails every case in milliseconds with an
        # empty answer; that is a broken harness, not a model result.
        client.models(timeout=2.0)
    except (LLMClientError, OSError) as exc:
        print(
            f"error: no model answered on {getattr(client, 'base_url', '')} "
            f"({exc}); start llama-server first",
            file=sys.stderr,
        )
        return 2

    print(
        f"run: commit {(git_state().get('commit') or 'unknown')[:8]} | "
        f"dataset {Path(args.cases).name} "
        f"sha256:{(file_version(args.cases).get('sha256') or 'unknown')[:12]} | "
        f"tasks {len(cases)} | executions {len(cases) * args.repeat}"
    )
    print(
        f"decoding: temperature {args.temperature} | seed {args.seed} | "
        f"max_tokens {args.max_tokens}"
    )
    print()

    outcomes = []
    for _ in range(args.repeat):
        for case in cases:
            try:
                outcome = run_case(
                    case,
                    client,
                    max_steps=args.max_steps,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    seed=args.seed,
                )
            except LLMClientError as exc:
                print(
                    f"error: {case.id}: model call failed ({exc})",
                    file=sys.stderr,
                )
                return 2
            outcomes.append(outcome)
            # The per-case block, failures and answer included: a live failure
            # is diagnosed from the log, not from a re-run.
            print(format_outcomes([outcome]).split("\n\n", 1)[0], flush=True)

    print()
    print(format_outcomes(outcomes).split("\n\n", 1)[1])

    if args.results is not None:
        unique = len({outcome.case.id for outcome in outcomes})
        passed = sum(1 for outcome in outcomes if outcome.passed)
        record = build_record(
            suite="live-agent-evals",
            dataset=args.cases,
            cases=[
                {
                    "id": outcome.case.id,
                    "execution": index // max(len(cases), 1),
                    "passed": outcome.passed,
                    "completed": outcome.completed,
                    "verified": outcome.verified,
                    "steps": outcome.steps,
                    "budget": outcome.budget,
                    "tool_calls": len(outcome.tools),
                    "wall_ms": round(outcome.wall_ms, 1),
                    "failures": list(outcome.failures),
                    "answer": outcome.answer,
                }
                for index, outcome in enumerate(outcomes)
            ],
            decoding=decoding_record(
                temperature=args.temperature,
                seed=args.seed,
                max_tokens=args.max_tokens,
                max_steps=args.max_steps,
            ),
            model=model_record(client),
            aggregate={
                "unique_cases": unique,
                "executions": len(outcomes),
                "passed": passed,
                "failed": len(outcomes) - passed,
                "pass_rate": passed / len(outcomes) if outcomes else 0.0,
                "steps_mean": statistics.fmean(o.steps for o in outcomes),
                "tool_calls_mean": statistics.fmean(
                    len(o.tools) for o in outcomes
                ),
                "p50_ms": statistics.median(o.wall_ms for o in outcomes),
                "wall_ms": round(sum(o.wall_ms for o in outcomes), 1),
            },
            notes=(
                "unique_cases is the number of distinct tasks; executions "
                "counts every repeated run (--repeat)."
            ),
        )
        print(f"results: {write_record(args.results, record)}")
    return 0 if all(outcome.passed for outcome in outcomes) else 1


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
