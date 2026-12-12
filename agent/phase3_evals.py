"""Scripted pipeline comparison for Phase 3.

This is **not** a live model measurement. The inference server was unavailable,
so every reply is scripted and the correctness of each deliverable is known by
construction. What it measures is the pipeline: model calls, tokens, protocol
recovery, leakage, truncation and repair, for four configurations:

A. Phase 2 shape: intermediate steps return a full report, no synthesis.
B. Single final synthesis over compact findings.
C. B plus protocol recovery (a fenced first reply).
D. C plus targeted repair (a failing synthesis, then a corrected answer).

Correctness is checked by comparing the final answer with the known-good
deliverable, not by trusting the harness's own verdict.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

from agent.harness.context import estimate_tokens
from agent.harness.harness import Harness, HarnessConfig
from agent.harness.memory import MemoryStore
from agent.harness.orchestrator import Orchestrator
from agent.tools import Workspace

CONFIGS = (
    "A_phase2_full_report",
    "B_single_synthesis",
    "C_single_synthesis_recovery",
    "D_single_synthesis_recovery_repair",
)

DELIVERABLE = (
    "## Summary\n\n"
    "The project is a small local agent harness. It plans a task, runs "
    "specialist steps and verifies the result before it reports completion.\n\n"
    "## Details\n\n"
    "The demo module defines `helper`, which returns its argument. The harness "
    "keeps evidence ids stable within one run and records a failed check "
    "instead of claiming success."
)

JSON_DELIVERABLE = (
    '{"summary": "small local agent harness", '
    '"modules": ["agent/demo.py"]}'
)

TASKS = (
    {
        "id": "repository-explanation",
        "goal": "Explain the architecture of this repository.",
        "deliverable": DELIVERABLE,
    },
    {
        "id": "architecture-analysis",
        "goal": "Analyse the architecture and identify two reliability risks.",
        "deliverable": DELIVERABLE,
    },
    {
        "id": "debugging",
        "goal": "Fix the failing test in agent/demo.py.",
        "deliverable": DELIVERABLE,
    },
    {
        "id": "code-modification",
        "goal": "Add a --json flag to the command line interface.",
        "deliverable": DELIVERABLE,
    },
    {
        "id": "evidence-review",
        "goal": "Review this code for reliability risks and cite the source.",
        "deliverable": DELIVERABLE,
    },
    {
        "id": "explicit-json",
        "goal": "Return the project summary as JSON.",
        "deliverable": JSON_DELIVERABLE,
    },
)

FINDING = json.dumps(
    {
        "findings": [
            {
                "kind": "observation",
                "claim": "agent/demo.py defines helper.",
                "locations": ["agent/demo.py:1"],
            }
        ],
        "summary": "agent/demo.py defines helper",
    }
)

BAD_SYNTHESIS = (
    "```python\n# agent/demo.py\ndef invented(x):\n    return x\n```"
)


class Scripted:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def chat(self, messages, **kwargs):
        self.calls.append([dict(message) for message in messages])
        item = self.replies.pop(0) if self.replies else '{"final": "done"}'
        if isinstance(item, tuple):
            text, finish = item
        else:
            text, finish = item, "stop"
        # Token counts are estimates from the text, not server usage. They
        # compare prompt and reply size across configurations; they are not a
        # measurement of a real model.
        prompt_tokens = sum(
            estimate_tokens(str(message.get("content", "")))
            for message in messages
        )
        return SimpleNamespace(
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=estimate_tokens(text),
            latency_seconds=0.0,
            finish_reason=finish,
        )


def _replies(config: str, task: dict, steps: int) -> list[str]:
    if config == "A_phase2_full_report":
        return [task["deliverable"]] * steps
    if config == "B_single_synthesis":
        return [FINDING] * steps + [task["deliverable"]]
    if config == "C_single_synthesis_recovery":
        return (
            ["```json\n" + FINDING + "\n```"]
            + [FINDING] * max(0, steps - 1)
            + [task["deliverable"]]
        )
    return (
        ["```json\n" + FINDING + "\n```"]
        + [FINDING] * max(0, steps - 1)
        + [BAD_SYNTHESIS, task["deliverable"]]
    )


def _workspace() -> tuple[tempfile.TemporaryDirectory, Path]:
    directory = tempfile.TemporaryDirectory()
    root = Path(directory.name)
    (root / "agent").mkdir(parents=True, exist_ok=True)
    (root / "agent" / "demo.py").write_text(
        "def helper(x):\n    return x\n", encoding="utf-8"
    )
    (root / "README.md").write_text(
        "# Demo\n\nA small local agent harness.\n", encoding="utf-8"
    )
    return directory, root


def run_task(config: str, task: dict) -> dict:
    directory, root = _workspace()
    try:
        steps = len(Orchestrator().plan(task["goal"]).steps)
        client = Scripted(_replies(config, task, steps))
        harness = Harness(
            client,
            Workspace(root),
            memory=MemoryStore(root / "memory.sqlite3"),
            config=HarnessConfig(
                synthesise=config != "A_phase2_full_report",
                run_tests=False,
                max_steps=1,
            ),
        )
        result = harness.run(task["goal"])
        answer = result.answer.strip()
        correct = answer == task["deliverable"].strip()
        metrics = result.metrics or {}
        return {
            "config": config,
            "task": task["id"],
            "intent": result.intent,
            "planned_steps": steps,
            "model_calls": len(result.model_calls),
            "prompt_tokens": metrics.get("prompt_tokens"),
            "completion_tokens": metrics.get("completion_tokens"),
            "protocol_recoveries": metrics.get("protocol_recoveries", 0),
            "truncated": result.truncated,
            "leaked": answer.startswith("{")
            and ('"final"' in answer or '"tool"' in answer),
            "outcome": result.evaluation.outcome,
            "task_completed": result.completed,
            "requirements_satisfied": sum(
                1
                for item in result.evaluation.requirements
                if item.get("status") == "satisfied"
            ),
            "requirements_total": len(result.evaluation.requirements),
            "repair": dict(result.evaluation.repair),
            "correct": correct,
            "false_completion": result.completed and not correct,
            "false_rejection": correct and not result.completed,
        }
    finally:
        directory.cleanup()


def _aggregate(rows: list[dict]) -> dict:
    def total(key: str) -> int:
        return sum(int(row[key] or 0) for row in rows)

    return {
        "tasks": len(rows),
        "model_calls": total("model_calls"),
        "mean_model_calls": round(total("model_calls") / max(1, len(rows)), 2),
        "prompt_tokens": total("prompt_tokens"),
        "completion_tokens": total("completion_tokens"),
        "protocol_recoveries": total("protocol_recoveries"),
        "truncated": sum(1 for row in rows if row["truncated"]),
        "leaked": sum(1 for row in rows if row["leaked"]),
        "verified": sum(1 for row in rows if row["task_completed"]),
        "correct": sum(1 for row in rows if row["correct"]),
        "false_completion": sum(1 for row in rows if row["false_completion"]),
        "false_rejection": sum(1 for row in rows if row["false_rejection"]),
        "repairs_invoked": sum(
            1 for row in rows if row["repair"].get("invoked")
        ),
        "repairs_accepted": sum(
            1 for row in rows if row["repair"].get("accepted")
        ),
    }


def evaluate() -> dict:
    rows = [run_task(config, task) for config in CONFIGS for task in TASKS]
    by_config = {
        config: _aggregate([row for row in rows if row["config"] == config])
        for config in CONFIGS
    }
    return {
        "kind": "scripted-pipeline-comparison",
        "note": (
            "Not a live model measurement: replies are scripted and correctness "
            "is known by construction. The inference server was unavailable."
        ),
        "configs": list(CONFIGS),
        "tasks": [task["id"] for task in TASKS],
        "by_config": by_config,
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m agent.phase3_evals",
        description="Run the scripted Phase 3 pipeline comparison.",
    )
    parser.add_argument("--json", default=None, help="write the record here")
    args = parser.parse_args(argv)
    record = evaluate()
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(json.dumps(record["by_config"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
