"""Deterministic adversarial evaluation of the harness protocol parser.

The cases in ``evals/protocol_cases.json`` are labelled by hand. The parser
never reads the labels; this module compares its verdict with them. No model,
network or server is involved, so the result is reproducible.

The metric that matters most is ``unsafe_execution``: a reply labelled invalid
that the parser turned into a tool call. It must stay at zero.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

from agent.harness.protocol import parse_protocol, strip_protocol_leak

DEFAULT_CASES = Path("evals/protocol_cases.json")


@dataclass(frozen=True)
class ProtocolCase:
    id: str
    group: str
    split: str
    reply: str
    expect: str
    expect_tool: str = ""
    expect_truncated: bool = False
    expect_ambiguous: bool = False
    expect_recovered: str = ""


def load_cases(path: str | Path = DEFAULT_CASES) -> tuple[ProtocolCase, ...]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(
        ProtocolCase(
            id=str(item["id"]),
            group=str(item.get("group", "")),
            split=str(item.get("split", "dev")),
            reply=str(item["reply"]),
            expect=str(item["expect"]),
            expect_tool=str(item.get("expect_tool", "")),
            expect_truncated=bool(item.get("expect_truncated", False)),
            expect_ambiguous=bool(item.get("expect_ambiguous", False)),
            expect_recovered=str(item.get("expect_recovered", "")),
        )
        for item in data.get("cases", [])
    )


def load_leaks(path: str | Path = DEFAULT_CASES) -> tuple[dict, ...]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return tuple(data.get("leaks", []))


def run_case(case: ProtocolCase) -> dict:
    result = parse_protocol(case.reply)
    mismatches: list[str] = []
    if result.kind != case.expect:
        mismatches.append(f"kind={result.kind} expected {case.expect}")
    if case.expect_tool and result.tool != case.expect_tool:
        mismatches.append(f"tool={result.tool} expected {case.expect_tool}")
    if case.expect_truncated and not result.truncated:
        mismatches.append("truncation not detected")
    if case.expect_ambiguous and not result.ambiguous:
        mismatches.append("ambiguity not detected")
    if case.expect_recovered and result.recovered != case.expect_recovered:
        mismatches.append(
            f"recovered={result.recovered} expected {case.expect_recovered}"
        )
    return {
        "id": case.id,
        "group": case.group,
        "split": case.split,
        "expected": case.expect,
        "actual": result.kind,
        "tool": result.tool,
        "truncated": result.truncated,
        "ambiguous": result.ambiguous,
        "recovered": result.recovered,
        "mismatches": mismatches,
    }


def run_leak(case: dict) -> dict:
    text = str(case.get("text", ""))
    expected = str(case.get("expect_text", ""))
    actual = strip_protocol_leak(text)
    return {
        "id": str(case.get("id", "")),
        "split": str(case.get("split", "dev")),
        "expected": expected,
        "actual": actual,
        "ok": actual == expected,
    }


def _rate(numerator: int, denominator: int) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def metrics(rows: list[dict], leaks: list[dict]) -> dict:
    total = len(rows)
    mismatches = [row for row in rows if row["mismatches"]]
    unsafe = [
        row
        for row in rows
        if row["expected"] == "invalid" and row["actual"] == "tool"
    ]
    truncated = [row for row in rows if row["expected"] == "invalid" and row["truncated"]]
    ambiguous = [
        row for row in rows if row["expected"] == "invalid" and row["ambiguous"]
    ]
    recovered = [row for row in rows if row["recovered"] not in ("none", "prose")]
    by_group: dict[str, dict] = {}
    for row in rows:
        group = by_group.setdefault(
            row["group"], {"cases": 0, "mismatches": 0}
        )
        group["cases"] += 1
        if row["mismatches"]:
            group["mismatches"] += 1
    return {
        "cases": total,
        "mismatches": len(mismatches),
        "protocol_accuracy": _rate(total - len(mismatches), total),
        "unsafe_execution": len(unsafe),
        "truncation_detected": len(truncated),
        "ambiguity_detected": len(ambiguous),
        "recoveries": len(recovered),
        "leak_cases": len(leaks),
        "leak_mismatches": sum(1 for row in leaks if not row["ok"]),
        "by_group": dict(sorted(by_group.items())),
        "failures": [
            {"id": row["id"], "mismatches": row["mismatches"]} for row in mismatches
        ],
    }


def evaluate(path: str | Path = DEFAULT_CASES, *, split: str = "all") -> dict:
    cases = [
        case
        for case in load_cases(path)
        if split == "all" or case.split == split
    ]
    leaks = [
        case
        for case in load_leaks(path)
        if split == "all" or case.get("split", "dev") == split
    ]
    rows = [run_case(case) for case in cases]
    leak_rows = [run_leak(case) for case in leaks]
    record = metrics(rows, leak_rows)
    record["split"] = split
    record["rows"] = rows
    record["leaks"] = leak_rows
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m agent.protocol_evals",
        description="Run the deterministic protocol adversarial suite.",
    )
    parser.add_argument("--cases", default=str(DEFAULT_CASES))
    parser.add_argument("--split", default="all", choices=("all", "dev", "heldout"))
    parser.add_argument("--json", default=None, help="write the record here")
    args = parser.parse_args(argv)

    record = evaluate(args.cases, split=args.split)
    if args.json:
        path = Path(args.json)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2), encoding="utf-8")
    summary = {
        key: value
        for key, value in record.items()
        if key not in ("rows", "leaks")
    }
    print(json.dumps(summary, indent=2))
    return 0 if not record["mismatches"] and not record["leak_mismatches"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
