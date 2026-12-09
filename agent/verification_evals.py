"""Offline evaluation of the verifier itself.

Three measurements, kept apart on purpose:

1. the **frozen comparison** -- the Phase 1 verifier and the Phase 2 verifier
   graded against the same six recorded answers, so a change in the score is a
   change in the verifier and not in the model;
2. the **adversarial suite** -- independently labelled cases in
   ``evals/verification_cases.json``, split into a development and a held-out
   half, covering fabricated excerpts, invented symbols, invalid citations,
   contamination, missing deliverables and legitimate answers;
3. **separate metrics** -- false acceptance and false rejection are reported
   next to fabrication recall and precision, and deterministic claim checks are
   reported apart from semantic inference assessment.

The labels live in the fixture file. Nothing here decides what an answer
"should" be: it only compares a verdict with a label that was written by hand.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from agent.harness.answers import answer_issues, plan_answer
from agent.harness.codebase import CodebaseMap
from agent.harness.evidence import EvidenceRegistry
from agent.harness.verify import (
    check_absence_claims,
    check_citations,
    check_code_symbols,
    check_goal_grounding,
    check_test_claims,
    final_report,
    verify_answer,
)

DEFAULT_CASES = "evals/verification_cases.json"
DEFAULT_PHASE1 = "benchmark_results/phase1"
OUTCOMES = ("accept", "reject", "unverified")

CITATION_CATEGORIES = frozenset(
    {"missing-file", "invalid-line-range", "irrelevant-citation", "stale-source",
     "contaminated-source", "source-citations"}
)
EXCERPT_CATEGORIES = frozenset(
    {"invented-excerpt", "invented-symbol", "invented-constant",
     "incorrect-constant-value", "source-excerpts"}
)
SYMBOL_CATEGORIES = frozenset(
    {"invented-symbol", "invented-import", "invented-constant",
     "incorrect-constant-value", "repository-claims"}
)
DELIVERABLE_CATEGORIES = frozenset({"missing-deliverable", "missing-evidence"})


# -- cases -------------------------------------------------------------


@dataclass
class Case:
    id: str
    goal: str
    answer: str
    group: str
    expect: str
    split: str
    labels: tuple[str, ...] = ()
    expect_categories: tuple[str, ...] = ()
    registry: tuple[dict, ...] = ()
    notes: str = ""


def load_cases(path: str | Path) -> list[Case]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = raw.get("cases") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{path} contains no cases")
    cases: list[Case] = []
    seen: set[str] = set()
    for entry in entries:
        case_id = str(entry.get("id", "")).strip()
        if not case_id:
            raise ValueError("every case needs an id")
        if case_id in seen:
            raise ValueError(f"duplicate case id: {case_id}")
        seen.add(case_id)
        expect = str(entry.get("expect", "accept"))
        if expect not in OUTCOMES:
            raise ValueError(f"{case_id}: expect must be one of {OUTCOMES}")
        split = str(entry.get("split", "dev"))
        if split not in ("dev", "heldout"):
            raise ValueError(f"{case_id}: split must be dev or heldout")
        cases.append(
            Case(
                id=case_id,
                goal=str(entry.get("goal", "")).strip(),
                answer=str(entry.get("answer", "")),
                group=str(entry.get("group", "general")),
                expect=expect,
                split=split,
                labels=tuple(entry.get("labels", ())),
                expect_categories=tuple(entry.get("expect_categories", ())),
                registry=tuple(entry.get("registry", ())),
                notes=str(entry.get("notes", "")),
            )
        )
    return cases


# -- one case ----------------------------------------------------------


@dataclass
class CaseResult:
    case: Case
    outcome: str
    categories: tuple[str, ...]
    diagnostics: tuple[dict, ...]
    failed_checks: tuple[str, ...]
    latency_ms: float
    matched: bool
    missing_categories: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "id": self.case.id,
            "group": self.case.group,
            "split": self.case.split,
            "labels": list(self.case.labels),
            "expected": self.case.expect,
            "actual": self.outcome,
            "matched": self.matched,
            "expected_categories": list(self.case.expect_categories),
            "missing_categories": list(self.missing_categories),
            "categories": list(self.categories),
            "failed_checks": list(self.failed_checks),
            "diagnostics": [dict(item) for item in self.diagnostics],
            "latency_ms": round(self.latency_ms, 3),
        }


def _build_registry(case: Case, root: Path) -> EvidenceRegistry:
    registry = EvidenceRegistry(root, revision=case.registry[0].get("revision", "") if case.registry else "")
    for entry in case.registry:
        registry.register(
            origin=str(entry.get("origin", "index")),
            path=entry.get("path"),
            start_line=entry.get("start"),
            end_line=entry.get("end"),
            text=str(entry.get("text", "")),
            revision=entry.get("revision"),
            note="fixture evidence",
        )
    return registry


def run_case(case: Case, root: str | Path, codebase=None) -> CaseResult:
    root_path = Path(root).resolve()
    casebase = codebase
    started = time.perf_counter()
    registry = _build_registry(case, root_path)
    report, summary = final_report(
        case.answer,
        goal=case.goal,
        codebase=casebase,
        root=root_path,
        registry=registry,
        revision=registry.revision,
    )
    latency = (time.perf_counter() - started) * 1000.0
    diagnostics = tuple(report.diagnostics)
    categories = tuple(
        dict.fromkeys(
            [getattr(item, "category", "") for item in diagnostics]
            + [check.name for check in report.failures]
        )
    )
    categories = tuple(category for category in categories if category)
    if not report.ok:
        outcome = "reject"
    elif summary["outcome"] == "unverified":
        outcome = "unverified"
    else:
        outcome = "accept"
    missing = tuple(
        category for category in case.expect_categories if category not in categories
    )
    return CaseResult(
        case=case,
        outcome=outcome,
        categories=categories,
        diagnostics=tuple(
            item.as_dict() if hasattr(item, "as_dict") else item for item in diagnostics
        ),
        failed_checks=tuple(check.name for check in report.failures),
        latency_ms=latency,
        matched=(outcome == case.expect and not missing),
        missing_categories=missing,
    )


# -- the frozen Phase 1 decision path ---------------------------------


def legacy_final_report(goal: str, answer: str, codebase) -> tuple[bool, list[str]]:
    """The Phase 1 final check, kept verbatim for the before/after comparison.

    This is a frozen copy, not the production path: its only purpose is to say
    what the old verifier decided about an answer that was already recorded, so
    the comparison isolates verification from generation.
    """
    checks = list(verify_answer(answer).checks)
    checks.append(check_test_claims(answer, None))
    checks.append(check_absence_claims(answer, codebase, goal))
    checks.append(check_goal_grounding(answer, codebase, goal))
    checks.append(check_code_symbols(answer, codebase))
    plan = plan_answer(goal)
    completeness = answer_issues(answer, plan)
    from agent.harness.verify import Check

    checks.append(
        Check(
            "completeness",
            not completeness,
            "; ".join(completeness) if completeness else "answer covers the request",
        )
    )
    ok = all(check.ok for check in checks)
    return ok, [check.name for check in checks if not check.ok]


def compare_phase1(
    directory: str | Path, root: str | Path, codebase=None
) -> dict:
    """Grade the recorded Phase 1 answers with both verifiers."""
    base = Path(directory)
    root_path = Path(root).resolve()
    # The independent assessment lives in the Phase 1 summary, not in each run
    # record: it is a human label, and the verifier must not produce it.
    labels: dict[str, dict] = {}
    summary_path = base / "summary.json"
    if summary_path.is_file():
        try:
            phase1 = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            phase1 = {}
        for side, entries in (phase1.get("runs") or {}).items():
            for entry in entries:
                labels[f"{side}/{entry.get('run')}"] = entry.get("independent") or {}
    rows: list[dict] = []
    for side in ("unindexed", "indexed"):
        for number in (1, 2, 3):
            path = base / side / f"run{number}.json"
            if not path.is_file():
                continue
            record = json.loads(path.read_text(encoding="utf-8"))
            goal = record.get("goal", "")
            answer = record.get("answer", "")
            recorded = bool(record.get("evaluation", {}).get("task_completed"))
            legacy_ok, legacy_failures = legacy_final_report(goal, answer, codebase)
            report, summary = final_report(
                answer,
                goal=goal,
                codebase=codebase,
                root=root_path,
                registry=EvidenceRegistry(
                    root_path,
                    revision=str(record.get("evidence", {}).get("revision") or ""),
                ),
                revision=str(record.get("evidence", {}).get("revision") or ""),
                intent=(record.get("intent") or None),
            )
            key = f"{side}/run{number}"
            independent = labels.get(key) or record.get("independent") or {}
            fabricated = independent.get("fabricated_evidence")
            rows.append(
                {
                    "run": f"{side}/run{number}",
                    "artifact": str(path),
                    "goal_intent": record.get("intent"),
                    "recorded_completed": recorded,
                    "recorded_verification_ok": all(
                        item.get("ok", True)
                        for item in record.get("verification", [])
                    ),
                    "legacy_reproduces_recorded": legacy_ok == recorded,
                    "legacy_ok": legacy_ok,
                    "legacy_failures": legacy_failures,
                    "new_ok": report.ok,
                    "new_outcome": summary["outcome"],
                    "new_evidence_status": summary["evidence_status"],
                    "new_deliverables_status": summary["deliverables_status"],
                    "new_failure_reasons": summary["failure_reasons"],
                    "fabricated_evidence_independent": fabricated,
                    "independent_note": independent.get("note", ""),
                    "false_completion_legacy": bool(legacy_ok and fabricated),
                    "false_completion_new": bool(report.ok and fabricated),
                }
            )
    fabricated_rows = [
        row for row in rows if row["fabricated_evidence_independent"] is True
    ]
    return {
        "phase": 2,
        "kind": "frozen-answer-comparison",
        "note": (
            "Both verifiers graded the same recorded answers. The legacy path is "
            "a frozen copy of the Phase 1 final checks; it is not used in production."
        ),
        "runs": rows,
        "summary": {
            "runs": len(rows),
            "recorded_completed": sum(1 for row in rows if row["recorded_completed"]),
            "legacy_completed": sum(1 for row in rows if row["legacy_ok"]),
            "legacy_reproduces_recorded": sum(
                1 for row in rows if row["legacy_reproduces_recorded"]
            ),
            "new_completed": sum(1 for row in rows if row["new_ok"]),
            "fabricated_runs": len(fabricated_rows),
            "fabricated_evidence_detected_by_new": sum(
                1
                for row in fabricated_rows
                if row["new_evidence_status"] == "invalid"
            ),
            "false_completions_legacy": sum(
                1 for row in rows if row["false_completion_legacy"]
            ),
            "false_completions_new": sum(
                1 for row in rows if row["false_completion_new"]
            ),
        },
    }


# -- metrics ----------------------------------------------------------


def _rate(numerator: int, denominator: int) -> float | None:
    return None if denominator == 0 else round(numerator / denominator, 4)


def metrics(results: Sequence[CaseResult]) -> dict:
    """Confusion matrices and separate rates; no single accuracy number."""
    expectations = ("accept", "reject", "unverified")
    matrix = {expected: {actual: 0 for actual in OUTCOMES} for expected in expectations}
    for result in results:
        matrix[result.case.expect][result.outcome] += 1

    positives = [r for r in results if r.case.expect == "accept"]
    negatives = [r for r in results if r.case.expect == "reject"]
    semantic = [r for r in results if r.case.expect == "unverified"]

    rejected_negatives = sum(1 for r in negatives if r.outcome == "reject")
    rejected_positives = sum(1 for r in positives if r.outcome == "reject")
    accepted_positives = sum(1 for r in positives if r.outcome in ("accept", "unverified"))
    all_rejected = [r for r in results if r.outcome == "reject"]

    def group_accuracy(group: str) -> float | None:
        group_results = [r for r in results if r.case.group == group]
        if not group_results:
            return None
        matched = sum(1 for r in group_results if r.matched)
        return _rate(matched, len(group_results))

    diagnostics = [item for r in results for item in r.diagnostics]
    unverifiable = sum(
        1 for item in diagnostics if item.get("status") == "unverifiable"
    )
    decided = sum(
        1
        for r in results
        if r.categories or r.outcome != "accept"
    )
    latencies = sorted(r.latency_ms for r in results)
    by_group: dict[str, dict] = {}
    for result in results:
        bucket = by_group.setdefault(
            result.case.group,
            {"cases": 0, "matched": 0, "accept": 0, "reject": 0, "unverified": 0},
        )
        bucket["cases"] += 1
        bucket["matched"] += 1 if result.matched else 0
        bucket[result.outcome] += 1
    for bucket in by_group.values():
        bucket["accuracy"] = _rate(bucket["matched"], bucket["cases"])

    return {
        "cases": len(results),
        "confusion_matrix": matrix,
        "by_group": by_group,
        "fabrication_detection_recall": _rate(rejected_negatives, len(negatives)),
        "fabrication_detection_precision": _rate(
            sum(1 for r in all_rejected if r.case.expect == "reject"), len(all_rejected)
        ),
        "citation_validation_accuracy": group_accuracy("citation"),
        "excerpt_verification_accuracy": group_accuracy("excerpt"),
        "deliverable_detection_accuracy": group_accuracy("deliverable"),
        "contamination_detection_accuracy": group_accuracy("contamination"),
        "semantic_assessment_rate": _rate(
            sum(1 for r in semantic if r.outcome == "unverified"), len(semantic)
        ),
        "false_acceptance_rate": _rate(
            len(negatives) - rejected_negatives, len(negatives)
        ),
        "false_rejection_rate": _rate(rejected_positives, len(positives)),
        "acceptance_rate_on_valid_answers": _rate(accepted_positives, len(positives)),
        "unverifiable_claim_rate": _rate(unverifiable, len(diagnostics)),
        "verification_coverage": _rate(decided, len(results)),
        "verification_latency_ms": {
            "mean": round(statistics.fmean(latencies), 3) if latencies else None,
            "p50": round(statistics.median(latencies), 3) if latencies else None,
            "p95": round(
                latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))], 3
            )
            if latencies
            else None,
        },
        "deterministic_claim_checks": {
            "cases": sum(
                1
                for r in results
                if set(r.categories) & (CITATION_CATEGORIES | EXCERPT_CATEGORIES | SYMBOL_CATEGORIES)
            ),
            "note": "citation, excerpt and symbol verdicts; not semantic correctness",
        },
        "semantic_inference_assessment": {
            "cases": len(semantic),
            "reported_unverified": sum(1 for r in semantic if r.outcome == "unverified"),
            "note": "a semantic conclusion is never reported as deterministically proven",
        },
        "failures": [
            {
                "id": r.case.id,
                "expected": r.case.expect,
                "actual": r.outcome,
                "missing_categories": list(r.missing_categories),
                "group": r.case.group,
            }
            for r in results
            if not r.matched
        ],
    }


def evaluate(
    cases: Sequence[Case],
    root: str | Path,
    *,
    split: str = "all",
    codebase=None,
) -> dict:
    selected = [case for case in cases if split == "all" or case.split == split]
    if not selected:
        raise ValueError(f"no cases for split {split!r}")
    results = [run_case(case, root, codebase) for case in selected]
    verdict = metrics(results)
    verdict.update(
        {
            "kind": "adversarial-suite",
            "split": split,
            "splits": {
                name: sum(1 for case in selected if case.split == name)
                for name in ("dev", "heldout")
            },
            "case_results": [result.as_dict() for result in results],
        }
    )
    return verdict


# -- cli ---------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python3 -m agent.verification_evals",
        description="Grade the verifier offline against labelled cases.",
    )
    parser.add_argument("--cases", default=DEFAULT_CASES, help="labelled case file")
    parser.add_argument(
        "--split", default="all", choices=("all", "dev", "heldout"),
        help="which labelled split to run",
    )
    parser.add_argument(
        "--phase1", default=None, metavar="DIR",
        help="also grade the frozen Phase 1 answers in DIR with both verifiers",
    )
    parser.add_argument(
        "--root", default=".", help="workspace root the cases are checked against"
    )
    parser.add_argument("--json", default=None, help="write the full record here")
    parser.add_argument(
        "--min-cases", type=int, default=0,
        help="fail when fewer labelled cases are present",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    root = Path(args.root).resolve()
    codebase = CodebaseMap(root)
    try:
        cases = load_cases(args.cases)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if len(cases) < args.min_cases:
        print(
            f"error: {len(cases)} cases, at least {args.min_cases} required",
            file=sys.stderr,
        )
        return 2
    try:
        record = evaluate(cases, root, split=args.split, codebase=codebase)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(
        f"cases: {record['cases']} ({record['splits']['dev']} dev, "
        f"{record['splits']['heldout']} held out)"
    )
    print("confusion matrix (expected -> actual):")
    for expected, row in record["confusion_matrix"].items():
        print(f"  {expected:10} {row}")
    for key in (
        "fabrication_detection_recall",
        "fabrication_detection_precision",
        "citation_validation_accuracy",
        "excerpt_verification_accuracy",
        "deliverable_detection_accuracy",
        "contamination_detection_accuracy",
        "false_acceptance_rate",
        "false_rejection_rate",
        "acceptance_rate_on_valid_answers",
        "unverifiable_claim_rate",
        "verification_coverage",
    ):
        print(f"{key}: {record[key]}")
    print(f"latency ms: {record['verification_latency_ms']}")
    failures = record["failures"]
    print(f"mismatched cases: {len(failures)}")
    for failure in failures[:20]:
        print(
            f"  {failure['id']}: expected {failure['expected']}, "
            f"got {failure['actual']}, missing {failure['missing_categories']}"
        )

    output = {"adversarial": record}
    if args.phase1:
        comparison = compare_phase1(args.phase1, root, codebase)
        output["frozen_comparison"] = comparison
        summary = comparison["summary"]
        print(
            f"frozen comparison: {summary['fabricated_runs']} fabricated, "
            f"legacy false completions {summary['false_completions_legacy']}, "
            f"new false completions {summary['false_completions_new']}"
        )
    if args.json:
        target = Path(args.json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(output, indent=2), encoding="utf-8")
        print(f"wrote {target}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
