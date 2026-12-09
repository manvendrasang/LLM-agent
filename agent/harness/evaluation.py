"""One evaluation record per run, shaped for later analysis.

Phase 1 recorded ``task_completed`` as if it meant "the answer is right". It
did not: ``check_answer`` is about form, and two indexed runs that invented
functions and constants were recorded as completed tasks. Phase 2 separates the
concepts, and keeps the old field as the user-visible completion flag so
existing readers keep working:

* ``execution_completed``  -- the run produced an answer without crashing
* ``plan_completed``       -- every planned step finished, no unrecovered step
* ``verification_completed`` -- the final checks ran
* ``evidence_valid``       -- ``True`` / ``False`` / ``None`` (nothing to check)
* ``deliverables_satisfied`` -- ``True`` / ``False`` / ``None`` (not requested)
* ``correctness``          -- ``verified`` / ``unverified`` / ``failed``
* ``outcome``              -- ``verified`` / ``partially_completed`` /
                              ``unverified`` / ``failed``
* ``failure_reasons``      -- stable codes, e.g. ``missing-deliverable:count:risk``

``task_completed`` is true only for a verified task. Successful tool execution
is not correctness, and neither is a plan that ran to the end.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Evaluation:
    task_completed: bool
    plan_followed: bool
    tool_calls_successful: bool
    tests_passed: bool | None
    factual_accuracy: float | None
    citations_verified: bool | None
    errors: tuple[str, ...]
    improvement_opportunities: tuple[str, ...]
    # Phase 2: execution and correctness are different facts.
    execution_completed: bool = True
    plan_completed: bool = True
    verification_completed: bool = False
    evidence_valid: bool | None = None
    deliverables_satisfied: bool | None = None
    correctness: str = "unverified"
    outcome: str = "unverified"
    failure_reasons: tuple[str, ...] = ()
    evidence_status: str = "not-applicable"
    deliverables_status: str = "not-requested"
    requirements: tuple[dict, ...] = ()
    diagnostics: tuple[dict, ...] = ()
    repair: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "task_completed": self.task_completed,
            "plan_followed": self.plan_followed,
            "tool_calls_successful": self.tool_calls_successful,
            "tests_passed": self.tests_passed,
            "factual_accuracy": self.factual_accuracy,
            "citations_verified": self.citations_verified,
            "errors": list(self.errors),
            "improvement_opportunities": list(self.improvement_opportunities),
            "execution_completed": self.execution_completed,
            "plan_completed": self.plan_completed,
            "verification_completed": self.verification_completed,
            "evidence_valid": self.evidence_valid,
            "deliverables_satisfied": self.deliverables_satisfied,
            "correctness": self.correctness,
            "outcome": self.outcome,
            "failure_reasons": list(self.failure_reasons),
            "evidence_status": self.evidence_status,
            "deliverables_status": self.deliverables_status,
            "requirements": [dict(item) for item in self.requirements],
            "diagnostics": [dict(item) for item in self.diagnostics],
            "repair": dict(self.repair),
        }

    @property
    def user_visible(self) -> str:
        """One line for a human: completed, partial, unverified or failed."""
        if self.outcome == "verified":
            return "completed and verified"
        if self.outcome == "partially_completed":
            return "completed partially: some required deliverables are missing"
        if self.outcome == "unverified":
            return "not verified: the answer could not be checked against evidence"
        return "failed: the checks did not pass"


def assess(
    *,
    completed: bool,
    plan_followed: bool,
    tool_calls: int,
    tool_failures: int,
    replans: int,
    tests_passed: bool | None,
    citations_verified: bool | None,
    errors: list[str],
    execution_completed: bool | None = None,
    evidence_status: str = "not-applicable",
    deliverables_status: str = "not-requested",
    failure_reasons: tuple[str, ...] = (),
    requirements: tuple[dict, ...] = (),
    diagnostics: tuple[dict, ...] = (),
    repair: dict | None = None,
    outcome: str | None = None,
) -> Evaluation:
    opportunities: list[str] = []
    if not completed:
        opportunities.append("The run did not complete; inspect the failed step.")
    if replans:
        opportunities.append(
            f"{replans} corrective step(s): strengthen the check before the "
            "failing step so the error is caught earlier."
        )
    if tool_failures:
        opportunities.append(
            f"{tool_failures} of {tool_calls} tool calls failed; tighten "
            "arguments or the specialist's tool allowlist."
        )
    if tests_passed is False:
        opportunities.append("Tests failed: fix the cause before changing prompts.")
    if tests_passed is None and completed:
        opportunities.append("No tests ran; add a verification command for this task type.")
    if citations_verified is False:
        opportunities.append("Citations did not validate; require sources before synthesis.")
    if evidence_status == "invalid":
        opportunities.append(
            "Evidence did not validate: remove or correct the unsupported claim, "
            "then cite a resolvable source."
        )
    if deliverables_status == "unsatisfied":
        opportunities.append(
            "A requested deliverable is missing; answer every part before finishing."
        )

    if execution_completed is None:
        execution_completed = completed or bool(plan_followed)
    if outcome is None:
        if not execution_completed:
            outcome = "failed"
        elif not completed:
            outcome = (
                "partially_completed"
                if deliverables_status == "unsatisfied"
                else "failed"
            )
        elif evidence_status == "unverifiable" or deliverables_status == "unknown":
            outcome = "unverified"
        else:
            outcome = "verified"
    evidence_valid: bool | None
    if evidence_status == "invalid":
        evidence_valid = False
    elif evidence_status in ("verified", "unverifiable"):
        evidence_valid = True
    else:
        evidence_valid = None
    deliverables_satisfied: bool | None
    if deliverables_status == "satisfied":
        deliverables_satisfied = True
    elif deliverables_status == "unsatisfied":
        deliverables_satisfied = False
    else:
        deliverables_satisfied = None

    if outcome == "verified":
        correctness = "verified"
    elif outcome == "partially_completed" or outcome == "unverified":
        correctness = "unverified"
    else:
        correctness = "failed"

    return Evaluation(
        task_completed=outcome == "verified",
        plan_followed=plan_followed,
        tool_calls_successful=tool_failures == 0,
        tests_passed=tests_passed,
        factual_accuracy=None,
        citations_verified=citations_verified,
        errors=tuple(errors),
        improvement_opportunities=tuple(dict.fromkeys(opportunities)),
        execution_completed=bool(execution_completed),
        plan_completed=plan_followed,
        verification_completed=True,
        evidence_valid=evidence_valid,
        deliverables_satisfied=deliverables_satisfied,
        correctness=correctness,
        outcome=outcome,
        failure_reasons=tuple(failure_reasons),
        evidence_status=evidence_status,
        deliverables_status=deliverables_status,
        requirements=tuple(requirements),
        diagnostics=tuple(diagnostics),
        repair=dict(repair or {}),
    )
