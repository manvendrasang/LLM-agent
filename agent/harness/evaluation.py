"""One evaluation record per run, shaped for later analysis.

The fields are the proposal's: did the task complete, did the plan hold, did
every tool call work, did tests pass, were citations verified, and what should
change next time. They are written to SQLite, so failures can be grouped and
prompt changes can be compared against a benchmark before being adopted.
"""

from __future__ import annotations

from dataclasses import dataclass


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
        }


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
    return Evaluation(
        task_completed=completed,
        plan_followed=plan_followed,
        tool_calls_successful=tool_failures == 0,
        tests_passed=tests_passed,
        factual_accuracy=None,
        citations_verified=citations_verified,
        errors=tuple(errors),
        improvement_opportunities=tuple(opportunities),
    )
