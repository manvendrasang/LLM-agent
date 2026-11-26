"""Intent routing, complexity estimation and deterministic task plans.

A 3B plans badly when asked to invent a plan in prose, but it follows a small
plan well. So the plan skeleton is code: each intent has a fixed procedure with
one owner per step and an explicit check. The model supplies the work inside a
step, not the shape of the run. ``replan`` adds a single corrective step when a
check fails, which is the self-correction loop's boundary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

INTENTS = (
    "development",
    "debugging",
    "research",
    "review",
    "architecture",
    "data",
    "documentation",
    "general",
)

_SIGNALS: dict[str, tuple[str, ...]] = {
    "debugging": (
        "bug", "error", "traceback", "exception", "crash", "fails", "failing",
        "broken", "regression", "flaky", "stack trace", "does not work",
        "not working", "fix",
    ),
    "development": (
        "implement", "add", "build", "create", "feature", "endpoint", "api",
        "refactor", "write", "make", "support", "function", "class", "cli",
    ),
    "research": (
        "research", "compare", "investigate", "find out", "evidence", "paper",
        "papers", "sources", "state of the art", "literature", "survey",
        "what is", "why does", "explain the difference", "cite",
    ),
    "review": (
        "review", "audit", "critique", "code quality", "security review",
        "check the code", "assess", "risk",
    ),
    "architecture": (
        "architecture", "system design", "scalability", "trade-off", "tradeoff",
        "design a system", "structure", "components", "diagram",
    ),
    "data": (
        "dataset", "data analysis", "analyse", "analyze", "statistics", "csv",
        "pandas", "metrics", "correlate", "distribution", "plot",
    ),
    "documentation": (
        "document", "documentation", "readme", "docstring", "tutorial",
        "guide", "explain how", "write docs", "docs",
    ),
}

_CLAUSE = re.compile(r"\b(and|then|also|after that|finally|plus)\b", re.I)
_PATH = re.compile(r"[\w./-]+\.(?:py|md|json|toml|cfg|txt|js|html|css)\b")


@dataclass(frozen=True)
class Intent:
    name: str
    confidence: float


@dataclass
class PlanStep:
    index: int
    title: str
    agent: str
    instruction: str
    verify: str = "answer"  # "answer", "tests", "citations", "none"
    status: str = "pending"  # "pending", "done", "failed"


@dataclass
class Plan:
    goal: str
    intent: str
    complexity: str
    steps: list[PlanStep] = field(default_factory=list)

    def as_dicts(self) -> list[dict]:
        return [
            {
                "index": step.index,
                "title": step.title,
                "agent": step.agent,
                "instruction": step.instruction,
                "verify": step.verify,
            }
            for step in self.steps
        ]


def classify(goal: str) -> Intent:
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError("goal must be a non-empty string")
    lowered = goal.lower()
    scores: dict[str, int] = {name: 0 for name in INTENTS}
    for intent, phrases in _SIGNALS.items():
        for phrase in phrases:
            if phrase in lowered:
                scores[intent] += 2 if " " in phrase else 1
    # A path or a code block is strong evidence of code work; "fix" alone is
    # not, because "fix this paragraph" is editing, not debugging.
    if _PATH.search(goal) or "```" in goal:
        scores["development"] += 2
    if "fix" in lowered and any(
        word in lowered
        for word in ("error", "test", "bug", "exception", "crash", "traceback", "fails")
    ):
        scores["debugging"] += 3
    best = max(INTENTS, key=lambda name: scores[name])
    if scores[best] == 0:
        return Intent("general", 0.3)
    ordered = sorted(scores.values(), reverse=True)
    second = ordered[1] if len(ordered) > 1 else 0
    total = sum(scores.values()) or 1
    confidence = min(0.95, 0.4 + (scores[best] - second) / total)
    return Intent(best, round(confidence, 2))


def estimate_complexity(goal: str) -> str:
    words = len(goal.split())
    clauses = len(_CLAUSE.findall(goal))
    paths = len(_PATH.findall(goal))
    score = words / 25 + clauses + paths / 2
    if score >= 4 or words > 90:
        return "high"
    if score >= 1.5 or words > 30:
        return "medium"
    return "low"


def _step(index: int, title: str, agent: str, instruction: str, verify: str = "answer") -> PlanStep:
    return PlanStep(index, title, agent, instruction, verify)


def _templates(goal: str, intent: str) -> list[PlanStep]:
    if intent == "debugging":
        return [
            _step(1, "Reproduce", "debugger",
                  "Reproduce the failure. Read the exact error or traceback and "
                  "the code that raises it. Report the command and the output."),
            _step(2, "Diagnose", "debugger",
                  "State one hypothesis for the cause and test it with a command "
                  "or a small reproduction. Name the files and lines involved."),
            _step(3, "Fix", "developer",
                  "Fix the confirmed cause with the smallest complete change. "
                  "Do not refactor unrelated code."),
            _step(4, "Verify", "developer",
                  "Run the project's tests or the failing command. Report the "
                  "result and fix the cause if it still fails.", "tests"),
            _step(5, "Review", "reviewer",
                  "Check the fix for correctness, side effects and a missing "
                  "regression test."),
        ]
    if intent == "research":
        return [
            _step(1, "Decompose", "researcher",
                  "Break the question into 2-4 answerable sub-questions and say "
                  "what evidence would settle each one.", "none"),
            _step(2, "Gather evidence", "researcher",
                  "Using the numbered sources provided in the context, extract "
                  "the passages that bear on each sub-question. Quote or "
                  "paraphrase only what a source says.", "citations"),
            _step(3, "Check contradictions", "researcher",
                  "Compare the sources: note disagreements, weak evidence and "
                  "what remains unknown. Do not smooth over a conflict.", "citations"),
            _step(4, "Synthesise", "researcher",
                  "Write the report: answer first, then findings with [n] "
                  "citations, then limitations. Every factual claim needs a "
                  "source number.", "citations"),
        ]
    if intent == "review":
        return [
            _step(1, "Inspect", "reviewer",
                  "Read the diff and the surrounding code. List what changed "
                  "and what it is supposed to do."),
            _step(2, "Check", "reviewer",
                  "Run the tests and any static check the project has. Report "
                  "failures with the command that produced them.", "tests"),
            _step(3, "Report", "reviewer",
                  "Report issues by severity with file:line, impact and a "
                  "concrete fix. State what you did not check."),
        ]
    if intent == "architecture":
        return [
            _step(1, "Inventory", "architect",
                  "Map the existing components, files and dependencies that the "
                  "question touches. Use the code map, not memory."),
            _step(2, "Options", "architect",
                  "Propose at least two designs with explicit trade-offs: cost, "
                  "risk, reversibility and fit with the current code."),
            _step(3, "Recommend", "architect",
                  "Choose one option and give the migration steps, the failure "
                  "modes and what to measure."),
            _step(4, "Review", "reviewer",
                  "Challenge the recommendation: hidden coupling, operational "
                  "cost and missing requirements."),
        ]
    if intent == "data":
        return [
            _step(1, "Inspect data", "data_analyst",
                  "Inspect the dataset's shape, columns, types and missing "
                  "values before computing anything."),
            _step(2, "Plan analysis", "data_analyst",
                  "State the questions, the method and the assumptions. Name "
                  "the exact computation you will run."),
            _step(3, "Compute", "data_analyst",
                  "Compute the result with the python tool. Report the code and "
                  "its output, not a remembered number."),
            _step(4, "Validate", "data_analyst",
                  "Check the result for obvious errors, state what it does not "
                  "prove, and summarise the finding."),
        ]
    if intent == "documentation":
        return [
            _step(1, "Inventory", "architect",
                  "Identify the public surface a reader needs: entry points, "
                  "commands, configuration and examples."),
            _step(2, "Outline", "developer",
                  "Produce an ordered outline with one sentence per section. "
                  "Do not write the document yet.", "none"),
            _step(3, "Write", "developer",
                  "Write the document section by section, using only behaviour "
                  "verified in the repository. Include runnable commands."),
            _step(4, "Check", "reviewer",
                  "Check every command and path in the document against the "
                  "repository; flag anything unverified."),
        ]
    if intent == "development":
        steps = [
            _step(1, "Understand", "architect",
                  "Find the files, symbols and conventions this change touches. "
                  "List exact paths and say what each one does.", "none"),
            _step(2, "Implement", "developer",
                  "Make the smallest complete change. Read each file before "
                  "editing it and keep the existing style."),
            _step(3, "Test", "developer",
                  "Run the project's tests, then fix any failure caused by the "
                  "change. Report the command and its result.", "tests"),
            _step(4, "Review", "reviewer",
                  "Review the diff for correctness, edge cases and missing "
                  "tests. Report concrete issues only."),
        ]
        return steps
    return [
        _step(1, "Understand", "architect",
              "Restate the request, list what is known and what is missing, and "
              "identify the files or sources needed.", "none"),
        _step(2, "Answer", "developer",
              "Answer the request completely, using the context provided. Show "
              "the reasoning steps that matter, not a stream of consciousness."),
        _step(3, "Check", "reviewer",
              "Check the answer for unsupported claims, missing parts and "
              "anything that was not verified."),
    ]


class Orchestrator:
    """Builds the plan and inserts corrective steps; never runs tools itself."""

    def __init__(self, *, max_replans: int = 1) -> None:
        if max_replans < 0:
            raise ValueError("max_replans must be >= 0")
        self.max_replans = max_replans

    def plan(self, goal: str) -> Plan:
        intent = classify(goal)
        plan = Plan(
            goal=goal,
            intent=intent.name,
            complexity=estimate_complexity(goal),
            steps=_templates(goal, intent.name),
        )
        for index, step in enumerate(plan.steps, start=1):
            step.index = index
        return plan

    def replan(
        self, plan: Plan, failed: PlanStep, reason: str, *, attempt: int
    ) -> PlanStep | None:
        """A corrective step after ``failed``, or None when retries are spent."""
        if attempt > self.max_replans:
            return None
        failed.status = "failed"
        agent = "debugger" if failed.agent != "debugger" else "developer"
        reason = " ".join(reason.split())[:400]
        corrective = _step(
            0,
            f"Correct: {failed.title}",
            agent,
            "The previous step failed its check. Read the failure, find the "
            "cause, and correct it without discarding working changes. "
            f"Failure: {reason}",
            failed.verify,
        )
        position = plan.steps.index(failed) + 1
        plan.steps.insert(position, corrective)
        for index, item in enumerate(plan.steps, start=1):
            item.index = index
        return corrective


def format_plan(plan: Plan) -> str:
    lines = [
        f"Intent: {plan.intent} (complexity: {plan.complexity})",
        f"Goal: {plan.goal}",
    ]
    for step in plan.steps:
        lines.append(
            f"{step.index}. [{step.agent}] {step.title} "
            f"(check: {step.verify}) - {step.instruction}"
        )
    return "\n".join(lines)
