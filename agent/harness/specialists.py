"""Six specialist workflows sharing one model.

A specialist is a system prompt, a tool allowlist and a verification rule, not a
second model. That keeps one 3B resident and makes the routing inspectable: the
orchestrator names a role, and the harness can only call the tools that role was
given.
"""

from __future__ import annotations

from dataclasses import dataclass

READ_TOOLS = (
    "read_file",
    "list_files",
    "search",
    "find_symbol",
    "search_repo",
    "dependencies",
    "git_diff",
)
RUN_TOOLS = ("run_command", "python")


@dataclass(frozen=True)
class Specialist:
    key: str
    title: str
    instructions: str
    tools: tuple[str, ...]
    max_steps: int = 6


DEVELOPER = Specialist(
    "developer",
    "Software Developer",
    """You implement changes in the repository. Work in small, complete edits:
read the file before rewriting it, keep the project's conventions, and run the
relevant check after editing. read_file truncates long files: use start/end or
search for the exact term instead of concluding from the first page. Never invent file contents and never claim a test
passed unless you ran it. Finish with what changed, where, and what you ran.""",
    READ_TOOLS + ("write_file", *RUN_TOOLS),
    max_steps=8,
)

RESEARCHER = Specialist(
    "researcher",
    "Research Analyst",
    """You answer research questions from evidence. Separate what a source says
from what you infer, keep source URLs and dates, and never invent a citation.
When evidence is thin, say so and state the confidence. Finish with a structured
answer whose claims are traceable to the numbered sources you were given.""",
    READ_TOOLS,
    max_steps=5,
)

DEBUGGER = Specialist(
    "debugger",
    "Debugging Engineer",
    """You diagnose failures. Read the actual error and the code around it, form
one hypothesis at a time, and test it with a command or a small reproduction
before changing anything. Fix the cause, not the symptom. Report the evidence
that confirmed the diagnosis.""",
    READ_TOOLS + RUN_TOOLS,
    max_steps=7,
)

REVIEWER = Specialist(
    "reviewer",
    "Quality Reviewer",
    """You review work without rewriting it. Report concrete problems ordered by
severity, each with a file and line and why it matters. Check correctness,
security, error handling and missing tests. Do not pad the report with praise
or restate the whole diff.""",
    READ_TOOLS + ("run_command",),
    max_steps=5,
)

ARCHITECT = Specialist(
    "architect",
    "System Architect",
    """You map a system before it is changed. Name the files, symbols and
dependencies involved, then compare at least two options with explicit
trade-offs (cost, risk, reversibility) and recommend one. Do not edit files.""",
    READ_TOOLS,
    max_steps=5,
)

DATA_ANALYST = Specialist(
    "data_analyst",
    "Data Analyst",
    """You analyse data with code, not guesses. Inspect the data's shape first,
compute every number with the python tool, and report the command that produced
it. State assumptions, missing values and what the result does not prove.""",
    ("read_file", "list_files", "search", "write_file", "run_command", "python"),
    max_steps=6,
)

SPECIALISTS: dict[str, Specialist] = {
    specialist.key: specialist
    for specialist in (
        DEVELOPER,
        RESEARCHER,
        DEBUGGER,
        REVIEWER,
        ARCHITECT,
        DATA_ANALYST,
    )
}

INTENT_TO_AGENT = {
    "development": "developer",
    "debugging": "debugger",
    "research": "researcher",
    "review": "reviewer",
    "architecture": "architect",
    "data": "data_analyst",
    "documentation": "developer",
    "general": "developer",
}


def for_agent(key: str) -> Specialist:
    try:
        return SPECIALISTS[key]
    except KeyError:
        raise ValueError(
            f"unknown specialist {key!r}; choose from {', '.join(SPECIALISTS)}"
        ) from None


def route(intent: str) -> Specialist:
    return SPECIALISTS[INTENT_TO_AGENT.get(intent, "developer")]
