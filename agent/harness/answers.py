"""Answer planning and completeness checks shared by chat and the harness.

A small model often stops after two generic sentences when a request has
several parts. The fix is not a longer system prompt: the request is classified
before generation, explicit requirements are added to the turn, and the reply
is checked against those requirements. If it is short or misses a requested
kind of evidence, one expansion pass is made with the same context.

The checks are structural on purpose. They catch omissions and truncation, not
truth; factual checks stay in ``verify`` and remain evidence-based.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from agent.harness.codebase import CodebaseMap
from agent.harness.context import ContextBuilder, ContextPlanner
from agent.harness.knowledge import KnowledgeIndex
from agent.harness.memory import MemoryStore
from agent.harness.orchestrator import classify, estimate_complexity
from agent.harness.verify import check_code_symbols

_HEADING = re.compile(r"(?m)^#{1,6}\s+\S")
_LIST_ITEM = re.compile(r"(?m)^\s*(?:\d+[.)]|[-*])\s+\S")
_CODE_FENCE = re.compile(r"```[A-Za-z0-9_+-]*\s*\n.+?```", re.S)
_SENTENCE = re.compile(r"[.!?](?:\s|$)")
_DETAIL = re.compile(
    r"(?i)\b(?:step[- ]by[- ]step|detailed|thorough|in depth|comprehensive|"
    r"compare|contrast|explain|why|how|design|architecture|review|plan|"
    r"trade-?offs?|pros and cons|research|documentation|readme|guide|"
    r"tutorial|analyse|analyze|dataset|metrics|difference|all|every|each)\b"
)
_CHAT_DETAIL = re.compile(
    r"(?i)\b(?:tell me|describe|overview|walk me through|summari[sz]e|"
    r"summary|explain|why|how|compare|guide|steps?)\b"
)
_CODE = re.compile(
    r"(?i)\b(?:code|function|class|script|program|implement|debug|traceback|"
    r"test|endpoint|api|cli|sql|python)\b"
)


@dataclass(frozen=True)
class AnswerPlan:
    kind: str
    complexity: str
    parts: tuple[str, ...]
    detailed: bool
    needs_code: bool
    min_words: int
    min_sections: int

    @property
    def prompt_block(self) -> str:
        if not self.detailed:
            return ""
        lines = [
            "Answer requirements (the harness checked these):",
            f"- The request has {len(self.parts)} part(s); address every one.",
            f"- Write at least {self.min_words} words and at least "
            f"{self.min_sections} distinct section(s).",
            "- Prefer concrete names, paths, commands, values and examples.",
            "- Finish the last part; do not stop after a summary sentence.",
        ]
        if self.needs_code:
            lines.append("- Include a complete, runnable code example in a fenced block.")
        return "\n".join(lines)


@dataclass(frozen=True)
class ChatPreparation:
    plan: AnswerPlan
    context: str

    @property
    def system_block(self) -> str:
        parts = [self.context.strip(), self.plan.prompt_block.strip()]
        return "\n\n".join(part for part in parts if part)


def _parts(text: str) -> tuple[str, ...]:
    listed = [line.strip(" \t-*") for line in text.splitlines() if _LIST_ITEM.match(line)]
    if len(listed) >= 2:
        return tuple(item[:100] for item in listed[:6])
    if text.count("?") >= 2:
        return tuple(
            part.strip(" ?\n")[:100]
            for part in text.split("?")
            if part.strip(" ?\n")
        )[:6]
    # Commas separate clauses more reliably than a bare "and": "compare
    # SQLite and Postgres" is one part, while "compare SQLite and Postgres,
    # explain the trade-offs, and give a migration plan" is three.
    clauses = [
        clause.strip(" ,.;:")
        for clause in re.split(r"\s*;\s*|,\s*(?:and|then)\s+", text)
        if clause.strip(" ,.;:")
    ]
    if len(clauses) >= 2:
        return tuple(clause[:100] for clause in clauses[:6])
    lowered = text.lower()
    for separator in (" and also ", " as well as ", " and "):
        if separator in lowered and len(text) > 45:
            position = lowered.index(separator)
            left = text[:position].strip(" ,.;:")
            right = text[position + len(separator):].strip(" ,.;:")
            if len(left) > 12 and len(right) > 10:
                return (left[:100], right[:100])
    return (text.strip()[:100],)


def plan_answer(
    text: str,
    *,
    intent: str | None = None,
    complexity: str | None = None,
    conversational: bool = False,
) -> AnswerPlan:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be non-empty")
    kind = intent or classify(text).name
    level = complexity or estimate_complexity(text)
    parts = _parts(text)
    detailed = (
        level in ("medium", "high")
        or kind in ("architecture", "review")
        or bool(_DETAIL.search(text))
        or (conversational and bool(_CHAT_DETAIL.search(text)))
        or len(parts) > 1
    )
    needs_code = kind in ("development", "debugging", "data") or bool(_CODE.search(text))
    if not detailed:
        min_words, sections = 0, 0
    else:
        min_words = min(420, 110 + 55 * max(1, len(parts)))
        sections = 2 if (len(parts) > 1 or kind in ("research", "architecture", "review", "documentation")) else 1
        if needs_code:
            min_words = max(140, min_words)
    return AnswerPlan(
        kind=kind,
        complexity=level,
        parts=parts,
        detailed=detailed,
        needs_code=needs_code,
        min_words=min_words,
        min_sections=sections,
    )


def _blocks(text: str) -> int:
    headings = len(_HEADING.findall(text))
    paragraphs = len([part for part in re.split(r"\n\s*\n", text) if part.strip()])
    return max(headings, paragraphs)


def answer_issues(answer: str, plan: AnswerPlan) -> list[str]:
    text = answer.strip() if isinstance(answer, str) else ""
    if not text:
        return ["the answer is empty"]
    if not plan.detailed:
        return []
    issues: list[str] = []
    words = len(re.findall(r"\b[\w'-]+\b", text))
    if words < plan.min_words:
        issues.append(
            f"only {words} words; this request needs at least {plan.min_words}"
        )
    if plan.min_sections and _blocks(text) < plan.min_sections:
        issues.append(
            f"only {_blocks(text)} section(s); this request needs at least "
            f"{plan.min_sections}"
        )
    if plan.needs_code and not _CODE_FENCE.search(text):
        issues.append("the request asks for code, but the answer has no fenced code block")
    if plan.detailed and len(_SENTENCE.findall(text)) < 2:
        issues.append("the answer stops after a single sentence")
    return issues


def expansion_prompt(request: str, answer: str, plan: AnswerPlan, issues: list[str]) -> str:
    parts = "\n".join(f"- {part}" for part in plan.parts)
    failures = "\n".join(f"- {issue}" for issue in issues)
    return f"""The user asked:
{request}

The request has these parts:
{parts}

Your draft failed the answer checks:
{failures}

Draft:
{answer}

Rewrite the complete answer. Keep every correct fact from the draft, cover each
part above, and add the missing detail. Do not invent facts the context does not
support. Use only project symbols and call signatures that actually exist; do
not invent arguments or APIs. Do not answer with a plan for how you would
answer, and do not stop after a summary. Use Markdown headings when they make
the structure clearer; include code where the request needs it."""


class ChatEnhancer:
    """Chat-side preparation and one-shot expansion over harness memory."""

    def __init__(
        self,
        memory: MemoryStore | None = None,
        *,
        knowledge: KnowledgeIndex | None = None,
        codebase: CodebaseMap | None = None,
        context_builder: ContextBuilder | None = None,
    ) -> None:
        self.memory = memory
        self.knowledge = knowledge
        # Knowledge already holds a map; accept one directly for callers
        # that only need the mechanical code check.
        self.codebase = codebase or (knowledge.codebase if knowledge else None)
        self.builder = context_builder or ContextBuilder()

    def prepare(self, request: str) -> ChatPreparation:
        plan = plan_answer(request, conversational=True)
        items = self.memory.recall_items(request) if self.memory is not None else []
        if self.knowledge is not None:
            try:
                items.extend(self.knowledge.context_items(request, limit=3))
            except Exception:
                pass
        planner = ContextPlanner()
        context_plan = planner.plan(
            request,
            plan.kind,
            total_tokens=1000,
            reserve_tokens=0,
        )
        package = self.builder.build(request, items, plan=context_plan)
        return ChatPreparation(plan, package.text)

    def code_issues(self, answer: str) -> list[str]:
        """Fabricated project imports, calls and attributes in code blocks."""
        if self.codebase is None:
            return []
        check = check_code_symbols(answer, self.codebase)
        if check.ok:
            return []
        return [f"code-symbols: {check.detail}"]

    def expand(
        self,
        client,
        messages,
        answer: str,
        plan: AnswerPlan,
        issues: list[str],
        *,
        request: str,
        max_tokens: int,
        temperature: float,
        sampling: dict | None = None,
    ) -> tuple[str, int]:
        # Keep the system prompt and budgeted history: the expansion must see
        # the same rules and evidence as the draft, or it can invent around it.
        clean_messages = [
            {"role": message["role"], "content": message["content"]}
            for message in messages
        ]
        prompt = expansion_prompt(request, answer, plan, issues)
        payload = [
            *clean_messages,
            {"role": "assistant", "content": answer},
            {"role": "user", "content": prompt},
        ]
        response = client.chat(
            payload,
            temperature=temperature,
            max_tokens=max_tokens,
            **(sampling or {}),
        )
        text = (getattr(response, "text", "") or "").strip()
        return text, int(getattr(response, "completion_tokens", 0) or 0)
