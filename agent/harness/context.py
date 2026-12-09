"""Context planning, ranking, deduplication, compression and assembly.

The model gets a context package, not a dump of every source. The pipeline is
explicit:

    plan -> retrieve items -> rank -> deduplicate -> detect conflicts
         -> compress per-source -> allocate tokens -> assemble

Retrieval is deliberately rule-based and stdlib-only. Every item keeps its
source and reference so a generated answer can be traced back to evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

_WORD = re.compile(r"[a-z0-9_]+")
_STOP = frozenset(
    """a an and are as at be been but by can could do does for from had has
    have how i if in into is it its may me more most my no not of on or our
    should so than that the their them then there these they this those to
    was we were what when where which who why will with would you your""".split()
)


def terms(text: str) -> list[str]:
    return [
        word
        for word in _WORD.findall(text.lower())
        if word not in _STOP and len(word) > 2
    ]


_NEGATION = re.compile(r"(?i)\b(?:not|no|never|cannot|can't|doesn't|isn't|without)\b")


def estimate_tokens(text: str) -> int:
    return 0 if not text else max(1, (len(text) + 3) // 4)


@dataclass(frozen=True)
class ContextItem:
    source: str
    text: str
    score: float = 0.0
    reference: str = ""
    authority: float = 0.5
    # Where the text came from: "ast" for a code-map record, "index" for a
    # retrieved source excerpt, "file" for direct file access, "memory",
    # "research", or "" when the producer does not say. Telemetry reports the
    # split, because a package of symbol names and a package of source lines
    # are not the same evidence.
    origin: str = ""

    def __post_init__(self) -> None:
        if not self.source.strip():
            raise ValueError("a context item needs a source")
        if self.authority < 0 or self.authority > 1:
            raise ValueError("authority must be in [0, 1]")


@dataclass(frozen=True)
class ContextBudget:
    total_tokens: int = 4000
    reserve_tokens: int = 700
    allocations: dict[str, float] = field(
        default_factory=lambda: {
            "rules": 0.10,
            "memory": 0.25,
            "knowledge": 0.35,
            "research": 0.20,
            "task": 0.10,
        }
    )

    def available(self) -> int:
        return max(0, self.total_tokens - self.reserve_tokens)

    def allowance(self, source: str) -> int:
        return int(self.available() * self.allocations.get(source, 0.10))


@dataclass(frozen=True)
class ContextPlan:
    query: str
    intent: str
    sources: tuple[str, ...]
    budget: ContextBudget


@dataclass(frozen=True)
class ContextPackage:
    items: tuple[ContextItem, ...]
    text: str
    tokens: int
    dropped: int
    conflicts: tuple[str, ...] = ()

    @property
    def references(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(item.reference for item in self.items if item.reference))


_SOURCE_ORDER = ("rules", "task", "memory", "knowledge", "research", "conversation")
_LABELS = {
    "rules": "Operating rules",
    "task": "Active task",
    "memory": "Long-term memory",
    "knowledge": "Repository and knowledge context",
    "research": "Research evidence",
    "conversation": "Conversation context",
}


class ContextPlanner:
    """Choose sources and a budget before anything is retrieved."""

    def plan(
        self,
        query: str,
        intent: str = "general",
        *,
        total_tokens: int = 4000,
        reserve_tokens: int = 700,
    ) -> ContextPlan:
        sources = ["rules", "task", "memory", "knowledge"]
        if intent == "research":
            sources.append("research")
        return ContextPlan(
            query=query,
            intent=intent,
            sources=tuple(sources),
            budget=ContextBudget(total_tokens, reserve_tokens),
        )


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def _overlap(left: str, right: str) -> float:
    wanted = set(terms(left))
    if not wanted:
        return 0.0
    return len(wanted & set(terms(right))) / len(wanted)


def _conflict(left: ContextItem, right: ContextItem) -> str | None:
    """Flag near-identical claims that disagree on negation.

    This is intentionally conservative: a broad text classifier would turn
    normal qualifications into false conflicts. The pair is kept in the
    package; the conflict is surfaced to the caller so it can be resolved by
    provenance rather than silently merged.
    """
    if _overlap(left.text, right.text) < 0.65:
        return None
    if bool(_NEGATION.search(left.text)) == bool(_NEGATION.search(right.text)):
        return None
    return (
        f"{left.source}:{left.reference or '?'} and "
        f"{right.source}:{right.reference or '?'} appear to disagree"
    )


def _compressed(text: str, max_chars: int) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    if max_chars < 80:
        return text[:max_chars]
    # Keep whole lines where possible; append a marker so the model knows the
    # excerpt was cut instead of assuming it saw the end.
    cut = text[: max_chars - 40]
    newline = cut.rfind("\n")
    if newline > max_chars // 2:
        cut = cut[:newline]
    return cut.rstrip() + "\n[... truncated ...]"


class ContextBuilder:
    """Rank, deduplicate, compress and assemble a bounded context package."""

    def build(
        self,
        query: str,
        items: Iterable[ContextItem],
        *,
        plan: ContextPlan | None = None,
    ) -> ContextPackage:
        plan = plan or ContextPlanner().plan(query)
        budget = plan.budget
        candidates = [
            item for item in items if item.text.strip() and item.source in plan.sources
        ]
        candidates.sort(
            key=lambda item: (
                item.score + item.authority * 0.25,
                item.authority,
                len(item.text),
            ),
            reverse=True,
        )

        selected: list[ContextItem] = []
        seen: set[str] = set()
        dropped = 0
        conflicts: list[str] = []
        per_source: dict[str, int] = {}

        for item in candidates:
            normalised = _normalise(item.text)
            if normalised in seen:
                dropped += 1
                continue
            allowance = budget.allowance(item.source)
            used = per_source.get(item.source, 0)
            cost = estimate_tokens(item.text)
            if cost > allowance - used:
                if allowance - used < 40:
                    dropped += 1
                    continue
                item = ContextItem(
                    item.source,
                    _compressed(item.text, (allowance - used) * 4),
                    item.score,
                    item.reference,
                    item.authority,
                    item.origin,
                )
                cost = estimate_tokens(item.text)
            seen.add(normalised)
            selected.append(item)
            per_source[item.source] = used + cost
            for other in selected[:-1]:
                note = _conflict(other, item)
                if note and note not in conflicts:
                    conflicts.append(note)

        selected.sort(key=lambda item: _SOURCE_ORDER.index(item.source) if item.source in _SOURCE_ORDER else 99)
        sections: list[str] = []
        for source in _SOURCE_ORDER:
            group = [item for item in selected if item.source == source]
            if not group:
                continue
            lines = [f"### {_LABELS.get(source, source)}"]
            for item in group:
                ref = f" ({item.reference})" if item.reference else ""
                lines.append(f"-{ref} {item.text.strip()}")
            sections.append("\n".join(lines))
        text = "\n\n".join(sections)
        return ContextPackage(
            items=tuple(selected),
            text=text,
            tokens=estimate_tokens(text),
            dropped=dropped,
            conflicts=tuple(conflicts),
        )
