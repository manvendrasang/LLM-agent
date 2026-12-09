"""Explicit deliverable tracking, in place of a word-count floor.

A word count measures length, not coverage: Phase 1's B2 answer was long enough
and still contained no reliability risk, and its risk list stopped at "1.". The
request itself states what is required ("three reliability risks, with evidence
from the source code"), so the requirements are read from the request and each
one is tracked separately.

The representation is deliberately small:

* ``count``    -- N *distinct* items of a kind, with near-duplicates counted once
* ``evidence`` -- a resolvable source reference for each counted item
* ``analysis`` -- a substantive section, not two sentences of preamble

Nothing here is specific to one benchmark prompt. A request that names no
count, no evidence and no analysis gets no requirements, which is what keeps
ordinary chat behaviour unchanged. When a requirement cannot be decided
deterministically -- no repository is available to resolve evidence -- it is
reported ``unknown`` rather than satisfied.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from agent.harness.claims import (
    Diagnostic,
    _BACKTICK_IDENT,
    _repo_anchors,
    _repo_paths,
    check_source_excerpts,
)

COUNT_VERBS = (
    "identify", "list", "name", "describe", "give", "provide", "find",
    "enumerate", "cover", "include", "outline", "propose", "state", "report",
    "explain", "summarise", "summarize", "recommend",
)
_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_COUNT = re.compile(
    r"(?i)\b(?:" + "|".join(COUNT_VERBS) + r")\b"
    r"[^.;\n]{0,60}?\b(?P<num>\d+|one|two|three|four|five|six|seven|eight|nine|ten)\b"
    r"\s+(?:(?:distinct|specific|separate|key|main|concrete|important|"
    r"independent|different)\s+)?"
    r"(?P<noun>[a-z][a-z-]*(?:\s+[a-z][a-z-]*)?)"
)
_PREPOSITIONS = frozenset(
    {"of", "in", "from", "for", "to", "with", "that", "which", "and", "on",
     "by", "at", "about", "using"}
)
_EVIDENCE = re.compile(
    r"(?i)\b(?:evidence|cite|citations?|sources?|grounded|support(?:ed|ing)? by|"
    r"backed by|reference(?:s|d)?)\b"
)
_ANALYSIS = re.compile(
    r"(?i)\b(?:analy[sz]e|analysis|assess|review|audit|evaluate|explain|"
    r"investigate|research|architecture)\b"
)
_HEADING = re.compile(r"^(#{1,6})\s+(?P<title>.+?)\s*$")
_LIST = re.compile(r"^\s*(?:\d+[.)]|[-*+])\s+(?P<item>.+?)\s*$")
_META = re.compile(
    r"(?i)(?:^(?:there (?:are|is|were|may be|might be))\b"
    r"|\b(?:some|several|a number of)\s+\w+\s+(?:need|should|must|exist)"
    r"|\b(?:does not|doesn't|has no|lacks?)\b[^.]{0,40}\b(?:known\s+)?"
    r"(?:risks?|issues?|problems?|concerns?)"
    r"|\bneed(?:s)? to be addressed\b"
    r"|\bthat need to be\b)"
)
_REFUSAL = re.compile(r"(?i)\b(?:i (?:cannot|can't|am unable to))\b")
_WORD = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class Requirement:
    key: str
    kind: str  # "count" | "evidence" | "analysis"
    description: str
    count: int = 1
    head: str = ""
    terms: tuple[str, ...] = ()
    required: bool = True

    def as_dict(self) -> dict:
        return {
            "key": self.key,
            "kind": self.kind,
            "description": self.description,
            "count": self.count,
            "head": self.head,
            "required": self.required,
        }


@dataclass(frozen=True)
class RequirementResult:
    requirement: Requirement
    status: str  # "satisfied" | "unsatisfied" | "unknown"
    detail: str = ""
    found: int = 0
    with_evidence: int = 0
    duplicates: int = 0
    items: tuple[str, ...] = ()

    @property
    def satisfied(self) -> bool:
        return self.status == "satisfied"

    def as_dict(self) -> dict:
        return {
            "key": self.requirement.key,
            "kind": self.requirement.kind,
            "status": self.status,
            "detail": self.detail,
            "found": self.found,
            "required": self.requirement.count,
            "with_evidence": self.with_evidence,
            "duplicates": self.duplicates,
        }


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 3:
        return word[:-3] + "y"
    if word.endswith(("ses", "xes", "ches", "shes", "sses")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _plural(word: str) -> str:
    if word.endswith("y") and not word.endswith(("ay", "ey", "oy", "uy")):
        return word[:-1] + "ies"
    if word.endswith(("s", "x", "ch", "sh")):
        return word + "es"
    return word + "s"


def _noun_forms(phrase: str) -> tuple[str, str, tuple[str, ...]]:
    """``(head, descriptor, forms)`` for a captured noun phrase."""
    words = [word for word in phrase.lower().split() if word]
    while words and words[-1] in _PREPOSITIONS:
        words.pop()
    if not words:
        return "", "", ()
    head = words[-1]
    singular = _singular(head)
    forms = tuple(
        dict.fromkeys([head, singular, _plural(singular), phrase.strip().lower()])
    )
    return singular, " ".join(words), forms


def derive_requirements(goal: str, *, intent: str | None = None) -> tuple[Requirement, ...]:
    """Read the deliverable requirements out of the request itself."""
    if not isinstance(goal, str) or not goal.strip():
        return ()
    requirements: list[Requirement] = []
    seen: set[str] = set()
    evidence_wanted = bool(_EVIDENCE.search(goal))
    counts: list[Requirement] = []
    for match in _COUNT.finditer(goal):
        raw = match.group("num").lower()
        count = _NUMBER_WORDS.get(raw)
        if count is None:
            try:
                count = int(raw)
            except ValueError:
                continue
        head, descriptor, forms = _noun_forms(match.group("noun"))
        if not head or len(head) < 3 or count < 1 or count > 10:
            continue
        if head in _PREPOSITIONS or head in ("the", "this", "that", "these"):
            continue
        key = f"count:{head}"
        if key in seen:
            continue
        seen.add(key)
        requirement = Requirement(
            key=key,
            kind="count",
            description=f"{count} distinct {descriptor or head}",
            count=count,
            head=head,
            terms=forms,
        )
        requirements.append(requirement)
        counts.append(requirement)
    if evidence_wanted:
        if counts:
            for count_requirement in counts:
                requirements.append(
                    Requirement(
                        key=f"evidence:{count_requirement.head}",
                        kind="evidence",
                        description=(
                            f"source evidence for each of the "
                            f"{count_requirement.count} "
                            f"{count_requirement.head}"
                        ),
                        count=count_requirement.count,
                        head=count_requirement.head,
                        terms=count_requirement.terms,
                    )
                )
        else:
            requirements.append(
                Requirement(
                    key="evidence:source",
                    kind="evidence",
                    description="source evidence for the claims",
                    count=1,
                    head="",
                    terms=(),
                )
            )
    wants_analysis = bool(_ANALYSIS.search(goal)) or (
        intent in ("architecture", "research", "review", "documentation")
    )
    if wants_analysis and not counts:
        requirements.append(
            Requirement(
                key="analysis",
                kind="analysis",
                description="a substantive analysis of the requested subject",
                head="",
            )
        )
    return tuple(requirements)


def _terms_of(text: str) -> set[str]:
    return {word for word in _WORD.findall(text.lower()) if len(word) > 2}


def _similar(left: str, right: str, *, threshold: float = 0.7) -> bool:
    a, b = _terms_of(left), _terms_of(right)
    if not a or not b:
        return False
    return len(a & b) / len(a | b) >= threshold


def _blocks(answer: str) -> list[tuple[int, int, str]]:
    """Per-heading blocks plus a leading block before the first heading."""
    lines = answer.splitlines()
    headings = [
        (index, len(match.group(1)), match.group("title"))
        for index, line in enumerate(lines)
        for match in [_HEADING.match(line)]
        if match is not None
    ]
    blocks: list[tuple[int, int, str]] = []
    if not headings:
        return [(0, len(lines), answer)]
    if headings[0][0] > 0:
        blocks.append((0, headings[0][0], "\n".join(lines[: headings[0][0]])))
    for position, (start, _level, _title) in enumerate(headings):
        end = headings[position + 1][0] if position + 1 < len(headings) else len(lines)
        blocks.append((start, end, "\n".join(lines[start:end])))
    return blocks


def _collect_items(answer: str, forms: tuple[str, ...]) -> list[str]:
    """Candidate deliverable items, from headings, list items and sentences.

    Two shapes count: one heading per item ("### Reliability Risk 1: ..."), or
    a section heading that names the kind followed by one subsection per item.
    A section heading with no subsections is one item, not a complete list.
    """
    lowered = answer.lower()
    if not any(form and form in lowered for form in forms):
        return []
    lines = answer.splitlines()
    headings = [
        (index, len(match.group(1)), match.group("title"))
        for index, line in enumerate(lines)
        for match in [_HEADING.match(line)]
        if match is not None
    ]
    direct: list[str] = []
    section_items: list[str] = []
    for position, (index, level, title) in enumerate(headings):
        if not any(form in title.lower() for form in forms):
            continue
        direct.append(title.strip())
        children: list[str] = []
        for next_index, next_level, next_title in headings[position + 1 :]:
            if next_level <= level:
                break
            children.append(next_title.strip())
            for line in lines[index + 1 : next_index]:
                entry = _LIST.match(line)
                if entry:
                    children.append(entry.group("item").strip())
        if children:
            section_items.extend(children)
    # One heading per item ("### Reliability Risk 1") or a section heading with
    # one subsection per item ("## Reliability Risks" + "### 1. ...").
    if section_items:
        return section_items
    if direct:
        return direct
    items: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n\s*\n", answer):
        sentence = sentence.strip()
        if sentence and any(form in sentence.lower() for form in forms):
            items.append(sentence)
    return items


def _distinct(items: list[str]) -> tuple[list[str], int]:
    kept: list[str] = []
    duplicates = 0
    for item in items:
        if _META.search(item):
            continue
        if len(_terms_of(item)) < 3:
            continue
        if any(_similar(item, other) for other in kept):
            duplicates += 1
            continue
        kept.append(item)
    return kept, duplicates


def _item_block(answer: str, item: str) -> str:
    for _start, _end, block in _blocks(answer):
        if item[:40] in block:
            return block
    return item


def _has_evidence(
    block: str,
    *,
    root: Path | None,
    anchors: frozenset[str],
    codebase=None,
) -> bool | None:
    """Whether a block cites resolvable source, or None when undecidable.

    A bare mention of a real file is not evidence: it proves the file exists,
    not that it supports the claim. Evidence means a line reference that
    resolves, a quoted excerpt that matches, or a project symbol defined in the
    file that is named beside the claim.
    """
    if root is None:
        return None
    decided = False
    names = [match.group("name").split(".")[-1] for match in _BACKTICK_IDENT.finditer(block)]
    for path, start, end in _repo_paths(block, anchors):
        if anchors and path.split("/")[0] not in anchors:
            continue
        target = (root / path).resolve()
        if root not in target.parents and target != root:
            continue
        if not target.is_file():
            decided = True
            continue
        decided = True
        if not start:
            # A named project symbol defined in that file is a real anchor.
            if codebase is not None:
                for name in names:
                    symbols = codebase.exact(name)
                    if any(symbol.path == path for symbol in symbols):
                        return True
            continue
        try:
            total = len(
                target.read_text(encoding="utf-8", errors="replace").splitlines()
            )
        except OSError:
            continue
        if 1 <= start <= end <= total:
            return True
    excerpt, diagnostics = check_source_excerpts(block, root)
    if "match the source" in check_detail(excerpt):
        return True
    # No line reference, no symbol and no matching excerpt: the block cites
    # nothing, which is decidable. ``unknown`` is reserved for the case where no
    # repository exists to check against.
    return False


def check_detail(check) -> str:
    return getattr(check, "detail", "") or ""


def evaluate_requirements(
    answer: str,
    requirements: tuple[Requirement, ...],
    *,
    root: str | Path | None = None,
    codebase=None,
) -> tuple[RequirementResult, ...]:
    """Decide every requirement: satisfied, unsatisfied, or unknown."""
    text = answer if isinstance(answer, str) else ""
    root_path = Path(root).resolve() if root is not None else None
    anchors = _repo_anchors(root_path)
    results: list[RequirementResult] = []
    counted: dict[str, list[str]] = {}

    for requirement in requirements:
        if requirement.kind == "analysis":
            words = len(_WORD.findall(text.lower()))
            blocks = _blocks(text)
            substantive = any(
                len(_WORD.findall(block.lower())) >= 25
                for _first, _last, block in blocks
            )
            if not text.strip() or _REFUSAL.search(text):
                results.append(
                    RequirementResult(
                        requirement, "unsatisfied", "the answer does not analyse it"
                    )
                )
            elif words >= 40 and (len(blocks) >= 2 or substantive):
                results.append(
                    RequirementResult(
                        requirement, "satisfied", f"{words} words of analysis"
                    )
                )
            else:
                results.append(
                    RequirementResult(
                        requirement,
                        "unsatisfied",
                        f"only {words} words; an analysis was requested",
                    )
                )
            continue

        if requirement.kind == "count":
            items = _collect_items(text, requirement.terms)
            distinct, duplicates = _distinct(items)
            counted[requirement.head] = distinct
            status = "satisfied" if len(distinct) >= requirement.count else "unsatisfied"
            detail = (
                f"{len(distinct)}/{requirement.count} distinct "
                f"{requirement.head}(s)"
            )
            if duplicates:
                detail += f"; {duplicates} near-duplicate(s) counted once"
            results.append(
                RequirementResult(
                    requirement,
                    status,
                    detail,
                    found=len(distinct),
                    duplicates=duplicates,
                    items=tuple(item[:120] for item in distinct),
                )
            )
            continue

        # evidence requirement
        head = requirement.head
        targets = counted.get(head, [])
        if not targets:
            results.append(
                RequirementResult(
                    requirement,
                    "unsatisfied",
                    f"no {head or 'claim'} to attach evidence to",
                    found=0,
                )
            )
            continue
        with_evidence = 0
        undecided = 0
        for item in targets:
            verdict = _has_evidence(
                _item_block(text, item),
                root=root_path,
                anchors=anchors,
                codebase=codebase,
            )
            if verdict is True:
                with_evidence += 1
            elif verdict is None:
                undecided += 1
        if undecided and not with_evidence:
            results.append(
                RequirementResult(
                    requirement,
                    "unknown",
                    "no repository is available to resolve evidence",
                    found=len(targets),
                )
            )
        elif with_evidence >= requirement.count:
            results.append(
                RequirementResult(
                    requirement,
                    "satisfied",
                    f"{with_evidence}/{len(targets)} item(s) cite source",
                    found=len(targets),
                    with_evidence=with_evidence,
                )
            )
        else:
            results.append(
                RequirementResult(
                    requirement,
                    "unsatisfied",
                    f"{with_evidence}/{len(targets)} item(s) cite resolvable source",
                    found=len(targets),
                    with_evidence=with_evidence,
                )
            )
    return tuple(results)


def deliverable_check(results: tuple[RequirementResult, ...]) -> tuple[object, tuple[Diagnostic, ...]]:
    """One check plus precise diagnostics for every unmet requirement."""
    from agent.harness.verify import Check

    if not results:
        return Check("deliverables", True, "no explicit deliverable requested"), ()
    diagnostics: list[Diagnostic] = []
    unmet = [result for result in results if result.status == "unsatisfied"]
    for result in unmet:
        missing = ""
        if result.requirement.kind == "count":
            missing = (
                f"{max(0, result.requirement.count - result.found)} more distinct "
                f"{result.requirement.head}(s)"
            )
        elif result.requirement.kind == "evidence":
            missing = (
                f"source evidence for "
                f"{max(0, result.requirement.count - result.with_evidence)} "
                f"{result.requirement.head or 'claim'}(s)"
            )
        diagnostics.append(
            Diagnostic(
                "missing-deliverable"
                if result.requirement.kind != "evidence"
                else "missing-evidence",
                result.requirement.description,
                "",
                result.detail,
                missing=missing,
                status="unsupported",
                repairable=True,
            )
        )
    if unmet:
        detail = "; ".join(
            f"{result.requirement.description}: {result.detail}"
            for result in unmet[:3]
        )
        return Check("deliverables", False, detail), tuple(diagnostics)
    unknown = [result for result in results if result.status == "unknown"]
    if unknown:
        return (
            Check(
                "deliverables",
                True,
                f"{len(unknown)} requirement(s) unverified: "
                + "; ".join(result.detail for result in unknown[:2]),
            ),
            (),
        )
    return (
        Check(
            "deliverables",
            True,
            "; ".join(result.detail for result in results),
        ),
        (),
    )
