"""A research pipeline that keeps evidence and citation separate.

The pipeline is deterministic: it decomposes a question, asks providers for
sources, extracts the passages that match, counts corroboration and prints a
report whose claims point at numbered sources. It never writes a synthesis of
its own; the researcher specialist writes prose from the passages, and the
citation check rejects numbers that do not exist.

Network access is opt-in (``--online``). Providers are plain stdlib ``urllib``
calls so the module stays dependency-free; tests inject a static provider.
"""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable, Protocol, Sequence

from agent.harness.memory import terms

_ATOM = "{http://www.w3.org/2005/Atom}"
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_NUMBER = re.compile(r"\b\d+(?:\.\d+)?\b")


def _now() -> str:
    return datetime.now(timezone.utc).date().isoformat()


@dataclass(frozen=True)
class Source:
    title: str
    url: str
    snippet: str
    retrieved_at: str
    source_type: str = "web"
    published: str = ""


class Provider(Protocol):
    name: str

    def search(self, query: str, limit: int) -> list[Source]: ...


class StaticProvider:
    """A provider over sources already in hand, for tests and offline files."""

    name = "static"

    def __init__(self, sources: Sequence[Source]) -> None:
        self.sources = tuple(sources)

    def search(self, query: str, limit: int) -> list[Source]:
        wanted = set(terms(query))
        scored = []
        for source in self.sources:
            text = f"{source.title} {source.snippet}"
            score = len(wanted & set(terms(text)))
            if score:
                scored.append((score, source))
        scored.sort(key=lambda pair: -pair[0])
        return [source for _, source in scored[:limit]]


def _fetch_json(url: str, timeout: float) -> object:
    request = urllib.request.Request(
        url, headers={"User-Agent": "LLM-agent-harness/1.0 (local research)"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


class WikipediaProvider:
    name = "wikipedia"

    def __init__(self, *, timeout: float = 10.0) -> None:
        self.timeout = timeout

    def search(self, query: str, limit: int) -> list[Source]:
        api = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(
            {
                "action": "query",
                "list": "search",
                "srsearch": query,
                "format": "json",
                "srlimit": max(1, min(limit, 5)),
            }
        )
        data = _fetch_json(api, self.timeout)
        hits = data.get("query", {}).get("search", []) if isinstance(data, dict) else []
        sources: list[Source] = []
        for hit in hits:
            title = str(hit.get("title", ""))
            if not title:
                continue
            summary = "https://en.wikipedia.org/api/rest_v1/page/summary/" + (
                urllib.parse.quote(title.replace(" ", "_"), safe="")
            )
            try:
                page = _fetch_json(summary, self.timeout)
            except (OSError, ValueError):
                continue
            extract = str(page.get("extract", "")).strip() if isinstance(page, dict) else ""
            if not extract:
                continue
            sources.append(
                Source(
                    title,
                    str(page.get("content_urls", {}).get("desktop", {}).get("page", summary)),
                    extract,
                    _now(),
                    "encyclopedia",
                )
            )
        return sources


class ArxivProvider:
    name = "arxiv"

    def __init__(self, *, timeout: float = 15.0) -> None:
        self.timeout = timeout

    def search(self, query: str, limit: int) -> list[Source]:
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
            {
                "search_query": f"all:{query}",
                "start": 0,
                "max_results": max(1, min(limit, 5)),
            }
        )
        request = urllib.request.Request(
            url, headers={"User-Agent": "LLM-agent-harness/1.0"}
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            root = ET.fromstring(response.read())
        sources: list[Source] = []
        for entry in root.findall(f"{_ATOM}entry"):
            title = " ".join((entry.findtext(f"{_ATOM}title") or "").split())
            summary = " ".join((entry.findtext(f"{_ATOM}summary") or "").split())
            link = entry.findtext(f"{_ATOM}id") or ""
            published = (entry.findtext(f"{_ATOM}published") or "")[:10]
            if title and summary:
                sources.append(
                    Source(title, link.strip(), summary, _now(), "paper", published)
                )
        return sources


class SemanticScholarProvider:
    name = "semantic-scholar"

    def __init__(self, *, timeout: float = 15.0) -> None:
        self.timeout = timeout

    def search(self, query: str, limit: int) -> list[Source]:
        url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(
            {
                "query": query,
                "limit": max(1, min(limit, 5)),
                "fields": "title,abstract,url,year",
            }
        )
        data = _fetch_json(url, self.timeout)
        rows = data.get("data", []) if isinstance(data, dict) else []
        sources: list[Source] = []
        for row in rows:
            abstract = str(row.get("abstract") or "").strip()
            title = str(row.get("title") or "").strip()
            if not title or not abstract:
                continue
            sources.append(
                Source(
                    title,
                    str(row.get("url") or ""),
                    abstract,
                    _now(),
                    "paper",
                    str(row.get("year") or ""),
                )
            )
        return sources


@dataclass(frozen=True)
class Finding:
    claim: str
    citations: tuple[int, ...]
    confidence: str  # "high", "medium", "low"


@dataclass(frozen=True)
class ResearchReport:
    question: str
    subquestions: tuple[str, ...]
    findings: tuple[Finding, ...]
    sources: tuple[Source, ...]
    contradictions: tuple[str, ...]
    errors: tuple[str, ...]
    markdown: str


def decompose(question: str) -> tuple[str, ...]:
    """The question plus any explicit sub-questions or coordinated clauses."""
    text = " ".join(question.split())
    if not text:
        raise ValueError("question must be non-empty")
    parts = [text]
    if text.count("?") > 1:
        parts = [part.strip(" ?") for part in text.split("?") if part.strip()]
    else:
        for separator in (" and also ", " versus ", " vs. ", " vs ", " and "):
            if separator in text.lower():
                left, _, right = text.lower().partition(separator)
                if left.strip() and right.strip():
                    original = text
                    position = original.lower().index(separator)
                    parts = [
                        original[:position].strip(),
                        original[position + len(separator) :].strip(),
                    ]
                    break
    seen: list[str] = []
    for part in parts:
        cleaned = part.strip(" ,.;:")
        if cleaned and cleaned.lower() not in {item.lower() for item in seen}:
            seen.append(cleaned)
    return tuple(seen)


def _sentences(text: str) -> list[str]:
    return [sentence.strip() for sentence in _SENTENCE.split(text) if sentence.strip()]


def extract_passages(source: Source, query: str, limit: int = 2) -> list[str]:
    wanted = set(terms(query))
    scored: list[tuple[float, str]] = []
    for sentence in _sentences(source.snippet):
        words = set(terms(sentence))
        if not words:
            continue
        score = len(wanted & words) / max(1, len(wanted))
        if score:
            scored.append((score, sentence))
    scored.sort(key=lambda pair: -pair[0])
    return [sentence for _, sentence in scored[:limit]]


def _corroboration(claim: str, sources: Sequence[Source]) -> int:
    wanted = set(terms(claim))
    if not wanted:
        return 0
    count = 0
    for source in sources:
        words = set(terms(source.snippet))
        if len(wanted & words) / len(wanted) >= 0.5:
            count += 1
    return count


class ResearchPipeline:
    """Deterministic gather/verify/report; the model writes prose from it."""

    def __init__(
        self,
        providers: Iterable[Provider],
        *,
        per_query: int = 3,
        max_sources: int = 10,
    ) -> None:
        if per_query < 1 or max_sources < 1:
            raise ValueError("per_query and max_sources must be positive")
        self.providers = tuple(providers)
        self.per_query = per_query
        self.max_sources = max_sources

    def collect(self, subquestions: Sequence[str]) -> tuple[list[Source], list[str]]:
        errors: list[str] = []
        seen: set[str] = set()
        sources: list[Source] = []
        for question in subquestions:
            for provider in self.providers:
                try:
                    found = provider.search(question, self.per_query)
                except Exception as exc:  # a provider is untrusted network input
                    errors.append(f"{provider.name}: {type(exc).__name__}: {exc}")
                    continue
                for source in found:
                    key = source.url or source.title
                    if key in seen:
                        continue
                    seen.add(key)
                    sources.append(source)
                    if len(sources) >= self.max_sources:
                        return sources, errors
        return sources, errors

    def run(self, question: str) -> ResearchReport:
        subquestions = decompose(question)
        sources, errors = self.collect(subquestions)
        findings: list[Finding] = []
        for subquestion in subquestions:
            best: tuple[float, str, int] | None = None
            for index, source in enumerate(sources, start=1):
                for passage in extract_passages(source, subquestion, limit=1):
                    support = _corroboration(passage, sources)
                    score = len(set(terms(subquestion)) & set(terms(passage)))
                    if best is None or (support, score) > (best[2], best[0]):
                        best = (float(score), passage, support, index)
            if best is None:
                continue
            _, claim, support, index = best
            confidence = "high" if support >= 2 else "medium" if support == 1 else "low"
            findings.append(Finding(claim, (index,), confidence))

        contradictions: list[str] = []
        for left in range(len(findings)):
            for right in range(left + 1, len(findings)):
                first, second = findings[left], findings[right]
                shared = set(terms(first.claim)) & set(terms(second.claim))
                if len(shared) >= 2 and _NUMBER.findall(first.claim) != _NUMBER.findall(
                    second.claim
                ):
                    contradictions.append(
                        f"{first.citations[0]} and {second.citations[0]} give different "
                        f"figures around {', '.join(sorted(shared)[:3])}"
                    )
        if not sources:
            errors = [*errors, "no sources found; nothing was verified"]
        markdown = self._markdown(question, subquestions, findings, sources, contradictions, errors)
        return ResearchReport(
            question,
            subquestions,
            tuple(findings),
            tuple(sources),
            tuple(contradictions),
            tuple(errors),
            markdown,
        )

    @staticmethod
    def _markdown(
        question: str,
        subquestions: Sequence[str],
        findings: Sequence[Finding],
        sources: Sequence[Source],
        contradictions: Sequence[str],
        errors: Sequence[str],
    ) -> str:
        lines = [f"# Research notes: {question}", ""]
        lines.append("## Questions")
        lines.extend(f"- {subquestion}" for subquestion in subquestions)
        lines.append("")
        lines.append("## Evidence")
        if findings:
            for finding in findings:
                citations = " ".join(f"[{index}]" for index in finding.citations)
                lines.append(
                    f"- {finding.claim} {citations} (confidence: {finding.confidence})"
                )
        else:
            lines.append("- No passage matched the question; nothing can be claimed.")
        lines.append("")
        if contradictions:
            lines.append("## Conflicts")
            lines.extend(f"- {item}" for item in contradictions)
            lines.append("")
        if errors:
            lines.append("## Gaps")
            lines.extend(f"- {item}" for item in errors)
            lines.append("")
        lines.append("## Sources")
        for index, source in enumerate(sources, start=1):
            published = f", {source.published}" if source.published else ""
            lines.append(
                f"{index}. {source.title} ({source.source_type}{published}) "
                f"retrieved {source.retrieved_at} -- {source.url}"
            )
        return "\n".join(lines)

    def prompt_context(self, report: ResearchReport, *, max_chars: int = 4000) -> str:
        """The evidence block a researcher step gets, numbered like the report."""
        lines = ["Numbered sources (cite claims as [n]):"]
        for index, source in enumerate(report.sources, start=1):
            lines.append(
                f"[{index}] {source.title} ({source.source_type}, "
                f"retrieved {source.retrieved_at})\n{source.url}\n{source.snippet}"
            )
        if report.contradictions:
            lines.append("Known conflicts between sources:")
            lines.extend(f"- {item}" for item in report.contradictions)
        if report.errors:
            lines.append("Gaps:")
            lines.extend(f"- {item}" for item in report.errors)
        return "\n\n".join(lines)[:max_chars]
