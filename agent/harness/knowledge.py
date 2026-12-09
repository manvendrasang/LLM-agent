"""A small knowledge index over the code map and an optional repo index.

The harness needs entities, relationships and evidence, not a vector database
for a few hundred files. Symbols and imports come from ``CodebaseMap``; ranked
excerpts come from the existing FTS index when one is supplied. Each result is
a ``ContextItem`` so the context ranker can merge it with memory and research.

Two kinds of item therefore travel under the same ``knowledge`` source, and
each one keeps its ``origin``: ``ast`` for a one-line code-map record, ``index``
for a real excerpt with source lines. That distinction is what evidence
telemetry reports, because the audit's finding was that indexed runs were
receiving the former while everyone assumed the latter.
"""

from __future__ import annotations

from agent.harness.codebase import CodebaseMap
from agent.harness.context import ContextItem, estimate_tokens
from agent.repo_index import redact_instructions, sanitise_fences


def _hint(value: object, name: str, default):
    """Read an optional field off a retriever without requiring its type."""
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _span(reference: str) -> tuple[str, int, int] | None:
    """``path:start-end`` or ``path:line`` as ``(path, start, end)``, or None."""
    path, _, numbers = reference.rpartition(":")
    if not path or not numbers:
        return None
    start, _, end = numbers.partition("-")
    try:
        first = int(start)
        last = int(end) if end else first
    except ValueError:
        return None
    return path, first, last


class KnowledgeIndex:
    """Entity discovery, dependency traversal and evidence retrieval."""

    def __init__(self, codebase: CodebaseMap, retriever=None) -> None:
        self.codebase = codebase
        self.retriever = retriever

    @property
    def indexed(self) -> bool:
        """Whether real repository excerpts are available to this index."""
        return self.retriever is not None

    def context_items(
        self,
        query: str,
        *,
        limit: int = 4,
        max_chars: int = 2400,
        stats: dict | None = None,
    ) -> list[ContextItem]:
        """AST symbol records plus, when an index exists, real source excerpts.

        ``max_chars`` is the total excerpt budget handed to the retriever, not a
        per-chunk cap: the caller derives it from the context budget so the
        ranker is not given more text than the package can hold. When a chunk
        already covers a symbol's line, the symbol record is dropped rather
        than delivered twice in two formats.
        """
        items: list[ContextItem] = []
        record = stats if stats is not None else {}
        record.setdefault("enabled", self.indexed)
        record.setdefault("query", query)
        record.setdefault("candidates", 0)
        record.setdefault("selected", 0)
        record.setdefault("chars", 0)
        record.setdefault("duration_ms", 0.0)
        record.setdefault("paths", [])
        record.setdefault("error", "")

        symbols = self.codebase.search(query, limit=limit)
        for symbol, score in symbols:
            doc = symbol.doc.strip().splitlines()[0][:140] if symbol.doc.strip() else ""
            text = f"{symbol.kind} {symbol.qualified} at {symbol.path}:{symbol.line}"
            if doc:
                text += f" -- {doc}"
            items.append(
                ContextItem(
                    "knowledge",
                    text,
                    score=score,
                    reference=f"{symbol.path}:{symbol.line}",
                    authority=0.8,
                    origin="ast",
                )
            )
        record["ast_items"] = len(items)

        if self.retriever is None:
            record["index_items"] = 0
            return items

        chunks: list = []
        try:
            # ``search_with_stats`` is the index's own accounting; a plain
            # ``search`` (a test double, or another retriever) is still
            # accepted, it just cannot report candidates.
            if hasattr(self.retriever, "search_with_stats"):
                chunks, measured = self.retriever.search_with_stats(
                    query, limit=limit, max_chars=max_chars
                )
                record["candidates"] = int(_hint(measured, "candidates", len(chunks)))
                record["selected"] = int(_hint(measured, "selected", len(chunks)))
                record["chars"] = int(
                    _hint(measured, "chars", sum(len(chunk.text) for chunk in chunks))
                )
                record["duration_ms"] = float(_hint(measured, "duration_ms", 0.0))
                record["paths"] = list(_hint(measured, "paths", []) or [])
            else:
                chunks = list(
                    self.retriever.search(query, limit=limit, max_chars=max_chars)
                )
                record["selected"] = len(chunks)
                record["chars"] = sum(len(chunk.text) for chunk in chunks)
                record["paths"] = [
                    getattr(chunk, "location", getattr(chunk, "path", ""))
                    for chunk in chunks
                ]
        except Exception as exc:  # noqa: BLE001 - a broken index costs excerpts only
            # Never fabricate evidence, and never fail the step over retrieval:
            # the AST map above still supplies what it can.
            record["error"] = f"{type(exc).__name__}: {exc}"
            chunks = []

        covered: list[tuple[str, int, int]] = []
        for chunk in chunks:
            text = str(getattr(chunk, "text", "")).strip()
            if not text:
                continue
            path = str(getattr(chunk, "path", ""))
            start = int(getattr(chunk, "start_line", 0) or 0)
            end = int(getattr(chunk, "end_line", start) or start)
            reference = getattr(chunk, "location", "")
            if not reference:
                reference = f"{path}:{start}-{end}"
            covered.append((path, start, end))
            # Excerpts travel into the system prompt, so they are treated as
            # data there: fences are defused and instruction-like text is
            # removed, exactly as the chat retriever already does it.
            items.append(
                ContextItem(
                    "knowledge",
                    redact_instructions(sanitise_fences(text)),
                    score=float(getattr(chunk, "score", 0.0)),
                    reference=reference,
                    authority=0.65,
                    origin="index",
                )
            )

        # An excerpt that already contains a symbol's line is better evidence
        # than the one-line record; keeping both spends budget saying it twice.
        if covered:
            items = [
                item
                for item in items
                if not self._within(item, covered)
            ]

        record["index_items"] = sum(1 for item in items if item.origin == "index")
        record["tokens"] = estimate_tokens(" ".join(
            item.text for item in items if item.origin == "index"
        ))
        if not record["chars"]:
            record["chars"] = sum(
                len(item.text) for item in items if item.origin == "index"
            )
        return items

    @staticmethod
    def _within(item: ContextItem, spans: list[tuple[str, int, int]]) -> bool:
        """Whether a context item is an AST record already covered by a span."""
        if item.origin != "ast" or not item.reference:
            return False
        location = _span(item.reference)
        if location is None:
            return False
        path, line, _end = location
        return any(
            path == start_path and first <= line <= last
            for start_path, first, last in spans
        )
