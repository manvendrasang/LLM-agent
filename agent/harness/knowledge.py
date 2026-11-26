"""A small knowledge index over the code map and an optional repo index.

The harness needs entities, relationships and evidence, not a vector database
for a few hundred files. Symbols and imports come from ``CodebaseMap``; ranked
excerpts come from the existing FTS index when one is supplied. Each result is
a ``ContextItem`` so the context ranker can merge it with memory and research.
"""

from __future__ import annotations

from agent.harness.codebase import CodebaseMap
from agent.harness.context import ContextItem


class KnowledgeIndex:
    """Entity discovery, dependency traversal and evidence retrieval."""

    def __init__(self, codebase: CodebaseMap, retriever=None) -> None:
        self.codebase = codebase
        self.retriever = retriever

    def context_items(
        self, query: str, *, limit: int = 4, max_chars: int = 2400
    ) -> list[ContextItem]:
        items: list[ContextItem] = []
        for symbol, score in self.codebase.search(query, limit=limit):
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
                )
            )
        if self.retriever is not None:
            try:
                chunks = self.retriever.search(query, limit=limit, max_chars=max_chars)
            except Exception:
                chunks = ()
            for chunk in chunks:
                items.append(
                    ContextItem(
                        "knowledge",
                        chunk.text.strip(),
                        score=float(getattr(chunk, "score", 0.0)),
                        reference=getattr(chunk, "location", getattr(chunk, "path", "")),
                        authority=0.65,
                    )
                )
        return items

