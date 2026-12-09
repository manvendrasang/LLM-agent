"""A per-run registry of evidence, with provenance and validation state.

Phase 1 delivered real excerpts and still verbatim-invented ones passed
verification, because nothing recorded *what* evidence the run had and nothing
could say whether a citation referred to it. This module is that record.

Every entry keeps an id, an origin, a path and line span, a content digest, the
repository revision, the symbols the span is known to define, a trust class and
a validation status. Entries are registered from the four sources the harness
already has -- indexed excerpts, direct file reads, AST symbol records and tool
execution results -- plus external research sources.

Two distinctions do the work:

* **trust** separates authoritative source material from derived or untrusted
  material. An AST record is ``derived``: a symbol summary proves a name and a
  location, not a function's implementation or behaviour. A benchmark result is
  ``untrusted``: it is a record of a run, and it cannot validate a claim about
  the code it describes.
* **status** separates "this evidence exists" from "this evidence still says
  what the run saw". A digest mismatch is a stale reference, not a match.

No source body is kept here: an entry stores a digest, never the text. The
digest is enough to prove a citation resolves, and it keeps telemetry free of
source content.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from agent.source_policy import (
    AUTHORITATIVE_CLASSES,
    GENERATED,
    RUNTIME,
    SOURCE,
    UNKNOWN,
    classify_source,
)

AUTHORITATIVE = "authoritative"
DERIVED = "derived"
UNTRUSTED = "untrusted"

VERIFIED = "verified"
UNVERIFIED = "unverified"
INVALID = "invalid"
STALE = "stale"
UNAVAILABLE = "unavailable"

_TRUST_BY_ORIGIN = {
    "index": AUTHORITATIVE,
    "file": AUTHORITATIVE,
    "external": DERIVED,
    "ast": DERIVED,
    "tool": DERIVED,
    "memory": UNTRUSTED,
    "answer": UNTRUSTED,
    "benchmark": UNTRUSTED,
}

# ``path:start-end`` or ``path:line``. Paths may not contain a colon on the
# platforms this harness runs on, so the last colon is the separator.
_SPAN = re.compile(r"^(?P<path>.+?):(?P<start>\d+)(?:-(?P<end>\d+))?$")


def span_of(reference: str) -> tuple[str, int, int] | None:
    """``path:start-end`` as ``(path, start, end)``, or None."""
    match = _SPAN.match(str(reference or "").strip())
    if match is None:
        return None
    start = int(match.group("start"))
    end = int(match.group("end") or start)
    return match.group("path"), start, end


def digest_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def digest_span(lines: list[str], start: int, end: int) -> str:
    """Digest of one inclusive line range, one-based."""
    if start < 1 or end < start or end > len(lines):
        return ""
    return digest_text("\n".join(lines[start - 1 : end]))


@dataclass(frozen=True)
class EvidenceEntry:
    """One piece of evidence this run may cite."""

    evidence_id: str
    origin: str
    reference: str
    trust: str
    status: str
    source_class: str
    path: str | None = None
    start_line: int | None = None
    end_line: int | None = None
    digest: str = ""
    revision: str = ""
    symbols: tuple[str, ...] = ()
    available: bool = True
    note: str = ""

    @property
    def authoritative(self) -> bool:
        """Whether this entry may establish a claim about the repository.

        A derived record may point at a location but cannot prove behaviour; a
        generated or runtime artifact may not validate anything, which is the
        Phase 1 contamination defect.
        """
        return self.trust == AUTHORITATIVE and self.source_class in (
            AUTHORITATIVE_CLASSES | {SOURCE}
        )

    @property
    def resolves(self) -> bool:
        return self.status in (VERIFIED, STALE)

    def as_dict(self) -> dict:
        """Telemetry shape: no source text, digest prefix only."""
        return {
            "evidence_id": self.evidence_id,
            "origin": self.origin,
            "reference": self.reference,
            "trust": self.trust,
            "status": self.status,
            "source_class": self.source_class,
            "path": self.path,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "digest": self.digest[:16],
            "revision": self.revision[:12],
            "symbols": list(self.symbols),
            "available": self.available,
            "note": self.note,
        }


class EvidenceRegistry:
    """Evidence for one run, keyed by a stable id and by its reference."""

    def __init__(self, root: str | Path | None, *, revision: str = "") -> None:
        self.root = Path(root).resolve() if root is not None else None
        self.revision = revision or ""
        self._entries: dict[str, EvidenceEntry] = {}
        self._keys: dict[str, str] = {}
        self._references: dict[str, str] = {}
        self._order: list[str] = []
        self._counter = 0
        self.tool_calls = 0

    # -- reading the tree ----------------------------------------------

    def _path(self, path: str) -> Path | None:
        if self.root is None or not path:
            return None
        try:
            target = (self.root / path).resolve()
        except (OSError, ValueError):
            return None
        if target != self.root and self.root not in target.parents:
            return None
        return target

    def read_lines(self, path: str) -> list[str] | None:
        target = self._path(path)
        if target is None or not target.is_file():
            return None
        try:
            return target.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return None

    def file_digest(self, path: str) -> str:
        lines = self.read_lines(path)
        return "" if lines is None else digest_text("\n".join(lines))

    # -- registration ---------------------------------------------------

    def _next_id(self) -> str:
        self._counter += 1
        return f"E{self._counter}"

    def register(
        self,
        *,
        origin: str,
        path: str | None = None,
        start_line: int | None = None,
        end_line: int | None = None,
        text: str = "",
        symbols: Iterable[str] = (),
        revision: str | None = None,
        trust: str | None = None,
        reference: str = "",
        source_class: str | None = None,
        note: str = "",
        available: bool | None = None,
        validate: bool = True,
    ) -> EvidenceEntry:
        """Add one entry; registering the same span twice returns the first."""
        origin = (origin or "tool").strip() or "tool"
        if path:
            path = str(path).replace("\\", "/").strip()
            while path.startswith("./"):
                path = path[2:]
        if reference and not path:
            parsed = span_of(reference)
            if parsed:
                path, start_line, end_line = parsed[0], parsed[1], parsed[2]
        if path and start_line is not None and end_line is None:
            end_line = start_line

        lines = self.read_lines(path) if path else None
        exists = lines is not None
        if start_line is not None and end_line is not None and exists:
            valid_range = 1 <= start_line <= end_line <= len(lines)
        else:
            valid_range = True
        if text:
            digest = digest_text(text)
        elif exists and start_line is not None and end_line is not None:
            digest = digest_span(lines, start_line, end_line)
        elif exists:
            digest = digest_text("\n".join(lines))
        else:
            digest = ""

        if source_class is None:
            source_class = classify_source(path) if path else UNKNOWN
        if trust is None:
            trust = _TRUST_BY_ORIGIN.get(origin, DERIVED)
            if source_class in (GENERATED, RUNTIME):
                trust = UNTRUSTED
        if origin == "ast" and not note:
            # A symbol record proves a name and a location, not behaviour.
            note = "symbol summary, not implementation"
        if available is None:
            available = exists or origin in ("ast", "external", "tool")
        if not reference:
            reference = (
                f"{path}:{start_line}-{end_line}"
                if path and start_line is not None
                else (path or origin)
            )

        status = VERIFIED
        if validate:
            if path and not exists:
                status = UNAVAILABLE
            elif not valid_range:
                status = INVALID
        previous = self._references.get(reference)
        if previous is not None:
            entry = self._entries[previous]
            # A later registration with the same reference and a different
            # digest is a modified source, not a new piece of evidence.
            if text and entry.digest and entry.digest != digest:
                refreshed = EvidenceEntry(
                    **{
                        **entry.__dict__,
                        "status": STALE,
                        "digest": digest,
                        "note": "reference changed since it was registered",
                    }
                )
                return self._replace(refreshed)
            if symbols and not entry.symbols:
                refreshed = EvidenceEntry(
                    **{**entry.__dict__, "symbols": tuple(dict.fromkeys(symbols))}
                )
                return self._replace(refreshed)
            return entry

        key = "|".join(
            [origin, path or "", str(start_line or 0), str(end_line or 0), digest]
        )
        if key in self._keys:
            return self._entries[self._keys[key]]
        entry = EvidenceEntry(
            evidence_id=self._next_id(),
            origin=origin,
            reference=reference,
            trust=trust,
            status=status,
            source_class=source_class,
            path=path,
            start_line=start_line,
            end_line=end_line,
            digest=digest,
            revision=(self.revision if revision is None else revision),
            symbols=tuple(dict.fromkeys(symbols)),
            available=bool(available),
            note=note,
        )
        self._entries[entry.evidence_id] = entry
        self._keys[key] = entry.evidence_id
        self._references[reference] = entry.evidence_id
        self._order.append(entry.evidence_id)
        return entry

    def _replace(self, entry: EvidenceEntry) -> EvidenceEntry:
        self._entries[entry.evidence_id] = entry
        return entry

    def register_context_item(self, item, *, revision: str | None = None):
        """Register one context item, if it is repository evidence.

        Memory items are previous model answers; research items are external.
        Memory is registered as untrusted when it carries a reference, so a
        recalled answer can never be quoted back as if it were source.
        """
        origin = getattr(item, "origin", "") or ""
        reference = getattr(item, "reference", "") or ""
        if origin in ("index", "file", "ast"):
            parsed = span_of(reference)
            if parsed is None and origin == "ast" and reference:
                parsed = span_of(reference)
            return self.register(
                origin=origin,
                path=parsed[0] if parsed else None,
                start_line=parsed[1] if parsed else None,
                end_line=parsed[2] if parsed else None,
                reference=reference if parsed is None else "",
                revision=revision,
                note="symbol summary, not implementation"
                if origin == "ast"
                else "",
            )
        if origin == "memory" and reference:
            return self.register(
                origin="memory",
                reference=reference,
                trust=UNTRUSTED,
                note="previous model answer",
                validate=False,
            )
        return None

    def register_external(self, title: str, url: str, *, snippet: str = ""):
        return self.register(
            origin="external",
            reference=url or title,
            text=snippet,
            source_class=UNKNOWN,
            trust=DERIVED,
            note=f"external source: {title}"[:200],
            validate=False,
        )

    def register_tool_result(
        self, name: str, arguments: dict, output: str, *, ok: bool = True
    ):
        """Record a tool call's evidence without recording its full output."""
        self.tool_calls += 1
        arguments = arguments if isinstance(arguments, dict) else {}
        if name == "read_file":
            path = str(arguments.get("path", "")).replace("\\", "/")
            header = re.search(
                r"^(?P<path>\S+) lines (?P<start>\d+)-(?P<end>\d+) of (?P<total>\d+)",
                (output or "").strip(),
            )
            if header:
                return self.register(
                    origin="file",
                    path=header.group("path"),
                    start_line=int(header.group("start")),
                    end_line=int(header.group("end")),
                    note="direct file read",
                )
            if path:
                return self.register(
                    origin="file", path=path, note="direct file read"
                )
            return None
        if name == "search_repo":
            query = str(arguments.get("query", ""))[:120]
            return self.register(
                origin="index",
                reference=f"tool:search_repo:{digest_text(query)[:8]}",
                note=f"tool excerpt search: {query}"[:200],
                validate=False,
            )
        if name in ("find_symbol", "dependencies"):
            target = str(arguments.get("name") or arguments.get("path") or "")
            return self.register(
                origin="ast",
                reference=f"tool:{name}:{target}"[:200],
                note="symbol lookup, not implementation",
                validate=False,
            )
        return self.register(
            origin="tool",
            reference=f"tool:{name}:{digest_text(output or '')[:12]}",
            trust=DERIVED,
            note=f"tool output: {name}"[:200],
            validate=False,
        )

    # -- resolution -----------------------------------------------------

    def resolve(self, evidence_id: str) -> EvidenceEntry | None:
        """An entry by id, ``E<n>``, or by reference; None if it is unknown."""
        key = str(evidence_id or "").strip()
        if not key:
            return None
        if key in self._entries:
            return self._entries[key]
        if key in self._references:
            return self._entries[self._references[key]]
        return None

    def resolve_reference(
        self, reference: str, *, revision: str | None = None
    ) -> EvidenceEntry | None:
        """Resolve ``path:start-end`` against the tree and the registry.

        An unknown reference is registered here first, so every citation in an
        answer has an id that resolves. The returned entry states whether the
        file exists, whether the range is valid, and whether the content still
        matches what was registered earlier.
        """
        reference = str(reference or "").strip()
        parsed = span_of(reference)
        if parsed is None:
            path, start, end = reference, None, None
        else:
            path, start, end = parsed
        if start is not None:
            # ``path:12`` and ``path:12-12`` name the same span; an earlier
            # registration under either spelling is the evidence to validate.
            for candidate in (f"{path}:{start}-{end}", f"{path}:{start}"):
                known = self._references.get(candidate)
                if known is not None:
                    return self._revalidate(self._entries[known])
        entry = self.register(
            origin="answer",
            path=path,
            start_line=start,
            end_line=end,
            revision=revision,
            trust=DERIVED,
            note="resolved from an answer citation",
        )
        if start is None:
            return entry
        lines = self.read_lines(path)
        if lines is None:
            if entry.status != UNAVAILABLE:
                return self._replace(
                    EvidenceEntry(**{**entry.__dict__, "status": UNAVAILABLE})
                )
            return entry
        if not (1 <= start <= end <= len(lines)):
            return self._replace(
                EvidenceEntry(
                    **{
                        **entry.__dict__,
                        "status": INVALID,
                        "note": f"{path} has {len(lines)} line(s)",
                    }
                )
            )
        return entry

    def _revalidate(self, entry: EvidenceEntry) -> EvidenceEntry:
        """Re-check a known entry against the tree without re-registering it."""
        lines = self.read_lines(entry.path or "")
        if entry.path and lines is None:
            return self._replace(
                EvidenceEntry(**{**entry.__dict__, "status": UNAVAILABLE})
            )
        if (
            entry.path
            and entry.start_line is not None
            and entry.end_line is not None
            and lines is not None
            and not (1 <= entry.start_line <= entry.end_line <= len(lines))
        ):
            return self._replace(
                EvidenceEntry(
                    **{
                        **entry.__dict__,
                        "status": INVALID,
                        "note": f"{entry.path} has {len(lines)} line(s)",
                    }
                )
            )
        reason = self.stale_reason(entry)
        if reason is not None:
            return self._replace(
                EvidenceEntry(
                    **{**entry.__dict__, "status": STALE, "note": reason}
                )
            )
        return entry

    def stale_reason(self, entry: EvidenceEntry) -> str | None:
        """Why a registered file evidence entry no longer matches, or None."""
        if entry.path is None or not entry.digest:
            return None
        lines = self.read_lines(entry.path)
        if lines is None:
            return f"{entry.path} is missing"
        current = (
            digest_span(lines, entry.start_line, entry.end_line)
            if entry.start_line is not None and entry.end_line is not None
            else digest_text("\n".join(lines))
        )
        if current and current != entry.digest:
            return f"{entry.path} changed since the evidence was registered"
        return None

    # -- reporting ------------------------------------------------------

    @property
    def entries(self) -> tuple[EvidenceEntry, ...]:
        return tuple(self._entries[key] for key in self._order)

    def ids(self) -> tuple[str, ...]:
        return tuple(self._order)

    def authoritative(self) -> tuple[EvidenceEntry, ...]:
        return tuple(entry for entry in self.entries if entry.authoritative)

    def by_origin(self, origin: str) -> tuple[EvidenceEntry, ...]:
        return tuple(entry for entry in self.entries if entry.origin == origin)

    def summary(self) -> dict:
        """Counts and ids only: a trace must not carry source content."""
        def count(key) -> dict:
            values: dict[str, int] = {}
            for entry in self.entries:
                value = key(entry)
                values[value] = values.get(value, 0) + 1
            return dict(sorted(values.items()))

        return {
            "entries": len(self._order),
            "tool_calls": self.tool_calls,
            "by_origin": count(lambda entry: entry.origin),
            "by_trust": count(lambda entry: entry.trust),
            "by_status": count(lambda entry: entry.status),
            "by_source_class": count(lambda entry: entry.source_class),
            "authoritative": len(self.authoritative()),
            "untrusted": sum(1 for entry in self.entries if entry.trust == UNTRUSTED),
            "revision": self.revision[:12],
            "ids": list(self._order),
        }
