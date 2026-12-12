"""Structured intermediate findings, separate from authoritative evidence.

A specialist step used to return a full report inside ``{"final": ...}``. That
made every step a second deliverable and asked a 3B model to write the same
material twice. A step now returns compact findings: a claim, the evidence ids
it rests on, the source locations, and its verification status.

Findings are *generated* material. They are never authoritative facts:

* a finding with no resolvable evidence is ``unverified``;
* a finding whose evidence ids do not resolve is ``unsupported``;
* only a finding backed by an authoritative registry entry is ``supported``.

The registry holds tool and context evidence, never findings, so a finding
cannot cite itself into validity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_EVIDENCE_ID = re.compile(r"^E\d{1,5}$")
_LOCATION = re.compile(
    r"^(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|md|json|toml|cfg|ini|ya?ml|"
    r"sql|sh|js|ts|html|css)(?::\d+(?:-\d+)?)?$"
)

SUPPORTED = "supported"
UNVERIFIED = "unverified"
UNSUPPORTED = "unsupported"
CONTRADICTED = "contradicted"


@dataclass(frozen=True)
class Finding:
    """One compact observation from a step, with its evidence links."""

    finding_id: str
    kind: str
    claim: str
    evidence: tuple[str, ...] = ()
    locations: tuple[str, ...] = ()
    status: str = UNVERIFIED
    requirements: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()
    source: str = "model"
    note: str = ""

    @property
    def validated(self) -> bool:
        return self.status == SUPPORTED

    def as_dict(self) -> dict:
        return {
            "finding_id": self.finding_id,
            "kind": self.kind,
            "claim": self.claim,
            "evidence": list(self.evidence),
            "locations": list(self.locations),
            "status": self.status,
            "requirements": list(self.requirements),
            "contradictions": list(self.contradictions),
            "source": self.source,
            "note": self.note,
        }


def _strings(value) -> tuple[str, ...]:
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, (list, tuple)):
        return ()
    return tuple(
        dict.fromkeys(
            str(item).strip() for item in value if str(item).strip()
        )
    )


class FindingStore:
    """The findings of one run, validated against that run's evidence."""

    def __init__(self, registry=None) -> None:
        self.registry = registry
        self._findings: list[Finding] = []
        self._counter = 0

    def _next_id(self) -> str:
        self._counter += 1
        return f"F{self._counter}"

    def add(
        self,
        *,
        kind: str,
        claim: str,
        evidence=(),
        locations=(),
        requirements=(),
        contradictions=(),
        source: str = "model",
        note: str = "",
    ) -> Finding | None:
        claim = " ".join(str(claim or "").split())
        if not claim:
            return None
        evidence_ids = tuple(
            item for item in _strings(evidence) if _EVIDENCE_ID.match(item)
        )
        locations = tuple(
            item for item in _strings(locations) if _LOCATION.match(item)
        )
        resolved = []
        authoritative = 0
        if self.registry is not None:
            for evidence_id in evidence_ids:
                entry = self.registry.resolve(evidence_id)
                if entry is None:
                    continue
                resolved.append(evidence_id)
                if getattr(entry, "authoritative", False):
                    authoritative += 1
        if evidence_ids and not resolved:
            status = UNSUPPORTED
            note = note or "the cited evidence ids do not resolve"
        elif authoritative:
            status = SUPPORTED
        else:
            status = UNVERIFIED
        finding = Finding(
            finding_id=self._next_id(),
            kind=(kind or "observation").strip()[:40],
            claim=claim[:500],
            evidence=tuple(resolved) or evidence_ids,
            locations=locations,
            status=status,
            requirements=_strings(requirements),
            contradictions=_strings(contradictions),
            source=source,
            note=note[:200],
        )
        self._findings.append(finding)
        return finding

    def add_from_step(self, step, payloads) -> tuple[Finding, ...]:
        """Record the findings one step returned, in order."""
        added: list[Finding] = []
        for payload in payloads or ():
            if not isinstance(payload, dict):
                continue
            claim = payload.get("claim") or payload.get("text") or ""
            finding = self.add(
                kind=str(payload.get("kind") or "observation"),
                claim=str(claim),
                evidence=payload.get("evidence") or (),
                locations=payload.get("locations") or (),
                requirements=payload.get("requirements") or (),
                contradictions=payload.get("contradictions") or (),
                source="model",
            )
            if finding is not None:
                added.append(finding)
        return tuple(added)

    def add_observation(self, claim: str, *, kind: str = "observation") -> Finding | None:
        """A finding the harness itself observed, still not authoritative."""
        return self.add(kind=kind, claim=claim, source="harness")

    @property
    def findings(self) -> tuple[Finding, ...]:
        return tuple(self._findings)

    def summary(self) -> dict:
        def count(key) -> dict:
            values: dict[str, int] = {}
            for finding in self._findings:
                value = key(finding)
                values[value] = values.get(value, 0) + 1
            return dict(sorted(values.items()))

        return {
            "findings": len(self._findings),
            "by_status": count(lambda finding: finding.status),
            "by_kind": count(lambda finding: finding.kind),
            "supported": sum(1 for f in self._findings if f.validated),
            "ids": [finding.finding_id for finding in self._findings],
        }

    def render(self, *, limit: int = 40) -> str:
        """A compact block for the synthesis prompt; no source bodies."""
        lines: list[str] = []
        for finding in self._findings[:limit]:
            evidence = f" evidence={','.join(finding.evidence)}" if finding.evidence else ""
            locations = (
                f" at={','.join(finding.locations)}" if finding.locations else ""
            )
            lines.append(
                f"- {finding.finding_id} [{finding.kind}, {finding.status}] "
                f"{finding.claim}{evidence}{locations}"
            )
        return "\n".join(lines)
