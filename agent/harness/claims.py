"""Deterministic checks for repository claims in an answer.

Four kinds of claim are checked, each against the tree rather than against the
model's confidence:

* a **citation** (``path:line``) must resolve: the file exists, it is inside
  the workspace, the range is valid, and any registered evidence for it still
  matches the file's content;
* a **source excerpt** -- a fenced block that names the file it came from --
  must match that file. Whitespace is normalised and an explicit omission
  marker is allowed; an invented function, statement or constant is not;
* a **symbol claim** ("``send_message`` is defined in ``agent/chat.py``") must
  agree with the AST and with the file text. Builtins, standard-library names
  and known third-party packages are not project claims;
* a **conclusive conclusion** ("this cannot fail", "this guarantees safety")
  is reported as *unverifiable*, because a static check cannot prove it.

The distinction that matters is between "the file exists" and "the file says
this". A citation to a real file that does not contain the claimed symbol is a
contradiction, not a pass. Proposed code, illustrative examples and code that
names no repository file are not excerpts and are not checked as such.
"""

from __future__ import annotations

import ast
import builtins
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from agent.harness.evidence import (
    GENERATED,
    RUNTIME,
    STALE,
    EvidenceRegistry,
    span_of,
)
from agent.source_policy import classify_source

_FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)
_SENTENCE = re.compile(r"[^.!?\n]+[.!?]?")
_CITED = re.compile(
    r"(?P<path>(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|md|toml|cfg|ini|json|"
    r"ya?ml|sql|sh|html|css|js|ts|txt))"
    r":(?P<start>\d+)(?:-(?P<end>\d+))?"
)
_BACKTICK_PATH = re.compile(
    r"`(?P<path>(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.(?:py|md|json|toml|cfg|ini|"
    r"ya?ml|sql|sh))`"
)
_BACKTICK_IDENT = re.compile(r"`(?P<name>[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)`")
_CLAIM_LINE = re.compile(
    r"^\s*(?:#|//|--)\s*(?:file:\s*)?"
    r"(?P<path>(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|md|json|toml|cfg|ini|"
    r"ya?ml|sql|sh|js|ts|html|css))"
    r"(?::(?P<start>\d+)(?:-(?P<end>\d+))?)?\s*$"
)
_OMISSION = re.compile(
    r"^\s*(?:#\s*)?(?:\.\.\.|\[\.\.\.\]|<\.\.\.>|\[truncated\]|"
    r"\.\.\.\s*omitted.*|#\s*omitted.*|\u2026)\s*$",
    re.I,
)
_PROPOSED = re.compile(
    r"(?i)\b(?:propos(?:e|ed|al)|suggest(?:ed|suggestion)?|you could (?:add|use|write)|"
    r"for example|examples? (?:of|below)|illustrat\w*|a possible (?:implementation|fix|"
    r"approach|design)|would look like|to fix, add|add (?:a|the) following|"
    r"pseudo-?code|sketch)\b"
)
_DEFINITION_CLAIM = re.compile(
    r"(?i)`(?P<name>[A-Za-z_][A-Za-z0-9_.]*)`[^.\n]{0,60}?\b(?:is|are)\s+"
    r"(?:defined|declared|implemented|located|found|resides?|lives?)\b[^.\n]{0,20}?"
    r"(?P<path>(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|md|json|toml|cfg|ini|"
    r"ya?ml|sql|sh|js|ts))(?::(?P<start>\d+)(?:-(?P<end>\d+))?)?"
)
_DEFINITION_CLAIM_REVERSED = re.compile(
    r"(?i)\b(?:defined|declared|implemented|located|found)\b[^.\n]{0,20}?"
    r"(?P<path>(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+\.(?:py|js|ts|md))"
    r"(?::(?P<start>\d+))?[^.\n]{0,20}?"
    r"`(?P<name>[A-Za-z_][A-Za-z0-9_.]*)`"
)
_DEF_LINE = re.compile(r"^\s*(?:async\s+)?def\s+(?P<name>\w+)|^\s*class\s+(?P<klass>\w+)")
_CONST_LINE = re.compile(
    r"^(?P<name>[A-Z][A-Z0-9_]{2,})\s*(?::\s*[^=]+)?=\s*(?P<value>.+?)\s*$"
)
_IMPORT_LINE = re.compile(
    r"^\s*(?:from\s+(?P<module>[A-Za-z_][\w.]*)\s+import\b|import\s+(?P<direct>[A-Za-z_][\w.]*))"
)
_PROSE_IMPORT = re.compile(
    r"(?i)\b(?:imports?|importing|depends on|rely on)\s+"
    r"`?(?P<module>[A-Za-z_][\w.]*)`?"
)
_CONST_VALUE_CLAIM = re.compile(
    r"(?i)`(?P<name>[A-Z][A-Z0-9_]{2,})`\s*(?:is|equals|=|of)\s*"
    r"(?P<value>-?\d+(?:\.\d+)?|'[^']*'|\"[^\"]*\"|True|False)"
)
_ABSOLUTE = re.compile(
    r"(?i)\b(?:cannot|can't|can never|will never|guarantees?|guaranteed|always|"
    r"never|proves?|proven|impossible|eliminates?|free of (?:bugs|risk)|"
    r"fully secure|is safe)\b"
)
_TOPIC = re.compile(
    r"(?i)\b(?:reliab\w*|security|safe(?:ty)?|correct\w*|race\w*|deadlock|injection|"
    r"leak\w*|corrupt\w*|failure|data loss)\b"
)
_TEST_TERMS = re.compile(r"(?i)\b(?:tests?|suite|verified|measured|benchmark)\b")

# Third-party packages an answer may legitimately name or use. The list is not
# a dependency check; it exists so that naming one is not read as a claim that
# this repository defines it.
_EXTERNAL = frozenset(
    {
        "requests", "numpy", "pandas", "yaml", "flask", "fastapi", "django",
        "torch", "transformers", "httpx", "pydantic", "bs4", "lxml",
        "matplotlib", "scipy", "sklearn", "click", "typer", "tqdm", "rich",
        "dotenv", "pytest", "sqlalchemy", "redis", "boto3", "jinja2", "aiohttp",
        "urllib3", "dateutil", "PIL", "cv2", "sklearn", "openai", "anthropic",
    }
)
_BUILTINS = frozenset(dir(builtins))
_STDLIB = frozenset(getattr(sys, "stdlib_module_names", frozenset()))


@dataclass(frozen=True)
class Diagnostic:
    """One precise reason a claim did not verify, in machine-readable form."""

    category: str
    claim: str
    claimed_location: str = ""
    actual: str = ""
    missing: str = ""
    status: str = "unsupported"  # unsupported | contradicted | unverifiable | untrusted
    repairable: bool = True

    def as_dict(self) -> dict:
        return {
            "category": self.category,
            "claim": self.claim,
            "claimed_location": self.claimed_location,
            "actual": self.actual,
            "missing": self.missing,
            "status": self.status,
            "repairable": self.repairable,
        }


# -- shared helpers ----------------------------------------------------


def _relative(path: str) -> str:
    text = str(path or "").replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    return text


def _inside(root: Path | None, path: str) -> Path | None:
    if root is None or not path:
        return None
    try:
        target = (Path(root) / _relative(path)).resolve()
    except (OSError, ValueError):
        return None
    root = Path(root).resolve()
    if target != root and root not in target.parents:
        return None
    return target


def _read(root: Path | None, path: str) -> list[str] | None:
    target = _inside(root, path)
    if target is None or not target.is_file():
        return None
    try:
        return target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None


def _normalise(lines: list[str]) -> list[str]:
    """Whitespace-only normalisation: trailing space and blank runs."""
    out = [line.rstrip() for line in lines]
    while out and not out[0].strip():
        out.pop(0)
    while out and not out[-1].strip():
        out.pop()
    collapsed: list[str] = []
    for line in out:
        if not line.strip() and collapsed and not collapsed[-1].strip():
            continue
        collapsed.append(line)
    return collapsed


def _norm_value(value: str) -> str:
    value = value.strip().rstrip(",")
    try:
        return repr(ast.literal_eval(value))
    except (ValueError, SyntaxError):
        return " ".join(value.split())


def _looks_like_literal(value: str) -> bool:
    """A one-line literal value, not the opening bracket of a long block."""
    text = value.strip().rstrip(",")
    if not text or text[-1] in "([{\\":
        return False
    try:
        ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return False
    return True


def _constants(path: Path) -> dict[str, str]:
    """Module and class level constants of one Python file, as ``repr``."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return {}
    found: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        for target in targets:
            if not isinstance(target, ast.Name) or not target.id.isupper():
                continue
            try:
                found[target.id] = repr(ast.literal_eval(node.value))
            except (ValueError, SyntaxError):
                continue
    return found


def _file_defines(lines: list[str] | None, name: str) -> bool:
    """Whether a file's text defines a function or class name."""
    if lines is None:
        return False
    pattern = re.compile(
        rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(name)}\b", re.M
    )
    return bool(pattern.search("\n".join(lines)))


def _contains(lines: list[str] | None, name: str) -> bool:
    if lines is None:
        return False
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    return bool(pattern.search("\n".join(lines)))


def _sentence(text: str, start: int, end: int) -> str:
    left = text.rfind("\n", 0, start) + 1
    right = text.find("\n", end)
    return text[left : right if right != -1 else len(text)]


def _repo_anchors(root: Path | None) -> frozenset[str]:
    """Top-level directory names; a path only claims the repository with one."""
    if root is None:
        return frozenset()
    try:
        return frozenset(
            entry.name for entry in Path(root).iterdir() if entry.is_dir()
        )
    except OSError:
        return frozenset()


def _repo_paths(answer: str, anchors: frozenset[str]) -> list[tuple[str, int, int]]:
    """Paths that point into the repository (top-level anchor or cited span)."""
    found: list[tuple[str, int, int]] = []
    for match in _CITED.finditer(answer):
        path = _relative(match.group("path"))
        found.append((path, int(match.group("start")), int(match.group("end") or match.group("start"))))
    for match in _BACKTICK_PATH.finditer(answer):
        path = _relative(match.group("path"))
        if anchors and path.split("/")[0] not in anchors:
            continue
        found.append((path, 0, 0))
    return list(dict.fromkeys(found))


def _knowledge_modules(codebase) -> frozenset[str]:
    if codebase is None:
        return frozenset()
    names = set(codebase.module_paths)
    names.update(path.rsplit(".", 1)[0] for path in list(names))
    for dependencies in getattr(codebase, "imports", {}).values():
        for dependency in dependencies:
            names.add(dependency)
            names.add(dependency.split(".")[0])
    return frozenset(names)


def _external_name(name: str) -> bool:
    top = name.split(".")[0]
    return top in _STDLIB or top in _EXTERNAL or name in _BUILTINS


# -- citations ---------------------------------------------------------


def check_source_citations(
    answer: str,
    root: str | Path | None,
    registry: EvidenceRegistry | None = None,
    *,
    revision: str = "",
) -> tuple[object, tuple[Diagnostic, ...]]:
    """Validate every ``path:line`` citation and every repository path claim."""
    from agent.harness.verify import Check

    if not isinstance(answer, str) or not answer.strip():
        return Check("source-citations", True, "no answer to cite"), ()
    registry = registry or EvidenceRegistry(root, revision=revision)
    anchors = _repo_anchors(Path(root) if root is not None else None)
    diagnostics: list[Diagnostic] = []
    checked = 0

    for path, start, end in _repo_paths(answer, anchors):
        location = f"{path}:{start}" + (f"-{end}" if end and end != start else "")
        if ".." in path.split("/"):
            # Container escape: the file may exist, but not as evidence about
            # this workspace.
            diagnostics.append(
                Diagnostic(
                    "outside-workspace",
                    "cited path leaves the workspace",
                    location,
                    "a repository citation must resolve inside the workspace",
                    status="contradicted",
                )
            )
            continue
        if anchors and path.split("/")[0] not in anchors:
            # A path outside the repository's own top level is not a claim
            # about this repository (``src/main.py`` in an example, a URL).
            continue
        lines = _read(Path(root), path)
        if lines is None:
            diagnostics.append(
                Diagnostic(
                    "missing-file",
                    "cited file does not exist",
                    location,
                    f"no such file under {Path(root) if root is not None else '.'}",
                    missing=path,
                    status="contradicted",
                )
            )
            continue
        if start:
            if not 1 <= start <= end <= len(lines):
                diagnostics.append(
                    Diagnostic(
                        "invalid-line-range",
                        "cited line range is outside the file",
                        location,
                        f"{path} has {len(lines)} line(s)",
                        status="contradicted",
                    )
                )
                continue
        entry = registry.resolve_reference(location, revision=revision)
        if entry is not None and entry.source_class in (GENERATED, RUNTIME):
            diagnostics.append(
                Diagnostic(
                    "contaminated-source",
                    "cited source is generated output, not repository source",
                    location,
                    f"source_class={entry.source_class}",
                    status="untrusted",
                )
            )
            continue
        if entry is not None:
            reason = registry.stale_reason(entry)
            if reason or entry.status == STALE:
                diagnostics.append(
                    Diagnostic(
                        "stale-source",
                        "cited content changed since the evidence was registered",
                        location,
                        reason or "registered digest differs from the file",
                        status="contradicted",
                    )
                )
                continue

    diagnostics.extend(_definition_location_claims(answer, Path(root), anchors))

    if diagnostics:
        detail = "; ".join(
            f"{item.category} at {item.claimed_location}: {item.claim}"
            for item in diagnostics[:4]
        )
        return Check("source-citations", False, detail), tuple(diagnostics)
    if checked:
        return (
            Check("source-citations", True, f"{checked} citation(s) resolve"),
            (),
        )
    return Check("source-citations", True, "no repository citation"), ()


def _definition_location_claims(
    answer: str, root: Path | None, anchors: frozenset[str]
) -> list[Diagnostic]:
    """A symbol claimed at a location must be at that location.

    This is the "existing but irrelevant citation" case: the file is real and
    the range is valid, but the named symbol is defined somewhere else, so the
    citation does not support the claim.
    """
    diagnostics: list[Diagnostic] = []
    seen: set[tuple[str, str]] = set()
    for pattern in (_DEFINITION_CLAIM, _DEFINITION_CLAIM_REVERSED):
        for match in pattern.finditer(answer):
            name = match.group("name").split(".")[-1]
            path = _relative(match.group("path"))
            if anchors and path.split("/")[0] not in anchors:
                continue
            start = int(match.group("start") or 0)
            end = int(match.group("end") or start) if start else 0
            key = (name, path)
            if key in seen:
                continue
            seen.add(key)
            lines = _read(root, path)
            if lines is None:
                continue  # reported by the citation check
            location = f"{path}:{start}-{end}" if start else path
            if start and 1 <= start <= end <= len(lines):
                span = "\n".join(lines[start - 1 : end])
            else:
                span = "\n".join(lines)
            if re.search(rf"\b{re.escape(name)}\b", span):
                continue
            definition = re.search(
                rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(name)}\b",
                "\n".join(lines),
                re.M,
            )
            if definition is None:
                if _contains(lines, name) and not start:
                    continue
            elif start:
                # A close line number is a rounding error, not an irrelevant
                # citation: only a definition far from the cited span counts.
                line = "\n".join(lines[: definition.start()]).count("\n") + 1
                if abs(line - start) <= 40:
                    continue
            else:
                continue
            diagnostics.append(
                Diagnostic(
                    "irrelevant-citation",
                    f"`{name}` is not at the cited location",
                    location,
                    "the cited span does not mention or define it",
                    missing=name,
                    status="contradicted",
                )
            )
    return diagnostics


# -- excerpts ----------------------------------------------------------


def _claimed_path(body: str) -> tuple[str, int | None, int | None] | None:
    for line in body.splitlines():
        if not line.strip():
            continue
        match = _CLAIM_LINE.match(line)
        if match is None:
            return None
        start = int(match.group("start")) if match.group("start") else None
        end = int(match.group("end")) if match.group("end") else start
        return _relative(match.group("path")), start, end
    return None


def _segments(lines: list[str]) -> list[list[str]]:
    """Split an excerpt on explicit omission markers."""
    segments: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        if _OMISSION.match(line):
            if current:
                segments.append(current)
                current = []
            continue
        current.append(line)
    if current:
        segments.append(current)
    return segments


def _matches_in_order(
    segments: list[list[str]], source: list[str]
) -> bool:
    position = 0
    for segment in segments:
        segment = _normalise(segment)
        if not segment:
            continue
        found = -1
        for index in range(position, len(source) - len(segment) + 1):
            if source[index : index + len(segment)] == segment:
                found = index
                break
        if found < 0:
            return False
        position = found + len(segment)
    return True


def check_source_excerpts(
    answer: str,
    root: str | Path | None,
    codebase=None,
) -> tuple[object, tuple[Diagnostic, ...]]:
    """Compare fenced blocks that claim a file against that file's text."""
    from agent.harness.verify import Check

    if not isinstance(answer, str) or "```" not in answer:
        return Check("source-excerpts", True, "no code block"), ()
    diagnostics: list[Diagnostic] = []
    verified = 0
    proposed = 0

    for match in _FENCE.finditer(answer):
        body = match.group(2)
        claim = _claimed_path(body)
        context = answer[max(0, match.start() - 300) : match.start()]
        if _PROPOSED.search(context.split("\n\n")[-1]):
            # A proposal may name the file it would change; it is not a quote
            # from that file and must not be graded as one.
            proposed += 1
            continue
        if claim is None:
            proposed += 1
            continue
        path, start, end = claim
        location = f"{path}:{start}-{end}" if start else path
        if _PROPOSED.search(body):
            proposed += 1
            continue
        lines = _read(Path(root), path)
        if lines is None:
            diagnostics.append(
                Diagnostic(
                    "missing-file",
                    "excerpt claims a file that does not exist",
                    location,
                    "no such file in the workspace",
                    missing=path,
                    status="contradicted",
                )
            )
            continue
        if classify_source(path) in (GENERATED, RUNTIME):
            # A run's own output is not source. Letting it validate a claim
            # would let a benchmark result confirm the claim it recorded.
            diagnostics.append(
                Diagnostic(
                    "contaminated-source",
                    "the quoted evidence is generated output, not source",
                    location,
                    f"source_class={classify_source(path)}",
                    status="untrusted",
                )
            )
            continue
        body_lines = body.splitlines()[1:]  # drop the path comment line
        if start and not (1 <= start <= end <= len(lines)):
            diagnostics.append(
                Diagnostic(
                    "invalid-line-range",
                    "excerpt claims a line range outside the file",
                    location,
                    f"{path} has {len(lines)} line(s)",
                    status="contradicted",
                )
            )
            continue
        if start:
            source = _normalise(lines[start - 1 : end])
        else:
            source = _normalise(lines)
        excerpt = _normalise(body_lines)
        if not excerpt:
            continue
        segments = _segments(body_lines)
        if len(segments) > 1 and _matches_in_order(segments, source):
            verified += 1
            continue
        if _matches_in_order([body_lines], source):
            verified += 1
            continue

        diagnostics.extend(
            _excerpt_diagnostics(
                Path(root), path, location, body_lines, lines, start, end
            )
        )

    if diagnostics:
        detail = "; ".join(
            f"{item.category} in {item.claimed_location}: {item.claim}"
            for item in diagnostics[:4]
        )
        return Check("source-excerpts", False, detail), tuple(diagnostics)
    if verified:
        return (
            Check("source-excerpts", True, f"{verified} excerpt(s) match the source"),
            (),
        )
    note = f"{proposed} proposed or unlabelled block(s) not treated as excerpts"
    return Check("source-excerpts", True, note), ()


def _excerpt_diagnostics(
    root: Path | None,
    path: str,
    location: str,
    body_lines: list[str],
    lines: list[str],
    start: int | None,
    end: int | None,
) -> list[Diagnostic]:
    """Explain why a claimed excerpt does not match its file."""
    diagnostics: list[Diagnostic] = []
    span = "\n".join(lines[start - 1 : end]) if start else "\n".join(lines)
    for line in body_lines:
        definition = _DEF_LINE.match(line)
        if definition:
            name = definition.group("name") or definition.group("klass")
            if not re.search(rf"\b(?:def|class)\s+{re.escape(name)}\b", span):
                diagnostics.append(
                    Diagnostic(
                        "invented-symbol",
                        f"`{name}` is not defined at the claimed location",
                        location,
                        f"no `def`/`class` {name} in the cited span",
                        missing=name,
                        status="contradicted",
                    )
                )
        constant = _CONST_LINE.match(line)
        if constant and _looks_like_literal(constant.group("value")):
            name = constant.group("name")
            if not re.search(rf"\b{re.escape(name)}\b", span):
                diagnostics.append(
                    Diagnostic(
                        "invented-constant",
                        f"`{name}` does not appear in the cited source",
                        location,
                        f"the file does not define {name}",
                        missing=name,
                        status="contradicted",
                    )
                )
    if not diagnostics:
        diagnostics.append(
            Diagnostic(
                "invented-excerpt",
                "the quoted lines are not in the cited file",
                location,
                "no contiguous or omission-separated match",
                status="unsupported",
            )
        )
    diagnostics.extend(_constant_mismatches(root, path, location, body_lines))
    return diagnostics


def _constant_mismatches(
    root: Path | None, path: str, location: str, body_lines: list[str]
) -> list[Diagnostic]:
    """Constants quoted with the wrong value are contradictions."""
    target = _inside(root, path)
    if target is None:
        return []
    actual = _constants(target)
    if not actual:
        return []
    diagnostics: list[Diagnostic] = []
    for line in body_lines:
        claim = _CONST_LINE.match(line)
        if claim is None or not _looks_like_literal(claim.group("value")):
            continue
        name, value = claim.group("name"), claim.group("value")
        if name not in actual:
            continue
        if _norm_value(value) != _norm_value(actual[name]):
            diagnostics.append(
                Diagnostic(
                    "incorrect-constant-value",
                    f"`{name}` is quoted as {value.strip()}",
                    location,
                    f"the file defines {name} = {actual[name]}",
                    status="contradicted",
                )
            )
    return diagnostics


# -- symbols -----------------------------------------------------------


def check_repository_claims(
    answer: str,
    codebase,
    root: str | Path | None = None,
    *,
    registry: EvidenceRegistry | None = None,
) -> tuple[object, tuple[Diagnostic, ...]]:
    """Verify symbols, imports and constants that an answer claims exist."""
    from agent.harness.verify import Check

    if not isinstance(answer, str) or not answer.strip():
        return Check("repository-claims", True, "no answer"), ()
    root_path = Path(root) if root is not None else None
    anchors = _repo_anchors(root_path)
    modules = _knowledge_modules(codebase)
    diagnostics: list[Diagnostic] = []
    verified = 0

    # 1. Backticked symbols tied to a repository path in the same sentence.
    for match in _BACKTICK_IDENT.finditer(answer):
        name = match.group("name")
        bare = name.split(".")[-1]
        sentence = _sentence(answer, match.start(), match.end())
        paths = [
            path
            for path, _start, _end in _repo_paths(sentence, anchors)
            if not anchors or path.split("/")[0] in anchors
        ]
        if not paths:
            continue
        if codebase is not None and (
            codebase.exact(bare) or codebase.find(bare, kind=None)
        ):
            verified += 1
            continue
        if _external_name(name) or bare in _BUILTINS:
            continue
        for path in paths:
            lines = _read(root_path, path)
            if lines is None:
                continue
            if _contains(lines, bare) or _file_defines(lines, bare):
                verified += 1
                break
        else:
            diagnostics.append(
                Diagnostic(
                    "invented-symbol",
                    f"`{name}` is claimed to exist in {paths[0]}",
                    paths[0],
                    "no such symbol in the workspace AST or in that file",
                    missing=bare,
                    status="contradicted",
                )
            )

    # 2. Constant values stated in prose.
    for match in _CONST_VALUE_CLAIM.finditer(answer):
        name, value = match.group("name"), match.group("value")
        location = ""
        actual: dict[str, str] = {}
        for path, _start, _end in _repo_paths(
            _sentence(answer, match.start(), match.end()), anchors
        ):
            target = _inside(root_path, path)
            if target is None:
                continue
            found = _constants(target)
            if name in found:
                location, actual = path, found
                break
        if not actual:
            if codebase is not None:
                continue
            continue
        if _norm_value(value) != _norm_value(actual[name]):
            diagnostics.append(
                Diagnostic(
                    "incorrect-constant-value",
                    f"`{name}` is stated as {value}",
                    location,
                    f"the file defines {name} = {actual[name]}",
                    status="contradicted",
                )
            )
        else:
            verified += 1

    # 3. Prose that says the project imports a module it does not import.
    for match in _PROSE_IMPORT.finditer(answer):
        module = match.group("module")
        sentence = _sentence(answer, match.start(), match.end())
        if not [
            path
            for path, _start, _end in _repo_paths(sentence, anchors)
            if not anchors or path.split("/")[0] in anchors
        ]:
            continue
        top = module.split(".")[0]
        if top in modules or module in modules or top in _STDLIB or top in _BUILTINS:
            continue
        diagnostics.append(
            Diagnostic(
                "invented-import",
                f"`{module}` is claimed to be imported by the project",
                sentence[:80],
                "the repository neither contains nor imports that module",
                missing=module,
                status="contradicted",
            )
        )

    # 4. Imports in fenced code that claims to quote a file, or that the prose
    #    explicitly attributes to a repository file.
    for match in _FENCE.finditer(answer):
        body = match.group(2)
        context = answer[max(0, match.start() - 400) : match.start()]
        claim = _claimed_path(body)
        attributed = bool(_repo_paths(context, anchors)) and re.search(
            r"(?i)\bimports?\b", context
        )
        if claim is None and not attributed:
            continue
        if _PROPOSED.search(context.split("\n\n")[-1]):
            continue
        for line in body.splitlines():
            found = _IMPORT_LINE.match(line)
            if found is None:
                continue
            module = found.group("module") or found.group("direct") or ""
            top = module.split(".")[0]
            if not module or module in modules or top in modules:
                continue
            if _external_name(module):
                continue
            diagnostics.append(
                Diagnostic(
                    "invented-import",
                    f"`{module}` is claimed to be imported by the project",
                    claim[0] if claim else "answer",
                    "the repository neither contains nor imports that module",
                    missing=module,
                    status="contradicted",
                )
            )

    if diagnostics:
        detail = "; ".join(
            f"{item.category}: {item.claim}" for item in diagnostics[:4]
        )
        return Check("repository-claims", False, detail), tuple(diagnostics)
    if verified:
        return (
            Check("repository-claims", True, f"{verified} symbol claim(s) verified"),
            (),
        )
    return Check("repository-claims", True, "no repository symbol claim"), ()


# -- conclusions -------------------------------------------------------


def check_conclusive_claims(
    answer: str, *, intent: str = "general", anchored: bool = False
) -> tuple[object, tuple[Diagnostic, ...]]:
    """Absolute safety/reliability conclusions that no check establishes.

    Only an answer that is about this repository (``anchored``) or a review-type
    task is assessed: an ordinary chat answer is allowed to be emphatic without
    the harness calling it a repository claim.
    """
    from agent.harness.verify import Check

    if not isinstance(answer, str) or not answer.strip():
        return Check("conclusive-claims", True, "no answer"), ()
    if not anchored and intent not in (
        "architecture", "review", "research", "debugging"
    ):
        return Check("conclusive-claims", True, "not a review-type answer"), ()
    diagnostics: list[Diagnostic] = []
    for match in _ABSOLUTE.finditer(answer):
        sentence = _sentence(answer, match.start(), match.end())
        if not _TOPIC.search(sentence):
            continue
        if _CITED.search(sentence) or re.search(r"\[\d+\]", sentence):
            continue
        if _TEST_TERMS.search(sentence):
            continue
        diagnostics.append(
            Diagnostic(
                "unsupported-conclusion",
                f"conclusive claim: {sentence.strip()[:160]}",
                "",
                "no cited source or test result establishes this",
                status="unverifiable",
                repairable=False,
            )
        )
        if len(diagnostics) >= 2:
            break
    if diagnostics:
        return (
            Check("conclusive-claims", True, "conclusions are unverified, not proven"),
            tuple(diagnostics),
        )
    return Check("conclusive-claims", True, "no absolute conclusion"), ()


# -- one call for the harness -----------------------------------------


def evidence_checks(
    answer: str,
    *,
    root: str | Path | None,
    codebase=None,
    registry: EvidenceRegistry | None = None,
    revision: str = "",
    intent: str = "general",
) -> tuple[list[object], list[Diagnostic]]:
    """All repository-claim checks plus one flat diagnostic list."""
    checks = []
    diagnostics: list[Diagnostic] = []
    anchors = _repo_anchors(Path(root) if root is not None else None)
    anchored = bool(_repo_paths(answer, anchors)) or bool(
        re.search(
            r"(?i)\b(?:this|the) (?:repository|project|codebase)\b", answer
        )
    )
    for factory in (
        lambda: check_source_citations(answer, root, registry, revision=revision),
        lambda: check_source_excerpts(answer, root, codebase),
        lambda: check_repository_claims(answer, codebase, root, registry=registry),
        lambda: check_conclusive_claims(
            answer, intent=intent, anchored=anchored
        ),
    ):
        check, found = factory()
        checks.append(check)
        diagnostics.extend(found)
    return checks, diagnostics
