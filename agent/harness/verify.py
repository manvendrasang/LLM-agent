"""Checks that turn a plausible answer into a verified one.

Nothing here asks the model whether it did well. The checks are mechanical:
balanced code fences, compilable Python, imports and calls that resolve against
the workspace AST, citations that point at real sources, paths that exist, and
the project's own test command. A failed check is the input to one corrective
step, not a reason to restate the same answer.
"""

from __future__ import annotations

import ast
import re
import textwrap
from dataclasses import dataclass

from agent.tools import Workspace

_FENCE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)
_CITATION = re.compile(r"\[(\d{1,3})\]")
_REFUSAL = re.compile(
    r"(?i)\b(?:i (?:can ?not|can't|am unable to) (?:help|assist|do that|draw|"
    r"browse|access|open)|as an ai(?: language)? model|i(?:'m| am) a text-based|"
    r"i do not have access)"
)


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass(frozen=True)
class ValidationDecision:
    accepted: bool
    retry: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerificationReport:
    checks: tuple[Check, ...]

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    @property
    def failures(self) -> tuple[Check, ...]:
        return tuple(check for check in self.checks if not check.ok)

    def summary(self) -> str:
        if self.ok:
            return "all checks passed: " + ", ".join(c.name for c in self.checks)
        return "; ".join(f"{check.name}: {check.detail}" for check in self.failures)


def check_answer(answer: str) -> list[Check]:
    text = answer.strip() if isinstance(answer, str) else ""
    checks = [Check("non-empty", bool(text), "the answer is empty")]
    if not text:
        return checks
    refusal = _REFUSAL.search(text)
    checks.append(
        Check(
            "not-a-refusal",
            refusal is None,
            "the answer refuses the task"
            if refusal is None
            else f"refused with {refusal.group(0)!r}",
        )
    )
    checks.append(
        Check(
            "balanced-fences",
            text.count("```") % 2 == 0,
            "an unclosed code block would swallow the rest of the answer",
        )
    )
    bad: list[str] = []
    for match in _FENCE.finditer(text):
        language = match.group(1).lower()
        if language not in ("python", "py"):
            continue
        # A block nested under a list is indented for Markdown; dedent it
        # before asking whether the code itself is valid.
        try:
            compile(textwrap.dedent(match.group(2)), "<answer>", "exec")
        except SyntaxError as exc:
            bad.append(f"line {exc.lineno}: {exc.msg}")
    checks.append(
        Check("python-syntax", not bad, "; ".join(bad[:3]) or "python blocks compile")
    )
    return checks


_TEST_CLAIM = re.compile(
    r"(?i)\b(?:tests?|suite|tested|testing)\b[^.\n]{0,60}"
    r"\b(?:pass(?:ed|es|ing)?|succeed(?:ed|s)?|successful(?:ly)?|"
    r"green|verified|works?|working)\b"
)


_IDENT = re.compile(r"\b(?:[A-Z][A-Za-z0-9]*|[a-z][a-z0-9]*_[a-z0-9_]+)\b")


def check_goal_grounding(answer: str, codebase, goal: str) -> Check:
    """If the goal names a symbol, the answer must mention it or its file."""
    symbols = []
    for token in dict.fromkeys(_IDENT.findall(goal)):
        exact = [
            symbol
            for symbol in codebase.find(token)
            if symbol.name == token or symbol.qualified == token
        ]
        if exact:
            symbols.append(exact[0])
        if len(symbols) >= 2:
            break
    if not symbols:
        return Check("goal-grounding", True, "no named symbol to anchor")
    missing = [
        symbol
        for symbol in symbols
        if symbol.name not in answer and symbol.path not in answer
    ]
    if missing:
        first = missing[0]
        return Check(
            "goal-grounding",
            False,
            f"answer never mentions {first.name}, defined at "
            f"{first.path}:{first.line}",
        )
    return Check("goal-grounding", True, "names the symbol from the goal")


_ABSENCE = re.compile(
    r"(?i)(?:\b(?:does not|doesn't|do not|don't|no)\b[^.\n]{0,50}"
    r"\b(?:contain|include|mention|implement|have|use)\b"
    r"|\bnot explicitly (?:mention|implement|use|contain|include)\b)"
)


def check_absence_claims(answer: str, codebase, goal: str) -> Check:
    """An answer that says "this code does not X" must survive a code search."""
    match = _ABSENCE.search(answer)
    if match is None:
        return Check("grounded-claims", True, "no absence claim")
    hits = codebase.search(goal, limit=3)
    if not hits:
        return Check("grounded-claims", True, "no contradicting definition found")
    symbol, _ = hits[0]
    return Check(
        "grounded-claims",
        False,
        f"answer claims {match.group(0)!r}, but {symbol.path}:{symbol.line} "
        f"defines {symbol.qualified} for this request",
    )


def check_test_claims(answer: str, tests_passed: bool | None) -> Check:
    """Refuse an answer that reports test results no run produced."""
    if tests_passed is True:
        return Check("test-claims", True, "tests ran and passed")
    match = _TEST_CLAIM.search(answer)
    if match is None:
        return Check("test-claims", True, "no unverified test claim")
    if tests_passed is False:
        return Check(
            "test-claims",
            False,
            f"answer claims tests succeeded, but they failed: {match.group(0)!r}",
        )
    return Check(
        "test-claims",
        False,
        f"answer claims test results, but no test run verified them: {match.group(0)!r}",
    )


def check_citations(answer: str, source_count: int) -> Check:
    numbers = [int(value) for value in _CITATION.findall(answer)]
    if not numbers:
        return Check("citations", False, "no [n] citation in the answer")
    invalid = sorted({number for number in numbers if not 1 <= number <= source_count})
    if invalid:
        return Check(
            "citations",
            False,
            f"cites {invalid}, but only {source_count} sources were supplied",
        )
    return Check(
        "citations",
        True,
        f"{len(numbers)} citation(s), all within 1-{source_count}",
    )


def run_tests(
    workspace: Workspace,
    command: str = "python3 -m unittest discover -s tests",
    *,
    timeout: float = 300.0,
) -> Check:
    result = workspace.run_command(command, timeout=timeout)
    detail = result.output.strip()
    lines = detail.splitlines()
    tail = "\n".join(lines[-12:])
    return Check("tests", result.ok, tail or "no output from the test command")


def _call_problems(symbol, call: "ast.Call", *, bound: bool) -> list[str]:
    """Compare one call with the definition's AST signature."""
    signature = getattr(symbol, "signature", None)
    if signature is None:
        return []
    params = list(signature.positional)
    required = set(signature.required)
    if bound and params and params[0] in ("self", "cls"):
        required.discard(params.pop(0))
    keywords = [keyword.arg for keyword in call.keywords]
    provided = {name for name in keywords if name}
    unpacked = any(name is None for name in keywords)
    problems: list[str] = []

    if not signature.kwarg:
        unknown = sorted(
            name
            for name in provided
            if name not in params and name not in signature.keyword_only
        )
        if unknown:
            problems.append(f"unexpected keyword argument(s): {', '.join(unknown)}")

    starred = any(isinstance(argument, ast.Starred) for argument in call.args)
    if not starred:
        if not signature.vararg and len(call.args) > len(params):
            problems.append(
                f"accepts at most {len(params)} positional argument(s), "
                f"got {len(call.args)}"
            )
        supplied = set(params[: min(len(call.args), len(params))]) | provided
        if not unpacked:
            missing = sorted(required - supplied)
            if missing:
                problems.append(f"missing required argument(s): {', '.join(missing)}")
        duplicates = sorted(provided & set(params[: min(len(call.args), len(params))]))
        if duplicates:
            problems.append(f"argument(s) supplied twice: {', '.join(duplicates)}")
    return problems


def _returned_class(signature) -> str:
    text = (getattr(signature, "returns", "") or "").strip().strip("'\"")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", text):
        return ""
    return text.rsplit(".", 1)[-1]


def _resolve_call(codebase, call: "ast.Call") -> list[tuple[object, bool]]:
    """Project definitions a call could refer to, with bound/unbound state."""
    function = call.func
    if isinstance(function, ast.Name):
        name = function.id
        receiver = None
    elif isinstance(function, ast.Attribute):
        name = function.attr
        receiver = function.value
    else:
        return []
    candidates = [
        symbol for symbol in codebase.exact(name) if symbol.kind != "class"
    ]
    found: list[tuple[object, bool]] = []
    for symbol in candidates:
        bound = symbol.kind == "method"
        if isinstance(receiver, ast.Name):
            classes = codebase.exact(receiver.id, kind="class")
            if classes:
                # ``Workspace.read_file`` is an unbound instance method, but
                # ``Workspace.static_helper`` and ``Workspace.class_helper``
                # still receive the class at call time.
                first = symbol.signature.positional[:1]
                bound = not (first and first[0] == "self")
        found.append((symbol, bound))
    return found


def check_code_symbols(answer: str, codebase) -> Check:
    """Resolve code-sample imports and calls against the workspace AST."""
    if not isinstance(answer, str) or not answer.strip():
        return Check("code-symbols", True, "no code sample")
    if codebase is None:
        return Check("code-symbols", True, "no code map")

    problems: list[str] = []
    checked = 0
    for match in _FENCE.finditer(answer):
        language = match.group(1).lower()
        if language not in ("python", "py"):
            continue
        source = textwrap.dedent(match.group(2))
        try:
            tree = ast.parse(source, "<answer>")
        except SyntaxError:
            # ``python-syntax`` owns invalid snippets and reports them once.
            continue
        defined = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
        returned: dict[str, str] = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name) or not isinstance(node.value, ast.Call):
                continue
            for symbol, _ in _resolve_call(codebase, node.value):
                class_name = _returned_class(symbol.signature)
                if class_name:
                    returned[target.id] = class_name
                    break

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and not node.level:
                path = codebase.module_paths.get(node.module)
                if not path or path.endswith("__init__.py"):
                    continue
                top_level = {
                    symbol.name
                    for symbol in codebase.symbols
                    if symbol.path == path and "." not in symbol.qualified
                }
                for alias in node.names:
                    if alias.name == "*" or alias.name in top_level:
                        continue
                    elsewhere = [
                        symbol for symbol in codebase.symbols if symbol.name == alias.name
                    ]
                    if elsewhere:
                        symbol = elsewhere[0]
                        problems.append(
                            f"`{alias.name}` is not defined in `{node.module}`; "
                            f"it is {symbol.kind} `{symbol.qualified}` at "
                            f"{symbol.path}:{symbol.line}"
                        )

            if not isinstance(node, ast.Call):
                continue
            if isinstance(node.func, ast.Name) and node.func.id in defined:
                continue
            candidates = _resolve_call(codebase, node)
            if not candidates:
                continue
            checked += 1
            candidate_problems: list[str] = []
            for symbol, bound in candidates:
                issues = _call_problems(symbol, node, bound=bound)
                if not issues:
                    candidate_problems = []
                    break
                candidate_problems.extend(issues)
            if candidate_problems:
                symbol = candidates[0][0]
                expected = symbol.signature.display(bound=candidates[0][1])
                problems.append(
                    f"`{symbol.qualified}{expected}` at {symbol.path}:{symbol.line}: "
                    + "; ".join(dict.fromkeys(candidate_problems))
                )

        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute) or not isinstance(node.value, ast.Name):
                continue
            class_name = returned.get(node.value.id)
            if not class_name:
                continue
            classes = codebase.exact(class_name, kind="class")
            if not classes or node.attr in classes[0].members:
                continue
            problems.append(
                f"`{node.value.id}.{node.attr}` is not a member of "
                f"`{classes[0].qualified}` at {classes[0].path}:{classes[0].line}"
            )

    if problems:
        return Check("code-symbols", False, "; ".join(problems[:4]))
    return Check(
        "code-symbols",
        True,
        f"{checked} project call(s) match the workspace" if checked else "no project calls",
    )


def quality_gate(
    report: VerificationReport, *, retries_remaining: int = 0
) -> ValidationDecision:
    """Decide whether to accept, repair once, or report failure.

    Retrying is only useful while the answer exists and a repair pass is
    budgeted. A second failure is final; the caller must not loop.
    """
    if report.ok:
        return ValidationDecision(True, False, ())
    reasons = tuple(
        f"{check.name}: {check.detail}" for check in report.failures
    )
    return ValidationDecision(False, retries_remaining > 0, reasons)


def verify_answer(answer: str) -> VerificationReport:
    return VerificationReport(tuple(check_answer(answer)))
