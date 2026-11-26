"""Repository understanding from Python's own AST.

Tree-sitter is not available in a stdlib-only project, and for Python it is not
needed: ``ast`` gives exact classes, functions, methods and import edges. The
map answers the questions a small model cannot hold in its head -- where a
symbol lives, what a file imports, what breaks if it changes -- and returns a
small excerpt instead of the repository.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from agent.tools import IGNORED_DIRECTORIES

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*|[a-z0-9]+")


def words(text: str) -> set[str]:
    """Lower-case identifier words, splitting snake_case and camelCase."""
    expanded = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return {part.lower() for part in _WORD.findall(expanded) if len(part) > 1}


@dataclass(frozen=True)
class Signature:
    """The callable shape needed to check a code sample against the repo."""

    positional: tuple[str, ...] = ()
    required: tuple[str, ...] = ()
    keyword_only: tuple[str, ...] = ()
    vararg: str = ""
    kwarg: str = ""
    returns: str = ""

    def display(self, *, bound: bool = False) -> str:
        positional = list(self.positional)
        required = set(self.required)
        if bound and positional and positional[0] in ("self", "cls"):
            required.discard(positional.pop(0))
        values = [
            name if name in required else f"{name}=..."
            for name in positional
        ]
        if self.keyword_only:
            if not self.vararg:
                values.append("*")
            values.extend(
                name if name in required else f"{name}=..."
                for name in self.keyword_only
            )
        if self.vararg:
            values.append(f"*{self.vararg}")
        if self.kwarg:
            values.append(f"**{self.kwarg}")
        text = f"({', '.join(values)})"
        return f"{text} -> {self.returns}" if self.returns else text


def _signature_of(node: ast.FunctionDef | ast.AsyncFunctionDef) -> Signature:
    args = node.args
    positional = tuple(arg.arg for arg in (*args.posonlyargs, *args.args))
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    required = [
        name for name, default in zip(positional, defaults) if default is None
    ]
    keyword_only = tuple(arg.arg for arg in args.kwonlyargs)
    required.extend(
        name
        for name, default in zip(keyword_only, args.kw_defaults)
        if default is None
    )
    returns = ast.unparse(node.returns) if node.returns is not None else ""
    return Signature(
        positional=positional,
        required=tuple(required),
        keyword_only=keyword_only,
        vararg=args.vararg.arg if args.vararg else "",
        kwarg=args.kwarg.arg if args.kwarg else "",
        returns=returns,
    )


@dataclass(frozen=True)
class Symbol:
    name: str
    qualified: str
    kind: str  # "class", "function", "method"
    path: str
    line: int
    doc: str = ""
    signature: Signature = Signature()
    members: tuple[str, ...] = ()


class CodebaseMap:
    """Symbols, docstrings and an import graph for one directory tree."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise ValueError(f"root is not a directory: {root}")
        self.symbols: list[Symbol] = []
        self.module_paths: dict[str, str] = {}
        self.path_modules: dict[str, str] = {}
        self.imports: dict[str, set[str]] = {}
        self._importers: dict[str, set[str]] = {}
        self.build()

    # -- construction --------------------------------------------------

    def _files(self) -> Iterable[Path]:
        for path in sorted(self.root.rglob("*.py")):
            relative = path.relative_to(self.root)
            if any(part in IGNORED_DIRECTORIES for part in relative.parts[:-1]):
                continue
            yield path

    @staticmethod
    def _module_name(relative: Path) -> str:
        parts = list(relative.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts.pop()
        return ".".join(parts)

    def build(self) -> None:
        parsed: list[tuple[Path, str, ast.Module]] = []
        for path in self._files():
            try:
                text = path.read_text(encoding="utf-8")
                tree = ast.parse(text, filename=str(path))
            except (OSError, UnicodeDecodeError, SyntaxError, ValueError):
                continue
            relative = path.relative_to(self.root).as_posix()
            module = self._module_name(Path(relative))
            parsed.append((path, module, tree))
            self.module_paths[module] = relative
            self.path_modules[relative] = module
            self.imports.setdefault(relative, set())

        for path, module, tree in parsed:
            relative = path.relative_to(self.root).as_posix()
            self._collect_symbols(tree, relative)
            self.imports[relative] = self._imports_of(module, tree)

        for source, dependencies in self.imports.items():
            for dependency in dependencies:
                self._importers.setdefault(dependency, set()).add(source)

    def _collect_symbols(self, tree: ast.Module, relative: str) -> None:
        def members_of(node: ast.ClassDef) -> tuple[str, ...]:
            names: list[str] = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    names.append(item.name)
                elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                    names.append(item.target.id)
                elif isinstance(item, ast.Assign):
                    names.extend(
                        target.id
                        for target in item.targets
                        if isinstance(target, ast.Name)
                    )
            return tuple(dict.fromkeys(names))

        def visit(node: ast.AST, prefix: str) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, ast.ClassDef):
                    qualified = f"{prefix}{child.name}"
                    self.symbols.append(
                        Symbol(
                            child.name,
                            qualified,
                            "class",
                            relative,
                            child.lineno,
                            ast.get_docstring(child) or "",
                            members=members_of(child),
                        )
                    )
                    visit(child, qualified + ".")
                elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qualified = f"{prefix}{child.name}"
                    kind = "method" if isinstance(node, ast.ClassDef) else "function"
                    self.symbols.append(
                        Symbol(
                            child.name,
                            qualified,
                            kind,
                            relative,
                            child.lineno,
                            ast.get_docstring(child) or "",
                            _signature_of(child),
                        )
                    )
                    visit(child, qualified + ".")
                else:
                    visit(child, prefix)

        visit(tree, "")

    def _imports_of(self, module: str, tree: ast.Module) -> set[str]:
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    parts = module.split(".")
                    # A module's package is everything before its own name; for a
                    # package __init__, the package itself is the module.
                    if not module.endswith("__init__"):
                        parts = parts[:-1]
                    up = node.level - 1
                    if up:
                        parts = parts[:-up] if up <= len(parts) else []
                    prefix = ".".join(parts)
                    base = ".".join(part for part in (prefix, base) if part)
                if base:
                    found.add(base)
                for alias in node.names:
                    candidate = f"{base}.{alias.name}" if base else alias.name
                    if candidate in self.module_paths:
                        found.add(candidate)
        return found

    # -- queries -------------------------------------------------------

    def exact(self, name: str, *, kind: str | None = None) -> list[Symbol]:
        matches = [symbol for symbol in self.symbols if symbol.name == name]
        if kind:
            matches = [symbol for symbol in matches if symbol.kind == kind]
        return matches

    def find(self, name: str, *, kind: str | None = None) -> list[Symbol]:
        wanted = name.strip().lower()
        exact = [
            symbol
            for symbol in self.symbols
            if symbol.name.lower() == wanted or symbol.qualified.lower() == wanted
        ]
        if exact:
            matches = exact
        else:
            matches = [
                symbol
                for symbol in self.symbols
                if wanted in symbol.name.lower()
                or wanted in symbol.qualified.lower()
            ]
        if kind:
            matches = [symbol for symbol in matches if symbol.kind == kind]
        return matches

    def dependencies(self, path: str) -> list[str]:
        return sorted(self.imports.get(path.lstrip("./"), set()))

    def importers(self, path: str) -> list[str]:
        relative = path.lstrip("./")
        module = self.path_modules.get(relative, "")
        dependents: set[str] = set()
        for dependency, sources in self._importers.items():
            if not module:
                break
            if dependency == module or module.startswith(dependency + "."):
                dependents.update(sources)
            elif dependency.startswith(module + "."):
                dependents.update(sources)
        return sorted(dependents - {relative})

    def search(self, query: str, limit: int = 5) -> list[tuple[Symbol, int]]:
        wanted = words(query)
        if not wanted:
            return []
        scored: list[tuple[int, Symbol]] = []
        for symbol in self.symbols:
            name_words = words(symbol.name)
            doc_words = words(symbol.doc)
            lowered = symbol.name.lower()
            score = 0
            if lowered == " ".join(sorted(wanted)):
                score += 20
            if lowered in query.lower():
                score += 8
            score += 5 * len(wanted & name_words)
            score += len(wanted & doc_words)
            if score:
                scored.append((score, symbol))
        scored.sort(key=lambda pair: (-pair[0], pair[1].path, pair[1].line))
        return [(symbol, score) for score, symbol in scored[:limit]]

    def context(self, query: str, *, limit: int = 4, max_chars: int = 3000) -> str:
        """A compact, prompt-sized description of what the query names."""
        if limit < 1 or max_chars < 1:
            raise ValueError("limit and max_chars must be positive")
        lines: list[str] = []
        for symbol, _ in self.search(query, limit=limit):
            doc = symbol.doc.strip().splitlines()[0][:120] if symbol.doc.strip() else ""
            lines.append(
                f"{symbol.path}:{symbol.line} {symbol.kind} {symbol.qualified}"
                + (f" -- {doc}" if doc else "")
            )
        if not lines:
            return ""
        text = "Relevant definitions:\n" + "\n".join(lines)
        return text[:max_chars]
