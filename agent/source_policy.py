"""What a file is, and whether it may be treated as repository evidence.

Phase 1 showed that a run's own output ranked above the modules it described: a
``benchmark_results/*.json`` file contains the whole task vocabulary, so the
index loved it, and an answer could then cite the benchmark as proof of the
claim the benchmark recorded. The fix is a classification that is decided by
the path, not by how well the text matches a question.

Six classes are enough:

``source``        code and configuration that a reader may rely on
``documentation`` prose written for a reader (README, docs/)
``test``          test code
``generated``     derived output: benchmark results, traces, reports
``runtime``       state produced by execution: databases, logs, model weights
``unknown``       a text file whose role is not recognisable

The policy is a value, not a global: an index records the policy it was built
with, so a reader can see why a file was left out instead of guessing. It is
also overridable per path (``allow``) because a project may keep a generated
file it really does want indexed.
"""

from __future__ import annotations

from dataclasses import dataclass
from fnmatch import fnmatch
from pathlib import PurePosixPath

SOURCE = "source"
DOCUMENTATION = "documentation"
TEST = "test"
GENERATED = "generated"
RUNTIME = "runtime"
UNKNOWN = "unknown"

CLASSES = (SOURCE, DOCUMENTATION, TEST, GENERATED, RUNTIME, UNKNOWN)

AUTHORITATIVE_CLASSES = frozenset({SOURCE, DOCUMENTATION, TEST})

# Directories whose contents are derived or produced, never edited by hand.
GENERATED_DIRECTORIES = frozenset(
    {
        "benchmark_results",
        "reports",
        "build",
        "dist",
        "htmlcov",
        ".ipynb_checkpoints",
        ".freebuff",
        "node_modules",
        "cuda",
    }
)
RUNTIME_DIRECTORIES = frozenset(
    {".git", "logs", "state", "data", "models", "__pycache__", ".mypy_cache",
     ".pytest_cache", ".ruff_cache", ".venv", "venv", ".eggs"}
)

DOCUMENTATION_SUFFIXES = frozenset({".md", ".rst", ".adoc", ".txt"})
DOCUMENTATION_NAMES = frozenset(
    {"readme", "changelog", "changes", "license", "licence", "contributing",
     "authors", "notice", "copying"}
)
RUNTIME_SUFFIXES = frozenset(
    {
        ".db", ".sqlite", ".sqlite3", ".db-journal", ".dump", ".log", ".jsonl",
        ".trace", ".gguf", ".safetensors", ".pt", ".pth", ".onnx", ".pyc",
        ".pyo", ".pid", ".lock", ".coverage",
    }
)
GENERATED_SUFFIXES = frozenset({".ipynb"})
SOURCE_SUFFIXES = frozenset(
    {
        ".py", ".js", ".ts", ".jsx", ".tsx", ".sh", ".sql", ".html", ".css",
        ".toml", ".cfg", ".ini", ".yaml", ".yml", ".json", ".xml",
    }
)

# Path patterns that mark derived output even outside a generated directory.
GENERATED_PATTERNS = (
    "benchmark_results/*",
    "*/benchmark_results/*",
    "*/benchmark_results",
    "reports/*",
    "*/reports/*",
    "build/*",
    "dist/*",
    "*.egg-info/*",
    "htmlcov/*",
    "*.jsonl",
    "*.trace",
    "*.log",
    "*.dump",
    "*.sql.gz",
    "*.sqlite3",
    "*.sqlite",
    "*.db",
    "*.pyc",
    "*.gguf",
    "*.safetensors",
    "*.pt",
    "*.pth",
    "*.onnx",
)

POLICY_VERSION = 1


def _parts(path: str | PurePosixPath) -> tuple[str, ...]:
    text = str(path).replace("\\", "/").strip()
    while text.startswith("./"):
        text = text[2:]
    return PurePosixPath(text).parts


def classify_source(path: str | PurePosixPath) -> str:
    """The class of one repository path; never depends on file content."""
    parts = _parts(path)
    if not parts:
        return UNKNOWN
    lowered = [part.lower() for part in parts]
    name = lowered[-1]
    suffix = PurePosixPath(name).suffix

    # A generated or runtime directory wins over the file's own suffix, so
    # ``state/index.sqlite3`` is runtime and ``benchmark_results/run.json`` is
    # generated instead of both being read as configuration.
    for part in lowered[:-1]:
        if part in GENERATED_DIRECTORIES:
            return GENERATED
        if part in RUNTIME_DIRECTORIES:
            return RUNTIME
    if suffix in RUNTIME_SUFFIXES:
        return RUNTIME
    if suffix in GENERATED_SUFFIXES:
        return GENERATED
    if lowered[0] == "tests" or name.startswith("test_") or name.endswith(
        "_test.py"
    ) or name in {"conftest.py", "tests.py"}:
        return TEST
    if suffix in DOCUMENTATION_SUFFIXES or PurePosixPath(name).stem in (
        DOCUMENTATION_NAMES
    ) or "docs" in lowered[:-1]:
        return DOCUMENTATION
    if suffix in SOURCE_SUFFIXES or suffix in {".py", ".md"}:
        return SOURCE
    return UNKNOWN


@dataclass(frozen=True)
class SourceDecision:
    """One path's verdict, with the reason a reader can inspect."""

    included: bool
    source_class: str
    reason: str

    def as_dict(self) -> dict:
        return {
            "included": self.included,
            "source_class": self.source_class,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ContaminationPolicy:
    """Which source classes may enter an index or validate a claim.

    ``exclude_generated`` and ``exclude_runtime`` are the two switches that
    matter; ``allow`` re-includes specific paths (fnmatch) for the project that
    really does want its report indexed.
    """

    exclude_generated: bool = True
    exclude_runtime: bool = True
    patterns: tuple[str, ...] = GENERATED_PATTERNS
    allow: tuple[str, ...] = ()
    version: int = POLICY_VERSION

    def __post_init__(self) -> None:
        if self.version < 1:
            raise ValueError("policy version must be positive")

    def _allowed(self, path: str) -> bool:
        return any(fnmatch(path, pattern) for pattern in self.allow)

    def decision(self, path: str | PurePosixPath) -> SourceDecision:
        parts = _parts(path)
        text = "/".join(parts)
        source_class = classify_source(text)
        if self._allowed(text):
            return SourceDecision(True, source_class, "allowed by policy")
        if source_class == GENERATED and self.exclude_generated:
            return SourceDecision(False, source_class, "generated artifact")
        if source_class == RUNTIME and self.exclude_runtime:
            return SourceDecision(False, source_class, "runtime artifact")
        if self.exclude_generated and any(
            fnmatch(text, pattern) for pattern in self.patterns
        ):
            return SourceDecision(False, source_class, "generated artifact (pattern)")
        return SourceDecision(True, source_class, "indexed")

    def allows(self, path: str | PurePosixPath) -> bool:
        return self.decision(path).included

    def as_dict(self) -> dict:
        return {
            "version": self.version,
            "exclude_generated": self.exclude_generated,
            "exclude_runtime": self.exclude_runtime,
            "patterns": list(self.patterns),
            "allow": list(self.allow),
        }


DEFAULT_POLICY = ContaminationPolicy()
