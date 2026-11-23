"""Check the machine, not the code: python, config, server, index, storage.

Every failure here is one a new machine hits before the first useful answer, so
the checks print one line each and the exit code says whether the setup is
usable. ``run_checks`` takes the client and the config, which keeps it testable
without a server.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from agent.config import Config, config_path, load_config
from agent.llm_client import LLMClientError, LocalLLMClient


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str


def _python_check(version: tuple[int, int, int]) -> Check:
    ok = version >= (3, 10)
    detail = f"{version[0]}.{version[1]}.{version[2]}"
    return Check("python>=3.10", ok, detail)


def _config_check() -> Check:
    path = config_path()
    if path is None:
        return Check("config", True, "no .llm-agent.json; using defaults")
    return Check("config", True, str(path))


def _storage_check(config: Config) -> Check:
    target = Path(config.chat_db)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=True):
            pass
    except OSError as exc:
        return Check("storage", False, f"{target.parent}: {exc}")
    return Check("storage", True, f"{target.parent} is writable")


def _index_check(config: Config) -> Check:
    if not config.index:
        return Check("index", True, "none configured")
    path = Path(config.index)
    if not path.is_file():
        return Check("index", False, f"missing: {path}")
    try:
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            count = connection.execute("SELECT count(*) FROM chunks").fetchone()
        finally:
            connection.close()
    except sqlite3.Error as exc:
        return Check("index", False, f"{path}: {exc}")
    total = count[0] if count else 0
    return Check("index", total > 0, f"{total} chunks in {path}")


def _server_checks(client: LocalLLMClient, config: Config) -> list[Check]:
    checks: list[Check] = []
    try:
        count = client.count_tokens("hello")
        checks.append(Check("tokenizer", count > 0, f"/tokenize ok ({count} tokens)"))
    except LLMClientError as exc:
        checks.append(Check("tokenizer", False, str(exc)))
        return checks

    try:
        prompt = client.count_prompt_tokens([{"role": "user", "content": "hi"}])
        checks.append(
            Check("chat template", prompt > 0, f"/apply-template ok ({prompt} tokens)")
        )
    except LLMClientError as exc:
        checks.append(Check("chat template", False, str(exc)))

    model = client.model or "(autodiscovered)"
    checks.append(Check("server", True, f"{config.base_url} model={model}"))
    return checks


def run_checks(
    config: Config,
    client: LocalLLMClient,
    *,
    version: tuple[int, int, int] = (
        sys.version_info.major,
        sys.version_info.minor,
        sys.version_info.micro,
    ),
) -> list[Check]:
    checks = [
        _python_check(version),
        _config_check(),
        _storage_check(config),
        _index_check(config),
    ]
    checks.extend(_server_checks(client, config))
    return checks


def format_checks(checks: Sequence[Check]) -> str:
    lines = [
        f"{'PASS' if check.ok else 'FAIL'}  {check.name:<16} {check.detail}"
        for check in checks
    ]
    failed = sum(1 for check in checks if not check.ok)
    lines.append("")
    lines.append(
        f"checks {len(checks)} | passed {len(checks) - failed} | failed {failed}"
    )
    return "\n".join(lines)


def main(
    argv: Sequence[str] | None = None,
    *,
    config: Config | None = None,
    client: LocalLLMClient | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent.doctor",
        description="Check that this machine can run the project.",
    )
    parser.add_argument("--config", default=None, metavar="PATH")
    parser.add_argument("--timeout", type=float, default=None)
    args = parser.parse_args(argv)

    try:
        loaded = config or load_config(args.config)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if client is None:
        client = LocalLLMClient(
            base_url=loaded.base_url,
            model=loaded.model or None,
            timeout_seconds=args.timeout or min(loaded.timeout_seconds, 10.0),
        )

    checks = run_checks(loaded, client)
    print(format_checks(checks))
    print(f"\n{loaded.describe()}")
    return 0 if all(check.ok for check in checks) else 1


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
