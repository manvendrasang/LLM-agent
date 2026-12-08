"""Check everything one command needs before it starts a model.

A missing GGUF, a ``llama-server`` that is not on PATH, or a server that is up
but has no model loaded all used to surface as an empty answer or a stack trace.
This module turns them into named checks with the command that fixes each one.
``agent doctor`` prints them; the web UI's startup can call ``checks`` too.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
from urllib.error import URLError
from urllib.request import urlopen

from agent.config import load_config, value
from agent.model_server import (
    DEFAULT_GPU_LAYERS,
    DEFAULT_MODEL_PATH,
    DEFAULT_MODEL_PORT,
)

MIN_PYTHON = (3, 10)


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""


def _model_served(base_url: str, timeout: float) -> tuple[bool, str]:
    try:
        with urlopen(f"{base_url.rstrip('/')}/v1/models", timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (URLError, OSError, ValueError) as exc:
        return False, f"{base_url} is not answering ({exc})"
    data = payload.get("data") if isinstance(payload, dict) else None
    names = [
        entry.get("id")
        for entry in (data or [])
        if isinstance(entry, dict) and isinstance(entry.get("id"), str)
    ]
    if not names:
        return False, f"{base_url} answered but lists no model"
    return True, f"{base_url} serves {', '.join(names)}"


def checks(
    config: dict | None = None,
    *,
    base_url: str | None = None,
    model_path: str | Path | None = None,
    timeout: float = 1.5,
) -> tuple[Check, ...]:
    """Every prerequisite, in the order a first run meets it."""
    config = config or {}
    url = base_url or value(config, "base_url", f"http://127.0.0.1:{DEFAULT_MODEL_PORT}")
    path = Path(
        model_path
        or value(config, "model_path", DEFAULT_MODEL_PATH)
    ).expanduser()
    results = [
        Check(
            "python",
            sys.version_info[:2] >= MIN_PYTHON,
            f"{sys.version.split()[0]} (needs {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+)",
            "install Python 3.10 or newer",
        )
    ]
    binary = shutil.which("llama-server")
    results.append(
        Check(
            "llama-server",
            binary is not None,
            binary or "not found on PATH",
            "install llama.cpp and put llama-server on PATH",
        )
    )
    # Only a local server would load this file; a hosted provider has no GGUF.
    provider = value(config, "provider", "local")
    local = "127.0.0.1" in url or "localhost" in url
    if provider == "local" and local:
        results.append(
            Check(
                "model file",
                path.is_file(),
                str(path) if path.is_file() else f"missing: {path}",
                "download a GGUF into models/gguf/ or set model_path in agent.json",
            )
        )
    served, detail = _model_served(url, timeout)
    results.append(
        Check(
            "inference server",
            served,
            detail,
            "run make ui (it starts llama-server) or start llama-server yourself",
        )
    )
    return tuple(results)


def format_checks(results: Sequence[Check]) -> str:
    lines = []
    for check in results:
        mark = "ok  " if check.ok else "FAIL"
        lines.append(f"{mark} {check.name}: {check.detail}")
        if not check.ok and check.fix:
            lines.append(f"     fix: {check.fix}")
    return "\n".join(lines)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="agent doctor",
        description="Check Python, llama-server, the GGUF file and the model server.",
    )
    parser.add_argument("--config", default=None, help="JSON config file to read")
    parser.add_argument("--base-url", default=None, help="inference server URL")
    parser.add_argument("--model-path", default=None, help="GGUF the UI would load")
    parser.add_argument("--gpu-layers", type=int, default=None)
    parser.add_argument("--timeout", type=float, default=1.5)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        config = load_config(args.config)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    results = checks(
        config,
        base_url=args.base_url,
        model_path=args.model_path,
        timeout=args.timeout,
    )
    print(format_checks(results))
    hint = config.get("model_path", DEFAULT_MODEL_PATH)
    if any(not check.ok for check in results):
        print(
            f"\nStart one with: make ui   (model {hint}, "
            f"gpu layers {config.get('gpu_layers', DEFAULT_GPU_LAYERS)})"
        )
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
