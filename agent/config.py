"""One optional JSON config file, read by the CLI and the web UI.

The project is stdlib-only and supports Python 3.10, so the format is JSON
rather than TOML (``tomllib`` arrived in 3.11). Every key is optional; a command
line flag still wins over the file, so the file only changes defaults.

Lookup order: an explicit ``--config PATH``, then ``$LLM_AGENT_CONFIG``, then
``./agent.json``. There is no home-directory file: the project is self-contained
and nothing outside it is read or written.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

CONFIG_ENV = "LLM_AGENT_CONFIG"
DEFAULT_NAME = "agent.json"

# Every key the file may set. Unknown keys are an error rather than a typo that
# silently does nothing.
ALLOWED_KEYS = (
    "root",
    "db",
    "provider",
    "base_url",
    "model",
    "model_path",
    "model_port",
    "gpu_layers",
    "context_tokens",
    "port",
    "host",
    "max_steps",
    "temperature",
    "max_tokens",
    "timeout",
    "verify",
    "approve_writes",
    "read_only",
    "allow_write",
    "deny",
    "allow_programs",
    "audit",
    "trace",
)

# Settings that take one string or a list of strings.
LIST_KEYS = ("allow_write", "deny", "allow_programs")


def config_path(explicit: str | Path | None = None) -> Path | None:
    """The config file to read, or None when none was named or exists."""
    if explicit is not None:
        return Path(explicit).expanduser()
    from_env = os.environ.get(CONFIG_ENV)
    if from_env:
        return Path(from_env).expanduser()
    local = Path(DEFAULT_NAME)
    return local if local.is_file() else None


def load_config(explicit: str | Path | None = None) -> dict[str, Any]:
    """Read the config file; a missing explicit path is an error."""
    explicit_named = explicit is not None
    path = config_path(explicit)
    if path is None:
        return {}
    if not path.is_file():
        if explicit_named:
            raise ValueError(f"config file not found: {path}")
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from exc
    except ValueError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")
    unknown = sorted(set(raw) - set(ALLOWED_KEYS))
    if unknown:
        raise ValueError(
            f"{path}: unknown setting(s) {', '.join(unknown)}; "
            f"known: {', '.join(ALLOWED_KEYS)}"
        )
    if "host" in raw and raw["host"] not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"{path}: host must be a loopback address")
    for key in LIST_KEYS:
        if key in raw:
            values = [raw[key]] if isinstance(raw[key], str) else raw[key]
            if not isinstance(values, list) or not all(
                isinstance(item, str) and item.strip() for item in values
            ):
                raise ValueError(
                    f"{path}: {key} must be a string or a list of "
                    "non-empty strings"
                )
    if "provider" in raw:
        # Imported here: providers imports the HTTP client, not the config.
        from agent.providers import PROVIDER_PRESETS

        if raw["provider"] not in PROVIDER_PRESETS:
            raise ValueError(
                f"{path}: provider must be one of: "
                f"{', '.join(sorted(PROVIDER_PRESETS))}"
            )
    return dict(raw)


def flag(argv, name: str = "--config") -> str | None:
    """A flag's value from raw argv, read before argparse runs."""
    tokens = list(argv)
    for index, token in enumerate(tokens):
        if token == name and index + 1 < len(tokens):
            return tokens[index + 1]
        if token.startswith(name + "="):
            return token.split("=", 1)[1]
    return None


def string_list(config: dict[str, Any], key: str) -> tuple[str, ...]:
    """A list-valued setting as a tuple; one string counts as a list of one."""
    raw = config.get(key)
    if raw is None:
        return ()
    values = [raw] if isinstance(raw, str) else list(raw)
    return tuple(item.strip() for item in values)


def value(config: dict[str, Any], key: str, fallback: Any) -> Any:
    """The configured value when it is set, else the caller's default."""
    if key in config and config[key] is not None:
        return config[key]
    return fallback
