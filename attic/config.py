"""One config file, so an install is not a README transcription exercise.

Precedence is explicit path, then ``.llm-agent.json`` in the working directory,
then the defaults below, with the two existing environment variables
(``LLM_BASE_URL``, ``LLM_MODEL``) applied last so a one-off run can still point
somewhere else. Every key is checked: an unknown key is an error, not a silently
ignored typo, because a config that half-applies is worse than none.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping

CONFIG_NAME = ".llm-agent.json"


@dataclass(frozen=True)
class ServerConfig:
    """How ``python -m agent.serve`` launches llama-server."""

    model_path: str = "models/gguf/qwen2.5-coder-3b-instruct-q4_k_m.gguf"
    host: str = "127.0.0.1"
    port: int = 8080
    alias: str = "qwen2.5-coder-3b"
    # 0 means CPU-only, which is the safe default: the bundled GGUF needs 2.1 GB
    # and a machine without a CUDA build would otherwise fail at startup.
    gpu_layers: int = 0
    ctx_size: int = 8192
    parallel: int = 1
    binary: str = "llama-server"


@dataclass(frozen=True)
class Config:
    base_url: str = "http://127.0.0.1:8080"
    model: str = ""
    timeout_seconds: float = 120.0
    context_tokens: int = 8192
    max_tokens: int = 512
    temperature: float = 0.0
    retrieval_limit: int = 6
    root: str = "."
    chat_db: str = "state/chat.sqlite3"
    task_db: str = "state/tasks.sqlite3"
    index: str = ""
    server: ServerConfig = field(default_factory=ServerConfig)

    def describe(self) -> str:
        model = self.model or "(autodiscovered)"
        return (
            f"base_url={self.base_url} model={model} "
            f"context_tokens={self.context_tokens} max_tokens={self.max_tokens} "
            f"root={self.root} chat_db={self.chat_db} index={self.index or '-'}"
        )


def _expect(mapping: Mapping[str, Any], key: str, kind, label: str):
    value = mapping[key]
    if kind is int and isinstance(value, bool):
        raise ValueError(f"{label} must be an integer")
    if not isinstance(value, kind):
        expected = {int: "an integer", float: "a number", str: "a string"}[kind]
        raise ValueError(f"{label} must be {expected}")
    return value


def _config_from(mapping: Mapping[str, Any]) -> Config:
    if not isinstance(mapping, Mapping):
        raise ValueError("config must be a JSON object")

    known = {
        "base_url", "model", "timeout_seconds", "context_tokens", "max_tokens",
        "temperature", "retrieval_limit", "root", "chat_db", "task_db", "index",
        "server",
    }
    unknown = set(mapping) - known
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")

    defaults = Config()
    values: dict[str, Any] = {}
    for key, kind in (
        ("base_url", str), ("model", str), ("timeout_seconds", float),
        ("context_tokens", int), ("max_tokens", int), ("temperature", float),
        ("retrieval_limit", int), ("root", str), ("chat_db", str),
        ("task_db", str), ("index", str),
    ):
        if key in mapping:
            values[key] = _expect(mapping, key, kind, key)

    if values.get("context_tokens", defaults.context_tokens) < 512:
        raise ValueError("context_tokens must be at least 512")
    if values.get("max_tokens", defaults.max_tokens) < 1:
        raise ValueError("max_tokens must be at least 1")
    if values.get("retrieval_limit", defaults.retrieval_limit) < 0:
        raise ValueError("retrieval_limit must not be negative")
    timeout = values.get("timeout_seconds", defaults.timeout_seconds)
    if timeout <= 0:
        raise ValueError("timeout_seconds must be positive")

    server = defaults.server
    if "server" in mapping:
        raw_server = mapping["server"]
        if not isinstance(raw_server, Mapping):
            raise ValueError("server must be a JSON object")
        server_known = {
            "model_path", "host", "port", "alias", "gpu_layers", "ctx_size",
            "parallel", "binary",
        }
        unknown_server = set(raw_server) - server_known
        if unknown_server:
            raise ValueError(
                f"unknown server config keys: {sorted(unknown_server)}"
            )
        server_values: dict[str, Any] = {}
        for key, kind in (
            ("model_path", str), ("host", str), ("port", int), ("alias", str),
            ("gpu_layers", int), ("ctx_size", int), ("parallel", int),
            ("binary", str),
        ):
            if key in raw_server:
                server_values[key] = _expect(
                    raw_server, key, kind, f"server.{key}"
                )
        server = replace(server, **server_values)

    if server.port < 1 or server.port > 65535:
        raise ValueError("server.port must be between 1 and 65535")
    if server.ctx_size < 512:
        raise ValueError("server.ctx_size must be at least 512")
    if server.parallel < 1:
        raise ValueError("server.parallel must be at least 1")

    return replace(defaults, server=server, **values)


def load_config(
    path: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Config:
    """Read the config file (if any) and apply the environment overrides."""
    env = os.environ if env is None else env
    config = Config()

    if path is not None:
        source = Path(path)
        if not source.is_file():
            raise ValueError(f"config file not found: {source}")
    else:
        candidate = Path(CONFIG_NAME)
        source = candidate if candidate.is_file() else None

    if source is not None:
        try:
            raw = json.loads(source.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"config file is not valid JSON: {source}") from exc
        config = _config_from(raw)

    overrides: dict[str, Any] = {}
    if env.get("LLM_BASE_URL"):
        overrides["base_url"] = env["LLM_BASE_URL"].rstrip("/")
    if env.get("LLM_MODEL"):
        overrides["model"] = env["LLM_MODEL"]
    if env.get("LLM_ROOT"):
        overrides["root"] = env["LLM_ROOT"]
    return replace(config, **overrides) if overrides else config


def config_path() -> Path | None:
    """The config file a run would use, or None for the built-in defaults."""
    candidate = Path(CONFIG_NAME)
    return candidate if candidate.is_file() else None
