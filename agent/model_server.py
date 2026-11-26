"""Start ``llama-server`` for the web UI, so one command serves both halves.

The web app is a client, not a model host: every turn is HTTP to a
``llama-server`` that the user used to have to start in another terminal.
``ModelServer`` closes that gap. If ``/v1/models`` already answers it adopts
that process and never touches it, so an externally started server (or
``--base-url`` pointing at another machine) keeps working. Otherwise it spawns
llama.cpp with the settings the README documents, waits until the API answers,
and terminates the child when the caller is done.

Nothing here guesses silently: a missing binary, a missing GGUF file or a child
that dies during load are all raised as ``ModelServerError`` with the command
that would have run, because a web UI that binds and then fails every turn is
worse than one that refuses to start.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

DEFAULT_MODEL_PATH = "models/gguf/qwen2.5-coder-3b-instruct-q4_k_m.gguf"
DEFAULT_MODEL_PORT = 8080
DEFAULT_CONTEXT = 8192
DEFAULT_GPU_LAYERS = 99
DEFAULT_ALIAS = "qwen2.5-coder-3b"


class ModelServerError(RuntimeError):
    """The inference server could not be reused or started."""


def is_loopback(base_url: str) -> bool:
    """True when starting a local server for this URL is meaningful."""
    try:
        host = urlsplit(base_url).hostname
    except ValueError:  # e.g. a malformed "[::1" URL
        return False
    return bool(host) and (host in {"localhost", "::1"} or host.startswith("127."))


def model_list(base_url: str, timeout: float = 1.0) -> list[Any] | None:
    """The ``data`` list from ``/v1/models``, or None if it did not answer."""
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/models",
        headers={"Accept": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, ValueError):
        return None
    entries = payload.get("data") if isinstance(payload, dict) else None
    return entries if isinstance(entries, list) else None


def models_ready(base_url: str, timeout: float = 1.0) -> bool:
    """True when ``/v1/models`` answers with at least one model."""
    return bool(model_list(base_url, timeout))


class ModelServer:
    """A ``llama-server`` this process either started or adopted."""

    def __init__(
        self,
        base_url: str,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        context: int = DEFAULT_CONTEXT,
        gpu_layers: int = DEFAULT_GPU_LAYERS,
        alias: str = DEFAULT_ALIAS,
        executable: str = "llama-server",
        ready_timeout: float = 180.0,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_path = str(model_path)
        self.context = context
        self.gpu_layers = gpu_layers
        self.alias = alias
        self.executable = executable
        self.ready_timeout = ready_timeout
        self.adopted = False
        self.process: subprocess.Popen | None = None
        self._log = log or (lambda message: None)

    def command(self) -> list[str]:
        url = urlsplit(self.base_url)
        host = url.hostname or "127.0.0.1"
        port = url.port or DEFAULT_MODEL_PORT
        return [
            self.executable,
            "--model", self.model_path,
            "--host", host,
            "--port", str(port),
            "--alias", self.alias,
            "--n-gpu-layers", str(self.gpu_layers),
            "--ctx-size", str(self.context),
            "--parallel", "1",
        ]

    def start(self) -> None:
        """Adopt a running server, or spawn one and wait until it answers."""
        if models_ready(self.base_url):
            self.adopted = True
            self._log(f"model server already running at {self.base_url}")
            return

        resolved = shutil.which(self.executable)
        if resolved is None:
            raise ModelServerError(
                f"{self.executable!r} is not on PATH: install llama.cpp, or "
                "start a server yourself and pass --no-model"
            )
        self.executable = resolved

        model = Path(self.model_path)
        if not model.is_file():
            raise ModelServerError(
                f"model file not found: {model} — pass --model-path, or see "
                "README \"Start the inference server\" for the download"
            )

        command = self.command()
        self._log(
            f"starting llama-server on {urlsplit(self.base_url).netloc} "
            f"(ctx {self.context}, {self.gpu_layers} GPU layers; "
            "first load takes a few seconds)"
        )
        try:
            self.process = subprocess.Popen(command)
        except OSError as exc:
            raise ModelServerError(
                f"cannot start {self.executable}: {exc}"
            ) from exc
        self._wait_ready()

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.ready_timeout
        while time.monotonic() < deadline:
            if models_ready(self.base_url):
                self._log(f"model ready at {self.base_url}")
                return
            status = self.process.poll() if self.process is not None else None
            if status is not None:
                raise ModelServerError(
                    f"llama-server exited with status {status} before "
                    f"answering on {self.base_url}"
                )
            time.sleep(0.2)
        self.stop()
        raise ModelServerError(
            f"llama-server did not answer on {self.base_url} within "
            f"{self.ready_timeout:.0f}s"
        )

    def stop(self) -> None:
        """Stop the child this object started; adopted servers are left alone."""
        process, self.process = self.process, None
        if process is None or process.poll() is not None:
            return
        self._log(f"stopping llama-server (pid {process.pid})")
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
