"""Launch the model server from the config instead of from memory.

The README command is four flags that matter (``--port``, ``--n-gpu-layers``,
``--ctx-size``, ``--alias``) and runs into the wrong default port every time.
``serve`` builds that command from ``Config.server``, prints it, and execs it.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence

from agent.config import Config, ServerConfig, load_config


def serve_argv(server: ServerConfig, *, model_path: str | None = None) -> list[str]:
    """The llama-server command line for one config, as an argv list."""
    path = Path(model_path or server.model_path)
    return [
        server.binary,
        "--model", str(path),
        "--host", server.host,
        "--port", str(server.port),
        "--alias", server.alias,
        "--n-gpu-layers", str(server.gpu_layers),
        "--ctx-size", str(server.ctx_size),
        "--parallel", str(server.parallel),
    ]


def main(
    argv: Sequence[str] | None = None,
    *,
    config: Config | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent.serve",
        description="Start llama-server with the flags this project expects.",
    )
    parser.add_argument("--config", default=None, metavar="PATH")
    parser.add_argument(
        "--model", default=None, metavar="GGUF",
        help="override server.model_path",
    )
    parser.add_argument(
        "--print", action="store_true", dest="print_only",
        help="print the command instead of running it",
    )
    args = parser.parse_args(argv)

    try:
        loaded = config or load_config(args.config)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    command = serve_argv(loaded.server, model_path=args.model)
    print(shlex.join(command), flush=True)
    if args.print_only:
        return 0

    if args.model is None and not Path(loaded.server.model_path).is_file():
        print(
            f"error: model file not found: {loaded.server.model_path}\n"
            "put a GGUF there, or pass --model /path/to.gguf",
            file=sys.stderr,
        )
        return 2
    try:
        completed = subprocess.run(command)
    except FileNotFoundError:
        print(
            f"error: {loaded.server.binary!r} is not on PATH; install llama.cpp",
            file=sys.stderr,
        )
        return 2
    return completed.returncode


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
