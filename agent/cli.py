"""The installed ``agent`` command: one binary, a subcommand per surface.

``pyproject.toml`` exposes ``agent`` and ``agent-ui``. The second is the browser
UI directly; this one is the multiplexer, so an installed project does not need
``python3 -m agent.<module>`` or a checkout on PYTHONPATH.
"""

from __future__ import annotations

import sys
from typing import Sequence

USAGE = """\
agent <command> [options]

commands:
  agent [options] TASK   edit a repository through tools (the coding loop)
  chat [options]         chat in the terminal
  harness [options] GOAL plan, execute and verify one task
  ui [options]           browser UI on http://127.0.0.1:8765/
  doctor [options]       check Python, llama-server, the model and the server
  version                print the version

Each command takes its own --help. Defaults can live in agent.json; the coding
agent, the UI and doctor read it (--config names another file, or
LLM_AGENT_CONFIG).
"""


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help", "help"}:
        print(USAGE, end="")
        return 0
    command, rest = args[0], args[1:]
    if command == "version":
        from agent import __version__

        print(__version__)
        return 0
    if command == "agent":
        from agent.agent_loop import main as run_agent

        return run_agent(rest)
    if command == "chat":
        from agent.chat import main as run_chat

        return run_chat(rest)
    if command == "harness":
        from agent.harness.harness import main as run_harness

        return run_harness(rest)
    if command == "ui":
        from agent.webapp import main as run_ui

        return run_ui(rest)
    if command == "doctor":
        from agent.preflight import main as run_doctor

        return run_doctor(rest)
    print(f"unknown command {command!r}\n", file=sys.stderr)
    print(USAGE, end="", file=sys.stderr)
    return 2


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
