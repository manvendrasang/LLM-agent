"""An HTTP surface, so something other than a terminal can call the assistant.

The CLI is a REPL: nothing else can use the project. This is a small JSON API on
the standard library's threaded server, with the same session store, chat
session and coding loop underneath, so an editor plugin or a script can hold a
conversation or ask the agent for one task.

Endpoints (``POST`` bodies are JSON):

- ``GET /health`` — liveness, model name, whether the agent endpoint is enabled.
- ``POST /v1/chat`` — ``{"message": "...", "session_id": "..."}``; the session is
  created when no id is given. Returns the reply and the turn timings.
- ``POST /v1/agent`` — ``{"task": "..."}``; runs the coding loop in the configured
  root. **Disabled by default**: a daemon that edits files on request is a
  different risk from a REPL, so it needs ``--allow-agent``.
- ``GET /v1/sessions`` — recent session ids and titles.

Localhost only unless ``--host`` says otherwise. ``--token`` requires
``Authorization: Bearer <token>`` on everything but ``/health``; it is not
authentication, it is a lock on a door that is otherwise open to anything that
can reach the port.
"""

from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Sequence
from urllib.parse import urlparse

from agent.chat import ChatSession
from agent.config import Config, load_config
from agent.llm_client import LocalLLMClient
from agent.session_store import SessionStore

MAX_BODY_BYTES = 1_000_000


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class Assistant:
    """The operations behind the routes, independent of HTTP."""

    def __init__(
        self,
        store: SessionStore,
        client: LocalLLMClient,
        config: Config,
        *,
        allow_agent: bool = False,
        system_prompt: str = "You are a concise Python assistant.",
    ) -> None:
        self.store = store
        self.client = client
        self.config = config
        self.allow_agent = allow_agent
        self.system_prompt = system_prompt

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model": self.client.model or "(autodiscovered)",
            "agent": self.allow_agent,
        }

    def sessions(self, limit: int = 20) -> dict[str, Any]:
        sessions = self.store.list_sessions(limit=limit)
        return {
            "sessions": [
                {"session_id": session.session_id, "title": session.title}
                for session in sessions
            ]
        }

    def chat(self, message: str, session_id: str | None) -> dict[str, Any]:
        if not isinstance(message, str) or not message.strip():
            raise ApiError(HTTPStatus.BAD_REQUEST, "message must be a non-empty string")

        if session_id is None:
            session = self.store.create_session(self.system_prompt)
        else:
            if not isinstance(session_id, str) or not session_id:
                raise ApiError(HTTPStatus.BAD_REQUEST, "session_id must be a string")
            session = self.store.get_session(session_id)
            if session is None:
                raise ApiError(HTTPStatus.NOT_FOUND, "session not found")

        chat = ChatSession(
            self.store,
            self.client,
            system_prompt=session.system_prompt or self.system_prompt,
            context_tokens=self.config.context_tokens,
            max_tokens=self.config.max_tokens,
            session_id=session.session_id,
        )
        result = chat.send(message)
        return {
            "session_id": session.session_id,
            "reply": result.text,
            "timings": {
                "prompt_ms": result.timings.prompt_ms,
                "generation_ms": result.timings.generation_ms,
                "total_ms": result.timings.total_ms,
            },
        }

    def agent(self, task: str) -> dict[str, Any]:
        if not self.allow_agent:
            raise ApiError(
                HTTPStatus.FORBIDDEN,
                "the agent endpoint is disabled; start with --allow-agent",
            )
        if not isinstance(task, str) or not task.strip():
            raise ApiError(HTTPStatus.BAD_REQUEST, "task must be a non-empty string")

        from agent.agent_loop import CodingAgent
        from agent.tools import Workspace

        agent = CodingAgent(
            Workspace(self.config.root),
            self.client,
            max_steps=6,
            max_tokens=self.config.max_tokens,
        )
        result = agent.run(task)
        return {
            "answer": result.answer,
            "completed": result.completed,
            "steps": [
                {"tool": step.tool, "ok": step.ok}
                for step in result.steps
                if step.kind == "tool"
            ],
            "total_ms": result.total_ms,
        }


def _handler_class(assistant: Assistant, token: str | None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "llm-agent"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            # Quiet by default: the request line is logged by the caller if it
            # wants it, and prompts must not reach stderr.
            if self.server.verbose:  # type: ignore[attr-defined]
                super().log_message(format, *args)

        def _authorised(self) -> bool:
            if token is None:
                return True
            header = self.headers.get("Authorization", "")
            return header == f"Bearer {token}"

        def _send(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict[str, Any]:
            length_header = self.headers.get("Content-Length", "0")
            try:
                length = int(length_header)
            except ValueError:
                raise ApiError(HTTPStatus.BAD_REQUEST, "bad Content-Length")
            if length < 0 or length > MAX_BODY_BYTES:
                raise ApiError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body too large")
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                raise ApiError(HTTPStatus.BAD_REQUEST, "body must be JSON")
            if not isinstance(data, dict):
                raise ApiError(HTTPStatus.BAD_REQUEST, "body must be a JSON object")
            return data

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/health":
                self._send(HTTPStatus.OK, assistant.health())
                return
            if not self._authorised():
                self._send(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                return
            try:
                if path == "/v1/sessions":
                    self._send(HTTPStatus.OK, assistant.sessions())
                else:
                    self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except ApiError as exc:
                self._send(exc.status, {"error": str(exc)})

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorised():
                self._send(HTTPStatus.UNAUTHORIZED, {"error": "unauthorized"})
                return
            path = urlparse(self.path).path
            try:
                body = self._read_json()
                if path == "/v1/chat":
                    self._send(
                        HTTPStatus.OK,
                        assistant.chat(
                            body.get("message"), body.get("session_id")
                        ),
                    )
                elif path == "/v1/agent":
                    self._send(HTTPStatus.OK, assistant.agent(body.get("task")))
                else:
                    self._send(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except ApiError as exc:
                self._send(exc.status, {"error": str(exc)})
            except Exception as exc:  # noqa: BLE001 - never leak a traceback
                self._send(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": f"{type(exc).__name__}: {exc}"},
                )

    return Handler


def build_server(
    assistant: Assistant,
    *,
    host: str = "127.0.0.1",
    port: int = 8787,
    token: str | None = None,
    verbose: bool = False,
) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer((host, port), _handler_class(assistant, token))
    server.daemon_threads = True
    server.verbose = verbose  # type: ignore[attr-defined]
    return server


def main(
    argv: Sequence[str] | None = None,
    *,
    assistant: Assistant | None = None,
) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m agent.server",
        description="Serve the assistant over a local JSON API.",
    )
    parser.add_argument("--config", default=None, metavar="PATH")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--token", default=None)
    parser.add_argument("--allow-agent", action="store_true")
    parser.add_argument("--system", default="You are a concise Python assistant.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    if assistant is None:
        try:
            config = load_config(args.config)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        store = SessionStore(config.chat_db)
        client = LocalLLMClient(
            base_url=config.base_url,
            model=config.model or None,
            timeout_seconds=config.timeout_seconds,
        )
        assistant = Assistant(
            store,
            client,
            config,
            allow_agent=args.allow_agent,
            system_prompt=args.system,
        )

    server = build_server(
        assistant,
        host=args.host,
        port=args.port,
        token=args.token,
        verbose=args.verbose,
    )
    host, port = server.server_address[:2]
    print(f"listening on http://{host}:{port} (agent={'on' if assistant.allow_agent else 'off'})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())
