"""Local web UI for ``ChatSession`` and the task harness.

``python -m agent.webapp`` serves one page plus a small JSON/SSE API on
loopback and prints the URL. It also starts the ``llama-server`` it talks to,
so one command is enough: a server already answering on the model URL is
reused, one this command started is stopped on Ctrl+C. Chat turns go through
``ChatSession``; task runs go through ``agent.harness.Harness``, the same
planner/verifier the CLI uses, so routing, tool allowlists, checks, replanning
and memory behave identically in both places, and sessions written here are the
ones ``agent.chat`` resumes.

Two kinds of conversation live here:

- **Chats** are sessions in ``state/chat.sqlite3`` with their own transcript
  and rolled-up summary. Each completed turn also refreshes a snapshot under
  "saved contexts", from where a chat can be restored; deleting a chat either
  keeps that snapshot or wipes it too. Notes marked as *shared memory* are
  stored in the same database and injected into every chat's system block.
- **Documents** can be attached to a chat turn or a harness task. PDF, Word,
  OpenDocument, EPUB, RTF, spreadsheet, HTML and plain-text files are
  extracted to text by ``agent.documents``; images are refused (no OCR).
- **Harness runs** are one task against a repository root that the browser
  names. The plan, each specialist step, corrective steps and the evaluation
  stream to the page; the run is recorded in ``state/harness.sqlite3`` so
  `python3 -m agent.harness --status` shows it too.

Loopback is the security boundary. The inference server has no API key, there
is no authentication, and the browser is not trusted beyond the page itself:
the bind address is restricted to a loopback name, write requests must carry a
JSON body (or no body for DELETE), and a request carrying another site's
``Origin`` header is refused, so a page on another site cannot drive this
server through the user's browser. Nothing is frameable and model output is
escaped before rendering.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import signal
import sqlite3
import sys
import threading
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import parse_qs, urlsplit

from agent import documents
from agent.agent_loop import AgentStep, CodingAgent
from agent.changes import ChangeError, ChangeLog, unified_diff
from agent.chat import DEFAULT_SYSTEM_PROMPT, ChatSession
from agent.config import load_config, string_list
from agent.harness import STAGES, Harness, HarnessConfig, index_summary
from agent.harness.answers import ChatEnhancer
from agent.harness.codebase import CodebaseMap
from agent.harness.knowledge import KnowledgeIndex
from agent.harness.memory import MemoryStore
from agent.harness.research import (
    ArxivProvider,
    ResearchPipeline,
    SemanticScholarProvider,
    WikipediaProvider,
)
from agent.llm_client import LLMClientError, LocalLLMClient
from agent.providers import (
    PROVIDER_PRESETS,
    DirectClientProvider,
    add_provider_argument,
    parse_route,
    provider_from_args,
)
from agent.model_server import (
    DEFAULT_CONTEXT,
    DEFAULT_GPU_LAYERS,
    DEFAULT_MODEL_PATH,
    DEFAULT_MODEL_PORT,
    ModelServer,
    ModelServerError,
    is_loopback,
)
from agent.reliability import CancelledError, CancellationToken
from agent.repo_index import (
    IndexUnavailableError,
    index_root_problem,
    open_index,
)
from agent.security import AuditLog, Policy
from agent.session_store import SessionStore
from agent.task_store import TaskStore
from agent.trace import Tracer
from agent.tools import ToolResult, Workspace

ASSET_DIR = Path(__file__).with_name("web")
ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
# Documents travel as base64 inside the JSON body, so the ceiling is the
# upload budget rather than a chat message. Loopback only.
MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_ATTACHMENTS = 5
MAX_ATTACHMENT_BYTES = 8 * 1024 * 1024
MAX_ATTACHMENT_CHARS = 12_000
SESSION_LIST_LIMIT = 50
HARNESS_MAX_STEPS_LIMIT = 20
AGENT_TASK_LIST_LIMIT = 20
DEFAULT_HARNESS_DB = "state/harness.sqlite3"
# How long the run waits for the browser to answer an approval prompt. A page
# that was closed leaves the run blocked otherwise; this turns it into a refusal.
APPROVAL_TIMEOUT_SECONDS = 600.0

# Chat options live in one place: this is the only difference between a turn
# here and a turn in the REPL, so it is also the only thing a caller overrides.
DEFAULT_CHAT_OPTIONS: dict[str, Any] = {
    "system_prompt": DEFAULT_SYSTEM_PROMPT,
    "context_tokens": DEFAULT_CONTEXT,
    # 512 tokens cut a detailed answer off mid-code in the browser, and 1024
    # still ended one four-part answer exactly at the cap. 1536 completed the
    # same question in 806 tokens, so the reply reserve has room to finish.
    "max_tokens": 1536,
    # Greedy decoding loops on open-ended prose with this 3B; see the README.
    "temperature": 0.7,
}

# Same shape as ``python3 -m agent.harness``: a task runs tests by default,
# gets one corrective step, and the final synthesis is checked.
DEFAULT_HARNESS_OPTIONS: dict[str, Any] = {
    "max_steps": 8,
    "max_replans": 1,
    "run_tests": True,
    "synthesise": True,
    "temperature": 0.2,
    "max_tokens": 700,
    # Zero derives the retrieved-context budget from the routed model's window;
    # a fixed number either starves a large model or overfills a small one.
    "context_tokens": 0,
    # stage -> "provider[:model]"; empty means one model for every stage.
    "routes": {},
}

# The stages a run can route separately, from the harness that runs them.
HARNESS_STAGES = STAGES

DEFAULT_AGENT_OPTIONS: dict[str, Any] = {
    "max_steps": 8,
    "max_tokens": 512,
    "temperature": 0.0,
    "verify": None,
    # Off by default: the CLI never asked, and a prompt on every write is a
    # choice the person running the UI makes, not a mode forced on them.
    "approve_writes": False,
    # The same scope and records the CLI flags expose, so a configured policy
    # governs a browser run instead of only the loop's own defaults.
    "read_only": False,
    "allow_write": (),
    "deny": (),
    "allow_programs": (),
    "audit": None,
    "trace": None,
}


class _HTTPError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _stage_routes(raw: Any) -> tuple[tuple[str, str], ...]:
    """Validate the form's routes: {"specialist": "local:qwen2.5-coder-3b"}."""
    if raw is None or raw == {} or raw == []:
        return ()
    if isinstance(raw, dict):
        entries: list[tuple[Any, Any]] = list(raw.items())
    elif isinstance(raw, list):
        entries = []
        for item in raw:
            if not isinstance(item, str) or "=" not in item:
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST,
                    "each route must be 'stage=provider[:model]'",
                )
            stage, _, spec = item.partition("=")
            entries.append((stage, spec))
    else:
        raise _HTTPError(
            HTTPStatus.BAD_REQUEST, "routes must be an object or a list"
        )

    routes: list[tuple[str, str]] = []
    for stage, spec in entries:
        if (
            not isinstance(stage, str)
            or not stage.strip()
            or not isinstance(spec, str)
            or not spec.strip()
        ):
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST,
                "each route needs a stage and a 'provider[:model]'",
            )
        stage, spec = stage.strip(), spec.strip()
        if stage not in HARNESS_STAGES:
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST,
                f"unknown stage {stage!r}; known: {', '.join(HARNESS_STAGES)}",
            )
        try:
            route = parse_route(spec)
        except ValueError as exc:
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST, f"route {stage!r}: {exc}"
            )
        if route.provider not in PROVIDER_PRESETS:
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST,
                f"route {stage!r} names unknown provider {route.provider!r}; "
                f"known: {', '.join(sorted(PROVIDER_PRESETS))}",
            )
        routes.append((stage, spec))
    return tuple(routes)


class ApprovalGate:
    """One write waiting for the person at the browser to say yes or no.

    The agent thread calls :meth:`ask` and blocks; the HTTP thread that receives
    the answer calls :meth:`resolve`. One run at a time means one pending write,
    so a condition variable is enough and nothing needs a queue.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._pending: str | None = None
        self._decision: bool | None = None
        self._allow_all = False

    @property
    def allow_all(self) -> bool:
        with self._condition:
            return self._allow_all

    def open(self, request_id: str) -> bool:
        """Register a pending write; False when every write is already allowed.

        Opening before the event is sent closes the race where a fast click
        arrives before the run is waiting and is then refused as unknown.
        """
        with self._condition:
            if self._allow_all:
                return False
            self._pending = request_id
            self._decision = None
            return True

    def wait(self, timeout: float = APPROVAL_TIMEOUT_SECONDS) -> bool:
        """Block until the pending write is answered; a timeout refuses it."""
        with self._condition:
            if self._pending is None:
                return False
            self._condition.wait_for(
                lambda: self._decision is not None, timeout=timeout
            )
            decision = bool(self._decision)
            self._pending = None
            self._decision = None
            return decision

    def ask(self, request_id: str, timeout: float = APPROVAL_TIMEOUT_SECONDS) -> bool:
        """Open and wait in one call, for callers with nothing to emit."""
        if not self.open(request_id):
            return True
        return self.wait(timeout)

    def resolve(
        self, request_id: str, approve: bool, *, remember: bool = False
    ) -> bool:
        """Answer the pending request; False when it is not the one waiting."""
        with self._condition:
            if self._pending is None or self._pending != request_id:
                return False
            self._decision = bool(approve)
            if approve and remember:
                self._allow_all = True
            self._condition.notify_all()
            return True

    @property
    def pending(self) -> str | None:
        with self._condition:
            return self._pending


class App:
    """Chat, memory, archive and agent configuration shared by requests."""

    def __init__(
        self,
        store: SessionStore,
        client: Any,
        *,
        options: dict[str, Any] | None = None,
        retriever: Any = None,
        harness_options: dict[str, Any] | None = None,
        harness_root: str | Path = ".",
        harness_db: str | Path = DEFAULT_HARNESS_DB,
        agent_root: str | Path | None = None,
        agent_db: str | Path | None = None,
        agent_options: dict[str, Any] | None = None,
        verbose: bool = False,
    ) -> None:
        self.store = store
        # One provider for everything this app does with a model, so discovery,
        # token counting and capabilities have a single home.
        self.client = (
            client if hasattr(client, "models") else DirectClientProvider(client)
        )
        self.options = {**DEFAULT_CHAT_OPTIONS, **(options or {})}
        self.retriever = retriever
        self.harness_options = {
            **DEFAULT_HARNESS_OPTIONS,
            **(harness_options or {}),
        }
        self.harness_root = str(Path(harness_root).resolve())
        self.harness_db = str(Path(harness_db))
        self.agent_root = str(Path(agent_root or harness_root).resolve())
        # The agent's task store and change ledger live beside the harness DB, so
        # a caller that moved one database also moved this one.
        agent_db = Path(agent_db) if agent_db is not None else Path(harness_db).with_name("agent.sqlite3")
        self.agent_db = str(agent_db)
        self.agent_changes_dir = agent_db.with_name("agent-changes")
        self.agent_options = {**DEFAULT_AGENT_OPTIONS, **(agent_options or {})}
        self.task_store = TaskStore(self.agent_db)
        self.verbose = verbose
        # One run at a time: two harness runs editing one tree would interleave.
        self.harness_lock = threading.Lock()
        self.agent_lock = threading.Lock()
        self.cancel: CancellationToken | None = None
        self.agent_run_id: str | None = None
        self.gate = ApprovalGate()
        self._chat_enhancer: ChatEnhancer | None = None

    # -- chats -----------------------------------------------------------

    def memory_block(self) -> str:
        """Shared notes, oldest first; read fresh for every turn."""
        notes = [memory.content for memory in self.store.list_memories()]
        if not notes:
            return ""
        body = "\n".join(f"- {note}" for note in reversed(notes))
        return (
            "Shared memory (notes the user saved for every chat, "
            f"authoritative):\n{body}"
        )

    def chat_enhancer(self) -> ChatEnhancer | None:
        """Harness memory and answer planning for chat; optional if the DB fails."""
        if self._chat_enhancer is None:
            try:
                knowledge = KnowledgeIndex(CodebaseMap(self.harness_root))
                self._chat_enhancer = ChatEnhancer(
                    MemoryStore(self.harness_db), knowledge=knowledge
                )
            except (OSError, ValueError, sqlite3.Error):
                return None
        return self._chat_enhancer

    def new_chat(
        self, session_id: str | None = None, model: str | None = None
    ) -> ChatSession:
        return ChatSession(
            self.store,
            self.client,
            session_id=session_id,
            retriever=self.retriever,
            memory=self.memory_block(),
            enhancer=self.chat_enhancer(),
            model=model,
            **self.options,
        )

    def sessions(self) -> list[dict[str, Any]]:
        rows = []
        for session in self.store.list_sessions(limit=SESSION_LIST_LIMIT):
            opening = ""
            for message in self.store.messages(session.session_id):
                if message.role == "user" and message.content.strip():
                    opening = message.content.strip().splitlines()[0][:80]
                    break
            rows.append(
                {
                    "id": session.session_id,
                    "title": session.title or opening or "empty chat",
                    "updated_at": session.updated_at,
                }
            )
        return rows

    def saved_contexts(self) -> list[dict[str, Any]]:
        return [
            {
                "id": context.context_id,
                "title": context.title,
                "message_count": context.message_count,
                "created_at": context.created_at,
            }
            for context in self.store.saved_contexts()
        ]

    def memories(self) -> list[dict[str, Any]]:
        return [
            {
                "id": memory.memory_id,
                "content": memory.content,
                "created_at": memory.created_at,
            }
            for memory in self.store.list_memories()
        ]

    def session_payload(self, session_id: str) -> dict[str, Any]:
        session = self.store.get_session(session_id)
        if session is None:
            raise KeyError(f"session {session_id} not found")
        return {
            "id": session.session_id,
            "title": session.title,
            "updated_at": session.updated_at,
            "messages": [
                {
                    "role": message.role,
                    "content": message.content,
                    "created_at": message.created_at,
                }
                for message in self.store.messages(session_id)
            ],
        }

    def model_status(self, timeout: float = 1.5) -> dict[str, Any]:
        """The host's advertised models; a stopped server is a normal state.

        The probe goes through the provider, so the UI and the harness discover
        models the same way. ``timeout`` keeps a wedged server from stalling the
        state poll that calls this.
        """
        try:
            models = [name for name in self.client.models(timeout=timeout) if name]
        except (LLMClientError, OSError, ValueError):
            return {"ok": False, "model": None, "models": []}
        if not models:
            return {"ok": False, "model": None, "models": []}
        # Every advertised model, so the chat view can offer a swap instead of a
        # restart: the first one is the server's own default.
        return {"ok": True, "model": models[0], "models": models}

    # -- harness ---------------------------------------------------------

    def agent_payload(self) -> dict[str, Any]:
        tasks = sorted(
            self.task_store.list_tasks(), key=lambda task: task.updated_at, reverse=True
        )
        return {
            "root": self.agent_root,
            "max_steps": self.agent_options["max_steps"],
            "max_steps_limit": HARNESS_MAX_STEPS_LIMIT,
            "verify": self.agent_options["verify"],
            "approve_writes": self.agent_options["approve_writes"],
            "busy": self.agent_lock.locked(),
            "run_id": self.agent_run_id,
            "pending_approval": self.gate.pending,
            "tasks": [
                {
                    "id": task.task_id,
                    "description": task.description,
                    "status": task.status,
                    "updated_at": task.updated_at,
                    "error": task.error,
                }
                for task in tasks[:AGENT_TASK_LIST_LIMIT]
            ],
        }

    def harness_payload(self) -> dict[str, Any]:
        return {
            "root": self.harness_root,
            "max_steps": self.harness_options["max_steps"],
            "max_steps_limit": HARNESS_MAX_STEPS_LIMIT,
            "max_replans": self.harness_options["max_replans"],
            "run_tests": self.harness_options["run_tests"],
            "context_tokens": self.harness_options["context_tokens"],
            "routes": dict(self.harness_options.get("routes") or {}),
            "stages": list(HARNESS_STAGES),
            "providers": sorted(PROVIDER_PRESETS),
            "busy": self.harness_lock.locked(),
        }


class Handler(BaseHTTPRequestHandler):
    server_version = "agent-webapp"
    protocol_version = "HTTP/1.0"  # no keep-alive: SSE ends when the body ends
    app: App

    # -- helpers ---------------------------------------------------------

    def log_message(self, fmt: str, *args: Any) -> None:
        if self.app.verbose:
            super().log_message(fmt, *args)

    def _common_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")

    def _send_json(self, status: HTTPStatus, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._common_headers()
        self.end_headers()
        self.wfile.write(body)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._send_json(status, {"error": message})

    def _send_asset(self, name: str, content_type: str) -> None:
        try:
            body = (ASSET_DIR / name).read_bytes()
        except OSError:
            self._error(HTTPStatus.NOT_FOUND, f"missing asset {name}")
            return
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._common_headers()
        self.end_headers()
        self.wfile.write(body)

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        return origin == f"http://{self.headers.get('Host', '')}"

    def _body(self) -> dict[str, Any]:
        if "application/json" not in self.headers.get("Content-Type", ""):
            raise _HTTPError(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "expected application/json"
            )
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "invalid Content-Length")
        if length <= 0:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "empty request body")
        if length > MAX_BODY_BYTES:
            raise _HTTPError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "body too large")
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "invalid JSON")
        if not isinstance(payload, dict):
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "expected a JSON object")
        return payload

    def _start_sse(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self._common_headers()
        self.end_headers()

    def _event(self, name: str, data: dict[str, Any]) -> None:
        self.wfile.write(
            f"event: {name}\ndata: {json.dumps(data)}\n\n".encode("utf-8")
        )
        self.wfile.flush()

    @staticmethod
    def _id_from(path: str, prefix: str) -> str | None:
        """The single path segment after ``prefix``, or None."""
        if not path.startswith(prefix):
            return None
        value = path[len(prefix):].strip("/")
        return value if value and "/" not in value else None

    # -- routes ----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        path = urlsplit(self.path).path
        if path in ASSETS:
            name, content_type = ASSETS[path]
            self._send_asset(name, content_type)
            return
        if path == "/api/state":
            self._send_json(
                HTTPStatus.OK,
                {
                    "sessions": self.app.sessions(),
                    "contexts": self.app.saved_contexts(),
                    "memory": self.app.memories(),
                    "model": self.app.model_status(),
                    "harness": self.app.harness_payload(),
                    "agent": self.app.agent_payload(),
                    "temperature": self.app.options["temperature"],
                    "max_tokens": self.app.options["max_tokens"],
                },
            )
            return
        if path == "/api/agent/tasks":
            self._send_json(HTTPStatus.OK, self.app.agent_payload())
            return
        session_id = self._id_from(path, "/api/sessions/")
        if session_id is not None:
            try:
                self._send_json(
                    HTTPStatus.OK, self.app.session_payload(session_id)
                )
            except KeyError as exc:
                self._error(HTTPStatus.NOT_FOUND, str(exc))
            return
        self._error(HTTPStatus.NOT_FOUND, f"no route for {path}")

    def do_POST(self) -> None:  # noqa: N802 (http.server naming)
        parsed = urlsplit(self.path)
        if not self._same_origin():
            self._error(HTTPStatus.FORBIDDEN, "cross-origin request refused")
            return
        context_id = self._id_from(parsed.path, "/api/archived/")
        try:
            if parsed.path == "/api/chat":
                self._chat()
            elif parsed.path == "/api/harness":
                self._harness()
            elif parsed.path == "/api/agent":
                self._agent()
            elif parsed.path == "/api/agent/cancel":
                self._agent_cancel()
            elif parsed.path == "/api/agent/approve":
                self._agent_approve()
            elif parsed.path == "/api/agent/revert":
                self._agent_revert()
            elif parsed.path == "/api/memory":
                self._add_memory()
            elif context_id is not None:
                self._restore_context(context_id)
            else:
                self._error(HTTPStatus.NOT_FOUND, f"no route for {parsed.path}")
        except _HTTPError as exc:
            self._error(exc.status, exc.message)

    def do_DELETE(self) -> None:  # noqa: N802 (http.server naming)
        parsed = urlsplit(self.path)
        if not self._same_origin():
            self._error(HTTPStatus.FORBIDDEN, "cross-origin request refused")
            return
        try:
            session_id = self._id_from(parsed.path, "/api/sessions/")
            context_id = self._id_from(parsed.path, "/api/archived/")
            memory_id = self._id_from(parsed.path, "/api/memory/")
            if session_id is not None:
                self._delete_session(session_id, parsed.query)
            elif context_id is not None:
                self._delete_context(context_id)
            elif memory_id is not None:
                self._delete_memory(memory_id)
            else:
                self._error(HTTPStatus.NOT_FOUND, f"no route for {parsed.path}")
        except _HTTPError as exc:
            self._error(exc.status, exc.message)

    # -- attachments -----------------------------------------------------

    def _document_block(self, payload: dict[str, Any]) -> str:
        """Decode attached documents into one context block, or "".

        Documents are written as a system message (chat) or ahead of the task
        (agent), so the typed message stays the user's own text and the
        injection gate only judges that text.
        """
        raw = payload.get("documents")
        if raw in (None, []):
            return ""
        if not isinstance(raw, list):
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "documents must be a list")
        if len(raw) > MAX_ATTACHMENTS:
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST,
                f"attach at most {MAX_ATTACHMENTS} documents",
            )

        blocks: list[str] = []
        used = 0
        for item in raw:
            if not isinstance(item, dict):
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST, "each document must be an object"
                )
            name = item.get("name")
            data = item.get("data")
            if not isinstance(name, str) or not name.strip():
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST,
                    "document name must be a non-empty string",
                )
            name = name.strip()
            if not documents.is_document(name):
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST,
                    f"{name}: unsupported document type",
                )
            if not isinstance(data, str) or not data:
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST, f"{name}: missing document data"
                )
            try:
                blob = base64.b64decode(data, validate=True)
            except (ValueError, binascii.Error):
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST, f"{name}: invalid base64 data"
                )
            if len(blob) > MAX_ATTACHMENT_BYTES:
                raise _HTTPError(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    f"{name}: larger than 8 MB",
                )
            try:
                text = documents.extract(blob, name)
            except documents.DocumentError as exc:
                raise _HTTPError(HTTPStatus.BAD_REQUEST, str(exc))
            if not text.strip():
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST, f"{name}: no readable text"
                )
            note = ""
            if len(text) > MAX_ATTACHMENT_CHARS:
                text = text[:MAX_ATTACHMENT_CHARS].rstrip()
                note = "\n[truncated to fit the context]"
            block = (
                f"=== {name} ({documents.document_kind(name)}) ===\n"
                f"{text}{note}\n=== end {name} ==="
            )
            if used + len(block) > MAX_ATTACHMENT_CHARS * 2:
                blocks.append(f"[{name} omitted: attachment limit reached]")
                break
            used += len(block)
            blocks.append(block)

        header = (
            "The user attached these documents. Read them and use them to "
            "answer; name the file when you quote it:\n\n"
        )
        return header + "\n\n".join(blocks)

    # -- chat ------------------------------------------------------------

    def _chat(self) -> None:
        payload = self._body()
        text = payload.get("message")
        if not isinstance(text, str) or not text.strip():
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST, "message must be a non-empty string"
            )
        session_id = payload.get("session_id") or None
        if session_id is not None and not isinstance(session_id, str):
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "session_id must be a string")

        model = payload.get("model")
        if model is not None:
            if not isinstance(model, str) or not model.strip():
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST, "model must be a non-empty string"
                )
            model = model.strip()
            if len(model) > 200:
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST, "model name is too long (200 max)"
                )

        block = self._document_block(payload)
        try:
            chat = self.app.new_chat(session_id, model=model)
        except KeyError as exc:
            raise _HTTPError(HTTPStatus.NOT_FOUND, str(exc))
        except ValueError as exc:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, str(exc))

        if block:
            self.app.store.append_message(chat.session_id, "system", block)

        # Headers are sent before the model runs, so from here on every outcome
        # is an SSE event: an error after this point cannot become a 4xx.
        self._start_sse()
        try:
            result = chat.send(
                text, on_token=lambda piece: self._event("token", {"text": piece})
            )
        except OSError:
            # The browser went away. ChatSession already rolled the turn back.
            return
        except Exception as exc:  # noqa: BLE001 - reported, not swallowed
            self._send_event_error(exc)
            return

        # Every completed turn refreshes the chat's saved context.
        self.app.store.save_context(chat.session_id)

        timings = result.timings
        try:
            self._event(
                "done",
                {
                    "session_id": chat.session_id,
                    "text": result.text,
                    "timings": {
                        "total_ms": round(timings.total_ms, 1),
                        "first_token_ms": round(timings.first_token_ms, 1),
                        "completion_tokens": timings.completion_tokens,
                        "prompt_tokens": timings.prompt_tokens,
                        "tokens_per_second": timings.tokens_per_second,
                        "retrieved": timings.retrieved,
                        "expanded": timings.expanded,
                    },
                    "dropped": getattr(result, "dropped_messages", 0),
                },
            )
        except OSError:
            return  # the turn is already persisted; only the reply was cut off

    def _send_event_error(self, exc: BaseException) -> None:
        try:
            self._event(
                "error", {"message": str(exc) or type(exc).__name__}
            )
        except OSError:
            pass

    # -- harness ---------------------------------------------------------

    def _harness(self) -> None:
        payload = self._body()
        task = payload.get("task")
        if not isinstance(task, str) or not task.strip():
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST, "task must be a non-empty string"
            )
        if len(task) > 4000:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "task is too long (4000 max)")
        prompt = task.strip()
        block = self._document_block(payload)
        if block:
            prompt = f"{block}\n\nTask: {prompt}"

        options = self.app.harness_options
        raw_root = payload.get("root")
        if raw_root in (None, ""):
            root = self.app.harness_root
        elif isinstance(raw_root, str):
            root = os.path.expanduser(raw_root.strip())
        else:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "root must be a string")

        max_steps = payload.get("max_steps", options["max_steps"])
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "max_steps must be an integer")
        if not 1 <= max_steps <= HARNESS_MAX_STEPS_LIMIT:
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST,
                f"max_steps must be between 1 and {HARNESS_MAX_STEPS_LIMIT}",
            )

        run_tests = payload.get("run_tests", options["run_tests"])
        if not isinstance(run_tests, bool):
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "run_tests must be a boolean")
        online = payload.get("online", False)
        if not isinstance(online, bool):
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "online must be a boolean")

        context_tokens = payload.get("context_tokens", options["context_tokens"])
        if (
            isinstance(context_tokens, bool)
            or not isinstance(context_tokens, int)
            or context_tokens < 0
        ):
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST,
                "context_tokens must be a non-negative integer",
            )
        routes = _stage_routes(payload.get("routes", options.get("routes")))

        try:
            workspace = Workspace(root)
        except ValueError as exc:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, str(exc))

        # One index serves chat and harness: it opens a read-only connection
        # per search, so a shared object is thread-safe, and the run lock below
        # serialises harness runs on top of that. It is only offered to a run
        # whose root it actually covers: excerpts from another tree would be
        # cited as evidence about this one.
        index = None
        index_state: dict[str, Any] = {
            "enabled": False,
            "revision": None,
            "stale": None,
            "reason": "no --repo-index was given; AST records only",
        }
        if self.app.retriever is not None:
            problem = index_root_problem(self.app.retriever, workspace.root)
            if problem:
                index_state["reason"] = problem
            else:
                index = self.app.retriever
                info = index_summary(index, workspace.root)
                index_state.update(
                    enabled=True,
                    revision=info["revision"],
                    stale=info["stale"],
                    reason="",
                )

        if not self.app.harness_lock.acquire(blocking=False):
            raise _HTTPError(
                HTTPStatus.CONFLICT, "a harness run is already in progress"
            )
        try:
            try:
                memory = MemoryStore(self.app.harness_db)
            except (OSError, sqlite3.Error) as exc:
                raise _HTTPError(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    f"cannot open harness memory: {exc}",
                )
            research = None
            if online:
                research = ResearchPipeline(
                    [WikipediaProvider(), ArxivProvider(), SemanticScholarProvider()]
                )
            harness = Harness(
                self.app.client,
                workspace,
                memory=memory,
                config=HarnessConfig(
                    max_steps=max_steps,
                    max_replans=options["max_replans"],
                    run_tests=run_tests,
                    synthesise=options["synthesise"],
                    temperature=options["temperature"],
                    max_tokens=options["max_tokens"],
                    context_tokens=context_tokens,
                    routes=routes,
                ),
                research=research,
                on_event=self._event,
                index=index,
            )
            self._start_sse()
            try:
                self._event(
                    "start",
                    {
                        "task": task.strip(),
                        "root": str(workspace.root),
                        "max_steps": max_steps,
                        "run_tests": run_tests,
                        "online": online,
                        "index": index_state,
                    },
                )
                result = harness.run(prompt)
            except OSError:
                return  # the browser went away; the run stops with it
            except Exception as exc:  # noqa: BLE001 - reported, not swallowed
                self._send_event_error(exc)
                return

            try:
                self._event(
                    "done",
                    {
                        "answer": result.answer,
                        "completed": result.completed,
                        "intent": result.intent,
                        "complexity": result.complexity,
                        "episode_id": result.episode_id,
                        "task_id": result.task_id,
                        "duration_ms": round(result.duration_ms, 1),
                        "tokens": result.tokens,
                        "context_tokens": result.context_tokens,
                        "context_budget": harness.context_budget(),
                        "evidence": result.evidence or {},
                        "routes": list(result.routes),
                        "metrics": result.metrics or {},
                        "evaluation": result.evaluation.as_dict(),
                        "verification": [
                            {
                                "name": check.name,
                                "ok": check.ok,
                                "detail": check.detail,
                            }
                            for check in result.verification.checks
                        ],
                        "steps": [
                            {
                                "index": outcome.step.index,
                                "title": outcome.step.title,
                                "agent": outcome.step.agent,
                                "ok": outcome.ok,
                                "tools": list(outcome.tools),
                                "failure": outcome.failure,
                            }
                            for outcome in result.steps
                        ],
                    },
                )
            except OSError:
                return
        finally:
            self.app.harness_lock.release()

    # -- coding agent ----------------------------------------------------

    def _agent_step(self, step: AgentStep) -> None:
        """Stream one step; a final answer travels in the ``done`` event."""
        if step.kind == "final":
            return
        # Arguments can carry a whole file body; only the identifying fields are
        # sent, so the page stays small.
        shown = {
            key: value
            for key, value in step.arguments.items()
            if key in {"path", "command", "query", "pattern", "glob", "name"}
        }
        self._event(
            "step",
            {
                "index": step.index,
                "kind": step.kind,
                "tool": step.tool,
                "arguments": shown,
                "ok": step.ok,
                "output": step.output[:800],
            },
        )

    def _agent(self) -> None:
        payload = self._body()
        task_id = payload.get("task_id")
        task: str | None
        if task_id is not None:
            if not isinstance(task_id, str) or not task_id.strip():
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST, "task_id must be a non-empty string"
                )
            record = self.app.task_store.get_task(task_id.strip())
            if record is None:
                raise _HTTPError(
                    HTTPStatus.NOT_FOUND, f"no task with id {task_id!r}"
                )
            task = None
            run_id = record.task_id
        else:
            raw_task = payload.get("task")
            if not isinstance(raw_task, str) or not raw_task.strip():
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST, "task must be a non-empty string"
                )
            if len(raw_task) > 4000:
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST, "task is too long (4000 max)"
                )
            task = raw_task.strip()
            run_id = ""

        options = self.app.agent_options
        raw_root = payload.get("root")
        if raw_root in (None, ""):
            root = self.app.agent_root
        elif isinstance(raw_root, str):
            root = os.path.expanduser(raw_root.strip())
        else:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "root must be a string")

        max_steps = payload.get("max_steps", options["max_steps"])
        if isinstance(max_steps, bool) or not isinstance(max_steps, int):
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "max_steps must be an integer")
        if not 1 <= max_steps <= HARNESS_MAX_STEPS_LIMIT:
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST,
                f"max_steps must be between 1 and {HARNESS_MAX_STEPS_LIMIT}",
            )

        verify = payload.get("verify", options["verify"])
        if verify is not None:
            if not isinstance(verify, str) or not verify.strip():
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST, "verify must be a command or null"
                )
            if len(verify) > 200:
                raise _HTTPError(
                    HTTPStatus.BAD_REQUEST, "verify is too long (200 max)"
                )
            verify = verify.strip()

        approve_writes = payload.get("approve_writes", options["approve_writes"])
        if not isinstance(approve_writes, bool):
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST, "approve_writes must be a boolean"
            )

        try:
            policy = Policy(
                read_only=bool(options["read_only"]),
                write_globs=(
                    tuple(options["allow_write"])
                    if options["allow_write"]
                    else Policy().write_globs
                ),
                deny_globs=tuple(options["deny"]),
                extra_programs=tuple(options["allow_programs"]),
            )
            workspace = Workspace(
                root,
                policy=policy,
                audit=AuditLog(options["audit"]) if options["audit"] else None,
            )
            tracer = Tracer(options["trace"]) if options["trace"] else None
        except (OSError, ValueError) as exc:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, str(exc))

        if not self.app.agent_lock.acquire(blocking=False):
            raise _HTTPError(
                HTTPStatus.CONFLICT, "an agent run is already in progress"
            )
        try:
            if not run_id:
                run_id = self.app.task_store.create_task(task or "").task_id
            changes = ChangeLog(
                self.app.agent_changes_dir, run_id, root=workspace.root
            )
            token = CancellationToken()
            self.app.cancel = token
            self.app.agent_run_id = run_id

            def write_gate(name: str, arguments: dict) -> ToolResult:
                """Record and, when asked, approve one write before it lands."""
                if name != "write_file":
                    return workspace.call(name, arguments)
                path = arguments.get("path")
                content = arguments.get("content")
                if not isinstance(path, str) or not isinstance(content, str):
                    return workspace.call(name, arguments)
                target = (workspace.root / path).resolve()
                try:
                    relative = target.relative_to(workspace.root).as_posix()
                except ValueError:
                    return workspace.call(name, arguments)
                existed = target.is_file()
                before = None
                if existed:
                    try:
                        before = target.read_text(encoding="utf-8")
                    except (OSError, UnicodeDecodeError):
                        # Unreadable is not revertable; leave it out of the ledger.
                        existed = False
                # Eligibility is decided before the write; the entry is only
                # appended once the write lands, so a denied or refused write
                # cannot be reverted into a change that never happened.
                recordable = existed or not target.exists()
                preview = unified_diff(relative, before, content)
                if approve_writes:
                    request_id = uuid.uuid4().hex
                    waiting = self.app.gate.open(request_id)
                    if waiting:
                        self._event(
                            "approval",
                            {
                                "id": request_id,
                                "run_id": run_id,
                                "path": relative,
                                "diff": preview,
                            },
                        )
                    if waiting and not self.app.gate.wait():
                        return ToolResult(
                            False,
                            "the user declined this write; do not retry it. "
                            "Explain what you would change instead.",
                            name,
                            arguments,
                        )
                result = workspace.call(name, arguments)
                if result.ok:
                    if recordable:
                        changes.record(relative, before, content)
                    self._event(
                        "write", {"path": relative, "diff": preview}
                    )
                return result

            agent = CodingAgent(
                workspace,
                self.app.client,
                max_steps=max_steps,
                temperature=options["temperature"],
                max_tokens=options["max_tokens"],
                verify=verify,
                retriever=self.app.retriever,
                store=self.app.task_store,
                task_id=run_id,
                trace=tracer,
                cancel=token,
                tool_runner=write_gate,
                on_step=self._agent_step,
            )

            self._start_sse()
            self._event(
                "start",
                {
                    "task_id": run_id,
                    "root": str(workspace.root),
                    "max_steps": max_steps,
                    "verify": verify,
                    "approve_writes": approve_writes,
                    "resume": task is None,
                },
            )
            try:
                result = agent.run(task)
            except CancelledError:
                try:
                    self._event(
                        "cancelled",
                        {"task_id": run_id, "message": "run cancelled; resume it when ready"},
                    )
                except OSError:
                    pass
                return
            except OSError:
                return  # the browser went away
            except Exception as exc:  # noqa: BLE001 - reported, not swallowed
                self._send_event_error(exc)
                return

            try:
                self._event(
                    "done",
                    {
                        "task_id": run_id,
                        "answer": result.answer,
                        "completed": result.completed,
                        "verified": result.verified,
                        "verify_output": result.verify_output[:2000],
                        "tokens": result.tokens,
                        "duration_ms": round(result.total_ms, 1),
                        "steps": [
                            {
                                "index": step.index,
                                "kind": step.kind,
                                "tool": step.tool,
                                "ok": step.ok,
                                "output": step.output[:400],
                            }
                            for step in result.steps
                        ],
                        "diff": self._agent_diff(changes),
                        "changed": [entry["path"] for entry in changes.entries()],
                    },
                )
            except OSError:
                return
        finally:
            self.app.cancel = None
            self.app.agent_run_id = None
            self.app.agent_lock.release()

    @staticmethod
    def _agent_diff(changes: ChangeLog) -> str:
        try:
            return changes.diff()
        except ChangeError as exc:
            return f"(diff unavailable: {exc})"

    def _agent_cancel(self) -> None:
        payload = self._body() if self.headers.get("Content-Length", "0") != "0" else {}
        task_id = payload.get("task_id")
        token = self.app.cancel
        if token is None:
            raise _HTTPError(HTTPStatus.CONFLICT, "no agent run is in progress")
        if task_id is not None and task_id != self.app.agent_run_id:
            raise _HTTPError(
                HTTPStatus.CONFLICT, "that run is not the one in progress"
            )
        token.cancel("cancelled from the browser")
        self._send_json(
            HTTPStatus.OK,
            {"cancelled": True, "task_id": self.app.agent_run_id},
        )

    def _agent_approve(self) -> None:
        payload = self._body()
        request_id = payload.get("id")
        approve = payload.get("approve")
        remember = payload.get("remember", False)
        if not isinstance(request_id, str) or not request_id:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "id must be a non-empty string")
        if not isinstance(approve, bool):
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "approve must be a boolean")
        if not isinstance(remember, bool):
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "remember must be a boolean")
        if not self.app.gate.resolve(request_id, approve, remember=remember):
            raise _HTTPError(
                HTTPStatus.CONFLICT, "that write is no longer waiting for an answer"
            )
        self._send_json(HTTPStatus.OK, {"approved": approve})

    def _agent_revert(self) -> None:
        payload = self._body()
        task_id = payload.get("task_id")
        if not isinstance(task_id, str) or not task_id.strip():
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST, "task_id must be a non-empty string"
            )
        if self.app.agent_lock.locked():
            raise _HTTPError(
                HTTPStatus.CONFLICT, "wait for the run to finish before reverting"
            )
        changes = ChangeLog(self.app.agent_changes_dir, task_id.strip())
        try:
            restored = changes.revert()
        except ChangeError as exc:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, str(exc))
        self._send_json(
            HTTPStatus.OK, {"task_id": task_id.strip(), "reverted": restored}
        )

    # -- memory ----------------------------------------------------------

    def _add_memory(self) -> None:
        payload = self._body()
        content = payload.get("content")
        if not isinstance(content, str) or not content.strip():
            raise _HTTPError(
                HTTPStatus.BAD_REQUEST, "content must be a non-empty string"
            )
        if len(content) > 2000:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, "content is too long (2000 max)")
        try:
            memory = self.app.store.add_memory(content)
        except ValueError as exc:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, str(exc))
        self._send_json(
            HTTPStatus.CREATED,
            {
                "id": memory.memory_id,
                "content": memory.content,
                "created_at": memory.created_at,
            },
        )

    def _delete_memory(self, raw_id: str) -> None:
        try:
            memory_id = int(raw_id)
        except ValueError:
            raise _HTTPError(HTTPStatus.NOT_FOUND, f"no memory {raw_id!r}")
        try:
            self.app.store.delete_memory(memory_id)
        except KeyError as exc:
            raise _HTTPError(HTTPStatus.NOT_FOUND, str(exc))
        self._send_json(HTTPStatus.OK, {"deleted": memory_id})

    # -- deleting and restoring chats ------------------------------------

    def _delete_session(self, session_id: str, query: str) -> None:
        keep = parse_qs(query).get("keep_context", ["0"])[0] not in {
            "0", "false", "no", "",
        }
        try:
            context_id = self.app.store.delete_session(
                session_id, keep_context=keep
            )
        except KeyError as exc:
            raise _HTTPError(HTTPStatus.NOT_FOUND, str(exc))
        self._send_json(
            HTTPStatus.OK,
            {
                "deleted": session_id,
                "kept_context": context_id,
                "contexts": self.app.saved_contexts(),
            },
        )

    def _delete_context(self, context_id: str) -> None:
        try:
            self.app.store.delete_saved_context(context_id)
        except KeyError as exc:
            raise _HTTPError(HTTPStatus.NOT_FOUND, str(exc))
        self._send_json(
            HTTPStatus.OK,
            {"deleted": context_id, "contexts": self.app.saved_contexts()},
        )

    def _restore_context(self, context_id: str) -> None:
        try:
            session = self.app.store.restore_context(context_id)
        except KeyError as exc:
            raise _HTTPError(HTTPStatus.NOT_FOUND, str(exc))
        except ValueError as exc:
            raise _HTTPError(HTTPStatus.UNPROCESSABLE_ENTITY, str(exc))
        self._send_json(
            HTTPStatus.CREATED,
            {"session_id": session.session_id, "title": session.title},
        )


def _raise_interrupt(signum: int, frame: Any) -> None:
    """Turn SIGTERM into the same clean shutdown as Ctrl+C."""
    raise KeyboardInterrupt


def serve(
    app: App, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    """Bind and return the server; the caller decides when to run it."""
    handler = type("BoundHandler", (Handler,), {"app": app})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def _config_hint(argv: Sequence[str]) -> str | None:
    """The --config value, read before argparse so it can supply defaults."""
    for index, token in enumerate(argv):
        if token == "--config" and index + 1 < len(argv):
            return argv[index + 1]
        if token.startswith("--config="):
            return token.split("=", 1)[1]
    return None


def _parse_args(
    argv: Sequence[str] | None, config: dict[str, Any] | None = None
) -> argparse.Namespace:
    config = config or {}
    parser = argparse.ArgumentParser(
        prog="python -m agent.webapp",
        description="Local browser UI for chat and the coding agent (loopback only).",
    )
    parser.add_argument(
        "--config", default=None, metavar="PATH",
        help="JSON defaults file (default: $LLM_AGENT_CONFIG or ./agent.json)",
    )
    parser.add_argument(
        "--db", default=config.get("db", "state/chat.sqlite3"),
        help="session database shared with the REPL (default: state/chat.sqlite3)",
    )
    parser.add_argument(
        "--host", default=config.get("host", "127.0.0.1"), choices=LOOPBACK_HOSTS,
        help="loopback address to bind (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port", type=int, default=config.get("port", 8765),
        help="port to bind (default: 8765)",
    )
    parser.add_argument(
        "--temperature", type=float, default=config.get("temperature", 0.7),
        help=(
            "chat sampling temperature (default: 0.7; 0.0 is greedy and loops "
            "on open-ended prose with this model)"
        ),
    )
    parser.add_argument(
        "--max-tokens", type=int, default=config.get("max_tokens", 1536),
        help=(
            "tokens reserved for each chat reply (default: 1536; 512 cut "
            "detailed answers off mid-answer even at 1024)"
        ),
    )
    parser.add_argument(
        "--context-tokens", type=int, default=config.get("context_tokens", DEFAULT_CONTEXT),
        help=(
            "context window; must match llama-server --ctx-size "
            f"(default: {DEFAULT_CONTEXT})"
        ),
    )
    parser.add_argument(
        "--system", default=DEFAULT_SYSTEM_PROMPT, help="chat system prompt"
    )
    parser.add_argument(
        "--repo-index", default=None, metavar="DB",
        help="retrieve excerpts from this index instead of answering unaided",
    )
    parser.add_argument(
        "--root", default=config.get("root", "."), metavar="DIR",
        help="default repository root for harness and agent tasks (default: .)",
    )
    parser.add_argument(
        "--harness-db", default=DEFAULT_HARNESS_DB, metavar="DB",
        help=f"harness memory database (default: {DEFAULT_HARNESS_DB})",
    )
    parser.add_argument(
        "--harness-max-steps", type=int, default=8, metavar="N",
        help="default harness step limit, at most 20 (default: 8)",
    )
    parser.add_argument(
        "--harness-replans", type=int, default=1, metavar="N",
        help="default corrective steps per task (default: 1)",
    )
    parser.add_argument(
        "--base-url", default=config.get("base_url"), help="inference server URL"
    )
    parser.add_argument(
        "--model", default=config.get("model"), help="model id to request"
    )
    add_provider_argument(parser, config.get("provider", "local"))
    parser.add_argument(
        "--no-model", action="store_true",
        help="use an inference server that is already running; start nothing",
    )
    parser.add_argument(
        "--model-path", default=config.get("model_path", DEFAULT_MODEL_PATH), metavar="GGUF",
        help=(
            "GGUF file the built-in server loads "
            f"(default: {DEFAULT_MODEL_PATH})"
        ),
    )
    parser.add_argument(
        "--model-port", type=int, default=config.get("model_port", DEFAULT_MODEL_PORT),
        help=(
            "loopback port the built-in server binds "
            f"(default: {DEFAULT_MODEL_PORT})"
        ),
    )
    parser.add_argument(
        "--model-gpu-layers", type=int, default=config.get("gpu_layers", DEFAULT_GPU_LAYERS), metavar="N",
        help=(
            "layers the built-in server offloads; 0 is CPU-only "
            f"(default: {DEFAULT_GPU_LAYERS})"
        ),
    )
    parser.add_argument(
        "--timeout", type=float, default=config.get("timeout", 120.0),
        help="request timeout in seconds",
    )
    parser.add_argument(
        "--verbose", action="store_true", help="log every HTTP request"
    )
    args = parser.parse_args(argv)
    if not 1 <= args.harness_max_steps <= HARNESS_MAX_STEPS_LIMIT:
        parser.error(
            f"--harness-max-steps must be between 1 and {HARNESS_MAX_STEPS_LIMIT}"
        )
    if args.harness_replans < 0:
        parser.error("--harness-replans must be zero or more")
    return args


def main(argv: Sequence[str] | None = None, *, client: Any | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        config = load_config(_config_hint(raw_argv))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args = _parse_args(argv, config)
    injected_client = client is not None

    try:
        store = SessionStore(args.db)
    except (OSError, sqlite3.Error) as exc:
        print(f"error: cannot open session database {args.db}: {exc}", file=sys.stderr)
        return 2

    if client is None:
        base_url = (
            args.base_url
            or os.environ.get("LLM_BASE_URL")
            or f"http://127.0.0.1:{args.model_port}"
        )
        client = provider_from_args(args, base_url=base_url)

    retriever = None
    if args.repo_index is not None:
        try:
            retriever = open_index(args.repo_index)
        except IndexUnavailableError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        reason = retriever.stale_reason()
        if reason is not None:
            print(f"warning: {reason}", file=sys.stderr)

    try:
        app = App(
            store,
            client,
            options={
                "system_prompt": args.system,
                "context_tokens": args.context_tokens,
                "max_tokens": args.max_tokens,
                "temperature": args.temperature,
            },
            retriever=retriever,
            harness_options={
                "max_steps": args.harness_max_steps,
                "max_replans": args.harness_replans,
            },
            harness_root=args.root,
            harness_db=args.harness_db,
            agent_root=args.root,
            agent_options={
                "max_steps": config.get(
                    "max_steps", DEFAULT_AGENT_OPTIONS["max_steps"]
                ),
                "verify": config.get("verify"),
                "approve_writes": bool(config.get("approve_writes", False)),
                "read_only": bool(config.get("read_only", False)),
                "allow_write": string_list(config, "allow_write"),
                "deny": string_list(config, "deny"),
                "allow_programs": string_list(config, "allow_programs"),
                "audit": config.get("audit"),
                "trace": config.get("trace"),
            },
            verbose=args.verbose,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        server = serve(app, host=args.host, port=args.port)
    except OSError as exc:
        print(f"error: cannot bind {args.host}:{args.port}: {exc}", file=sys.stderr)
        return 2

    # One command is enough: start the model server this UI talks to, unless
    # one is already answering or the user pointed us somewhere remote. Binding
    # first means a busy port fails before a model is loaded into memory.
    model_server: ModelServer | None = None
    if not injected_client and not args.no_model and is_loopback(client.base_url):
        model_server = ModelServer(
            base_url=client.base_url,
            model_path=args.model_path,
            context=args.context_tokens,
            gpu_layers=args.model_gpu_layers,
            log=lambda message: print(message, flush=True),
        )
        try:
            model_server.start()
        except ModelServerError as exc:
            print(f"error: {exc}", file=sys.stderr)
            server.server_close()
            return 2
        except KeyboardInterrupt:
            # Ctrl+C while llama.cpp loads: stop it rather than orphan it.
            print("\nstopping")
            model_server.stop()
            server.server_close()
            return 0

    host, port = server.server_address[:2]
    shown = "127.0.0.1" if host in {"::1", "localhost"} else host
    print(f"sessions {args.db} | model {getattr(client, 'base_url', '?')}", flush=True)
    if model_server is None:
        print("model server: not managed by this command", flush=True)
    else:
        print(
            "model server: "
            + ("reused" if model_server.adopted else "started by this command"),
            flush=True,
        )
    print(f"harness root {app.harness_root}", flush=True)
    print(f"open http://{shown}:{port}/  (Ctrl+C to stop)", flush=True)
    try:
        signal.signal(signal.SIGTERM, _raise_interrupt)
    except (ValueError, OSError):
        pass  # not the main thread: Ctrl+C still works
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        server.server_close()
        if model_server is not None:
            model_server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
