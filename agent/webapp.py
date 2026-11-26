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
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import parse_qs, urlsplit

from agent import documents
from agent.chat import DEFAULT_SYSTEM_PROMPT, ChatSession
from agent.harness import Harness, HarnessConfig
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
from agent.model_server import (
    DEFAULT_CONTEXT,
    DEFAULT_GPU_LAYERS,
    DEFAULT_MODEL_PATH,
    DEFAULT_MODEL_PORT,
    ModelServer,
    ModelServerError,
    is_loopback,
    model_list,
)
from agent.repo_index import IndexUnavailableError, open_index
from agent.session_store import SessionStore
from agent.tools import Workspace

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
DEFAULT_HARNESS_DB = "state/harness.sqlite3"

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
    "context_tokens": 4000,
}


class _HTTPError(Exception):
    def __init__(self, status: HTTPStatus, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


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
        verbose: bool = False,
    ) -> None:
        self.store = store
        self.client = client
        self.options = {**DEFAULT_CHAT_OPTIONS, **(options or {})}
        self.retriever = retriever
        self.harness_options = {
            **DEFAULT_HARNESS_OPTIONS,
            **(harness_options or {}),
        }
        self.harness_root = str(Path(harness_root).resolve())
        self.harness_db = str(Path(harness_db))
        self.verbose = verbose
        # One run at a time: two harness runs editing one tree would interleave.
        self.harness_lock = threading.Lock()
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

    def new_chat(self, session_id: str | None = None) -> ChatSession:
        return ChatSession(
            self.store,
            self.client,
            session_id=session_id,
            retriever=self.retriever,
            memory=self.memory_block(),
            enhancer=self.chat_enhancer(),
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
        """Probe ``/v1/models`` once; a stopped server is a normal state."""
        entries = model_list(getattr(self.client, "base_url", ""), timeout)
        if entries is None:
            return {"ok": False, "model": None}
        first = entries[0] if entries and isinstance(entries[0], dict) else None
        return {"ok": True, "model": first.get("id") if first else None}

    # -- harness ---------------------------------------------------------

    def harness_payload(self) -> dict[str, Any]:
        return {
            "root": self.harness_root,
            "max_steps": self.harness_options["max_steps"],
            "max_steps_limit": HARNESS_MAX_STEPS_LIMIT,
            "max_replans": self.harness_options["max_replans"],
            "run_tests": self.harness_options["run_tests"],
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
                    "temperature": self.app.options["temperature"],
                    "max_tokens": self.app.options["max_tokens"],
                },
            )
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

        block = self._document_block(payload)
        try:
            chat = self.app.new_chat(session_id)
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

        try:
            workspace = Workspace(root)
        except ValueError as exc:
            raise _HTTPError(HTTPStatus.BAD_REQUEST, str(exc))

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
                    context_tokens=options["context_tokens"],
                ),
                research=research,
                on_event=self._event,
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


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m agent.webapp",
        description="Local browser UI for chat and the coding agent (loopback only).",
    )
    parser.add_argument(
        "--db", default="state/chat.sqlite3",
        help="session database shared with the REPL (default: state/chat.sqlite3)",
    )
    parser.add_argument(
        "--host", default="127.0.0.1", choices=LOOPBACK_HOSTS,
        help="loopback address to bind (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port", type=int, default=8765, help="port to bind (default: 8765)"
    )
    parser.add_argument(
        "--temperature", type=float, default=0.7,
        help=(
            "chat sampling temperature (default: 0.7; 0.0 is greedy and loops "
            "on open-ended prose with this model)"
        ),
    )
    parser.add_argument(
        "--max-tokens", type=int, default=1536,
        help=(
            "tokens reserved for each chat reply (default: 1536; 512 cut "
            "detailed answers off mid-answer even at 1024)"
        ),
    )
    parser.add_argument(
        "--context-tokens", type=int, default=DEFAULT_CONTEXT,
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
        "--root", default=".", metavar="DIR",
        help="default repository root for harness tasks (default: .)",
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
        "--base-url", default=None, help="inference server URL"
    )
    parser.add_argument("--model", default=None, help="model id to request")
    parser.add_argument(
        "--no-model", action="store_true",
        help="use an inference server that is already running; start nothing",
    )
    parser.add_argument(
        "--model-path", default=DEFAULT_MODEL_PATH, metavar="GGUF",
        help=(
            "GGUF file the built-in server loads "
            f"(default: {DEFAULT_MODEL_PATH})"
        ),
    )
    parser.add_argument(
        "--model-port", type=int, default=DEFAULT_MODEL_PORT,
        help=(
            "loopback port the built-in server binds "
            f"(default: {DEFAULT_MODEL_PORT})"
        ),
    )
    parser.add_argument(
        "--model-gpu-layers", type=int, default=DEFAULT_GPU_LAYERS, metavar="N",
        help=(
            "layers the built-in server offloads; 0 is CPU-only "
            f"(default: {DEFAULT_GPU_LAYERS})"
        ),
    )
    parser.add_argument(
        "--timeout", type=float, default=120.0, help="request timeout in seconds"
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
    args = _parse_args(argv)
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
        client = LocalLLMClient(
            base_url=base_url,
            model=args.model,
            timeout_seconds=args.timeout,
        )

    retriever = None
    if args.repo_index is not None:
        try:
            retriever = open_index(args.repo_index)
        except IndexUnavailableError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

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
