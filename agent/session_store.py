from __future__ import annotations

import json
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from agent.db import open_connection, transaction, utc_now
from agent.migrations import migrate

ROLES = {"system", "user", "assistant"}

SCHEMA_VERSION = 3


def _create_sessions(db) -> None:
    db.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            title TEXT,
            system_prompt TEXT NOT NULL DEFAULT '',
            summary TEXT NOT NULL DEFAULT '',
            summarised_until INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)
    columns = {
        row["name"]
        for row in db.execute("PRAGMA table_info(sessions)").fetchall()
    }
    if "summarised_until" not in columns:
        db.execute(
            "ALTER TABLE sessions ADD COLUMN "
            "summarised_until INTEGER NOT NULL DEFAULT 0"
        )
    db.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            message_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL
                REFERENCES sessions(session_id) ON DELETE CASCADE,
            role TEXT NOT NULL
                CHECK (role IN ('system', 'user', 'assistant')),
            content TEXT NOT NULL,
            created_at TEXT NOT NULL,
            token_count INTEGER
        )
    """)
    db.execute("""
        CREATE INDEX IF NOT EXISTS idx_messages_session
        ON messages(session_id, message_id)
    """)


def _create_memory_and_contexts(db) -> None:
    """Step 1: shared memory notes and saved chat contexts.

    A memory note belongs to the database, not to a session: it is injected
    into every chat. A saved context is a snapshot of one chat, refreshed after
    every completed turn and kept when the chat is deleted, so history is never
    lost silently and wiping it is a separate, explicit choice.
    """
    db.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS contexts (
            context_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            message_count INTEGER NOT NULL,
            payload TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)


def _link_contexts_to_sessions(db) -> None:
    """Step 2: one saved context per chat, so a turn refreshes it in place."""
    columns = {
        row["name"]
        for row in db.execute("PRAGMA table_info(contexts)").fetchall()
    }
    if "session_id" not in columns:
        db.execute("ALTER TABLE contexts ADD COLUMN session_id TEXT")
    db.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_contexts_session "
        "ON contexts(session_id)"
    )
    # Chats written before this step get a snapshot now, so the panel counts
    # them without waiting for another turn.
    for session in db.execute("SELECT * FROM sessions").fetchall():
        if db.execute(
            "SELECT 1 FROM contexts WHERE session_id = ?",
            (session["session_id"],),
        ).fetchone():
            continue
        messages = db.execute(
            "SELECT role, content, token_count FROM messages "
            "WHERE session_id = ? ORDER BY message_id",
            (session["session_id"],),
        ).fetchall()
        if not messages:
            continue
        opening = next(
            (
                row["content"].strip().splitlines()[0][:80]
                for row in messages
                if row["role"] == "user" and row["content"].strip()
            ),
            "empty chat",
        )
        payload = json.dumps(
            {
                "system_prompt": session["system_prompt"],
                "summary": session["summary"],
                "messages": [
                    {
                        "role": row["role"],
                        "content": row["content"],
                        "token_count": row["token_count"],
                    }
                    for row in messages
                ],
            },
            ensure_ascii=False,
        )
        db.execute(
            """
            INSERT INTO contexts (
                context_id, title, message_count, payload, created_at,
                session_id
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                uuid.uuid4().hex,
                session["title"] or opening,
                len(messages),
                payload,
                utc_now(),
                session["session_id"],
            ),
        )


MIGRATIONS = (_create_sessions, _create_memory_and_contexts, _link_contexts_to_sessions)


@dataclass(frozen=True)
class Session:
    session_id: str
    title: str | None
    system_prompt: str
    summary: str
    summarised_until: int
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class Message:
    message_id: int
    session_id: str
    role: str
    content: str
    created_at: str
    token_count: int | None


@dataclass(frozen=True)
class Memory:
    memory_id: int
    content: str
    created_at: str


@dataclass(frozen=True)
class SavedContext:
    context_id: str
    title: str
    message_count: int
    created_at: str


class SessionStore:
    """Chat sessions and their message history, persisted in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self._initialize()

    @contextmanager
    def _connection(self) -> Iterator:
        with transaction(open_connection(self.db_path)) as connection:
            yield connection

    def _initialize(self) -> None:
        with self._connection() as db:
            migrate(
                db, name="sessions", steps=MIGRATIONS, version=SCHEMA_VERSION
            )

    @staticmethod
    def _session(row) -> Session:
        return Session(
            session_id=row["session_id"],
            title=row["title"],
            system_prompt=row["system_prompt"],
            summary=row["summary"],
            summarised_until=row["summarised_until"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _message(row) -> Message:
        return Message(
            message_id=row["message_id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            created_at=row["created_at"],
            token_count=row["token_count"],
        )

    def create_session(
        self,
        system_prompt: str = "",
        *,
        title: str | None = None,
        session_id: str | None = None,
    ) -> Session:
        if not isinstance(system_prompt, str):
            raise ValueError("system_prompt must be a string")

        session_id = session_id or uuid.uuid4().hex
        now = utc_now()
        with self._connection() as db:
            db.execute(
                """
                INSERT INTO sessions (
                    session_id, title, system_prompt, summary,
                    created_at, updated_at
                ) VALUES (?, ?, ?, '', ?, ?)
                """,
                (session_id, title, system_prompt, now, now),
            )

        session = self.get_session(session_id)
        if session is None:
            # Cannot happen after the INSERT above; fail loudly rather than
            # return None (an assert would vanish under python -O).
            raise RuntimeError(f"session {session_id} vanished after insert")
        return session

    def set_system_prompt(self, session_id: str, system_prompt: str) -> Session:
        """Replace the prompt a chat answers under, without touching messages."""
        if not isinstance(system_prompt, str):
            raise ValueError("system_prompt must be a string")

        with self._connection() as db:
            cursor = db.execute(
                "UPDATE sessions SET system_prompt = ? WHERE session_id = ?",
                (system_prompt, session_id),
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Session not found: {session_id}")

        session = self.get_session(session_id)
        if session is None:
            raise RuntimeError(f"session {session_id} vanished after update")
        return session

    def get_session(self, session_id: str) -> Session | None:
        with self._connection() as db:
            row = db.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return self._session(row) if row else None

    def list_sessions(self, limit: int | None = None) -> list[Session]:
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1")

        query = "SELECT * FROM sessions ORDER BY updated_at DESC, session_id"
        params: tuple = ()
        if limit is not None:
            query += " LIMIT ?"
            params = (limit,)

        with self._connection() as db:
            rows = db.execute(query, params).fetchall()
        return [self._session(row) for row in rows]

    def append_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        token_count: int | None = None,
    ) -> Message:
        if role not in ROLES:
            raise ValueError(f"Invalid message role: {role}")
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        if token_count is not None and (
            isinstance(token_count, bool)
            or not isinstance(token_count, int)
            or token_count < 0
        ):
            raise ValueError("token_count must be a non-negative integer")

        now = utc_now()
        with self._connection() as db:
            exists = db.execute(
                "SELECT 1 FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if exists is None:
                raise KeyError(f"Session not found: {session_id}")

            cursor = db.execute(
                """
                INSERT INTO messages (
                    session_id, role, content, created_at, token_count
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, role, content, now, token_count),
            )
            db.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (now, session_id),
            )
            message_id = cursor.lastrowid

        return Message(
            message_id=int(message_id),
            session_id=session_id,
            role=role,
            content=content,
            created_at=now,
            token_count=token_count,
        )

    def messages(self, session_id: str, limit: int | None = None) -> list[Message]:
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1")
        if self.get_session(session_id) is None:
            raise KeyError(f"Session not found: {session_id}")

        with self._connection() as db:
            if limit is None:
                rows = db.execute(
                    "SELECT * FROM messages WHERE session_id = ? "
                    "ORDER BY message_id",
                    (session_id,),
                ).fetchall()
            else:
                rows = db.execute(
                    """
                    SELECT * FROM (
                        SELECT * FROM messages
                        WHERE session_id = ?
                        ORDER BY message_id DESC
                        LIMIT ?
                    ) ORDER BY message_id
                    """,
                    (session_id, limit),
                ).fetchall()

        return [self._message(row) for row in rows]

    def set_summary(
        self,
        session_id: str,
        summary: str,
        *,
        summarised_until: int | None = None,
    ) -> Session:
        """Store the summary and, optionally, the last message it covers."""
        if not isinstance(summary, str):
            raise ValueError("summary must be a string")
        if summarised_until is not None and (
            isinstance(summarised_until, bool)
            or not isinstance(summarised_until, int)
            or summarised_until < 0
        ):
            raise ValueError("summarised_until must be a non-negative integer")

        now = utc_now()
        with self._connection() as db:
            if summarised_until is None:
                cursor = db.execute(
                    "UPDATE sessions SET summary = ?, updated_at = ? "
                    "WHERE session_id = ?",
                    (summary, now, session_id),
                )
            else:
                cursor = db.execute(
                    "UPDATE sessions SET summary = ?, summarised_until = ?, "
                    "updated_at = ? WHERE session_id = ?",
                    (summary, summarised_until, now, session_id),
                )
            if cursor.rowcount != 1:
                raise KeyError(f"Session not found: {session_id}")

        session = self.get_session(session_id)
        if session is None:
            raise RuntimeError(f"session {session_id} vanished after update")
        return session

    def delete_message(self, message_id: int) -> None:
        """Remove one message, used to roll back a turn that never completed."""
        if isinstance(message_id, bool) or not isinstance(message_id, int):
            raise ValueError("message_id must be an integer")

        with self._connection() as db:
            cursor = db.execute(
                "DELETE FROM messages WHERE message_id = ?", (message_id,)
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Message not found: {message_id}")

    # -- shared memory --------------------------------------------------

    def add_memory(self, content: str) -> Memory:
        """Store a note that every chat receives in its system block."""
        if not isinstance(content, str):
            raise ValueError("content must be a string")
        text = content.strip()
        if not text:
            raise ValueError("content must not be empty")

        now = utc_now()
        with self._connection() as db:
            cursor = db.execute(
                "INSERT INTO memories (content, created_at) VALUES (?, ?)",
                (text, now),
            )
            memory_id = int(cursor.lastrowid)
        return Memory(memory_id=memory_id, content=text, created_at=now)

    def list_memories(self) -> list[Memory]:
        """Newest first: the panel shows recent notes at the top."""
        with self._connection() as db:
            rows = db.execute(
                "SELECT * FROM memories ORDER BY memory_id DESC"
            ).fetchall()
        return [
            Memory(
                memory_id=row["memory_id"],
                content=row["content"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def delete_memory(self, memory_id: int) -> None:
        if isinstance(memory_id, bool) or not isinstance(memory_id, int):
            raise ValueError("memory_id must be an integer")
        with self._connection() as db:
            cursor = db.execute(
                "DELETE FROM memories WHERE memory_id = ?", (memory_id,)
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Memory not found: {memory_id}")

    # -- deleting a chat ------------------------------------------------

    def save_context(self, session_id: str) -> str:
        """Snapshot a chat into ``contexts``, refreshing its existing row.

        Called after every completed turn (and before a chat is deleted), so
        "Saved contexts" always mirrors the chats that exist. The payload is a
        plain copy — editing or deleting the live chat never mutates it.
        """
        session = self.get_session(session_id)
        if session is None:
            raise KeyError(f"Session not found: {session_id}")

        with self._connection() as db:
            rows = db.execute(
                "SELECT role, content, token_count FROM messages "
                "WHERE session_id = ? ORDER BY message_id",
                (session_id,),
            ).fetchall()
            opening = next(
                (
                    row["content"].strip().splitlines()[0][:80]
                    for row in rows
                    if row["role"] == "user" and row["content"].strip()
                ),
                "empty chat",
            )
            title = session.title or opening
            payload = json.dumps(
                {
                    "system_prompt": session.system_prompt,
                    "summary": session.summary,
                    "messages": [
                        {
                            "role": row["role"],
                            "content": row["content"],
                            "token_count": row["token_count"],
                        }
                        for row in rows
                    ],
                },
                ensure_ascii=False,
            )
            existing = db.execute(
                "SELECT context_id FROM contexts WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if existing is not None:
                context_id = existing["context_id"]
                db.execute(
                    "UPDATE contexts SET title = ?, message_count = ?, "
                    "payload = ? WHERE context_id = ?",
                    (title, len(rows), payload, context_id),
                )
            else:
                context_id = uuid.uuid4().hex
                db.execute(
                    """
                    INSERT INTO contexts (
                        context_id, title, message_count, payload,
                        created_at, session_id
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        context_id,
                        title,
                        len(rows),
                        payload,
                        utc_now(),
                        session_id,
                    ),
                )
        return context_id

    def delete_session(
        self, session_id: str, *, keep_context: bool = False
    ) -> str | None:
        """Delete a chat, keeping or removing its saved context snapshot.

        Returns the saved context id when ``keep_context`` is set. The whole
        session row goes either way: an orphaned summary with no messages is
        not a chat anyone can resume. Keeping the context leaves the snapshot
        in place (refreshed first), from where it can be restored into a new
        chat; wiping deletes it along with the messages and summary.
        """
        if self.get_session(session_id) is None:
            raise KeyError(f"Session not found: {session_id}")

        context_id = self.save_context(session_id) if keep_context else None
        with self._connection() as db:
            if context_id is None:
                db.execute(
                    "DELETE FROM contexts WHERE session_id = ?", (session_id,)
                )
            db.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            db.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        return context_id

    def saved_contexts(self) -> list[SavedContext]:
        with self._connection() as db:
            rows = db.execute(
                "SELECT * FROM contexts ORDER BY created_at DESC, context_id"
            ).fetchall()
        return [
            SavedContext(
                context_id=row["context_id"],
                title=row["title"],
                message_count=row["message_count"],
                created_at=row["created_at"],
            )
            for row in rows
        ]

    def restore_context(self, context_id: str) -> Session:
        """Recreate a chat from a saved context and return the new session."""
        with self._connection() as db:
            row = db.execute(
                "SELECT * FROM contexts WHERE context_id = ?", (context_id,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Context not found: {context_id}")
        try:
            payload = json.loads(row["payload"])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"saved context {context_id} is unreadable") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"saved context {context_id} is unreadable")

        messages = payload.get("messages")
        if not isinstance(messages, list):
            messages = []
        session = self.create_session(
            payload.get("system_prompt") or "", title=row["title"]
        )
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = message.get("content")
            if role not in ROLES or not isinstance(content, str):
                continue
            tokens = message.get("token_count")
            self.append_message(
                session.session_id,
                role,
                content,
                token_count=tokens if isinstance(tokens, int) else None,
            )
        summary = payload.get("summary")
        if isinstance(summary, str) and summary:
            self.set_summary(session.session_id, summary)
        # The restored chat adopts the snapshot, so later turns refresh this
        # row instead of filing a second copy of the same conversation.
        with self._connection() as db:
            db.execute(
                "UPDATE contexts SET session_id = ? WHERE context_id = ?",
                (session.session_id, context_id),
            )
        return session

    def delete_saved_context(self, context_id: str) -> None:
        with self._connection() as db:
            cursor = db.execute(
                "DELETE FROM contexts WHERE context_id = ?", (context_id,)
            )
            if cursor.rowcount != 1:
                raise KeyError(f"Context not found: {context_id}")
