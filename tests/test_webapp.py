"""The web UI is a thin shell over ChatSession and the task harness.

Scripted clients stand in for the model, so the HTTP surface, the SSE framing,
the security refusals, the persistence and the delete/restore choices are all
checked without a server or a GPU. Anything about reply quality is measured
elsewhere.
"""

from __future__ import annotations

import base64
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from agent.harness.memory import MemoryStore
from agent.llm_client import LLMConnectionError
from agent.session_store import SessionStore
from agent.webapp import App, serve


class FakeStream:
    """The subset of ChatStream that ChatSession touches."""

    def __init__(self, pieces: list[str]) -> None:
        self.pieces = pieces
        self.text = ""
        self.first_token_seconds = 0.01
        self.latency_seconds = 0.05
        self.completion_tokens = len(pieces)
        self.token_logprobs: tuple[float, ...] = ()

    def __iter__(self):
        for piece in self.pieces:
            self.text += piece
            yield piece


class FakeClient:
    base_url = "http://127.0.0.1:9"  # unreachable on purpose: status probe fails

    def __init__(self, pieces=("Hel", "lo"), error: Exception | None = None):
        self.pieces = list(pieces)
        self.error = error
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages, **kwargs):
        raise AssertionError("the chat app must stream")

    def chat_stream(self, messages, **kwargs):
        self.calls.append([dict(message) for message in messages])
        if self.error is not None:
            raise self.error
        return FakeStream(self.pieces)

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)


class ScriptedHarnessClient:
    """Plays back model replies; the last one repeats if the loop asks again."""

    base_url = "http://127.0.0.1:9"
    completion_tokens = 1
    token_logprobs: tuple[float, ...] = ()
    latency_seconds = 0.0

    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages, **kwargs):
        self.calls.append([dict(message) for message in messages])
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return type("Reply", (), {"text": text, "completion_tokens": 1})()

    def count_tokens(self, text: str) -> int:
        return max(1, len(text) // 4)


class WebappTest(unittest.TestCase):
    def start(self, client=None, **app_kwargs):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db = str(Path(self.tmp.name) / "chat.sqlite3")
        self.store = SessionStore(self.db)
        self.client = client or FakeClient()
        # The temp dir doubles as the harness workspace unless a test overrides it.
        app_kwargs.setdefault("harness_root", self.tmp.name)
        app_kwargs.setdefault(
            "harness_db", str(Path(self.tmp.name) / "harness.sqlite3")
        )
        # Most tests do not care about the suite or a synthesis call; harness
        # tests that do pass their own options.
        app_kwargs.setdefault(
            "harness_options", {"synthesise": False, "run_tests": False}
        )
        self.app = App(self.store, self.client, **app_kwargs)
        self.server = serve(self.app, port=0)
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.shutdown)
        host, port = self.server.server_address[:2]
        self.base = f"http://{host}:{port}"

    def request(self, path, *, method="GET", body=None, headers=None):
        data = None
        if body is not None:
            data = json.dumps(body).encode()
        headers = dict(headers or {})
        if body is not None:
            # Only default the type; a test that sets its own must keep it.
            headers.setdefault("Content-Type", "application/json")
        request = urllib.request.Request(
            self.base + path, data=data, method=method, headers=headers
        )
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.status, response.read().decode()
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, exc.read().decode()

    def sse_events(self, raw: str) -> list[tuple[str, dict]]:
        events = []
        for block in raw.split("\n\n"):
            name, data = None, None
            for line in block.splitlines():
                if line.startswith("event:"):
                    name = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:].strip())
            if name and data is not None:
                events.append((name, data))
        return events

    def chat_turn(self, message, session_id=None):
        return self.request(
            "/api/chat",
            method="POST",
            body={"message": message, "session_id": session_id},
        )

    def write_file(self, name: str, text: str) -> Path:
        path = Path(self.tmp.name) / name
        path.write_text(text, encoding="utf-8")
        return path

    # -- page ------------------------------------------------------------

    def test_index_is_served(self):
        self.start()
        status, body = self.request("/")
        self.assertEqual(status, 200)
        self.assertIn('<script src="/app.js">', body)
        self.assertIn('id="harness-view"', body)

    def test_assets_are_served_with_their_types(self):
        self.start()
        status, css = self.request("/style.css")
        self.assertEqual(status, 200)
        self.assertIn("--bg", css)

    def test_unknown_path_is_404(self):
        self.start()
        status, _ = self.request("/api/nope")
        self.assertEqual(status, 404)

    # -- chats -----------------------------------------------------------

    def test_state_lists_chats_memory_and_the_harness_defaults(self):
        self.start()
        status, raw = self.request("/api/state")
        self.assertEqual(status, 200)
        payload = json.loads(raw)
        self.assertEqual(payload["sessions"], [])
        self.assertEqual(payload["memory"], [])
        self.assertEqual(payload["contexts"], [])
        self.assertEqual(payload["harness"]["root"], self.tmp.name)
        self.assertEqual(payload["harness"]["max_steps"], 8)
        self.assertEqual(payload["harness"]["max_replans"], 1)
        self.assertIs(payload["model"]["ok"], False)

    def test_a_chat_appears_in_the_list_once_it_has_a_message(self):
        self.start()
        self.assertEqual(json.loads(self.request("/api/state")[1])["sessions"], [])

        status, raw = self.chat_turn("hello there")
        self.assertEqual(status, 200)
        session_id = self.sse_events(raw)[-1][1]["session_id"]

        rows = json.loads(self.request("/api/state")[1])["sessions"]
        self.assertEqual([row["id"] for row in rows], [session_id])
        self.assertEqual(rows[0]["title"], "hello there")

    def test_opening_an_unknown_chat_is_404(self):
        self.start()
        status, raw = self.request("/api/sessions/does-not-exist")
        self.assertEqual(status, 404)
        self.assertIn("not found", json.loads(raw)["error"])

    # -- chat ------------------------------------------------------------

    def test_chat_streams_tokens_and_persists_both_messages(self):
        self.start()
        status, raw = self.chat_turn("hi there")
        self.assertEqual(status, 200)
        events = self.sse_events(raw)
        self.assertEqual([name for name, _ in events], ["token", "token", "done"])
        self.assertEqual(
            "".join(data["text"] for name, data in events if name == "token"),
            "Hello",
        )

        session_id = events[-1][1]["session_id"]
        messages = self.store.messages(session_id)
        self.assertEqual([m.role for m in messages], ["user", "assistant"])
        self.assertEqual(messages[1].content, "Hello")
        self.assertEqual(events[-1][1]["timings"]["completion_tokens"], 2)

    def test_chat_continues_an_existing_session(self):
        self.start()
        session = self.store.create_session("system")
        self.store.append_message(session.session_id, "user", "earlier")
        status, _ = self.chat_turn("again", session_id=session.session_id)
        self.assertEqual(status, 200)
        contents = [m.content for m in self.store.messages(session.session_id)]
        self.assertEqual(contents, ["earlier", "again", "Hello"])

    def test_a_model_failure_is_an_error_event_and_rolls_the_turn_back(self):
        self.start(client=FakeClient(error=LLMConnectionError("server down")))
        session = self.store.create_session("system")
        status, raw = self.chat_turn("hi", session_id=session.session_id)
        self.assertEqual(status, 200)  # headers were already sent
        events = self.sse_events(raw)
        self.assertEqual(events[-1][0], "error")
        self.assertIn("server down", events[-1][1]["message"])
        self.assertEqual(self.store.messages(session.session_id), [])

    def test_empty_message_is_rejected(self):
        self.start()
        status, _ = self.chat_turn("  ")
        self.assertEqual(status, 400)

    def test_a_non_string_session_id_is_rejected(self):
        self.start()
        status, raw = self.request(
            "/api/chat", method="POST", body={"message": "hi", "session_id": 7}
        )
        self.assertEqual(status, 400)
        self.assertIn("session_id", json.loads(raw)["error"])

    # -- shared memory ---------------------------------------------------

    def test_memory_round_trip_and_it_reaches_the_prompt(self):
        self.start()
        status, raw = self.request(
            "/api/memory", method="POST", body={"content": "Use tabs, not spaces."}
        )
        self.assertEqual(status, 201)
        memory_id = json.loads(raw)["id"]
        self.assertEqual(json.loads(self.request("/api/state")[1])["memory"][0]["content"],
                         "Use tabs, not spaces.")

        self.chat_turn("hi")
        system = self.client.calls[0][0]
        self.assertEqual(system["role"], "system")
        self.assertIn("Use tabs, not spaces.", system["content"])

        status, _ = self.request(f"/api/memory/{memory_id}", method="DELETE")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(self.request("/api/state")[1])["memory"], [])

    def test_empty_memory_is_rejected(self):
        self.start()
        status, _ = self.request("/api/memory", method="POST", body={"content": " "})
        self.assertEqual(status, 400)

    def test_deleting_an_unknown_memory_is_404(self):
        self.start()
        status, _ = self.request("/api/memory/999", method="DELETE")
        self.assertEqual(status, 404)

    # -- deleting a chat -------------------------------------------------

    def delete(self, session_id, keep: bool):
        return self.request(
            f"/api/sessions/{session_id}?keep_context={1 if keep else 0}",
            method="DELETE",
        )

    def test_delete_chat_keeping_its_context_then_restore_it(self):
        self.start()
        session = self.store.create_session("system")
        self.store.append_message(session.session_id, "user", "first question")
        self.store.append_message(session.session_id, "assistant", "first answer")
        self.store.set_summary(session.session_id, "a summary")

        status, raw = self.delete(session.session_id, keep=True)
        self.assertEqual(status, 200)
        context_id = json.loads(raw)["kept_context"]
        self.assertIsNotNone(context_id)
        self.assertIsNone(self.store.get_session(session.session_id))
        with self.assertRaises(KeyError):
            self.store.messages(session.session_id)

        contexts = json.loads(self.request("/api/state")[1])["contexts"]
        self.assertEqual([c["id"] for c in contexts], [context_id])
        self.assertEqual(contexts[0]["message_count"], 2)
        self.assertEqual(contexts[0]["title"], "first question")

        status, raw = self.request(
            f"/api/archived/{context_id}", method="POST", body={}
        )
        self.assertEqual(status, 201)
        restored = json.loads(raw)["session_id"]
        self.assertNotEqual(restored, session.session_id)
        self.assertEqual(
            [m.content for m in self.store.messages(restored)],
            ["first question", "first answer"],
        )
        self.assertEqual(self.store.get_session(restored).summary, "a summary")

    def test_delete_chat_and_wiping_its_context_keeps_nothing(self):
        self.start()
        session = self.store.create_session("system")
        self.store.append_message(session.session_id, "user", "secret")
        status, raw = self.delete(session.session_id, keep=False)
        self.assertEqual(status, 200)
        self.assertIsNone(json.loads(raw)["kept_context"])
        payload = json.loads(self.request("/api/state")[1])
        self.assertEqual(payload["sessions"], [])
        self.assertEqual(payload["contexts"], [])

    def test_deleting_an_unknown_chat_is_404(self):
        self.start()
        status, _ = self.delete("nope", keep=True)
        self.assertEqual(status, 404)

    def test_deleting_a_saved_context_is_permanent(self):
        self.start()
        session = self.store.create_session("system")
        _, raw = self.delete(session.session_id, keep=True)
        context_id = json.loads(raw)["kept_context"]
        status, _ = self.request(f"/api/archived/{context_id}", method="DELETE")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(self.request("/api/state")[1])["contexts"], [])

    def test_cross_origin_delete_is_refused(self):
        self.start()
        session = self.store.create_session("system")
        status, _ = self.request(
            f"/api/sessions/{session.session_id}",
            method="DELETE",
            headers={"Origin": "http://evil.example"},
        )
        self.assertEqual(status, 403)
        self.assertIsNotNone(self.store.get_session(session.session_id))

    # -- harness ---------------------------------------------------------

    def harness_run(self, body):
        return self.request("/api/harness", method="POST", body=body)

    def test_harness_streams_the_plan_checked_steps_and_evaluation(self):
        self.start(client=ScriptedHarnessClient([
            '{"tool": "read_file", "arguments": {"path": "note.txt"}}',
            '{"final": "the note says hi"}',
            '{"final": "the note says hi"}',
            '{"final": "the note says hi"}',
        ]))
        self.write_file("note.txt", "hi\n")

        status, raw = self.harness_run({"task": "summarise the file contents"})
        self.assertEqual(status, 200)
        events = self.sse_events(raw)
        names = [name for name, _ in events]
        self.assertEqual(names[:2], ["start", "plan"])
        self.assertEqual(names[-1], "done")

        plan = events[1][1]
        self.assertEqual(plan["intent"], "general")
        self.assertEqual(len(plan["steps"]), 3)
        self.assertEqual(plan["steps"][0]["agent"], "architect")

        steps = [data for name, data in events if name == "step"]
        self.assertEqual(len(steps), 3)
        self.assertEqual(steps[0]["title"], "Understand")
        self.assertEqual(steps[0]["tools"], ["read_file"])
        self.assertTrue(steps[0]["ok"])

        done = events[-1][1]
        self.assertEqual(done["answer"], "the note says hi")
        self.assertTrue(done["completed"])
        self.assertEqual(done["intent"], "general")
        self.assertEqual(len(done["steps"]), 3)
        self.assertTrue(done["evaluation"]["task_completed"])
        self.assertTrue(done["episode_id"])
        self.assertTrue(done["verification"])

        # A harness run is not a chat, but it is recorded in harness memory.
        self.assertEqual(json.loads(self.request("/api/state")[1])["sessions"], [])
        episodes = MemoryStore(self.app.harness_db).recent_episodes()
        self.assertEqual(len(episodes), 1)
        self.assertTrue(episodes[0].success)

    def test_harness_reports_a_corrective_step(self):
        self.start(client=ScriptedHarnessClient([
            '{"final": "I cannot help with that."}',
            '{"final": "A complete answer."}',
            '{"final": "A complete answer."}',
            '{"final": "A complete answer."}',
        ]))
        status, raw = self.harness_run({"task": "summarise this project"})
        self.assertEqual(status, 200)
        events = self.sse_events(raw)
        replans = [data for name, data in events if name == "replan"]
        self.assertEqual(len(replans), 1)
        self.assertIn("after", replans[0])
        done = events[-1][1]
        self.assertTrue(done["completed"])
        self.assertFalse(done["evaluation"]["plan_followed"])
        self.assertTrue(done["evaluation"]["improvement_opportunities"])

    def test_harness_rejects_a_missing_root(self):
        self.start()
        status, raw = self.harness_run(
            {"task": "x", "root": str(Path(self.tmp.name) / "missing")}
        )
        self.assertEqual(status, 400)
        self.assertIn("directory", json.loads(raw)["error"])

    def test_harness_request_validation(self):
        self.start()
        cases = [
            {"task": ""},
            {"task": "x", "max_steps": 0},
            {"task": "x", "max_steps": 21},
            {"task": "x", "max_steps": "3"},
            {"task": "x", "run_tests": "yes"},
            {"task": "x", "online": 1},
            {"task": "x", "root": 3},
        ]
        for body in cases:
            with self.subTest(body=body):
                status, _ = self.harness_run(body)
                self.assertEqual(status, 400)

    def test_harness_is_not_run_by_the_chat_client(self):
        # FakeClient.chat raises: reaching the harness endpoint with it must be
        # a clean error, never a silent chat turn.
        self.start()
        status, raw = self.harness_run({"task": "read something"})
        self.assertEqual(status, 200)
        self.assertEqual(self.sse_events(raw)[-1][0], "error")

    # -- saved contexts and documents ------------------------------------

    def test_a_completed_turn_files_the_chat_as_a_saved_context(self):
        self.start()
        status, raw = self.chat_turn("what is in this repo?")
        self.assertEqual(status, 200)
        contexts = json.loads(self.request("/api/state")[1])["contexts"]
        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0]["title"], "what is in this repo?")
        self.assertEqual(contexts[0]["message_count"], 2)

        # A second turn refreshes the same context instead of filing another.
        session_id = self.sse_events(raw)[-1][1]["session_id"]
        self.chat_turn("and the tests?", session_id)
        contexts = json.loads(self.request("/api/state")[1])["contexts"]
        self.assertEqual(len(contexts), 1)
        self.assertEqual(contexts[0]["message_count"], 4)

    def test_an_attached_document_reaches_the_model(self):
        self.start()
        payload = base64.b64encode(b"# Notes\nthe build uses make test").decode()
        status, raw = self.request(
            "/api/chat",
            method="POST",
            body={
                "message": "summarise the attachment",
                "documents": [{"name": "notes.md", "data": payload}],
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.sse_events(raw)[-1][0], "done")
        context = self.client.calls[0]
        joined = "\n".join(m["content"] for m in context)
        self.assertIn("notes.md", joined)
        self.assertIn("the build uses make test", joined)
        self.assertTrue(any(m["role"] == "system" for m in context))
        # The document is context, not a visible transcript message.
        session_id = self.sse_events(raw)[-1][1]["session_id"]
        messages = json.loads(
            self.request(f"/api/sessions/{session_id}")[1]
        )["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant"])

    def test_an_image_attachment_is_refused(self):
        self.start()
        payload = base64.b64encode(b"\x89PNG\r\n\x1a\n").decode()
        status, raw = self.request(
            "/api/chat",
            method="POST",
            body={
                "message": "look",
                "documents": [{"name": "shot.png", "data": payload}],
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("unsupported", json.loads(raw)["error"])
        self.assertEqual(self.client.calls, [])

    def test_a_broken_pdf_attachment_is_refused_cleanly(self):
        self.start()
        payload = base64.b64encode(b"%PDF-1.4 no text").decode()
        status, raw = self.request(
            "/api/chat",
            method="POST",
            body={
                "message": "read",
                "documents": [{"name": "a.pdf", "data": payload}],
            },
        )
        self.assertEqual(status, 400)
        self.assertIn("PDF", json.loads(raw)["error"])
        self.assertEqual(self.client.calls, [])

    # -- security --------------------------------------------------------

    def test_post_requires_a_json_content_type(self):
        self.start()
        status, _ = self.request(
            "/api/chat",
            method="POST",
            body={"message": "hi"},
            headers={"Content-Type": "text/plain"},
        )
        self.assertEqual(status, 415)

    def test_cross_origin_post_is_refused(self):
        self.start()
        status, raw = self.request(
            "/api/chat",
            method="POST",
            body={"message": "hi"},
            headers={"Origin": "http://evil.example"},
        )
        self.assertEqual(status, 403)
        self.assertIn("cross-origin", json.loads(raw)["error"])
        self.assertEqual(self.client.calls, [])  # refused before the model ran

    def test_same_origin_post_is_allowed(self):
        self.start()
        status, raw = self.request(
            "/api/chat",
            method="POST",
            body={"message": "hi"},
            headers={"Origin": self.base},
        )
        self.assertEqual(status, 200)
        self.assertEqual(self.sse_events(raw)[-1][0], "done")

    def test_a_get_route_is_not_a_post_route(self):
        self.start()
        status, _ = self.request("/api/state", method="POST", body={})
        self.assertEqual(status, 404)


if __name__ == "__main__":
    unittest.main()
