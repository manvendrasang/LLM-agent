import tempfile
import threading
import time
import unittest
from pathlib import Path

from agent.chat import ChatSession
from agent.llm_client import LLMResponse
from agent.session_store import SessionStore


class SlowClient:
    """Records how many turns are inside the model call at the same time."""

    def __init__(self, delay=0.05):
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def count_tokens(self, text):
        return 1

    def count_prompt_tokens(self, messages):
        return 1

    def chat(self, messages, *, temperature=0.0, max_tokens=64, seed=None,
             logprobs=False):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            time.sleep(self.delay)
            return LLMResponse(
                text="ok",
                model="fake",
                prompt_tokens=1,
                completion_tokens=1,
                total_tokens=2,
                latency_seconds=self.delay,
            )
        finally:
            with self._guard:
                self.active -= 1


class TurnLockTests(unittest.TestCase):
    def test_two_turns_on_one_session_do_not_interleave(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        store = SessionStore(Path(temp_dir.name) / "chat.sqlite3")
        session = store.create_session("be brief")
        client = SlowClient()
        chat = ChatSession(
            store,
            client,
            session_id=session.session_id,
            context_tokens=2048,
            max_tokens=64,
            summarize=False,
        )

        threads = [
            threading.Thread(target=chat.send, args=(f"message {i}",),
                             kwargs={"stream": False})
            for i in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)

        self.assertEqual(client.max_active, 1)
        contents = [message.content for message in store.messages(session.session_id)]
        self.assertIn("message 0", contents)
        self.assertIn("message 1", contents)
        # Two user turns, two answers, no partial pair.
        self.assertEqual(len(contents), 4)

    def test_the_lock_is_per_session(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        store = SessionStore(Path(temp_dir.name) / "chat.sqlite3")
        client = SlowClient(delay=0.05)
        first = ChatSession(store, client, context_tokens=2048, max_tokens=64,
                            summarize=False)
        second = ChatSession(store, client, context_tokens=2048, max_tokens=64,
                             summarize=False)

        threads = [
            threading.Thread(target=chat.send, args=("hi",),
                             kwargs={"stream": False})
            for chat in (first, second)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)

        self.assertEqual(client.max_active, 2)


if __name__ == "__main__":
    unittest.main()
