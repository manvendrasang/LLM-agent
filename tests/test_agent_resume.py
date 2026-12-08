import tempfile
import unittest
from pathlib import Path

from agent.agent_loop import CodingAgent
from agent.llm_client import LLMConnectionError, LLMResponse
from agent.task_store import TaskStore
from agent.tools import Workspace


class FakeClient:
    def __init__(self, replies, fail_on_call=None):
        self.replies = list(replies)
        self.fail_on_call = fail_on_call
        self.calls = []

    def chat(self, messages, *, temperature=0.0, max_tokens=256, seed=None):
        self.calls.append([dict(message) for message in messages])
        if self.fail_on_call == len(self.calls):
            raise LLMConnectionError("Could not connect to the inference server")
        index = len(self.calls) - 1
        text = self.replies[index] if index < len(self.replies) else self.replies[-1]
        return LLMResponse(
            text=text,
            model="fake-model",
            prompt_tokens=None,
            completion_tokens=None,
            total_tokens=None,
            latency_seconds=0.0,
        )


class StoredRunTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name) / "ws"
        self.root.mkdir()
        (self.root / "app.py").write_text("value = 1\n", encoding="utf-8")
        self.store = TaskStore(Path(temp_dir.name) / "tasks.sqlite3")
        self.task = self.store.create_task("set value to 2")

    def _agent(self, client, **kwargs):
        return CodingAgent(
            Workspace(self.root),
            client,
            store=self.store,
            task_id=self.task.task_id,
            **kwargs,
        )

    def test_a_completed_run_is_stored_and_replayed_without_the_model(self):
        client = FakeClient(
            [
                '{"tool": "write_file", "arguments": {"path": "app.py", '
                '"content": "value = 2\\n"}}',
                '{"final": "set value to 2"}',
            ]
        )
        result = self._agent(client).run()

        self.assertTrue(result.completed)
        record = self.store.get_task(self.task.task_id)
        self.assertEqual(record.status, "completed")
        self.assertEqual(record.result, "set value to 2")
        self.assertEqual(record.checkpoint["stage"], "done")
        self.assertEqual(record.checkpoint["steps"][0]["tool"], "write_file")

        # A finished task answers from its checkpoint; the model is not called.
        other = FakeClient(['{"final": "should not be used"}'])
        replay = self._agent(other).run()

        self.assertEqual(replay.answer, "set value to 2")
        self.assertEqual(replay.steps[0].tool, "write_file")
        self.assertEqual(other.calls, [])

    def test_an_interrupted_run_resumes_at_the_step_that_failed(self):
        interrupted = FakeClient(
            [
                '{"tool": "read_file", "arguments": {"path": "app.py"}}',
                '{"tool": "write_file", "arguments": {"path": "app.py", '
                '"content": "value = 2\\n"}}',
            ],
            fail_on_call=3,
        )

        with self.assertRaises(LLMConnectionError):
            self._agent(interrupted).run()

        record = self.store.get_task(self.task.task_id)
        self.assertEqual(record.status, "failed")
        self.assertIn("connect", record.error)
        self.assertEqual(record.checkpoint["stage"], "loop")
        self.assertEqual(
            [step["tool"] for step in record.checkpoint["steps"]],
            ["read_file", "write_file"],
        )

        resumed = FakeClient(['{"final": "set value to 2"}'])
        result = self._agent(resumed).run()

        self.assertTrue(result.completed)
        self.assertEqual(result.tools_used, ("read_file", "write_file"))
        self.assertEqual((self.root / "app.py").read_text(), "value = 2\n")
        # The transcript it resumes with still holds the earlier exchange, and
        # the resumed turn is request number one of the new client.
        self.assertEqual(len(resumed.calls), 1)
        transcript = "\n".join(m["content"] for m in resumed.calls[0])
        self.assertIn("read_file -> ok", transcript)
        self.assertIn("set value to 2", resumed.calls[0][1]["content"])

    def test_the_step_limit_counts_the_steps_already_taken(self):
        first = FakeClient(
            [
                '{"tool": "list_files"}',
                '{"tool": "list_files"}',
                '{"tool": "list_files"}',
            ],
            fail_on_call=3,
        )
        with self.assertRaises(LLMConnectionError):
            self._agent(first, max_steps=3).run()

        # One step is on the checkpoint (the repeated call is nudged rather
        # than run again), so a three-step task has two left, not three.
        resumed = FakeClient([
            '{"tool": "read_file", "arguments": {"path": "app.py"}}',
            '{"tool": "list_files"}',
            '{"final": "done"}',
        ])
        result = self._agent(resumed, max_steps=3).run()

        self.assertFalse(result.completed)
        self.assertEqual(len(result.steps), 3)
        self.assertEqual(len(resumed.calls), 2)

    def test_a_failed_verification_is_stored_as_failed(self):
        task = self.store.create_task("make ok.txt")
        client = FakeClient(['{"final": "done"}'])

        result = CodingAgent(
            Workspace(self.root),
            client,
            store=self.store,
            task_id=task.task_id,
            verify='python3 -c "raise SystemExit(1)"',
        ).run()

        self.assertFalse(result.completed)
        record = self.store.get_task(task.task_id)
        self.assertEqual(record.status, "failed")
        self.assertIn("verification failed", record.error)
        # Not final: only "completed" closes a checkpoint, so a resume picks the
        # transcript up again instead of replaying the failed attempt.
        self.assertEqual(record.checkpoint["stage"], "loop")
        self.assertFalse(record.checkpoint["completed"])

    def test_a_step_limit_run_resumes_with_a_larger_budget(self):
        task = self.store.create_task("read then answer")
        first = FakeClient(
            [
                '{"tool": "read_file", "arguments": {"path": "app.py"}}',
                '{"tool": "list_files", "arguments": {"pattern": "*.py"}}',
            ]
        )
        result = CodingAgent(
            Workspace(self.root), first, store=self.store, task_id=task.task_id,
            max_steps=2,
        ).run()

        self.assertFalse(result.completed)
        record = self.store.get_task(task.task_id)
        self.assertEqual(record.status, "failed")
        self.assertIn("step limit", record.error)
        self.assertEqual(record.checkpoint["stage"], "loop")

        resumed = FakeClient(['{"final": "read it twice"}'])
        result = CodingAgent(
            Workspace(self.root), resumed, store=self.store, task_id=task.task_id,
            max_steps=3,
        ).run()

        self.assertTrue(result.completed)
        self.assertEqual(result.answer, "read it twice")
        self.assertEqual(len(result.steps), 3)
        self.assertEqual(self.store.get_task(task.task_id).status, "completed")

    def test_a_bad_task_id_is_an_error(self):
        agent = CodingAgent(
            Workspace(self.root),
            FakeClient(['{"final": "x"}']),
            store=self.store,
            task_id="missing",
        )

        with self.assertRaises(KeyError):
            agent.run()

    def test_store_and_task_id_must_come_together(self):
        with self.assertRaises(ValueError):
            CodingAgent(Workspace(self.root), FakeClient([]), store=self.store)
        with self.assertRaises(ValueError):
            CodingAgent(Workspace(self.root), FakeClient([]), task_id="x")


if __name__ == "__main__":
    unittest.main()
