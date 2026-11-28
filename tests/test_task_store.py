import sqlite3, tempfile, unittest
from pathlib import Path
from agent.task_store import TaskStore

class TaskStoreTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.addCleanup(self.td.cleanup)
        self.db = Path(self.td.name) / "tasks.sqlite3"
        self.store = TaskStore(self.db)

    def test_create_task_starts_queued(self):
        t = self.store.create_task("Build a test agent")
        self.assertTrue(t.task_id)
        self.assertEqual(t.description, "Build a test agent")
        self.assertEqual(t.status, "queued")
        self.assertEqual(t.checkpoint, {})
        self.assertIsNone(t.result)
        self.assertIsNone(t.error)
        self.assertTrue(t.created_at)

    def test_rejects_empty_description(self):
        for d in ("", "   ", "\n\t"):
            with self.subTest(d=repr(d)):
                with self.assertRaises(ValueError):
                    self.store.create_task(d)

    def test_checkpoint_persists(self):
        t = self.store.create_task("Resume")
        self.store.save_checkpoint(t.task_id, {"phase": "retrieval", "completed_steps": ["inspect"], "metadata": {"attempt": 2}})
        r = TaskStore(self.db).get_task(t.task_id)
        self.assertEqual(r.checkpoint, {"phase": "retrieval", "completed_steps": ["inspect"], "metadata": {"attempt": 2}})

    def test_status_and_result_persisted(self):
        t = self.store.create_task("Report")
        self.store.update_status(t.task_id, "completed", result="Report generated")
        r = TaskStore(self.db).get_task(t.task_id)
        self.assertEqual(r.status, "completed")
        self.assertEqual(r.result, "Report generated")

    def test_missing_task_raises_key_error(self):
        with self.assertRaises(KeyError):
            self.store.update_status("missing", "failed")

    def test_invalid_status_rejected(self):
        t = self.store.create_task("Invalid")
        with self.assertRaises(ValueError):
            self.store.update_status(t.task_id, "unknown")
        with self.assertRaises(ValueError):
            self.store.list_tasks(status="unknown")

    def test_connections_closed_after_ops(self):
        conns = []
        class Rec(TaskStore):
            def _connect(self):
                c = super()._connect(); conns.append(c); return c
        rec = Rec(self.db)
        t = rec.create_task("Close conns")
        rec.save_checkpoint(t.task_id, {"step": 1})
        rec.update_status(t.task_id, "completed", result="done")
        rec.get_task(t.task_id)
        rec.list_tasks(status="completed")
        self.assertGreater(len(conns), 1)
        for c in conns:
            with self.assertRaises(sqlite3.ProgrammingError):
                c.execute("SELECT 1")

if __name__ == "__main__":
    unittest.main()