import sqlite3
import tempfile
import unittest
from pathlib import Path

from agent.migrations import SchemaTooNew, migrate, schema_version
from agent.session_store import SCHEMA_VERSION, SessionStore
from agent.task_store import TaskStore


class MigrateTests(unittest.TestCase):
    def _connection(self):
        connection = sqlite3.connect(":memory:")
        connection.row_factory = sqlite3.Row
        self.addCleanup(connection.close)
        return connection

    def test_a_fresh_database_runs_every_step_once(self):
        applied = []

        def step_one(db):
            applied.append(1)
            db.execute("CREATE TABLE one (x INTEGER)")

        def step_two(db):
            applied.append(2)
            db.execute("ALTER TABLE one ADD COLUMN y INTEGER")

        connection = self._connection()
        self.assertEqual(
            migrate(connection, name="t", steps=(step_one, step_two)), 2
        )
        self.assertEqual(applied, [1, 2])
        self.assertEqual(schema_version(connection), 2)

        # A second open applies nothing.
        migrate(connection, name="t", steps=(step_one, step_two))
        self.assertEqual(applied, [1, 2])

    def test_a_newer_database_is_refused(self):
        connection = self._connection()
        connection.execute("PRAGMA user_version = 3")

        with self.assertRaises(SchemaTooNew) as caught:
            migrate(connection, name="tasks", steps=(lambda db: None,))

        self.assertIn("schema 3", str(caught.exception))

    def test_a_version_outside_the_steps_is_rejected(self):
        with self.assertRaises(ValueError):
            migrate(self._connection(), name="t", steps=(lambda db: None,), version=2)

    def test_steps_run_inside_the_callers_transaction(self):
        connection = self._connection()

        def broken(db):
            db.execute("CREATE TABLE partial (x INTEGER)")
            raise RuntimeError("boom")

        with self.assertRaises(RuntimeError):
            migrate(connection, name="t", steps=(broken,))
        self.assertEqual(schema_version(connection), 0)


class StoreSchemaTests(unittest.TestCase):
    def test_a_new_task_database_is_versioned(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tasks.sqlite3"
            TaskStore(path)

            connection = sqlite3.connect(path)
            try:
                self.assertEqual(schema_version(connection), 1)
            finally:
                connection.close()

    def test_an_unversioned_database_upgrades_without_losing_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "tasks.sqlite3"
            store = TaskStore(path)
            task = store.create_task("keep me")

            connection = sqlite3.connect(path)
            try:
                connection.execute("PRAGMA user_version = 0")
                connection.commit()
            finally:
                connection.close()

            reopened = TaskStore(path)
            self.assertEqual(
                reopened.get_task(task.task_id).description, "keep me"
            )
            connection = sqlite3.connect(path)
            try:
                self.assertEqual(schema_version(connection), 1)
            finally:
                connection.close()

    def test_a_session_database_is_versioned_and_refuses_a_newer_schema(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "chat.sqlite3"
            store = SessionStore(path)
            session = store.create_session("be brief")

            connection = sqlite3.connect(path)
            try:
                self.assertEqual(schema_version(connection), SCHEMA_VERSION)
                # One step beyond this build must be refused, not half-read.
                connection.execute(
                    f"PRAGMA user_version = {SCHEMA_VERSION + 1}"
                )
                connection.commit()
            finally:
                connection.close()

            with self.assertRaises(SchemaTooNew):
                SessionStore(path)

            connection = sqlite3.connect(path)
            try:
                self.assertEqual(
                    connection.execute(
                        "SELECT system_prompt FROM sessions WHERE session_id = ?",
                        (session.session_id,),
                    ).fetchone()[0],
                    "be brief",
                )
            finally:
                connection.close()


if __name__ == "__main__":
    unittest.main()
