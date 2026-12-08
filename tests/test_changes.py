"""The per-run change ledger: what the UI shows and what Revert undoes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent.changes import ChangeError, ChangeLog, unified_diff


class ChangeLogTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.db = self.root / "agent-changes"
        (self.root / "kept.txt").write_text("old\n", encoding="utf-8")

    def test_a_diff_names_the_file_and_both_sides(self):
        text = unified_diff("a.py", "x = 1\n", "x = 2\n")
        self.assertIn("--- a/a.py", text)
        self.assertIn("+++ b/a.py", text)
        self.assertIn("-x = 1", text)
        self.assertIn("+x = 2", text)

    def test_a_new_file_diffs_against_dev_null(self):
        text = unified_diff("new.py", None, "print('hi')\n")
        self.assertIn("--- /dev/null", text)
        self.assertIn("+print('hi')", text)

    def test_recording_two_writes_keeps_both_and_survives_a_reload(self):
        log = ChangeLog(self.db, "run1", root=self.root)
        log.record("kept.txt", "old\n", "new\n")
        log.record("made.txt", None, "created\n")
        (self.root / "kept.txt").write_text("new\n", encoding="utf-8")
        (self.root / "made.txt").write_text("created\n", encoding="utf-8")

        payload = json.loads((self.db / "run1.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["root"], str(self.root.resolve()))
        self.assertEqual(len(payload["changes"]), 2)
        self.assertEqual(ChangeLog(self.db, "run1").logged_root(), str(self.root.resolve()))
        self.assertIn("+created", ChangeLog(self.db, "run1").diff())

    def test_revert_restores_the_old_text_and_removes_created_files(self):
        log = ChangeLog(self.db, "run2", root=self.root)
        log.record("kept.txt", "old\n", "new\n")
        log.record("made.txt", None, "created\n")
        (self.root / "kept.txt").write_text("new\n", encoding="utf-8")
        (self.root / "made.txt").write_text("created\n", encoding="utf-8")

        restored = log.revert()
        self.assertEqual(restored, ["made.txt", "kept.txt"])
        self.assertEqual((self.root / "kept.txt").read_text(encoding="utf-8"), "old\n")
        self.assertFalse((self.root / "made.txt").exists())
        self.assertFalse((self.db / "run2.json").exists())

    def test_a_ledger_without_a_root_cannot_revert(self):
        log = ChangeLog(self.db, "run3")
        with self.assertRaises(ChangeError):
            log.revert()

    def test_a_path_outside_the_workspace_is_refused_on_revert(self):
        log = ChangeLog(self.db, "run4", root=self.root)
        self.db.mkdir(parents=True, exist_ok=True)
        (self.db / "run4.json").write_text(
            json.dumps(
                {
                    "task_id": "run4",
                    "root": str(self.root),
                    "changes": [
                        {"path": "../outside.txt", "before": "x", "after": "y"}
                    ],
                }
            ),
            encoding="utf-8",
        )
        with self.assertRaises(ChangeError):
            log.revert()

    def test_a_task_id_cannot_escape_the_ledger_directory(self):
        with self.assertRaises(ValueError):
            ChangeLog(self.db, "../run")


if __name__ == "__main__":
    unittest.main()
