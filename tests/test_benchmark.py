"""Provenance tests: what a run record says about the run that produced it."""

import json
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path

from agent.benchmark import (
    build_record,
    decoding_record,
    file_version,
    git_state,
    index_label,
    index_record,
    model_record,
    parse_quantization,
    write_record,
)


class QuantizationTests(unittest.TestCase):
    def test_a_served_name_names_its_quantization(self):
        self.assertEqual(
            parse_quantization("qwen2.5-coder-3b-instruct-q4_k_m"), "q4_k_m"
        )
        self.assertEqual(
            parse_quantization("llama-3.1-8b-instruct.Q5_K_M"), "q5_k_m"
        )
        self.assertEqual(parse_quantization("deepseek-coder-6.7b-f16"), "f16")

    def test_an_unquantized_name_is_null_not_a_guess(self):
        self.assertIsNone(parse_quantization("gpt-4o-mini"))
        self.assertIsNone(parse_quantization(""))
        self.assertIsNone(parse_quantization(None))


class FileVersionTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.dir = Path(temp_dir.name)

    def test_the_digest_changes_with_the_content(self):
        path = self.dir / "cases.json"
        path.write_text("[]", encoding="utf-8")
        first = file_version(path)
        path.write_text("[-1]", encoding="utf-8")
        second = file_version(path)

        self.assertTrue(first["exists"])
        self.assertEqual(first["bytes"], 2)
        self.assertNotEqual(first["sha256"], second["sha256"])

    def test_a_missing_dataset_is_reported_as_missing(self):
        record = file_version(self.dir / "absent.json")

        self.assertFalse(record["exists"])
        self.assertNotIn("sha256", record)


class GitStateTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)

    def test_a_directory_that_is_not_a_repository_is_not_an_error(self):
        record = git_state(self.root)

        self.assertFalse(record["available"])
        self.assertIsNone(record["commit"])
        self.assertIsNone(record["dirty"])

    @unittest.skipUnless(shutil.which("git"), "git is not installed")
    def test_commit_and_dirty_state_are_recorded(self):
        subprocess.run(["git", "init", "-q"], cwd=self.root, check=True)
        (self.root / "a.txt").write_text("one\n", encoding="utf-8")
        identity = ["-c", "user.email=t@example.com", "-c", "user.name=t"]
        subprocess.run(["git", *identity, "add", "."], cwd=self.root, check=True)
        subprocess.run(
            ["git", *identity, "commit", "-qm", "first"], cwd=self.root, check=True
        )

        clean = git_state(self.root)
        self.assertTrue(clean["available"])
        self.assertEqual(len(clean["commit"]), 40)
        self.assertFalse(clean["dirty"])
        self.assertEqual(clean["changed_files"], [])

        (self.root / "a.txt").write_text("two\n", encoding="utf-8")
        dirty = git_state(self.root)
        self.assertTrue(dirty["dirty"])
        self.assertIn("a.txt", dirty["changed_files"])


class IndexRecordTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.db = Path(temp_dir.name) / "index.sqlite3"
        connection = sqlite3.connect(self.db)
        connection.execute(
            "CREATE TABLE index_meta (key TEXT PRIMARY KEY, value TEXT)"
        )
        connection.executemany(
            "INSERT INTO index_meta (key, value) VALUES (?, ?)",
            [("commit", "a" * 40), ("root", "/tmp/corpus"), ("chunks", "214"),
             ("symbols", "192")],
        )
        connection.commit()
        connection.close()

    def test_the_index_source_revision_is_reported(self):
        record = index_record(self.db, repo_revision="a" * 40)

        self.assertTrue(record["enabled"])
        self.assertEqual(record["revision"], "a" * 40)
        self.assertEqual(record["chunks"], 214)
        self.assertFalse(record["stale"])
        self.assertNotIn("STALE", index_label(record))

    def test_an_index_built_at_another_commit_is_marked_stale(self):
        record = index_record(self.db, repo_revision="b" * 40)

        self.assertTrue(record["stale"])
        self.assertIn("STALE", index_label(record))

    def test_no_index_is_recorded_as_retrieval_disabled(self):
        self.assertEqual(index_record(None), {"enabled": False})
        self.assertIn("retrieval disabled", index_label(index_record(None)))

    def test_a_missing_index_file_is_reported_not_raised(self):
        record = index_record(self.db.with_name("absent.sqlite3"), repo_revision="x")

        self.assertTrue(record["enabled"])
        self.assertFalse(record["available"])


class ModelRecordTests(unittest.TestCase):
    def test_the_model_record_carries_id_endpoint_and_quantization(self):
        class Client:
            model = "qwen2.5-coder-3b-instruct-q4_k_m"
            base_url = "http://127.0.0.1:8080"

        record = model_record(Client())

        self.assertEqual(record["id"], "qwen2.5-coder-3b-instruct-q4_k_m")
        self.assertEqual(record["base_url"], "http://127.0.0.1:8080")
        self.assertEqual(record["quantization"], "q4_k_m")
        self.assertEqual(record["declared_context_window"], 32768)

    def test_an_unknown_client_does_not_invent_a_model(self):
        record = model_record(object())

        self.assertIsNone(record["id"])
        self.assertEqual(record["declared_context_window"], 8192)


class RunRecordTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.dir = Path(temp_dir.name)
        self.cases = self.dir / "cases.json"
        self.cases.write_text("[]", encoding="utf-8")

    def record(self, **overrides):
        fields = dict(
            suite="chat-evals",
            dataset=self.cases,
            cases=[{"id": "a", "passed": True}, {"id": "b", "passed": False}],
            decoding=decoding_record(temperature=0.0, seed=42, max_tokens=512),
            model={"id": "m"},
            index={"enabled": False},
            aggregate={"passed": 1},
        )
        fields.update(overrides)
        return build_record(**fields)

    def test_unique_tasks_are_counted_apart_from_executions(self):
        record = self.record(
            cases=[{"id": "a"}, {"id": "a"}, {"id": "b"}], executions=3
        )

        self.assertEqual(record["unique_cases"], 2)
        self.assertEqual(record["executions"], 3)
        self.assertEqual(len(record["cases"]), 3)

    def test_a_record_names_its_repository_dataset_and_index(self):
        record = self.record(index=index_record(None))

        self.assertIn("commit", record["repository"])
        self.assertTrue(record["dataset"]["exists"])
        self.assertEqual(record["dataset"]["unique_cases"], 2)
        self.assertEqual(record["index"], {"enabled": False})
        self.assertEqual(record["decoding"]["seed"], 42)
        self.assertEqual(record["aggregate"], {"passed": 1})

    def test_writing_a_record_produces_json(self):
        path = self.dir / "nested" / "run.json"

        written = write_record(path, self.record())

        self.assertEqual(written, path)
        loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["schema_version"], 1)
        self.assertEqual(loaded["suite"], "chat-evals")


if __name__ == "__main__":
    unittest.main()
