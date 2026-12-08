"""Config defaults and the preflight checks behind ``agent doctor``."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from agent import config, preflight


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "agent.json"

    def write(self, payload) -> Path:
        self.path.write_text(json.dumps(payload), encoding="utf-8")
        return self.path

    def test_an_explicit_file_supplies_values(self):
        path = self.write({"root": "/tmp/project", "max_steps": 4})
        loaded = config.load_config(path)
        self.assertEqual(loaded["root"], "/tmp/project")
        self.assertEqual(config.value(loaded, "max_steps", 8), 4)

    def test_a_missing_explicit_file_is_an_error(self):
        with self.assertRaises(ValueError):
            config.load_config(Path(self.temp.name) / "absent.json")

    def test_unknown_keys_are_rejected(self):
        path = self.write({"max_step": 4})
        with self.assertRaises(ValueError) as caught:
            config.load_config(path)
        self.assertIn("max_step", str(caught.exception))

    def test_a_non_loopback_host_is_rejected(self):
        path = self.write({"host": "0.0.0.0"})
        with self.assertRaises(ValueError):
            config.load_config(path)

    def test_a_list_setting_takes_one_string_or_a_list(self):
        path = self.write(
            {
                "allow_write": "src/**",
                "deny": ["*.key"],
                "allow_programs": ["ruff"],
            }
        )
        loaded = config.load_config(path)
        self.assertEqual(config.string_list(loaded, "allow_write"), ("src/**",))
        self.assertEqual(config.string_list(loaded, "deny"), ("*.key",))
        self.assertEqual(config.string_list(loaded, "allow_programs"), ("ruff",))
        self.assertEqual(config.string_list(loaded, "audit"), ())

    def test_a_non_string_in_a_list_setting_is_rejected(self):
        path = self.write({"deny": ["ok", 3]})
        with self.assertRaises(ValueError) as caught:
            config.load_config(path)
        self.assertIn("deny", str(caught.exception))

    def test_an_unknown_provider_is_rejected(self):
        path = self.write({"provider": "nope"})
        with self.assertRaises(ValueError) as caught:
            config.load_config(path)
        self.assertIn("ollama", str(caught.exception))

    def test_the_environment_names_the_file(self):
        path = self.write({"port": 9000})
        with mock.patch.dict(os.environ, {config.CONFIG_ENV: str(path)}):
            self.assertEqual(config.load_config()["port"], 9000)

    def test_the_agent_cli_takes_its_scope_from_the_file(self):
        from agent.agent_loop import _parse_args

        loaded = {
            "allow_write": ["src/**"],
            "deny": ["*.key"],
            "allow_programs": ["pytest"],
            "audit": "state/audit.jsonl",
            "trace": "state/trace.jsonl",
            "db": "state/tasks.sqlite3",
            "provider": "ollama",
            "timeout": 30.0,
        }
        args = _parse_args(["do it"], loaded)
        self.assertEqual(args.allow_write, ["src/**"])
        self.assertEqual(args.deny, ["*.key"])
        self.assertEqual(args.allow_program, ["pytest"])
        self.assertEqual(args.audit, "state/audit.jsonl")
        self.assertEqual(args.trace, "state/trace.jsonl")
        self.assertEqual(args.db, "state/tasks.sqlite3")
        self.assertEqual(args.provider, "ollama")
        self.assertEqual(args.timeout, 30.0)

    def test_a_flag_still_wins_over_the_file(self):
        from agent.agent_loop import _parse_args

        args = _parse_args(
            ["do it", "--deny", "keep/*", "--provider", "local"],
            {"deny": ["*.key"], "provider": "ollama"},
        )
        self.assertEqual(args.deny, ["*.key", "keep/*"])
        self.assertEqual(args.provider, "local")

    def test_the_ui_takes_its_timeout_and_provider_from_the_file(self):
        from agent.webapp import _parse_args as webapp_args

        args = webapp_args([], {"timeout": 30.0, "provider": "ollama"})
        self.assertEqual(args.timeout, 30.0)
        self.assertEqual(args.provider, "ollama")

    def test_flag_reads_both_spellings(self):
        self.assertEqual(config.flag(["--config", "x.json"]), "x.json")
        self.assertEqual(config.flag(["--config=y.json"]), "y.json")
        self.assertIsNone(config.flag(["--other"]))


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.model = Path(self.temp.name) / "model.gguf"
        self.model.write_bytes(b"gguf")

    def test_a_present_model_and_python_pass(self):
        results = preflight.checks(
            {"model_path": str(self.model), "provider": "local"},
            base_url="http://127.0.0.1:9",
        )
        by_name = {check.name: check for check in results}
        self.assertTrue(by_name["python"].ok)
        self.assertTrue(by_name["model file"].ok)
        # Nothing is listening on port 9; the check names that instead of raising.
        self.assertFalse(by_name["inference server"].ok)

    def test_a_missing_model_is_reported_with_a_fix(self):
        results = preflight.checks(
            {"model_path": str(Path(self.temp.name) / "absent.gguf")},
            base_url="http://127.0.0.1:9",
        )
        missing = next(check for check in results if check.name == "model file")
        self.assertFalse(missing.ok)
        self.assertIn("model_path", missing.fix)

    def test_the_hint_branch_is_not_taken_for_a_remote_provider(self):
        results = preflight.checks(
            {"provider": "openai", "model_path": "/nope.gguf"},
            base_url="https://example.com",
        )
        self.assertNotIn("model file", {check.name for check in results})


if __name__ == "__main__":
    unittest.main()
