import unittest
from pathlib import Path

from agent.agent_evals import ScriptedClient
from agent.live_evals import (
    LiveCase,
    format_outcomes,
    load_cases,
    parse_case,
    run_case,
)


CASES = Path(__file__).resolve().parent.parent / "evals" / "agent_live_cases.json"


class LiveCaseFileTests(unittest.TestCase):
    def test_the_shipped_file_loads(self):
        cases = load_cases(CASES)

        self.assertEqual(len(cases), 4)
        self.assertEqual(len({case.id for case in cases}), 4)
        for case in cases:
            self.assertTrue(case.files, case.id)

    def test_unknown_fields_are_rejected(self):
        with self.assertRaises(ValueError) as caught:
            parse_case({"id": "x", "task": "t", "replies": ["{}"]})

        self.assertIn("unknown", str(caught.exception))

    def test_a_task_is_required(self):
        with self.assertRaises(ValueError) as caught:
            parse_case({"id": "x", "task": "  "})

        self.assertIn("task", str(caught.exception))

    def test_bad_max_steps_is_rejected(self):
        with self.assertRaises(ValueError):
            parse_case({"id": "x", "task": "t", "max_steps": 0})


class RunCaseTests(unittest.TestCase):
    def _case(self, **overrides):
        fields = {
            "id": "t",
            "task": "fix it",
            "files": {"app.py": "value = 1\n"},
            "expect_files": {"app.py": "value = 2"},
        }
        fields.update(overrides)
        return LiveCase(**fields)

    def test_a_case_records_steps_tools_and_time(self):
        client = ScriptedClient(
            [
                '{"tool": "write_file", "arguments": {"path": "app.py", '
                '"content": "value = 2\\n"}}',
                '{"final": "changed value to 2"}',
            ]
        )

        outcome = run_case(self._case(), client)

        self.assertTrue(outcome.passed, outcome.failures)
        self.assertEqual(outcome.steps, 2)
        self.assertEqual(outcome.tools, ("write_file",))
        self.assertGreater(outcome.wall_ms, 0)
        self.assertEqual(outcome.answer, "changed value to 2")

    def test_a_wrong_edit_is_reported_with_the_answer(self):
        client = ScriptedClient(['{"final": "nothing to do"}'])

        outcome = run_case(self._case(), client)

        self.assertFalse(outcome.passed)
        self.assertTrue(any("value = 2" in f for f in outcome.failures))
        report = format_outcomes([outcome])
        self.assertIn("answer: nothing to do", report)
        self.assertIn("passed 0", report)

    def test_max_steps_override_reaches_the_loop(self):
        client = ScriptedClient(
            [
                '{"tool": "list_files", "arguments": {"pattern": "*.py"}}',
                '{"tool": "list_files", "arguments": {"pattern": "*.md"}}',
            ]
        )

        outcome = run_case(self._case(), client, max_steps=2)

        self.assertEqual(outcome.steps, 2)
        self.assertEqual(outcome.budget, 2)
        self.assertFalse(outcome.completed)


if __name__ == "__main__":
    unittest.main()
