import json
import tempfile
import unittest
from pathlib import Path

from agent.agent_loop import CodingAgent
from agent.llm_client import LLMResponse
from agent.tools import Workspace
from agent.trace import Tracer, format_summary, summarize


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)

    def chat(self, messages, *, temperature=0.0, max_tokens=256, seed=None):
        text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return LLMResponse(
            text=text,
            model="fake",
            prompt_tokens=1,
            completion_tokens=1,
            total_tokens=2,
            latency_seconds=0.0,
        )


class TracerTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.path = Path(temp_dir.name) / "run.jsonl"
        self.tracer = Tracer(self.path)

    def test_events_are_json_lines(self):
        self.tracer.event("run_start", task_chars=12)

        entry = json.loads(self.path.read_text().splitlines()[0])
        self.assertEqual(entry["kind"], "run_start")
        self.assertEqual(entry["task_chars"], 12)
        self.assertIn("ts", entry)

    def test_a_span_records_a_duration(self):
        with self.tracer.span("tool_call", tool="read_file"):
            pass

        entry = json.loads(self.path.read_text().splitlines()[0])
        self.assertTrue(entry["ok"])
        self.assertEqual(entry["tool"], "read_file")
        self.assertGreaterEqual(entry["duration_ms"], 0)

    def test_a_failed_span_is_recorded_and_reraised(self):
        with self.assertRaises(RuntimeError):
            with self.tracer.span("model_call", index=0):
                raise RuntimeError("boom")

        entry = json.loads(self.path.read_text().splitlines()[0])
        self.assertFalse(entry["ok"])
        self.assertEqual(entry["error"], "RuntimeError")

    def test_summarize_counts_and_percentiles(self):
        self.tracer.event("run_start")
        self.tracer.event("tool_call", ok=True, duration_ms=10.0)
        self.tracer.event("tool_call", ok=False, duration_ms=30.0, tool="read_file")

        summary = summarize(self.path)

        self.assertEqual(summary["events"], 3)
        self.assertEqual(summary["counts"]["tool_call"], 2)
        self.assertEqual(summary["timings"]["tool_call"]["p95_ms"], 30.0)
        self.assertEqual(len(summary["failures"]), 1)
        report = format_summary(summary)
        self.assertIn("tool_call", report)
        self.assertIn("failures 1", report)

    def test_invalid_lines_are_reported_not_fatal(self):
        self.path.write_text("not json\n", encoding="utf-8")

        summary = summarize(self.path)

        self.assertEqual(summary["events"], 0)
        self.assertEqual(summary["failures"][0]["line"], 1)

    def test_an_agent_run_writes_model_and_tool_events(self):
        workspace_dir = Path(self.path.parent) / "ws"
        workspace_dir.mkdir()
        (workspace_dir / "app.py").write_text("value = 1\n", encoding="utf-8")
        client = FakeClient(
            [
                '{"tool": "read_file", "arguments": {"path": "app.py"}}',
                '{"final": "value is 1"}',
            ]
        )

        result = CodingAgent(
            Workspace(workspace_dir), client, trace=self.tracer
        ).run("what is value?")

        self.assertTrue(result.completed)
        summary = summarize(self.path)
        for kind in ("run_start", "model_call", "tool_call", "run_end"):
            self.assertIn(kind, summary["counts"], kind)
        self.assertEqual(summary["counts"]["model_call"], 2)
        self.assertEqual(summary["counts"]["tool_call"], 1)
        self.assertEqual(summary["failures"], [])


if __name__ == "__main__":
    unittest.main()
