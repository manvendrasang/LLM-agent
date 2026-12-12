"""Phase 3: protocol robustness, findings, synthesis and targeted repair."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent.agent_loop import parse_action
from agent.harness.calls import CallLog
from agent.harness.evidence import EvidenceRegistry
from agent.harness.findings import FindingStore
from agent.harness.harness import Harness, HarnessConfig
from agent.harness.memory import MemoryStore
from agent.harness.protocol import (
    merge_continuation,
    parse_protocol,
    strip_protocol_leak,
)
from agent.harness.registry import ToolRegistry
from agent.harness.verify import (
    check_complete_output,
    check_evidence_references,
    final_report,
)
from agent.security import Policy
from agent.tools import Workspace


class Scripted:
    """A deterministic client: one reply per call, with a finish reason."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[list[dict]] = []

    def chat(self, messages, **kwargs):
        self.calls.append([dict(message) for message in messages])
        item = self.replies.pop(0) if self.replies else '{"final": "done"}'
        if isinstance(item, tuple):
            text, finish = item
        else:
            text, finish = item, "stop"
        return SimpleNamespace(
            text=text,
            prompt_tokens=10,
            completion_tokens=5,
            latency_seconds=0.0,
            finish_reason=finish,
        )


def workspace(files=None):
    directory = tempfile.TemporaryDirectory()
    root = Path(directory.name)
    for name, content in (files or {}).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return directory, root


def make_harness(root, replies, *, config=None):
    memory = MemoryStore(root / "memory.sqlite3")
    client = Scripted(replies)
    harness = Harness(
        client,
        Workspace(root),
        memory=memory,
        config=config
        or HarnessConfig(synthesise=False, run_tests=False, max_steps=2),
    )
    return harness, client


class ProtocolParsingTests(unittest.TestCase):
    def test_a_valid_tool_object_is_one_action(self):
        result = parse_protocol(
            '{"tool": "read_file", "arguments": {"path": "a.py"}}'
        )
        self.assertEqual(result.kind, "tool")
        self.assertEqual(result.tool, "read_file")
        self.assertEqual(result.arguments, {"path": "a.py"})

    def test_a_fenced_object_is_recovered(self):
        result = parse_protocol('Planning:\n```json\n{"final": "done"}\n```')
        self.assertEqual(result.kind, "final")
        self.assertEqual(result.text, "done")
        self.assertEqual(result.recovered, "fence")

    def test_reasoning_content_is_separated(self):
        result = parse_protocol(
            "<thinking>I should read the file.</thinking>\n"
            '{"tool": "read_file", "arguments": {"path": "a.py"}}'
        )
        self.assertEqual(result.kind, "tool")
        self.assertEqual(result.tool, "read_file")
        self.assertEqual(result.recovered, "reasoning")

    def test_a_thinking_line_is_separated(self):
        result = parse_protocol(
            "Thinking: the answer is obvious.\n"
            '{"final": "the answer"}'
        )
        self.assertEqual(result.kind, "final")
        self.assertEqual(result.text, "the answer")

    def test_unknown_fields_are_ignored(self):
        result = parse_protocol(
            '{"final": "ok", "confidence": 0.9, "notes": ["x"]}'
        )
        self.assertEqual(result.kind, "final")
        self.assertEqual(result.text, "ok")

    def test_missing_required_fields_are_invalid(self):
        self.assertEqual(parse_protocol('{"tool": 3}').kind, "invalid")
        self.assertEqual(
            parse_protocol('{"tool": "read_file", "arguments": []}').kind,
            "invalid",
        )
        self.assertEqual(parse_protocol('{"path": "a.py"}').kind, "invalid")

    def test_truncated_json_is_invalid_and_never_a_tool(self):
        result = parse_protocol(
            '{"tool": "write_file", "arguments": {"path": "a.py", "content": "x'
        )
        self.assertEqual(result.kind, "invalid")
        self.assertTrue(result.truncated)
        self.assertEqual(result.recovered, "truncated")

    def test_two_competing_objects_are_ambiguous(self):
        result = parse_protocol(
            '{"tool": "read_file", "arguments": {"path": "a.py"}}\n'
            '{"tool": "write_file", "arguments": {"path": "b.py"}}'
        )
        self.assertEqual(result.kind, "invalid")
        self.assertTrue(result.ambiguous)
        self.assertIn("competing", result.reason)

    def test_plain_prose_is_a_final_answer_unless_structured_is_required(self):
        self.assertEqual(parse_protocol("The tests pass.").kind, "final")
        strict = parse_protocol("The tests pass.", require_structured=True)
        self.assertEqual(strict.kind, "invalid")
        self.assertEqual(strict.recovered, "prose")

    def test_parse_action_keeps_the_existing_contract(self):
        self.assertEqual(parse_action("The tests pass.").kind, "final")
        self.assertEqual(parse_action('{"path": "a.py"}').kind, "invalid")
        action = parse_action('{"final": "changed {x} in a.py"} and then text')
        self.assertEqual(action.text, "changed {x} in a.py")

    def test_findings_are_a_protocol_action(self):
        action = parse_action(
            json.dumps(
                {
                    "findings": [
                        {"kind": "observation", "claim": "a.py defines x"}
                    ],
                    "summary": "one finding",
                }
            )
        )
        self.assertEqual(action.kind, "findings")
        self.assertEqual(action.text, "one finding")
        self.assertEqual(len(action.findings), 1)


class LeakAndContinuationTests(unittest.TestCase):
    def test_a_protocol_object_is_unwrapped_from_a_deliverable(self):
        self.assertEqual(
            strip_protocol_leak('{"final": "the real answer"}'),
            "the real answer",
        )
        self.assertEqual(
            strip_protocol_leak(
                'Here is the answer.\n\n{"final": "the real answer"}'
            ),
            "Here is the answer.",
        )

    def test_ordinary_json_is_preserved(self):
        text = '{"risks": ["one", "two"]}'
        self.assertEqual(strip_protocol_leak(text), text)

    def test_continuation_does_not_repeat_a_paragraph(self):
        base = "First paragraph.\n\nSecond paragraph."
        extra = "Second paragraph.\n\nThird paragraph."
        merged = merge_continuation(base, extra)
        self.assertEqual(merged.count("Second paragraph."), 1)
        self.assertIn("Third paragraph.", merged)

    def test_continuation_that_repeats_everything_adds_nothing(self):
        base = "Only paragraph."
        self.assertEqual(merge_continuation(base, base), base)


class EvidenceAndCompletionTests(unittest.TestCase):
    def test_unknown_evidence_ids_fail(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            registry = EvidenceRegistry(root)
            registry.register(origin="file", path="a.py", start_line=1, end_line=1)
            self.assertTrue(check_evidence_references("See E1.", registry).ok)
            failed = check_evidence_references("See E99.", registry)
            self.assertFalse(failed.ok)
            self.assertEqual(failed.category, "unknown-evidence")
        finally:
            temp.cleanup()

    def test_truncated_output_is_not_complete(self):
        self.assertTrue(check_complete_output("done", False).ok)
        failed = check_complete_output("half a sentence", True)
        self.assertFalse(failed.ok)
        self.assertEqual(failed.category, "truncated-output")

    def test_a_truncated_answer_is_not_verified(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            report, summary = final_report(
                "A complete answer.",
                goal="summarise this project",
                codebase=None,
                root=root,
                truncated=True,
            )
            self.assertFalse(report.ok)
            self.assertEqual(summary["outcome"], "failed")
            self.assertIn("truncated-output:failed", summary["failure_reasons"])
        finally:
            temp.cleanup()

    def test_a_finding_cannot_validate_itself(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            registry = EvidenceRegistry(root)
            store = FindingStore(registry)
            unsupported = store.add(
                kind="observation", claim="a.py defines y", evidence=["E1"]
            )
            self.assertEqual(unsupported.status, "unsupported")
            self.assertFalse(unsupported.validated)
            entry = registry.register(
                origin="file", path="a.py", start_line=1, end_line=1
            )
            supported = store.add(
                kind="observation",
                claim="a.py defines x",
                evidence=[entry.evidence_id],
            )
            self.assertEqual(supported.status, "supported")
            self.assertTrue(supported.validated)
        finally:
            temp.cleanup()


class HarnessSynthesisTests(unittest.TestCase):
    def test_findings_are_recorded_and_not_treated_as_a_report(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            finding = json.dumps(
                {
                    "findings": [
                        {
                            "kind": "observation",
                            "claim": "a.py sets x to 1",
                            "locations": ["a.py:1"],
                        }
                    ],
                    "summary": "a.py sets x to 1",
                }
            )
            harness, _ = make_harness(root, [finding] * 3)
            result = harness.run("summarise this project for a new reader")
            self.assertGreaterEqual(result.findings["findings"], 3)
            self.assertTrue(all(step.findings for step in result.steps))
            self.assertEqual(result.answer, "a.py sets x to 1")
        finally:
            temp.cleanup()

    def test_synthesis_receives_evidence_and_findings_separately(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            harness, _ = make_harness(root, [])
            entry = harness.evidence.register(
                origin="file", path="a.py", start_line=1, end_line=1
            )
            harness.findings.add(
                kind="observation", claim="a.py sets x", evidence=[entry.evidence_id]
            )
            prompt = harness._synthesis_prompt(
                "summarise this project",
                (),
                intent="general",
                requirements=(),
                contradictions=(),
            )
            self.assertIn("Authoritative source evidence", prompt)
            self.assertIn(entry.evidence_id, prompt)
            self.assertIn("Findings from the work", prompt)
            self.assertIn("not authoritative", prompt)
        finally:
            temp.cleanup()

    def test_one_synthesis_call_and_one_bounded_continuation(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            finding = json.dumps(
                {"findings": [{"kind": "observation", "claim": "x is 1"}],
                 "summary": "x is 1"}
            )
            harness, client = make_harness(
                root,
                [finding] * 3
                + [("First half of the answer.", "length"),
                   ("Second half of the answer.", "stop")],
                config=HarnessConfig(
                    synthesise=True, run_tests=False, max_steps=1
                ),
            )
            result = harness.run("summarise this project for a new reader")
            self.assertIn("First half", result.answer)
            self.assertIn("Second half", result.answer)
            self.assertFalse(result.truncated)
            synthesis_calls = [
                call for call in result.model_calls if call["stage"] == "synthesise"
            ]
            self.assertEqual(len(synthesis_calls), 2)
            self.assertTrue(synthesis_calls[1]["continuation"])
        finally:
            temp.cleanup()

    def test_an_unfinished_synthesis_is_not_complete(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            finding = json.dumps(
                {"findings": [{"kind": "observation", "claim": "x is 1"}],
                 "summary": "x is 1"}
            )
            harness, _ = make_harness(
                root,
                [finding] * 3
                + [("A truncated answer", "length"),
                   ("", "length")],
                config=HarnessConfig(
                    synthesise=True, run_tests=False, max_steps=1
                ),
            )
            result = harness.run("summarise this project for a new reader")
            self.assertTrue(result.truncated)
            self.assertFalse(result.completed)
            self.assertIn("truncated-output:failed", result.evaluation.failure_reasons)
        finally:
            temp.cleanup()

    def test_protocol_leak_in_synthesis_is_unwrapped(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            finding = json.dumps(
                {"findings": [{"kind": "observation", "claim": "x is 1"}],
                 "summary": "x is 1"}
            )
            harness, _ = make_harness(
                root,
                [finding] * 3 + ['{"final": "The deliverable."}'],
                config=HarnessConfig(
                    synthesise=True, run_tests=False, max_steps=1
                ),
            )
            result = harness.run("summarise this project for a new reader")
            self.assertEqual(result.answer, "The deliverable.")
            self.assertTrue(result.completed, result.verification.summary())
        finally:
            temp.cleanup()

    def test_explicit_json_output_is_preserved(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            finding = json.dumps(
                {"findings": [{"kind": "observation", "claim": "x is 1"}],
                 "summary": "x is 1"}
            )
            answer = '{"risks": ["one", "two"]}'
            harness, _ = make_harness(
                root,
                [finding] * 3 + [answer],
                config=HarnessConfig(
                    synthesise=True, run_tests=False, max_steps=1
                ),
            )
            result = harness.run("summarise this project for a new reader")
            self.assertEqual(result.answer, answer)
            self.assertTrue(result.completed, result.verification.summary())
        finally:
            temp.cleanup()


class RepairTests(unittest.TestCase):
    def test_repair_prompt_names_the_failed_claim(self):
        temp, root = workspace({"agent/demo.py": "LIMIT = 8\n"})
        try:
            answer = "```python\n# agent/demo.py\ndef invented(x):\n    return x\n```"
            finding = json.dumps(
                {"findings": [{"kind": "observation", "claim": "demo"}],
                 "summary": "demo"}
            )
            harness, client = make_harness(
                root,
                [finding] * 3 + [json.dumps({"final": answer})],
                config=HarnessConfig(
                    synthesise=True, run_tests=False, max_steps=1
                ),
            )
            result = harness.run("Summarise this project for a new reader.")
            self.assertTrue(result.evaluation.repair["invoked"])
            repair_prompt = client.calls[-1][-1]["content"]
            self.assertIn("invented-symbol", repair_prompt)
            self.assertIn("agent/demo.py", repair_prompt)
        finally:
            temp.cleanup()

    def test_repair_prompt_leak_is_rejected(self):
        temp, root = workspace({"agent/demo.py": "LIMIT = 8\n"})
        try:
            answer = "```python\n# agent/demo.py\ndef invented(x):\n    return x\n```"
            leaked = (
                "Your final answer failed these checks. Rewrite only the parts "
                "that failed."
            )
            finding = json.dumps(
                {"findings": [{"kind": "observation", "claim": "demo"}],
                 "summary": "demo"}
            )
            harness, _ = make_harness(
                root,
                [finding] * 3 + [json.dumps({"final": answer}), leaked],
                config=HarnessConfig(
                    synthesise=True, run_tests=False, max_steps=1
                ),
            )
            result = harness.run("Summarise this project for a new reader.")
            self.assertIn(
                "leaked", result.evaluation.repair["blocked_reason"]
            )
            self.assertNotIn("failed these checks", result.answer)
        finally:
            temp.cleanup()


class SafetyTests(unittest.TestCase):
    def test_an_ambiguous_tool_call_is_not_executed(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            ambiguous = (
                '{"tool": "write_file", "arguments": {"path": "a.py", '
                '"content": "y = 2"}}\n'
                '{"tool": "write_file", "arguments": {"path": "b.py", '
                '"content": "z = 3"}}'
            )
            harness, _ = make_harness(
                root,
                [ambiguous, '{"final": "nothing was written"}'] * 3,
            )
            harness.run("summarise this project for a new reader")
            self.assertEqual((root / "a.py").read_text(), "x = 1\n")
            self.assertFalse((root / "b.py").exists())
        finally:
            temp.cleanup()

    def test_read_only_still_refuses_a_write(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            registry = ToolRegistry(Workspace(root, policy=Policy(read_only=True)))
            result = registry.call(
                "write_file", {"path": "a.py", "content": "y = 2"}
            )
            self.assertFalse(result.ok)
            self.assertIn("read-only", result.output)
        finally:
            temp.cleanup()

    def test_a_failed_step_propagates_a_failed_outcome(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            harness, _ = make_harness(
                root,
                ['{"tool": "read_file", "arguments": {"path": "a.py"}}'] * 6,
                config=HarnessConfig(
                    synthesise=False, run_tests=False, max_steps=1
                ),
            )
            result = harness.run("summarise this project for a new reader")
            self.assertFalse(result.completed)
            self.assertIn(result.evaluation.outcome, ("failed", "partially_completed"))
        finally:
            temp.cleanup()


if __name__ == "__main__":
    unittest.main()
