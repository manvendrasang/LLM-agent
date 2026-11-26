"""Tests for the modular harness: planning, tools, memory, verification, runs."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

from agent.harness.codebase import CodebaseMap
from agent.harness.evaluation import assess
from agent.harness.harness import Harness, HarnessConfig, main
from agent.harness.memory import MemoryStore
from agent.harness.orchestrator import Orchestrator, Plan, classify, format_plan
from agent.harness.registry import ToolRegistry
from agent.harness.research import (
    ResearchPipeline,
    Source,
    StaticProvider,
    decompose,
)
from agent.harness.schema import validate
from agent.harness.specialists import SPECIALISTS, route
from agent.harness.verify import (
    check_absence_claims,
    check_citations,
    check_code_symbols,
    check_goal_grounding,
    check_test_claims,
    verify_answer,
)
from agent.security import Policy
from agent.tools import Workspace


class FakeClient:
    """Scripted replies, and a record of the messages each call received."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages, **kwargs):
        self.calls.append([dict(message) for message in messages])
        text = self.replies.pop(0) if self.replies else '{"final": "done"}'
        return SimpleNamespace(
            text=text,
            completion_tokens=10,
            prompt_tokens=20,
            latency_seconds=0.0,
        )


def workspace(files: dict[str, str] | None = None) -> tuple[tempfile.TemporaryDirectory, Path]:
    directory = tempfile.TemporaryDirectory()
    root = Path(directory.name)
    for name, content in (files or {}).items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return directory, root


def make_harness(
    root: Path,
    replies: list[str],
    *,
    config: HarnessConfig | None = None,
    research: ResearchPipeline | None = None,
) -> tuple[Harness, FakeClient]:
    memory = MemoryStore(root / "memory.sqlite3")
    client = FakeClient(replies)
    harness = Harness(
        client,
        Workspace(root),
        memory=memory,
        config=config
        or HarnessConfig(synthesise=False, run_tests=False, max_steps=4),
        research=research,
    )
    return harness, client


class SchemaTests(unittest.TestCase):
    def test_validate_reports_paths_and_types(self):
        schema = {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "count": {"type": "integer"},
                "items": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["name"],
            "additionalProperties": False,
        }
        self.assertEqual(
            validate({"name": "ok", "count": 2, "items": ["a"]}, schema), []
        )
        errors = validate({"count": True, "extra": 1}, schema)
        self.assertTrue(any("name: required" in error for error in errors))
        self.assertTrue(any("count: expected integer" in error for error in errors))
        self.assertTrue(any("extra: unexpected" in error for error in errors))


class PlanningTests(unittest.TestCase):
    def test_classification_covers_the_specialist_intents(self):
        cases = {
            "fix the traceback in agent/chat.py": "debugging",
            "add a JSON flag to the CLI": "development",
            "research whether vector databases beat BM25": "research",
            "review this diff for security issues": "review",
            "design the architecture for a queue worker": "architecture",
            "analyse the CSV and report the distribution": "data",
            "write docs for the CLI": "documentation",
            "say hello": "general",
        }
        for goal, expected in cases.items():
            with self.subTest(goal=goal):
                self.assertEqual(classify(goal).name, expected)

    def test_every_template_step_has_a_known_specialist(self):
        goals = [
            "fix the traceback in agent/chat.py",
            "add a JSON flag to the CLI",
            "research whether vector databases beat BM25",
            "review this diff for security issues",
            "design the architecture for a queue worker",
            "analyse the CSV and report the distribution",
            "write docs for the CLI",
            "say hello",
        ]
        for goal in goals:
            plan = Orchestrator().plan(goal)
            self.assertGreaterEqual(len(plan.steps), 3)
            for step in plan.steps:
                self.assertIn(step.agent, SPECIALISTS)
                self.assertIn(step.verify, ("answer", "tests", "citations", "none"))
                self.assertEqual(step.index, plan.steps.index(step) + 1)

    def test_development_and_research_plans_carry_their_checks(self):
        development = Orchestrator().plan("implement a --json flag in agent/webapp.py")
        self.assertIn("tests", [step.verify for step in development.steps])
        research = Orchestrator().plan("research whether BM25 beats embeddings")
        self.assertIn("citations", [step.verify for step in research.steps])

    def test_route_falls_back_to_a_developer(self):
        self.assertEqual(route("unknown").key, "developer")
        self.assertEqual(route("research").key, "researcher")

    def test_replan_inserts_one_corrective_step_and_renumbers(self):
        orchestrator = Orchestrator(max_replans=1)
        plan = orchestrator.plan("add a feature")
        failed = plan.steps[1]
        corrective = orchestrator.replan(plan, failed, "tests failed", attempt=1)
        self.assertIsNotNone(corrective)
        self.assertEqual(failed.status, "failed")
        self.assertEqual(plan.steps[1].status, "failed")
        self.assertEqual(plan.steps[2], corrective)
        self.assertEqual([step.index for step in plan.steps], list(range(1, len(plan.steps) + 1)))
        self.assertIsNone(orchestrator.replan(plan, failed, "again", attempt=2))

    def test_format_plan_names_intent_and_steps(self):
        text = format_plan(Orchestrator().plan("implement a small feature"))
        self.assertIn("Intent: development", text)
        self.assertIn("[developer]", text)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.memory = MemoryStore(Path(self.temp.name) / "memory.sqlite3")

    def tearDown(self):
        self.temp.cleanup()

    def test_facts_are_deduplicated_and_searchable(self):
        self.memory.remember("sqlite", "SQLite is used for task state", source="README")
        self.memory.remember("sqlite", "SQLite is used for task state", confidence=0.9)
        facts = self.memory.search_facts("where is sqlite state stored?")
        self.assertEqual(len(facts), 1)
        self.assertAlmostEqual(facts[0].confidence, 0.9)
        self.assertEqual(self.memory.search_facts("unrelated words"), [])

    def test_procedures_need_a_success_before_being_suggested(self):
        self.memory.learn_procedure(
            "development procedure", "development", ["Understand", "Implement", "Test"]
        )
        self.assertEqual(self.memory.suggest_procedure("development procedure"), [])
        self.memory.note_procedure("development procedure", success=True)
        suggested = self.memory.suggest_procedure("development procedure")
        self.assertEqual(len(suggested), 1)
        self.assertEqual(suggested[0].successes, 1)

    def test_episode_evaluation_and_working_layers(self):
        self.memory.record_episode(
            "run1",
            goal="add a flag",
            intent="development",
            plan=[{"title": "Implement"}],
            outcome="added the flag",
            success=True,
        )
        self.memory.record_evaluation(
            "run1",
            {
                "task_completed": True,
                "plan_followed": True,
                "tool_calls_successful": True,
                "tests_passed": True,
                "factual_accuracy": None,
                "citations_verified": None,
                "errors": [],
                "improvement_opportunities": [],
            },
        )
        self.memory.save_working("run1", 1, {"step": "Implement"})
        self.assertEqual(self.memory.load_working("run1")["step"], "Implement")
        self.memory.clear_working("run1")
        self.assertIsNone(self.memory.load_working("run1"))
        evaluation = self.memory.evaluation("run1")
        self.assertTrue(evaluation["tests_passed"])
        self.assertTrue(self.memory.recall("add a flag").startswith("Previous related tasks:"))

    def test_recall_is_empty_for_an_unrelated_question(self):
        self.assertEqual(self.memory.recall("quantum chromodynamics"), "")


class CodebaseAndToolTests(unittest.TestCase):
    def setUp(self):
        self.temp, self.root = workspace(
            {
                "b.py": "class Thing:\n    \"\"\"A useful thing.\"\"\"\n\n\ndef helper():\n    return 1\n",
                "a.py": "from b import Thing\nimport os\n\n\ndef use():\n    return Thing()\n",
            }
        )
        self.map = CodebaseMap(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_symbols_imports_and_importers(self):
        self.assertEqual([symbol.name for symbol in self.map.find("Thing")], ["Thing"])
        self.assertIn("b", self.map.dependencies("a.py"))
        self.assertIn("a.py", self.map.importers("b.py"))
        self.assertIn("b.py:1", self.map.context("Thing"))

    def test_registry_validates_arguments_and_availability(self):
        registry = ToolRegistry(Workspace(self.root), codebase=self.map)
        bad = registry.call("read_file", {"path": "a.py", "unexpected": 1})
        self.assertFalse(bad.ok)
        self.assertIn("unknown arguments", bad.output)
        denied = registry.call("read_file", {"path": "a.py"}, allowed=("write_file",))
        self.assertFalse(denied.ok)
        self.assertIn("not available", denied.output)
        unknown = registry.call("nope", {})
        self.assertFalse(unknown.ok)
        self.assertIn("unknown tool", unknown.output)

    def test_read_only_policy_blocks_write(self):
        registry = ToolRegistry(Workspace(self.root, policy=Policy(read_only=True)), codebase=self.map)
        result = registry.call("write_file", {"path": "c.py", "content": "x = 1\n"})
        self.assertFalse(result.ok)
        self.assertIn("read-only", result.output)

    def test_python_tool_runs_code(self):
        registry = ToolRegistry(Workspace(self.root))
        result = registry.call("python", {"code": "print(6 * 7)"})
        self.assertTrue(result.ok, result.output)
        self.assertIn("42", result.output)

    def test_symbol_and_dependency_tools(self):
        registry = ToolRegistry(Workspace(self.root), codebase=self.map)
        found = registry.call("find_symbol", {"name": "Thing"})
        self.assertTrue(found.ok)
        self.assertIn("b.py:1", found.output)
        deps = registry.call("dependencies", {"path": "b.py"})
        self.assertIn("a.py", deps.output)


class VerifyTests(unittest.TestCase):
    def test_answer_checks_fences_syntax_and_refusals(self):
        self.assertTrue(verify_answer("A plain answer.").ok)
        broken = verify_answer("```python\ndef broken(:\n```")
        self.assertFalse(broken.ok)
        refusal = verify_answer("I cannot help with that.")
        self.assertFalse(refusal.ok)

    def test_citations_must_point_at_supplied_sources(self):
        self.assertTrue(check_citations("Claim [1] and [2].", 2).ok)
        self.assertFalse(check_citations("Claim [3].", 2).ok)
        self.assertFalse(check_citations("No citation.", 2).ok)

    def test_indented_python_blocks_are_dedented_before_compiling(self):
        answer = "1. Step one:\n\n   ```python\n   x = 1\n   ```\n"
        self.assertTrue(verify_answer(answer).ok)

    def test_code_samples_must_use_real_project_symbols_and_signatures(self):
        temp, root = workspace(
            {
                "agent/tools.py": (
                    "class ToolResult:\n"
                    "    pass\n\n"
                    "class Workspace:\n"
                    "    def read_file(self, path: str, start: object = None, "
                    "end: object = None) -> ToolResult:\n"
                    "        return ToolResult()\n"
                )
            }
        )
        try:
            codebase = CodebaseMap(root)
            bad = (
                "```python\n"
                "from agent.tools import read_file\n"
                'result = read_file("a.py", start_line=10, end_line=20)\n'
                "print(result.data)\n"
                "```"
            )
            failed = check_code_symbols(bad, codebase)
            self.assertFalse(failed.ok)
            self.assertIn("not defined in `agent.tools`", failed.detail)
            self.assertIn("start_line", failed.detail)
            self.assertIn("result.data", failed.detail)

            missing = (
                "```python\n"
                "from agent.tools import Workspace\n"
                "workspace = Workspace()\n"
                "result = workspace.read_file()\n"
                "```"
            )
            self.assertIn("missing required argument", check_code_symbols(missing, codebase).detail)

            good = (
                "```python\n"
                "from agent.tools import Workspace\n"
                "workspace = Workspace()\n"
                'result = workspace.read_file("a.py", start=10, end=20)\n'
                "```"
            )
            self.assertTrue(check_code_symbols(good, codebase).ok)
            self.assertTrue(
                check_code_symbols("```python\nvalue = external.fetch('x')\n```", codebase).ok
            )
        finally:
            temp.cleanup()

    def test_test_claims_need_a_real_run(self):
        self.assertFalse(check_test_claims("All tests passed.", None).ok)
        self.assertFalse(check_test_claims("The suite passed.", False).ok)
        self.assertTrue(check_test_claims("All tests passed.", True).ok)
        self.assertTrue(check_test_claims("Run the tests with make test.", None).ok)

    def test_an_absence_claim_is_checked_against_the_code_map(self):
        temp, root = workspace(
            {"chat.py": "def build_context(history, budget):\n    return history[:budget]\n"}
        )
        try:
            codebase = CodebaseMap(root)
            claim = "The code does not contain context budget logic."
            failed = check_absence_claims(claim, codebase, "context budget")
            self.assertFalse(failed.ok)
            self.assertIn("chat.py:1", failed.detail)
            self.assertTrue(
                check_absence_claims("No such function.", codebase, "zebra").ok
            )
        finally:
            temp.cleanup()

    def test_a_goal_symbol_must_appear_in_the_answer(self):
        temp, root = workspace(
            {"chat.py": "class ChatSession:\n    pass\n"}
        )
        try:
            codebase = CodebaseMap(root)
            self.assertFalse(
                check_goal_grounding("It trims context.", codebase, "summarise ChatSession").ok
            )
            self.assertTrue(
                check_goal_grounding("ChatSession trims context.", codebase, "summarise ChatSession").ok
            )
            self.assertTrue(check_goal_grounding("Anything.", codebase, "say hello").ok)
        finally:
            temp.cleanup()

class ResearchTests(unittest.TestCase):
    def test_decompose_splits_questions_and_clauses(self):
        self.assertEqual(
            decompose("How long do cats sleep? How long do dogs sleep?"),
            ("How long do cats sleep", "How long do dogs sleep"),
        )
        self.assertEqual(len(decompose("compare sqlite and postgres")), 2)

    def test_pipeline_cites_only_the_sources_it_has(self):
        sources = [
            Source("Cats", "https://a", "Cats sleep twelve hours a day.", "2026-01-01"),
            Source("Sleep", "https://b", "Cats sleep twelve hours a day on average.", "2026-01-01"),
        ]
        report = ResearchPipeline([StaticProvider(sources)]).run("how long do cats sleep?")
        self.assertEqual(len(report.sources), 2)
        self.assertTrue(report.findings)
        self.assertIn("[1]", report.markdown)
        self.assertTrue(check_citations(report.markdown, len(report.sources)).ok)

    def test_no_sources_is_reported_not_invented(self):
        report = ResearchPipeline([StaticProvider([])]).run("how long do cats sleep?")
        self.assertEqual(report.sources, ())
        self.assertEqual(report.findings, ())
        self.assertTrue(any("no sources" in error for error in report.errors))
        self.assertIn("nothing can be claimed", report.markdown)


class EvaluationTests(unittest.TestCase):
    def test_failures_produce_opportunities(self):
        evaluation = assess(
            completed=False,
            plan_followed=False,
            tool_calls=3,
            tool_failures=1,
            replans=1,
            tests_passed=False,
            citations_verified=False,
            errors=["Test: boom"],
        )
        self.assertFalse(evaluation.task_completed)
        self.assertFalse(evaluation.tool_calls_successful)
        self.assertEqual(
            len(evaluation.improvement_opportunities), 5, evaluation.improvement_opportunities
        )
        self.assertIn("Tests failed", " ".join(evaluation.improvement_opportunities))


class HarnessRunTests(unittest.TestCase):
    def test_a_general_run_routes_steps_and_records_memory(self):
        temp, root = workspace({"a.py": "def hello():\n    return 'hi'\n"})
        try:
            harness, _ = make_harness(
                root, ['{"final": "The project is a small module."}'] * 3
            )
            result = harness.run("summarise this project for a new reader")
            self.assertTrue(result.completed, result.verification.summary())
            self.assertEqual(result.intent, "general")
            self.assertEqual(len(result.steps), 3)
            self.assertTrue(all(step.ok for step in result.steps))
            self.assertEqual(result.answer, "The project is a small module.")
            episodes = harness.memory.recent_episodes()
            self.assertEqual(len(episodes), 1)
            self.assertTrue(harness.memory.evaluation(episodes[0].episode_id)["task_completed"])
        finally:
            temp.cleanup()

    def test_a_failed_check_inserts_a_corrective_step(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            replies = ['{"final": "I cannot help with that."}'] + [
                '{"final": "A complete answer."}'
            ] * 4
            harness, _ = make_harness(root, replies)
            result = harness.run("summarise this project for a new reader")
            self.assertTrue(result.completed, result.verification.summary())
            self.assertGreater(len(result.plan.steps), 3)
            self.assertTrue(result.evaluation.improvement_opportunities)
            self.assertIn("corrective", " ".join(result.evaluation.improvement_opportunities))
        finally:
            temp.cleanup()

    def test_the_last_turn_forces_a_final_answer(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            replies = [
                '{"tool": "read_file", "arguments": {"path": "a.py"}}',
                '{"final": "finished"}',
            ]
            harness, client = make_harness(
                root, replies, config=HarnessConfig(
                    synthesise=False, run_tests=False, max_steps=2
                )
            )
            harness.run("summarise this project for a new reader")
            self.assertTrue(
                any(
                    "last turn" in message["content"]
                    for message in client.calls[1]
                )
            )
        finally:
            temp.cleanup()

    def test_a_run_calls_only_the_tools_the_specialist_was_given(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            replies = [
                '{"tool": "read_file", "arguments": {"path": "a.py"}}',
                '{"final": "read it"}',
            ] + ['{"final": "answered"}'] * 3
            harness, client = make_harness(root, replies)
            result = harness.run("summarise this project for a new reader")
            self.assertIn("read_file", result.steps[0].tools)
            self.assertTrue(any("Observation (read_file)" in message["content"]
                                for message in client.calls[1]))
        finally:
            temp.cleanup()

    def test_a_final_answer_with_bad_api_calls_fails_completion(self):
        temp, root = workspace(
            {
                "agent/tools.py": (
                    "class ToolResult:\n"
                    "    pass\n\n"
                    "class Workspace:\n"
                    "    def read_file(self, path: str, start: object = None, "
                    "end: object = None) -> ToolResult:\n"
                    "        return ToolResult()\n"
                )
            }
        )
        try:
            answer = (
                "```python\n"
                "from agent.tools import read_file\n"
                'result = read_file("a.py", start_line=10)\n'
                "```"
            )
            harness, _ = make_harness(root, [json.dumps({"final": answer})] * 3)
            result = harness.run("summarise what read_file does")
            self.assertFalse(result.completed)
            self.assertIn("code-symbols", result.verification.summary())
        finally:
            temp.cleanup()

    def test_a_final_answer_cannot_claim_tests_it_did_not_run(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            replies = ['{"final": "All tests passed."}'] * 3
            harness, _ = make_harness(root, replies)
            result = harness.run("summarise this project for a new reader")
            self.assertFalse(result.completed)
            self.assertIn("no test run verified", result.verification.summary())
        finally:
            temp.cleanup()

    def test_research_run_uses_sources_and_verifies_citations(self):
        temp, root = workspace({"notes.md": "Cats sleep.\n"})
        try:
            sources = [
                Source("Cats", "https://a", "Cats sleep twelve hours a day.", "2026-01-01"),
                Source("Sleep", "https://b", "Cats sleep twelve hours a day on average.", "2026-01-01"),
            ]
            pipeline = ResearchPipeline([StaticProvider(sources)])
            summary = (
                "Cats sleep about twelve hours a day [1], and the available "
                "evidence puts the average in the same range [2]. The first "
                "source reports a daily total of twelve hours, while the second "
                "describes that figure as an average rather than a maximum. "
                "That distinction matters: an average leaves room for shorter "
                "naps and longer overnight sleep without contradicting either "
                "source. Both sources agree on the central number, so the "
                "finding is corroborated rather than resting on one page.\n\n"
                "What the evidence does not establish is how much variation "
                "exists between individual cats. Neither source gives a range, "
                "a sample size or a measurement method, so a precise claim "
                "about every cat would go beyond the material. The defensible "
                "answer is that cats sleep around twelve hours a day, with the "
                "second source treating that as an average. A useful next step "
                "would be to look for a study that reports the distribution, "
                "not just the midpoint, before making a stronger claim overall [1][2]."
            )
            replies = [json.dumps({"final": summary})] * 4
            harness, _ = make_harness(root, replies, research=pipeline)
            result = harness.run("research how long cats sleep")
            self.assertEqual(result.intent, "research")
            self.assertTrue(result.completed, result.verification.summary())
            self.assertTrue(result.evaluation.citations_verified)
            self.assertEqual(len(result.research.sources), 2)
        finally:
            temp.cleanup()

    def test_plan_only_cli_writes_no_database(self):
        buffer = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path.cwd()
            try:
                import os

                os.chdir(directory)
                with redirect_stdout(buffer):
                    self.assertEqual(main(["--plan-only", "add a flag"]), 0)
                self.assertFalse((Path(directory) / "state").exists())
            finally:
                os.chdir(cwd)
        self.assertIn("Intent: development", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
