"""Essential harness tests: planning, verification, memory, runs."""

from __future__ import annotations
import io, json, tempfile, unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from agent.harness.codebase import CodebaseMap
from agent.harness.harness import Harness, HarnessConfig, main
from agent.harness.memory import MemoryStore
from agent.harness.orchestrator import Orchestrator, classify
from agent.harness.research import ResearchPipeline, Source, StaticProvider, decompose
from agent.harness.schema import validate
from agent.harness.specialists import SPECIALISTS, route
from agent.harness.verify import check_citations, check_code_symbols, verify_answer
from agent.tools import Workspace


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies); self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append([dict(message) for message in messages])
        text = self.replies.pop(0) if self.replies else '{"final": "done"}'
        return SimpleNamespace(text=text, completion_tokens=10, prompt_tokens=20,
            latency_seconds=0.0)


def workspace(files=None):
    directory = tempfile.TemporaryDirectory()
    root = Path(directory.name)
    for name, content in (files or {}).items():
        path = root / name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return directory, root


def make_harness(root, replies, *, config=None, research=None):
    memory = MemoryStore(root / "memory.sqlite3")
    client = FakeClient(replies)
    harness = Harness(client, Workspace(root), memory=memory,
        config=config or HarnessConfig(synthesise=False, run_tests=False, max_steps=4),
        research=research)
    return harness, client


class SchemaTests(unittest.TestCase):
    def test_validate_reports_paths_and_types(self):
        schema = {"type": "object",
            "properties": {"name": {"type": "string"}, "count": {"type": "integer"},
                "items": {"type": "array", "items": {"type": "string"}}},
            "required": ["name"], "additionalProperties": False}
        self.assertEqual(validate({"name": "ok", "count": 2, "items": ["a"]}, schema), [])
        errors = validate({"count": True, "extra": 1}, schema)
        self.assertTrue(any("name: required" in error for error in errors))
        self.assertTrue(any("count: expected integer" in error for error in errors))
        self.assertTrue(any("extra: unexpected" in error for error in errors))


class PlanningTests(unittest.TestCase):
    def test_classification_covers_specialist_intents(self):
        cases = {"fix the traceback": "debugging", "add a JSON flag": "development",
            "research vector db": "research", "review diff": "review",
            "design the architecture for a queue worker": "architecture",
            "analyse CSV": "data", "write docs": "documentation", "say hello": "general"}
        for goal, expected in cases.items():
            with self.subTest(goal=goal): self.assertEqual(classify(goal).name, expected)

    def test_every_template_step_has_known_specialist(self):
        goals = ["fix traceback", "add JSON flag", "research vector db", "review diff",
            "design the architecture for a queue worker", "analyse CSV", "write docs", "say hello"]
        for goal in goals:
            plan = Orchestrator().plan(goal)
            self.assertGreaterEqual(len(plan.steps), 3)
            for step in plan.steps:
                self.assertIn(step.agent, SPECIALISTS)
                self.assertIn(step.verify, ("answer", "tests", "citations", "none"))
                self.assertEqual(step.index, plan.steps.index(step) + 1)

    def test_development_and_research_carry_checks(self):
        dev = Orchestrator().plan("implement a --json flag")
        research = Orchestrator().plan("research whether BM25 beats embeddings")
        self.assertIn("tests", [step.verify for step in dev.steps])
        self.assertIn("citations", [step.verify for step in research.steps])

    def test_route_falls_back_to_developer(self):
        self.assertEqual(route("unknown").key, "developer")
        self.assertEqual(route("research").key, "researcher")

    def test_replan_inserts_one_corrective_step(self):
        orch = Orchestrator(max_replans=1)
        plan = orch.plan("add a feature")
        failed = plan.steps[1]
        corrective = orch.replan(plan, failed, "tests failed", attempt=1)
        self.assertIsNotNone(corrective); self.assertEqual(failed.status, "failed")
        self.assertEqual(plan.steps[2], corrective)
        self.assertEqual([step.index for step in plan.steps], list(range(1, len(plan.steps) + 1)))
        self.assertIsNone(orch.replan(plan, failed, "again", attempt=2))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(); self.addCleanup(self.td.cleanup)
        self.memory = MemoryStore(Path(self.td.name) / "memory.sqlite3")

    def test_facts_deduplicated_and_searchable(self):
        self.memory.remember("sqlite", "SQLite is used for task state", source="README")
        self.memory.remember("sqlite", "SQLite is used for task state", confidence=0.9)
        facts = self.memory.search_facts("where is sqlite state stored?")
        self.assertEqual(len(facts), 1); self.assertAlmostEqual(facts[0].confidence, 0.9)
        self.assertEqual(self.memory.search_facts("unrelated words"), [])

    def test_procedures_need_success_before_suggested(self):
        self.memory.learn_procedure("dev proc", "development", ["Understand", "Implement", "Test"])
        self.assertEqual(self.memory.suggest_procedure("dev proc"), [])
        self.memory.note_procedure("dev proc", success=True)
        suggested = self.memory.suggest_procedure("dev proc")
        self.assertEqual(len(suggested), 1); self.assertEqual(suggested[0].successes, 1)

    def test_episode_evaluation_and_working(self):
        self.memory.record_episode("run1", goal="add a flag", intent="development",
            plan=[{"title": "Implement"}], outcome="added the flag", success=True)
        self.memory.record_evaluation("run1",
            {"task_completed": True, "plan_followed": True, "tool_calls_successful": True,
                "tests_passed": True, "factual_accuracy": None, "citations_verified": None,
                "errors": [], "improvement_opportunities": []})
        self.memory.save_working("run1", 1, {"step": "Implement"})
        self.assertEqual(self.memory.load_working("run1")["step"], "Implement")
        self.memory.clear_working("run1"); self.assertIsNone(self.memory.load_working("run1"))
        evaluation = self.memory.evaluation("run1")
        self.assertTrue(evaluation["tests_passed"])
        self.assertTrue(self.memory.recall("add a flag").startswith("Previous related tasks:"))


class VerifyTests(unittest.TestCase):
    def test_answer_checks_fences_syntax_and_refusals(self):
        self.assertTrue(verify_answer("A plain answer.").ok)
        self.assertFalse(verify_answer("```python\ndef broken(:\n```").ok)
        self.assertFalse(verify_answer("I cannot help with that.").ok)

    def test_citations_must_point_at_supplied_sources(self):
        self.assertTrue(check_citations("Claim [1] and [2.]", 2).ok)
        self.assertFalse(check_citations("Claim [3.]", 2).ok)
        self.assertFalse(check_citations("No citation.", 2).ok)

    def test_indented_python_blocks_dedented_before_compiling(self):
        answer = "1. Step one:\n\n```python\nx = 1\n```\n"
        self.assertTrue(verify_answer(answer).ok)

    def test_code_samples_must_use_real_project_symbols(self):
        temp, root = workspace({"agent/tools.py":
            "class ToolResult:\n    pass\n\nclass Workspace:\n    def read_file(self, path: str, start: object = None, "
            "end: object = None) -> ToolResult:\n        return ToolResult()"})
        try:
            codebase = CodebaseMap(root)
            bad = ("```python\nfrom agent.tools import read_file\n"
                'result = read_file("a.py", start_line=10, end_line=20)\nprint(result.data)\n```')
            failed = check_code_symbols(bad, codebase)
            self.assertFalse(failed.ok)
            self.assertIn("not defined in `agent.tools`", failed.detail)
            self.assertIn("start_line", failed.detail)
            self.assertIn("result.data", failed.detail)

            missing = ("```python\nfrom agent.tools import Workspace\n"
                "workspace = Workspace()\nresult = workspace.read_file()\n```")
            self.assertIn("missing required argument", check_code_symbols(missing, codebase).detail)

            good = ("```python\nfrom agent.tools import Workspace\n"
                "workspace = Workspace()\nresult = workspace.read_file(\"a.py\", start=10, end=20)\n```")
            self.assertTrue(check_code_symbols(good, codebase).ok)
            self.assertTrue(check_code_symbols("```python\nvalue = external.fetch('x')\n```", codebase).ok)
        finally: temp.cleanup()


class ResearchTests(unittest.TestCase):
    def test_decompose_splits_questions_and_clauses(self):
        self.assertEqual(decompose("How long do cats sleep? How long do dogs sleep?"),
            ("How long do cats sleep", "How long do dogs sleep"))
        self.assertEqual(len(decompose("compare sqlite and postgres")), 2)

    def test_pipeline_cites_only_the_sources_it_has(self):
        sources = [Source("Cats", "https://a", "Cats sleep twelve hours a day.", "2026-01-01"),
            Source("Sleep", "https://b", "Cats sleep twelve hours a day on average.", "2026-01-01")]
        report = ResearchPipeline([StaticProvider(sources)]).run("how long do cats sleep?")
        self.assertEqual(len(report.sources), 2); self.assertTrue(report.findings)
        self.assertIn("[1]", report.markdown)
        self.assertTrue(check_citations(report.markdown, len(report.sources)).ok)

    def test_no_sources_is_reported_not_invented(self):
        report = ResearchPipeline([StaticProvider([])]).run("how long do cats sleep?")
        self.assertEqual(report.sources, ()); self.assertEqual(report.findings, ())
        self.assertTrue(any("no sources" in error for error in report.errors))
        self.assertIn("nothing can be claimed", report.markdown)


class HarnessRunTests(unittest.TestCase):
    def test_general_run_routes_steps_and_records_memory(self):
        temp, root = workspace({"a.py": "def hello(): return 'hi'"})
        try:
            harness, _ = make_harness(root, ['{"final": "The project is a small module."}'] * 3)
            result = harness.run("summarise this project for a new reader")
            self.assertTrue(result.completed, result.verification.summary())
            self.assertEqual(result.intent, "general")
            self.assertEqual(len(result.steps), 3)
            self.assertTrue(all(step.ok for step in result.steps))
            self.assertEqual(result.answer, "The project is a small module.")
            episodes = harness.memory.recent_episodes(); self.assertEqual(len(episodes), 1)
            self.assertTrue(harness.memory.evaluation(episodes[0].episode_id)["task_completed"])
        finally: temp.cleanup()

    def test_failed_check_inserts_corrective_step(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            replies = ['{"final": "I cannot help with that."}'] + ['{"final": "A complete answer."}'] * 4
            harness, _ = make_harness(root, replies)
            result = harness.run("summarise this project for a new reader")
            self.assertTrue(result.completed, result.verification.summary())
            self.assertGreater(len(result.plan.steps), 3)
            self.assertTrue(result.evaluation.improvement_opportunities)
            self.assertIn("corrective", " ".join(result.evaluation.improvement_opportunities))
        finally: temp.cleanup()

    def test_last_turn_forces_final_answer(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            replies = ['{"tool": "read_file", "arguments": {"path": "a.py"}}',
                '{"final": "finished"}']
            harness, client = make_harness(root, replies,
                config=HarnessConfig(synthesise=False, run_tests=False, max_steps=2))
            harness.run("summarise this project for a new reader")
            self.assertTrue(any("last turn" in message["content"] for message in client.calls[1]))
        finally: temp.cleanup()

    def test_run_calls_only_specialist_tools(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            replies = ['{"tool": "read_file", "arguments": {"path": "a.py"}}',
                '{"final": "read it"}'] + ['{"final": "answered"}'] * 3
            harness, client = make_harness(root, replies)
            result = harness.run("summarise this project for a new reader")
            self.assertIn("read_file", result.steps[0].tools)
            self.assertTrue(any("Observation (read_file)" in message["content"]
                for message in client.calls[1]))
        finally: temp.cleanup()

    def test_bad_api_calls_fails_completion(self):
        temp, root = workspace({"agent/tools.py":
            "class ToolResult:\n    pass\n\nclass Workspace:\n    def read_file(self, path: str, start: object = None, "
            "end: object = None) -> ToolResult:\n        return ToolResult()"})
        try:
            answer = ("```python\nfrom agent.tools import read_file\n"
                'result = read_file("a.py", start_line=10)\n```')
            harness, _ = make_harness(root, [json.dumps({"final": answer})] * 3)
            result = harness.run("summarise what read_file does")
            self.assertFalse(result.completed)
            self.assertIn("code-symbols", result.verification.summary())
        finally: temp.cleanup()

    def test_final_answer_cannot_claim_tests_not_run(self):
        temp, root = workspace({"a.py": "x = 1\n"})
        try:
            harness, _ = make_harness(root, ['{"final": "All tests passed."}'] * 3)
            result = harness.run("summarise this project for a new reader")
            self.assertFalse(result.completed)
            self.assertIn("no test run verified", result.verification.summary())
        finally: temp.cleanup()

    def test_research_uses_sources_and_verifies_citations(self):
        temp, root = workspace({"notes.md": "Cats sleep.\n"})
        try:
            sources = [Source("Cats", "https://a", "Cats sleep twelve hours a day.", "2026-01-01"),
                Source("Sleep", "https://b", "Cats sleep twelve hours a day on average.", "2026-01-01")]
            pipeline = ResearchPipeline([StaticProvider(sources)])
            summary = ("Cats sleep about twelve hours a day [1], and the available "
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
                "not just the midpoint, before making a stronger claim overall [1][2].")
            harness, _ = make_harness(root, [json.dumps({"final": summary})] * 4, research=pipeline)
            result = harness.run("research how long cats sleep")
            self.assertEqual(result.intent, "research")
            self.assertTrue(result.completed, result.verification.summary())
            self.assertTrue(result.evaluation.citations_verified)
            self.assertEqual(len(result.research.sources), 2)
        finally: temp.cleanup()

    def test_plan_only_cli_writes_no_database(self):
        buffer = io.StringIO()
        with tempfile.TemporaryDirectory() as directory:
            cwd = Path.cwd()
            try:
                import os; os.chdir(directory)
                with redirect_stdout(buffer):
                    self.assertEqual(main(["--plan-only", "add a flag"]), 0)
                self.assertFalse((Path(directory) / "state").exists())
            finally: os.chdir(cwd)
        self.assertIn("Intent: development", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
