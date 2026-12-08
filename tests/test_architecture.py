"""Tests for the control-plane layers added to the harness and chat."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent.chat import ChatSession
from agent.harness.answers import ChatEnhancer, answer_issues, plan_answer
from agent.harness.codebase import CodebaseMap
from agent.harness.context import (
    ContextBudget,
    ContextBuilder,
    ContextItem,
    ContextPlan,
    ContextPlanner,
)
from agent.harness.harness import Harness, HarnessConfig
from agent.harness.knowledge import KnowledgeIndex
from agent.harness.memory import MemoryStore
from agent.harness.tasks import (
    CLASSIFIED,
    COMPLETED,
    EXECUTING,
    INTERRUPTED,
    PLANNED,
    TaskManager,
)
from agent.harness.telemetry import MetricsStore
from agent.providers import ModelRouter, OpenAICompatibleProvider, ProviderError
from agent.session_store import SessionStore
from agent.tools import Workspace


class ArchitectureWorkspace(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "app.py").write_text(
            "def build_context(history, budget):\n"
            "    \"\"\"Fit history into the token budget.\"\"\"\n"
            "    return history[:budget]\n",
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()


class TaskTests(ArchitectureWorkspace):
    def test_lifecycle_versions_checkpoints_and_recovery(self):
        manager = TaskManager(self.root / "state.sqlite3")
        task = manager.create("fix the cache", priority=2)
        self.assertEqual(task.status, "received")
        task = manager.transition(task.task_id, CLASSIFIED)
        task = manager.transition(
            task.task_id, PLANNED, checkpoint={"plan": ["inspect", "fix"]}
        )
        task = manager.transition(task.task_id, EXECUTING)
        self.assertEqual(task.checkpoint["plan"], ["inspect", "fix"])
        self.assertGreater(task.version, 1)

        # A new manager over the same file is what a restart looks like.
        restarted = TaskManager(self.root / "state.sqlite3")
        recovered = restarted.recover()
        self.assertEqual(len(recovered), 1)
        self.assertEqual(restarted.get(task.task_id).status, INTERRUPTED)

    def test_invalid_transition_is_rejected(self):
        manager = TaskManager(self.root / "state.sqlite3")
        task = manager.create("x")
        with self.assertRaises(ValueError):
            manager.transition(task.task_id, COMPLETED)


class ContextTests(unittest.TestCase):
    def test_rank_deduplicate_compress_and_detect_conflicts(self):
        budget = ContextBudget(
            total_tokens=120,
            reserve_tokens=0,
            allocations={"memory": 0.5, "knowledge": 0.5},
        )
        plan = ContextPlan(
            "cache",
            "general",
            ("memory", "knowledge"),
            budget,
        )
        items = [
            ContextItem("memory", "The cache is enabled.", score=2.0, reference="a"),
            ContextItem("memory", "The cache is enabled.", score=1.0, reference="b"),
            ContextItem("knowledge", "The cache is not enabled.", score=1.5, reference="c"),
            ContextItem("knowledge", "x " * 400, score=0.2, reference="long"),
        ]
        package = ContextBuilder().build("cache", items, plan=plan)
        self.assertLessEqual(package.tokens, 120)
        self.assertEqual(package.dropped, 1)
        self.assertTrue(package.conflicts)
        self.assertTrue(package.references)

    def test_planner_includes_research_only_for_research(self):
        planner = ContextPlanner()
        self.assertIn("research", planner.plan("why", "research").sources)
        self.assertNotIn("research", planner.plan("why", "development").sources)


class KnowledgeTests(ArchitectureWorkspace):
    def test_context_items_come_from_the_code_map(self):
        codebase = CodebaseMap(self.root)
        index = KnowledgeIndex(codebase)
        items = index.context_items("build_context")
        self.assertTrue(items)
        self.assertEqual(items[0].source, "knowledge")
        self.assertIn("app.py", items[0].reference)


class MemoryProvenanceTests(ArchitectureWorkspace):
    def test_every_accepted_fact_version_is_kept(self):
        memory = MemoryStore(self.root / "memory.sqlite3")
        fact = memory.remember("cache", "The cache is enabled", source="README", confidence=0.4)
        memory.remember("cache", "The cache is enabled", source="tests", confidence=0.9)
        versions = memory.provenance(fact.fact_id)
        self.assertEqual(len(versions), 2)
        self.assertEqual(versions[-1]["source"], "tests")
        self.assertAlmostEqual(memory.search_facts("cache")[0].confidence, 0.9)


class TelemetryTests(ArchitectureWorkspace):
    def test_metrics_are_persisted_per_run(self):
        store = MetricsStore(self.root / "state.sqlite3")
        store.save("run1", {"context_tokens": 12, "model_tokens": 30})
        self.assertEqual(store.get("run1")["context_tokens"], 12)
        self.assertIsNone(store.get("missing"))


class AnswerPlanTests(unittest.TestCase):
    def test_multi_part_requests_require_a_complete_answer(self):
        plan = plan_answer(
            "Compare SQLite and Postgres, explain the trade-offs, and give a "
            "migration plan."
        )
        self.assertTrue(plan.detailed)
        self.assertGreaterEqual(plan.min_words, 200)
        self.assertTrue(answer_issues("SQLite is simpler.", plan))

    def test_simple_greeting_is_not_expanded(self):
        plan = plan_answer("hello there")
        self.assertFalse(plan.detailed)
        self.assertEqual(answer_issues("Hello!", plan), [])


class ChatEnhancerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.memory = MemoryStore(self.root / "memory.sqlite3")
        self.memory.remember("sqlite", "SQLite stores task state", source="README")

    def tearDown(self):
        self.temp.cleanup()

    def test_prepare_injects_memory_and_requirements(self):
        prepared = ChatEnhancer(self.memory).prepare(
            "Explain how SQLite stores task state and why it matters."
        )
        self.assertTrue(prepared.plan.detailed)
        self.assertIn("SQLite stores task state", prepared.system_block)
        self.assertIn("Answer requirements", prepared.system_block)

    def test_chat_expands_a_short_detailed_answer(self):
        class Client:
            def __init__(self):
                self.replies = [
                    (
                        "The context budget is the number of tokens available "
                        "for the system prompt, summary and recent turns. The "
                        "session trims whole turns until the rendered prompt "
                        "fits, so the newest message always survives. A summary "
                        "replaces older turns, which keeps decisions and file "
                        "names without replaying the transcript.\n\n"
                        "This matters because the model window is shared with "
                        "the reply. Reserving reply space prevents an answer "
                        "from being cut off, and trimming whole turns avoids "
                        "half a code block or half a sentence. The result is a "
                        "predictable prompt size with the most recent evidence "
                        "kept in view."
                    ),
                ]
                self.chat_calls = 0
                self.stream_calls = 0

            def count_tokens(self, text):
                return max(1, len(text) // 4)

            def chat(self, messages, **kwargs):
                self.chat_calls += 1
                return SimpleNamespace(
                    text=self.replies.pop(0),
                    completion_tokens=30,
                    prompt_tokens=10,
                    latency_seconds=0.01,
                    token_logprobs=(),
                )

            def chat_stream(self, messages, **kwargs):
                self.stream_calls += 1

                class Stream:
                    text = "It is a budget."
                    first_token_seconds = 0.01
                    latency_seconds = 0.02
                    completion_tokens = 4
                    token_logprobs = ()

                    def __iter__(self):
                        yield self.text

                return Stream()

        store = SessionStore(self.root / "chat.sqlite3")
        client = Client()
        chat = ChatSession(
            store,
            client,
            enhancer=ChatEnhancer(self.memory),
            max_tokens=256,
        )
        result = chat.send("Explain how the context budget works and why it matters.")
        self.assertTrue(result.timings.expanded)
        self.assertIn("This matters", result.text)
        self.assertEqual(client.chat_calls, 1)

    def test_chat_code_issues_follow_the_workspace_signatures(self):
        (self.root / "pkg").mkdir()
        (self.root / "pkg" / "__init__.py").write_text("")
        (self.root / "pkg" / "tools.py").write_text(
            "class Result:\n"
            "    pass\n\n"
            "def read(path, start=None) -> Result:\n"
            "    return Result()\n"
        )
        enhancer = ChatEnhancer(self.memory, codebase=CodebaseMap(self.root))
        bad = (
            "```python\n"
            "from pkg.tools import read\n"
            'data = read("a.txt", end=2)\n'
            "print(data.output)\n"
            "```"
        )
        issues = enhancer.code_issues(bad)
        self.assertTrue(any("end" in issue for issue in issues))
        self.assertTrue(any("data.output" in issue for issue in issues))
        good = (
            "```python\n"
            "from pkg.tools import read\n"
            'data = read("a.txt", start=1)\n'
            "```"
        )
        self.assertEqual(enhancer.code_issues(good), [])

    def test_chat_repairs_a_code_block_that_invents_an_api(self):
        (self.root / "pkg").mkdir()
        (self.root / "pkg" / "__init__.py").write_text("")
        (self.root / "pkg" / "tools.py").write_text(
            "class Result:\n"
            "    pass\n\n"
            "def read(path, start=None) -> Result:\n"
            "    return Result()\n"
        )
        prose = (
            "Reading a file starts with a resolved path. The workspace resolves "
            "the path against the project root first, which stops a relative path "
            "from escaping the project and makes a later permission error easier "
            "to understand. The call then applies the requested line range while "
            "the bytes are read, so only that slice is held in memory instead of "
            "the whole file. The result object reports whether the read succeeded, "
            "the text that was produced, and the tool call that produced it. Check "
            "the success flag before using the text, because a missing file or an "
            "invalid range is reported through the flag instead of an exception. "
            "The example below passes a start line and an end line, both one-based "
            "and inclusive, which makes the returned slice predictable. Keeping "
            "both bounds explicit is useful for generated files and logs, where "
            "loading the whole file would waste the context window and hide the "
            "lines that matter. This is the same pattern the project uses in its "
            "own tools, so the example should look familiar."
        )
        draft = prose + (
            "\n\n```python\n"
            "from pkg.tools import read\n"
            'data = read("notes.txt", end=5)\n'
            "print(data.output)\n"
            "```"
        )
        repaired = prose + (
            "\n\n```python\n"
            "from pkg.tools import read\n"
            'data = read("notes.txt", start=1)\n'
            "```"
        )

        class Client:
            def __init__(self):
                self.replies = [draft, repaired]
                self.calls = []

            def count_tokens(self, text):
                return max(1, len(text) // 4)

            def chat(self, messages, **kwargs):
                self.calls.append(list(messages))
                return SimpleNamespace(
                    text=self.replies.pop(0),
                    completion_tokens=30,
                    prompt_tokens=10,
                    latency_seconds=0.01,
                    token_logprobs=(),
                )

        client = Client()
        chat = ChatSession(
            SessionStore(self.root / "chat.sqlite3"),
            client,
            enhancer=ChatEnhancer(self.memory, codebase=CodebaseMap(self.root)),
            max_tokens=256,
        )
        result = chat.send(
            "How do I read a file with this API? Include a code example.",
            stream=False,
        )
        self.assertTrue(result.timings.expanded)
        self.assertIn("start=1", result.text)
        self.assertNotIn("end=5", result.text)
        self.assertEqual(len(client.calls), 2)
        self.assertIn("code-symbols", client.calls[1][-1]["content"])


class HarnessIntegrationTests(ArchitectureWorkspace):
    def test_a_model_error_leaves_a_failed_task(self):
        class Client:
            def chat(self, messages, **kwargs):
                raise RuntimeError("model went away")

        harness = Harness(
            Client(),
            Workspace(self.root),
            memory=MemoryStore(self.root / "memory.sqlite3"),
            config=HarnessConfig(synthesise=False, run_tests=False, max_steps=2),
        )
        with self.assertRaises(RuntimeError):
            harness.run("summarise this project")
        task = harness.tasks.recent(1)[0]
        self.assertEqual(task.status, "failed")
        self.assertIn("model went away", task.error)

    def test_a_run_records_a_task_metrics_and_context(self):
        class Client:
            def chat(self, messages, **kwargs):
                return SimpleNamespace(
                    text='{"final": "A complete answer about the project."}',
                    completion_tokens=5,
                    prompt_tokens=5,
                    latency_seconds=0.0,
                )

        harness = Harness(
            Client(),
            Workspace(self.root),
            memory=MemoryStore(self.root / "memory.sqlite3"),
            config=HarnessConfig(synthesise=False, run_tests=False, max_steps=4),
        )
        result = harness.run("summarise this project for a new reader")
        self.assertTrue(result.completed, result.verification.summary())
        self.assertTrue(result.task_id)
        self.assertTrue(result.context_tokens)
        task = harness.tasks.get(result.task_id)
        self.assertEqual(task.status, COMPLETED)
        metrics = harness.telemetry.get(result.task_id)
        self.assertIsNotNone(metrics)
        self.assertIn("context_tokens", metrics)
        self.assertTrue(any(check.name == "completeness" for check in result.verification.checks))


class HarnessRoutingTests(ArchitectureWorkspace):
    """Per-stage routes, and a context budget taken from the routed window."""

    class Recorder:
        def __init__(self, text, model):
            self.text, self.model, self.calls = text, model, []

        def chat(self, messages, **kwargs):
            self.calls.append(dict(kwargs))
            return SimpleNamespace(
                text=self.text,
                prompt_tokens=2,
                completion_tokens=2,
                latency_seconds=0.0,
                token_logprobs=(),
            )

    def harness(self, client, **config):
        return Harness(
            client,
            Workspace(self.root),
            memory=MemoryStore(self.root / "memory.sqlite3"),
            config=HarnessConfig(**config),
        )

    def test_a_cheap_model_runs_steps_and_a_large_one_synthesises(self):
        small = self.Recorder('{"final": "app.py builds the context."}', "qwen2.5-coder-3b")
        big = self.Recorder("app.py builds the context for the reader.", "qwen2.5-coder-32b")
        router = ModelRouter(
            {
                "small": OpenAICompatibleProvider("small", client=small),
                "big": OpenAICompatibleProvider("big", client=big),
            },
            {"specialist": "small", "synthesise": "big", "repair": "big"},
            default="small",
        )
        result = self.harness(router, run_tests=False, max_steps=2).run(
            "summarise this project for a new reader"
        )
        self.assertTrue(small.calls)
        self.assertTrue(big.calls)
        self.assertEqual(result.answer, "app.py builds the context for the reader.")
        stages = {row["stage"]: row for row in result.routes}
        self.assertEqual(stages["specialist"]["provider"], "small")
        self.assertEqual(stages["synthesise"]["provider"], "big")

    def test_the_context_budget_follows_the_routed_window(self):
        client = self.Recorder('{"final": "x"}', "qwen2.5-coder-32b")
        harness = self.harness(OpenAICompatibleProvider("local", client=client))
        self.assertEqual(harness.router.context_window("specialist"), 32768)
        self.assertEqual(harness.context_budget("specialist"), 16384)
        self.assertEqual(harness.context_budget("synthesise"), 16384)

    def test_an_explicit_budget_wins_but_is_clamped_to_the_window(self):
        provider = OpenAICompatibleProvider(
            "local", client=self.Recorder('{"final": "x"}', "qwen2.5-coder-32b")
        )
        self.assertEqual(
            self.harness(provider, context_tokens=4096).context_budget(), 4096
        )
        self.assertEqual(
            self.harness(provider, context_tokens=10 ** 6).context_budget(),
            32768 - 700,
        )

    def test_a_bare_client_gets_the_conservative_window(self):
        harness = self.harness(SimpleNamespace(chat=lambda messages, **kwargs: None))
        self.assertEqual(harness.router.context_window("specialist"), 8192)
        self.assertEqual(harness.context_budget("specialist"), 4096)

    def test_a_configured_route_can_pin_a_model_without_a_second_client(self):
        client = self.Recorder('{"final": "app.py builds the context."}', "qwen2.5-coder-3b")
        harness = self.harness(
            OpenAICompatibleProvider("local", client=client),
            synthesise=False,
            run_tests=False,
            max_steps=2,
            routes=(("specialist", "local:qwen2.5-coder-32b"),),
        )
        harness.run("summarise this project for a new reader")
        self.assertEqual(client.calls[0]["model"], "qwen2.5-coder-32b")
        self.assertEqual(harness.context_budget("specialist"), 16384)
        self.assertIsNone(harness.router.route("synthesise").model)

    def test_an_unknown_route_provider_is_rejected(self):
        with self.assertRaises(ProviderError):
            self.harness(
                OpenAICompatibleProvider("local", client=self.Recorder("x", "m")),
                routes=(("plan", "ghost:model"),),
            )


if __name__ == "__main__":
    unittest.main()
