"""Essential agent loop tests: tool calls, verification, search, and control flow."""

import tempfile, time, unittest
from pathlib import Path
from agent.agent_loop import CodingAgent, main, parse_action
from agent.llm_client import LLMConnectionError, LLMResponse, ToolCall
from agent.reliability import CancellationToken, CancelledError
from agent.repo_index import Chunk
from agent.tools import Workspace


class FakeClient:
    def __init__(self, replies, fail_on_call=None):
        self.replies = list(replies); self.fail_on_call = fail_on_call
        self.calls = []

    def chat(self, messages, *, temperature=0.0, max_tokens=256, seed=None):
        self.calls.append([dict(message) for message in messages])
        if self.fail_on_call == len(self.calls):
            raise LLMConnectionError("Could not connect to the inference server")
        index = len(self.calls) - 1
        text = self.replies[index] if index < len(self.replies) else self.replies[-1]
        return LLMResponse(text=text, model="fake-model",
            prompt_tokens=None, completion_tokens=None,
            total_tokens=None, latency_seconds=0.0)


class ParseActionTests(unittest.TestCase):
    def test_tool_call(self):
        action = parse_action('{"tool": "read_file", "arguments": {"path": "a.py"}}')
        self.assertEqual(action.kind, "tool"); self.assertEqual(action.tool, "read_file")
        self.assertEqual(action.arguments, {"path": "a.py"})

    def test_malformed_tool_call_is_not_an_answer(self):
        action = parse_action(
            '{"tool": "write_file", "arguments": {"path": "a.py", '
            '"content": """x = 1"""}}'
        )
        self.assertEqual(action.kind, "invalid")
        self.assertIn("not valid JSON", action.reason)

    def test_tool_call_without_arguments(self):
        action = parse_action('{"tool": "list_files"}')
        self.assertEqual(action.kind, "tool"); self.assertEqual(action.arguments, {})

    def test_fenced_json_is_accepted(self):
        reply = 'Planning:\n```json\n{"final": "done"}\n```'
        action = parse_action(reply)
        self.assertEqual(action.kind, "final"); self.assertEqual(action.text, "done")

    def test_plain_prose_is_final_answer(self):
        action = parse_action("The tests pass.")
        self.assertEqual(action.kind, "final"); self.assertEqual(action.text, "The tests pass.")

    def test_object_without_action_is_invalid(self):
        action = parse_action('{"path": "a.py"}')
        self.assertEqual(action.kind, "invalid"); self.assertIn("tool", action.reason)

    def test_non_string_tool_is_invalid(self):
        action = parse_action('{"tool": 3}')
        self.assertEqual(action.kind, "invalid")

    def test_a_native_style_function_block_is_a_tool_call(self):
        action = parse_action(
            '```json\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```'
        )
        self.assertEqual(action.kind, "tool")
        self.assertEqual(action.tool, "read_file")
        self.assertEqual(action.arguments, {"path": "a.py"})

    def test_arguments_must_be_object(self):
        action = parse_action('{"tool": "read_file", "arguments": ["a.py"]}')
        self.assertEqual(action.kind, "invalid"); self.assertIn("arguments", action.reason)

    def test_braces_inside_strings_do_not_confuse(self):
        action = parse_action('{"final": "changed {x} in a.py"} and then some text')
        self.assertEqual(action.kind, "final"); self.assertEqual(action.text, "changed {x} in a.py")


class CodingAgentTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory(); self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name); (self.root / "app.py").write_text("value = 1\n", encoding="utf-8")
        self.workspace = Workspace(self.root)

    def test_a_final_answer_about_a_named_file_must_open_it_first(self):
        client = FakeClient([
            '{"final": "app.py sets value to 1."}',
            '{"tool": "read_file", "arguments": {"path": "app.py"}}',
            '{"final": "app.py sets value to 1."}',
        ])
        agent = CodingAgent(self.workspace, client, max_steps=4)
        result = agent.run("What does app.py contain?")
        self.assertTrue(result.completed)
        self.assertEqual([step.kind for step in result.steps], ["tool", "final"])
        self.assertIn("app.py", client.calls[1][-1]["content"])

    def test_repeating_a_tool_call_is_nudged_not_rerun(self):
        client = FakeClient([
            '{"tool": "read_file", "arguments": {"path": "app.py"}}',
            '{"tool": "read_file", "arguments": {"path": "app.py"}}',
            '{"final": "app.py sets value to 1."}',
        ])
        agent = CodingAgent(self.workspace, client, max_steps=3)
        result = agent.run("What does app.py contain?")
        self.assertTrue(result.completed)
        self.assertEqual([step.kind for step in result.steps], ["tool", "final"])
        self.assertIn("already called read_file", client.calls[2][-1]["content"])

    def test_a_task_without_a_file_name_may_answer_directly(self):
        client = FakeClient(['{"final": "Nothing to do."}'])
        agent = CodingAgent(self.workspace, client, max_steps=2)
        result = agent.run("Say hello and stop.")
        self.assertTrue(result.completed)
        self.assertEqual(len(client.calls), 1)

    def test_a_claim_of_an_edit_without_a_write_is_sent_back(self):
        client = FakeClient([
            '{"final": "Added a helper function to app.py."}',
            '{"tool": "write_file", "arguments": '
            '{"path": "app.py", "content": "def helper():\\n    return 1\\n"}}',
            '{"final": "Added a helper function to app.py."}',
        ])
        agent = CodingAgent(self.workspace, client, max_steps=4)
        result = agent.run("Add a helper function.")
        self.assertTrue(result.completed)
        self.assertEqual([step.kind for step in result.steps], ["tool", "final"])
        self.assertIn("write_file never updated", client.calls[1][-1]["content"])
        self.assertIn("def helper", (self.root / "app.py").read_text())

    def test_an_edit_claim_needs_a_write_to_the_file_it_names(self):
        client = FakeClient([
            '{"tool": "write_file", "arguments": '
            '{"path": "other.py", "content": "x = 1\\n"}}',
            '{"final": "Added clamp to app.py."}',
            '{"tool": "write_file", "arguments": '
            '{"path": "app.py", "content": "value = 2\\n"}}',
            '{"final": "Added clamp to app.py."}',
        ])
        agent = CodingAgent(self.workspace, client, max_steps=6)
        result = agent.run("Implement clamping.")
        self.assertTrue(result.completed)
        self.assertIn("write_file never updated", client.calls[2][-1]["content"])
        self.assertEqual((self.root / "app.py").read_text(), "value = 2\n")

    def test_a_test_claim_without_a_run_is_sent_back(self):
        client = FakeClient([
            '{"final": "All tests passed."}',
            '{"final": "The workspace sets value to 1."}',
        ])
        agent = CodingAgent(self.workspace, client, max_steps=3)
        result = agent.run("Summarise the workspace.")
        self.assertTrue(result.completed)
        self.assertEqual([step.kind for step in result.steps], ["final"])
        self.assertIn("no test command was run", client.calls[1][-1]["content"])

    def test_a_test_claim_after_a_failed_run_is_sent_back(self):
        client = FakeClient([
            '{"tool": "run_command", "arguments": '
            '{"command": "python3 -m unittest discover -q -s missing"}}',
            '{"final": "All tests passed."}',
            '{"final": "The suite could not be found."}',
        ])
        agent = CodingAgent(self.workspace, client, max_steps=4)
        result = agent.run("Check the suite.")
        self.assertTrue(result.completed)
        self.assertEqual(result.steps[-1].kind, "final")
        self.assertIn("last test command failed", client.calls[2][-1]["content"])

    def test_a_test_claim_after_a_real_run_is_accepted(self):
        (self.root / "test_ok.py").write_text(
            "import unittest\n\n"
            "class T(unittest.TestCase):\n"
            "    def test_ok(self):\n"
            "        self.assertTrue(True)\n",
            encoding="utf-8",
        )
        client = FakeClient([
            '{"tool": "run_command", "arguments": '
            '{"command": "python3 -m unittest -q test_ok"}}',
            '{"final": "All tests passed."}',
        ])
        agent = CodingAgent(self.workspace, client, max_steps=3)
        result = agent.run("Check the suite.")
        self.assertTrue(result.completed)
        self.assertEqual(result.steps[-1].kind, "final")

    def test_a_model_that_will_not_open_the_file_ends_unfinished(self):
        # A rejected answer is never accepted later: the run runs out of turns
        # and reports that it did, instead of returning the guess as its result.
        client = FakeClient(['{"final": "app.py is fine."}'])
        agent = CodingAgent(self.workspace, client, max_steps=2)
        result = agent.run("What does app.py contain?")
        self.assertFalse(result.completed)
        self.assertEqual(len(client.calls), 4)
        self.assertEqual([step.kind for step in result.steps], [])
        self.assertEqual(result.answer, "app.py is fine.")

    def test_native_tool_calls_are_executed(self):
        class NativeClient:
            def __init__(self):
                self.calls = []; self.tools = None
            def chat(self, messages, *, temperature=0.0, max_tokens=256,
                     seed=None, tools=None, tool_choice=None):
                self.calls.append([dict(message) for message in messages])
                self.tools = tools
                if len(self.calls) == 1:
                    return LLMResponse(text="", model="fake", prompt_tokens=None,
                        completion_tokens=None, total_tokens=None,
                        latency_seconds=0.0,
                        tool_calls=(ToolCall("call_1", "read_file",
                            {"path": "app.py"}),))
                return LLMResponse(text='{"final": "value is 1"}', model="fake",
                    prompt_tokens=None, completion_tokens=None,
                    total_tokens=None, latency_seconds=0.0)
        client = NativeClient()
        agent = CodingAgent(self.workspace, client, max_steps=3)
        result = agent.run("What does app.py contain?")
        self.assertTrue(result.completed)
        self.assertEqual(result.tools_used, ("read_file",))
        self.assertEqual(client.tools[0]["function"]["name"], "read_file")
        self.assertEqual(client.calls[1][-2]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(client.calls[1][-1]["role"], "tool")
        self.assertEqual(client.calls[1][-1]["tool_call_id"], "call_1")
        self.assertIn("value = 1", client.calls[1][-1]["content"])

    def test_tool_call_executed_and_observed(self):
        client = FakeClient(['{"tool": "read_file", "arguments": {"path": "app.py"}}',
            '{"final": "value is 1"}'])
        result = CodingAgent(self.workspace, client).run("what is value?")
        self.assertTrue(result.completed); self.assertEqual(result.answer, "value is 1")
        self.assertEqual(result.tools_used, ("read_file",))
        observation = client.calls[1][-1]; self.assertEqual(observation["role"], "user")
        self.assertIn("read_file -> ok", observation["content"]); self.assertIn("value = 1", observation["content"])

    def test_write_lands_on_disk(self):
        client = FakeClient(['{"tool": "write_file", "arguments": {"path": "fix.py", '
            '"content": "ok = True\\n"}}', '{"final": "wrote fix.py"}'])
        result = CodingAgent(self.workspace, client).run("add fix.py")
        self.assertTrue(result.completed); self.assertEqual((self.root / "fix.py").read_text(), "ok = True\n")

    def test_tool_error_fed_back(self):
        client = FakeClient(['{"tool": "read_file", "arguments": {"path": "missing.py"}}',
            '{"final": "it is missing"}'])
        result = CodingAgent(self.workspace, client).run("read missing.py")
        self.assertFalse(result.steps[0].ok); self.assertIn("error", client.calls[1][-1]["content"])
        self.assertEqual(result.answer, "it is missing")

    def test_invalid_json_gets_correction(self):
        client = FakeClient(['{"nope": 1}', '{"final": "no change was needed"}'])
        result = CodingAgent(self.workspace, client).run("do it")
        self.assertEqual(result.steps[0].kind, "invalid")
        self.assertIn("not a valid action", client.calls[1][-1]["content"])
        self.assertTrue(result.completed)

    def test_plain_prose_ends_the_run(self):
        client = FakeClient(["Nothing to change."])
        result = CodingAgent(self.workspace, client).run("look around")
        self.assertTrue(result.completed); self.assertEqual(result.answer, "Nothing to change.")
        self.assertEqual(len(client.calls), 1)

    def test_cancelled_run_stops_at_next_step(self):
        cancel = CancellationToken()
        class CancellingClient(FakeClient):
            def chat(self, messages, **kwargs):
                response = super().chat(messages, **kwargs); cancel.cancel(); return response
        client = CancellingClient(['{"tool": "read_file", "arguments": {"path": "app.py"}}'])
        with self.assertRaises(CancelledError):
            CodingAgent(self.workspace, client, cancel=cancel).run("read app.py")
        self.assertEqual(len(client.calls), 1)

    def test_step_limit_stops_looping_model(self):
        client = FakeClient([
            '{"tool": "list_files", "arguments": {"pattern": "*.py"}}',
            '{"tool": "list_files", "arguments": {"pattern": "*.md"}}',
            '{"tool": "list_files", "arguments": {"pattern": "*.txt"}}',
        ])
        result = CodingAgent(self.workspace, client, max_steps=3).run("loop")
        self.assertFalse(result.completed); self.assertEqual(len(result.steps), 3)
        self.assertEqual(len(result.tools_used), 3)

    def test_an_endless_repeat_ends_at_the_turn_budget(self):
        client = FakeClient(['{"tool": "list_files"}'])
        result = CodingAgent(self.workspace, client, max_steps=3).run("loop")
        self.assertFalse(result.completed)
        self.assertEqual(len(result.steps), 1)
        self.assertEqual(len(client.calls), 6)

    def test_failed_verification_fed_back_and_passes(self):
        verify = 'python3 -c "import pathlib,sys; sys.exit(0 if pathlib.Path(\'ok.txt\').exists() else 1)"'
        client = FakeClient(['{"final": "done"}',
            '{"tool": "write_file", "arguments": {"path": "ok.txt", "content": "1\\n"}}',
            '{"final": "now done"}'])
        result = CodingAgent(self.workspace, client, verify=verify).run("make ok.txt")
        self.assertTrue(result.completed); self.assertTrue(result.verified)
        feedback = client.calls[1][-1]["content"]
        self.assertIn("Verification failed", feedback)
        self.assertIn("First error:", feedback)
        self.assertIn("No file has been changed", feedback)
        self.assertEqual((self.root / "ok.txt").read_text(), "1\n")

    def test_verification_gives_up_after_attempts(self):
        client = FakeClient(['{"final": "done"}'])
        result = CodingAgent(self.workspace, client,
            verify='python3 -c "raise SystemExit(1)"', verify_attempts=1).run("task")
        self.assertFalse(result.completed); self.assertFalse(result.verified)
        self.assertEqual(len(client.calls), 2)

    def test_connection_error_ends_run_without_raising(self):
        client = FakeClient(['{"final": "x"}'], fail_on_call=1)
        result = CodingAgent(self.workspace, client).run("task")
        self.assertFalse(result.completed); self.assertEqual(result.steps[0].kind, "invalid")

    def test_search_repo_with_retriever(self):
        class FakeRetriever:
            def __init__(self): self.queries = []
            def search(self, query, *, limit=4):
                self.queries.append(query)
                return [Chunk("agent/chat.py", 10, 12, "def send(): ...")]
        retriever = FakeRetriever()
        client = FakeClient(['{"tool": "search_repo", "arguments": {"query": "send"}}',
            '{"final": "send is in chat.py"}'])
        result = CodingAgent(self.workspace, client, retriever=retriever).run("where is send?")
        self.assertEqual(retriever.queries, ["send"]); self.assertEqual(result.tools_used, ("search_repo",))
        self.assertIn("agent/chat.py:10-12", client.calls[1][-1]["content"])

    def test_search_repo_without_index_is_error(self):
        client = FakeClient(['{"tool": "search_repo", "arguments": {"query": "x"}}',
            '{"final": "no index"}'])
        result = CodingAgent(self.workspace, client).run("find x")
        self.assertFalse(result.steps[0].ok); self.assertIn("no repository index", result.steps[0].output)

    def test_deadline_stops_cli_with_error(self):
        class SlowClient(FakeClient):
            def chat(self, messages, **kwargs):
                time.sleep(0.03); return super().chat(messages, **kwargs)
        client = SlowClient(['{"tool": "list_files"}', '{"final": "done"}'])
        code = main(["task", "--root", str(self.root), "--deadline", "0.01"], client=client)
        self.assertEqual(code, 1); self.assertEqual(len(client.calls), 1)

    def test_observations_trimmed_to_context_budget(self):
        for name in ("one", "two", "three", "four"):
            (self.root / f"{name}.txt").write_text(f"MARKER-{name.upper()} " * 300, encoding="utf-8")
        reads = ['{"tool": "read_file", "arguments": {"path": "one.txt"}}',
            '{"tool": "read_file", "arguments": {"path": "two.txt"}}',
            '{"tool": "read_file", "arguments": {"path": "three.txt"}}',
            '{"tool": "read_file", "arguments": {"path": "four.txt"}}',
            '{"final": "done"}']
        client = FakeClient(reads)
        agent = CodingAgent(self.workspace, client,
            observation_chars=2000, max_context_chars=4000)
        agent.run("read every file")
        last = "\n".join(message["content"] for message in client.calls[-1])
        self.assertIn("MARKER-FOUR", last); self.assertNotIn("MARKER-ONE", last)
        ceiling = len(agent._system()) + len("read every file") + 2000 + 400
        for call in client.calls:
            self.assertLessEqual(sum(len(message["content"]) for message in call), ceiling)


if __name__ == "__main__":
    unittest.main()
