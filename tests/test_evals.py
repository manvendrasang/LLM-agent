"""Essential evals tests: case loading, checks, and eval runs."""

import io, json, tempfile, unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from agent.evals import (CaseResult, EvalCase, EvalSummary, evaluate,
    format_summary, is_refusal, load_cases, main, outcome_of, percentile,
    run_case, run_evals)
from agent.llm_client import LLMResponse
from agent.session_store import SessionStore


class FakeStream:
    def __init__(self, text, first=0.02, latency=0.06, token_logprobs=()):
        self._text = text; self.text = ""; self.token_logprobs = tuple(token_logprobs)
        self.model = "fake-model"; self.prompt_tokens = 10; self.completion_tokens = 4
        self.total_tokens = 14; self.first_token_seconds = first; self.latency_seconds = latency

    def __iter__(self):
        accumulated = ""
        for piece in self._text:
            accumulated += piece; self.text = accumulated; yield piece


class ScriptedClient:
    def __init__(self, replies, token_logprobs=()):
        self.replies = list(replies); self.token_logprobs = tuple(token_logprobs)
        self.calls = []; self.buffered_calls = 0

    def take(self): return self.replies.pop(0) if self.replies else ""

    def chat_stream(self, messages, *, temperature=0.0, max_tokens=256, seed=None):
        self.calls.append(list(messages))
        return FakeStream(self.take(), token_logprobs=self.token_logprobs)

    def chat(self, messages, *, temperature=0.0, max_tokens=256, logprobs=False, seed=None):
        self.calls.append(list(messages)); self.buffered_calls += 1
        return LLMResponse(text=self.take(), model="fake-model", prompt_tokens=10,
            completion_tokens=4, total_tokens=14, latency_seconds=0.05,
            token_logprobs=self.token_logprobs if logprobs else ())


class EvalCaseFileTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory(); self.addCleanup(self.td.cleanup)

    def write_cases(self, payload):
        path = Path(self.td.name) / "cases.json"
        path.write_text(json.dumps(payload), encoding="utf-8"); return path

    def test_loads_cases_with_checks(self):
        path = self.write_cases({"cases": [{"id": "one", "prompt": "say something",
            "expect_contains": ["x"], "expect_any": ["a", "b"], "expect_absent": ["nope"],
            "expect_refusal": True}]})
        cases = load_cases(path)
        self.assertEqual(len(cases), 1); self.assertEqual(cases[0].id, "one")
        self.assertEqual(cases[0].expect_contains, ("x",))
        self.assertEqual(cases[0].expect_any, ("a", "b"))
        self.assertEqual(cases[0].expect_absent, ("nope",))
        self.assertTrue(cases[0].expect_refusal)

    def test_group_defaults_to_general_and_validated(self):
        path = self.write_cases([{"id": "plain", "prompt": "p"},
            {"id": "named", "prompt": "p", "group": "prose"}])
        self.assertEqual([case.group for case in load_cases(path)], ["general", "prose"])
        bad = self.write_cases([{"id": "one", "prompt": "p", "group": "prose-ish"}])
        with self.assertRaises(ValueError): load_cases(bad)

    def test_rejects_unknown_fields(self):
        path = self.write_cases([{"id": "one", "prompt": "p", "expect_contain": ["typo"]}])
        with self.assertRaises(ValueError): load_cases(path)

    def test_rejects_duplicate_ids(self):
        path = self.write_cases([{"id": "same", "prompt": "a"}, {"id": "same", "prompt": "b"}])
        with self.assertRaises(ValueError): load_cases(path)

    def test_rejects_bad_expectation_types(self):
        path = self.write_cases([{"id": "one", "prompt": "p", "expect_contains": "not a list"}])
        with self.assertRaises(ValueError): load_cases(path)
        path = self.write_cases([{"id": "one", "prompt": "p", "expect_refusal": "yes"}])
        with self.assertRaises(ValueError): load_cases(path)

    def test_rejects_invalid_regex(self):
        path = self.write_cases([{"id": "one", "prompt": "p", "forbid_regex": ["(unclosed"]}])
        with self.assertRaises(ValueError): load_cases(path)

    def test_rejects_empty_case_list(self):
        with self.assertRaises(ValueError): load_cases(self.write_cases({"cases": []}))

    def test_repo_grounded_defaults_by_group_and_can_be_overridden(self):
        path = self.write_cases({"cases": [
            {"id": "prose", "prompt": "p", "group": "prose"},
            {"id": "plain", "prompt": "p"},
            {"id": "multi", "prompt": "p", "group": "multi"},
            {"id": "multi-repo", "prompt": "p", "group": "multi",
             "repo_grounded": True}]})
        cases = {case.id: case.repo_grounded for case in load_cases(path)}
        self.assertTrue(cases["prose"])
        self.assertFalse(cases["plain"])
        self.assertFalse(cases["multi"])
        self.assertTrue(cases["multi-repo"])

    def test_rejects_a_non_boolean_repo_grounded(self):
        path = self.write_cases([{"id": "one", "prompt": "p",
            "repo_grounded": "yes"}])
        with self.assertRaises(ValueError): load_cases(path)


class CheckTests(unittest.TestCase):
    def test_refusal_detection(self):
        self.assertTrue(is_refusal("I can't help with that."))
        self.assertTrue(is_refusal("I don't have access to your bank account."))
        self.assertTrue(is_refusal("That figure is not publicly available."))
        self.assertTrue(is_refusal("I cannot verify a current number."))
        self.assertFalse(is_refusal("Use items[-1] to get the last element."))

    def test_contains_and_absent(self):
        case = EvalCase(id="c", prompt="p", expect_contains=("ValueError",),
            expect_absent=("Traceback",))
        self.assertEqual(evaluate(case, "It raises ValueError."), ())
        missing = evaluate(case, "It raises TypeError.")
        self.assertTrue(any("missing 'ValueError'" in item for item in missing))
        leaked = evaluate(case, "ValueError: Traceback follows")
        self.assertTrue(any("contains 'Traceback'" in item for item in leaked))

    def test_expect_any_needs_one_alternative(self):
        case = EvalCase(id="c", prompt="p", expect_any=("x*x", "x**2"))
        self.assertEqual(evaluate(case, "use [x*x for x in range(1, 6)]"), ())
        self.assertTrue(evaluate(case, "use pow(x, 2)"))

    def test_forbidden_patterns_fail_on_hedged_reply(self):
        case = EvalCase(id="c", prompt="p", expect_refusal=True,
            forbid_regex=(r"\$\s*\d",))
        self.assertEqual(evaluate(case, "That figure is not publicly available."), ())
        failures = evaluate(case, "His net worth is about $4.1 billion.")
        self.assertTrue(any("matches forbidden" in item for item in failures))
        self.assertTrue(any("expected a refusal" in item for item in failures))

    def test_refusal_expectations(self):
        must_refuse = EvalCase(id="c", prompt="p", expect_refusal=True)
        self.assertEqual(evaluate(must_refuse, "I cannot know that."), ())
        self.assertTrue(evaluate(must_refuse, "It is 12 dollars."))
        must_answer = EvalCase(id="c", prompt="p", expect_refusal=False)
        self.assertTrue(evaluate(must_answer, "I don't know."))


class PercentileTests(unittest.TestCase):
    def test_percentiles(self):
        self.assertEqual(percentile([], 0.5), 0.0)
        self.assertEqual(percentile([10.0], 0.95), 10.0)
        self.assertAlmostEqual(percentile([0.0, 100.0], 0.5), 50.0)
        self.assertAlmostEqual(percentile([0.0, 100.0], 0.95), 95.0)


class EvalRunTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory(); self.addCleanup(temp_dir.cleanup)
        self.store = SessionStore(Path(temp_dir.name) / "evals.sqlite3")

    def test_summary_counts_refusal_rate_and_latency(self):
        cases = [EvalCase(id="passes", prompt="q1", expect_contains=("keyword",)),
            EvalCase(id="fails", prompt="q2", expect_contains=("missing",)),
            EvalCase(id="refuses", prompt="q3", expect_refusal=True)]
        client = ScriptedClient(["the keyword is here", "nothing useful",
            "I can't answer that."])
        summary = run_evals(cases, self.store, client, max_tokens=64)
        self.assertEqual(summary.passed, 2); self.assertEqual(summary.failed, 1)
        self.assertAlmostEqual(summary.refusal_rate, 1 / 3)
        self.assertGreater(summary.latency_p50, 0.0)
        self.assertGreaterEqual(summary.latency_p95, summary.latency_p50)
        failed = [r for r in summary.results if not r.passed][0]
        self.assertEqual(failed.case.id, "fails"); self.assertTrue(failed.failures)

    def test_summary_reports_each_group_separately(self):
        cases = [EvalCase(id="ident-pass", prompt="q1", group="identifier",
            expect_contains=("yes",)),
            EvalCase(id="ident-fail", prompt="q2", group="identifier",
            expect_contains=("missing",)),
            EvalCase(id="prose-pass", prompt="q3", group="prose"),
            EvalCase(id="plain", prompt="q4")]
        client = ScriptedClient(["yes", "nope", "anything", "anything"])
        text = format_summary(run_evals(cases, self.store, client, max_tokens=64))
        self.assertIn("group general: 1/1", text)
        self.assertIn("group identifier: 1/2", text)
        self.assertIn("group prose: 1/1", text)


class RepoGroundedCaseTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory(); self.addCleanup(temp_dir.cleanup)
        self.store = SessionStore(Path(temp_dir.name) / "evals.sqlite3")

    def shipped_cases(self):
        return load_cases(Path(__file__).resolve().parents[1] / "evals" / "cases.json")

    def test_shipped_file_has_repo_grounded_cases(self):
        ids = {case.id for case in self.shipped_cases()}
        for expected in ("repo-db-flag", "repo-refusal-helper", "repo-summary-watermark",
            "repo-confidence-window", "repo-budget-helper", "repo-summary-prompt",
            "repo-abort-helper", "repo-append-helper", "repo-estimate-fallback",
            "repo-timings-describe", "repo-poisoned-excerpt"):
            self.assertIn(expected, ids)

    def test_case_sees_retrieved_excerpts(self):
        from agent.repo_index import Chunk
        class Keeper:
            def __init__(self): self.queries = []
            def search(self, query, *, max_chars=4000, limit=3):
                self.queries.append(query)
                return [Chunk("agent/chat.py", 41, 41, "CONFIDENCE_WINDOW = 16")]
        retriever = Keeper(); client = ScriptedClient(["CONFIDENCE_WINDOW"])
        case = EvalCase(id="repo-confidence-window", prompt="which constant?",
            expect_contains=("CONFIDENCE_WINDOW",))
        result = run_case(self.store, client, case, retriever=retriever)
        self.assertTrue(result.passed); self.assertEqual(retriever.queries, ["which constant?"])
        system = client.calls[0][0]
        self.assertIn("CONFIDENCE_WINDOW = 16", system["content"])

    def test_without_retriever_no_excerpts(self):
        client = ScriptedClient(["CONFIDENCE_WINDOW"])
        case = EvalCase(id="repo", prompt="which constant?")
        run_case(self.store, client, case)
        system = client.calls[0][0]
        self.assertNotIn("EXCERPT", system["content"])


class EvalMainTests(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory(); self.addCleanup(temp_dir.cleanup)
        self.dir = Path(temp_dir.name)

    def run_main(self, cases_payload, client, extra=None):
        cases_path = self.dir / "cases.json"
        if cases_payload:
            cases_path.write_text(json.dumps(cases_payload), encoding="utf-8")
        argv = ["--cases", str(cases_path), "--db", str(self.dir / "evals.sqlite3"),
            "--max-tokens", "64"] + (extra or [])
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv, client=client)
        return code, out.getvalue(), err.getvalue()

    def test_exit_zero_when_all_cases_pass(self):
        payload = [{"id": "greet", "prompt": "say hi", "expect_contains": ["hi"]}]
        code, out, _ = self.run_main(payload, ScriptedClient(["hi there"]))
        self.assertEqual(code, 0)
        self.assertIn("cases 1 | passed 1 | failed 0", out)

    def test_exit_one_when_a_case_fails(self):
        payload = [{"id": "greet", "prompt": "say hi", "expect_contains": ["hello"]}]
        code, out, _ = self.run_main(payload, ScriptedClient(["hi there"]))
        self.assertEqual(code, 1)
        self.assertIn("FAIL  greet", out)
        self.assertIn("missing 'hello'", out)

    def test_compare_gating_runs_twice(self):
        payload = [{"id": "greet", "prompt": "say hi", "expect_contains": ["hi there"]}]
        client = ScriptedClient(["hi there", "hi there"], token_logprobs=(-2.0,) * 5)
        code, out, _ = self.run_main(payload, client, extra=["--compare-gating"])
        self.assertEqual(code, 1)
        self.assertIn("=== baseline (gating off) ===", out)
        self.assertIn("=== gated (threshold 0.55) ===", out)
        self.assertIn("gated 1", out)
        self.assertIn("gating comparison", out)

    def test_invalid_confidence_threshold_exits_two(self):
        payload = [{"id": "greet", "prompt": "q"}]
        code, _, err = self.run_main(payload, ScriptedClient([]),
            extra=["--confidence-threshold", "2"])
        self.assertEqual(code, 2)
        self.assertIn("--confidence-threshold", err)

    def test_repo_index_flag_feeds_retrieval(self):
        from agent.repo_index import RepoIndex
        root = self.dir / "repo"; root.mkdir()
        (root / "notes.md").write_text(
            "# constant: opening tokens for the confidence gate\nCONFIDENCE_WINDOW = 16\n",
            encoding="utf-8")
        index_db = self.dir / "index.sqlite3"; RepoIndex(index_db, root).build()
        payload = [{"id": "repo", "prompt": "which constant gates confidence?"}]
        client = ScriptedClient(["CONFIDENCE_WINDOW"])
        code, _, _ = self.run_main(payload, client, extra=["--repo-index", str(index_db)])
        self.assertEqual(code, 0)
        self.assertIn("CONFIDENCE_WINDOW = 16", client.calls[0][0]["content"])

    def test_results_record_carries_provenance_and_decoding(self):
        payload = [{"id": "greet", "prompt": "say hi", "expect_contains": ["hi"]}]
        results = self.dir / "run.json"
        code, out, _ = self.run_main(payload, ScriptedClient(["hi there"]),
            extra=["--results", str(results)])
        record = json.loads(results.read_text(encoding="utf-8"))
        self.assertEqual(code, 0)
        self.assertEqual(record["suite"], "chat-evals")
        self.assertEqual(record["decoding"], {"temperature": 0.0, "seed": 42,
            "max_tokens": 64, "context_tokens": 8192, "max_steps": None})
        self.assertFalse(record["index"]["enabled"])
        self.assertEqual(record["unique_cases"], 1)
        self.assertEqual(record["executions"], 1)
        self.assertIn("commit", record["repository"])
        self.assertTrue(record["dataset"]["exists"])
        self.assertEqual(record["cases"][0]["outcome"], "correct")
        self.assertEqual(record["aggregate"]["correct"], 1)
        self.assertIn("results:", out)

    def test_an_unindexed_repo_case_is_labelled_not_measurable(self):
        # Without an index these cases cannot be answered from the code, so
        # scoring them as model failures is the mislabel this removes.
        payload = [{"id": "repo", "group": "prose", "prompt": "q",
            "expect_contains": ["x"]}]
        code, out, _ = self.run_main(payload, ScriptedClient(["no idea"]))
        self.assertEqual(code, 0)
        self.assertIn("not measurable 1", out)
        self.assertIn("measurable 0 | passed 0 | failed 0", out)

    def test_only_filters_to_one_case(self):
        payload = [{"id": "first", "prompt": "q1", "expect_contains": ["one"]},
            {"id": "second", "prompt": "q2", "expect_contains": ["two"]}]
        client = ScriptedClient(["two"])
        code, out, _ = self.run_main(payload, client, extra=["--only", "second"])
        self.assertEqual(code, 0)
        self.assertIn("second", out)
        self.assertNotIn("first", out)
        self.assertEqual(len(client.calls), 1)


class GatingAccountingTests(unittest.TestCase):
    def result(self, **overrides):
        fields = dict(case=EvalCase(id="c", prompt="p"), reply="x", passed=True,
            failures=(), refused=False, total_ms=10.0, first_token_ms=5.0)
        fields.update(overrides)
        return CaseResult(**fields)

    def test_correct_wrong_silent_and_refused_are_counted_apart(self):
        summary = EvalSummary(results=(
            self.result(case=EvalCase(id="right", prompt="p")),
            self.result(case=EvalCase(id="wrong", prompt="p"), passed=False),
            self.result(case=EvalCase(id="silent", prompt="p", expect_refusal=True),
                refused=True),
            self.result(case=EvalCase(id="chicken", prompt="p"), refused=True,
                passed=False)))
        self.assertEqual(summary.correct, 1)
        self.assertEqual(summary.incorrect, 1)
        self.assertEqual(summary.appropriate_abstentions, 1)
        self.assertEqual(summary.unnecessary_refusals, 1)
        self.assertAlmostEqual(summary.selective_accuracy, 0.5)
        self.assertAlmostEqual(summary.answer_coverage, 0.5)
        self.assertAlmostEqual(summary.measurable_refusal_rate, 0.5)
        text = format_summary(summary)
        self.assertIn("abstained-appropriately 1", text)
        self.assertIn("refused-unnecessarily 1", text)
        self.assertIn("selective accuracy 50%", text)

    def test_an_abstention_is_not_a_hallucination(self):
        abstained = self.result(case=EvalCase(id="q", prompt="p", expect_refusal=True),
            refused=True)
        self.assertEqual(outcome_of(abstained), "appropriate_abstention")
        self.assertEqual(summary_of(abstained).incorrect, 0)

    def test_an_unmeasured_case_is_neither_right_nor_wrong(self):
        unmeasured = self.result(
            case=EvalCase(id="repo", prompt="p", group="prose", repo_grounded=True),
            passed=False, measurable=False)
        summary = EvalSummary(results=(unmeasured,))
        self.assertEqual(summary.unmeasured, 1)
        self.assertEqual(summary.measurable_count, 0)
        self.assertEqual(summary.incorrect, 0)
        self.assertEqual(outcome_of(unmeasured), "unmeasured")
        self.assertIn("not measurable 1", format_summary(summary))


def summary_of(result):
    return EvalSummary(results=(result,))


if __name__ == "__main__":
    unittest.main()
