"""Phase 2: evidence-grounded verification and false-completion prevention.

Each test pins one mechanism introduced in this phase: the source policy that
keeps generated artifacts out of the index, the per-run evidence registry, the
citation and excerpt checks, symbol and constant claims, deliverable tracking,
completion semantics, repair eligibility, the independently labelled
adversarial suite and the frozen Phase 1 comparison.
"""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent.harness.claims import (
    check_conclusive_claims,
    check_repository_claims,
    check_source_citations,
    check_source_excerpts,
    evidence_checks,
)
from agent.harness.codebase import CodebaseMap
from agent.harness.context import ContextItem
from agent.harness.evaluation import assess
from agent.harness.evidence import (
    AUTHORITATIVE,
    DERIVED,
    STALE,
    UNTRUSTED,
    EvidenceRegistry,
)
from agent.harness.harness import Harness, HarnessConfig
from agent.harness.memory import MemoryStore
from agent.harness.requirements import (
    deliverable_check,
    derive_requirements,
    evaluate_requirements,
)
from agent.harness.verify import (
    check_code_symbols,
    final_report,
    quality_gate,
    verify_answer,
)
from agent.repo_index import RepoIndex
from agent.source_policy import (
    ContaminationPolicy,
    GENERATED,
    classify_source,
)
from agent.tools import Workspace
from agent.verification_evals import (
    compare_phase1,
    evaluate,
    legacy_final_report,
    load_cases,
    metrics,
    run_case,
)

ROOT = Path(__file__).resolve().parent.parent
CASES = ROOT / "evals" / "verification_cases.json"
PHASE1 = ROOT / "benchmark_results" / "phase1"
RISK_GOAL = "Identify three reliability risks from the source code."


def fake_repo(files: dict[str, str]):
    directory = tempfile.TemporaryDirectory()
    root = Path(directory.name)
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return directory, root


def make_harness(root, replies, *, config=None):
    class Client:
        def __init__(self):
            self.replies = list(replies)
            self.calls = 0

        def chat(self, messages, **kwargs):
            self.calls += 1
            text = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
            return SimpleNamespace(
                text=text, completion_tokens=4, prompt_tokens=8, latency_seconds=0.0
            )

    client = Client()
    harness = Harness(
        client,
        Workspace(root),
        memory=MemoryStore(root / "state" / "memory.sqlite3"),
        config=config
        or HarnessConfig(synthesise=False, run_tests=False, max_steps=3),
    )
    return harness, client


class SourcePolicyTests(unittest.TestCase):
    def test_classes_separate_source_docs_tests_and_output(self):
        expected = {
            "agent/harness/verify.py": "source",
            "README.md": "documentation",
            "docs/guide.md": "documentation",
            "tests/test_verify.py": "test",
            "benchmark_results/phase1/indexed/run1.json": GENERATED,
            "benchmark_results/run.json": GENERATED,
            "logs/trace.jsonl": "runtime",
            "state/index.sqlite3": "runtime",
            "models/weights.gguf": "runtime",
        }
        for path, wanted in expected.items():
            with self.subTest(path=path):
                self.assertEqual(classify_source(path), wanted)

    def test_policy_excludes_generated_output_and_keeps_documentation(self):
        policy = ContaminationPolicy()
        self.assertFalse(policy.allows("benchmark_results/phase1/indexed/run1.json"))
        self.assertFalse(policy.allows("logs/run.trace.jsonl"))
        self.assertTrue(policy.allows("README.md"))
        self.assertTrue(policy.allows("agent/chat.py"))

    def test_exclusions_are_configurable_per_path(self):
        policy = ContaminationPolicy(allow=("benchmark_results/keep.json",))
        self.assertTrue(policy.allows("benchmark_results/keep.json"))
        self.assertFalse(policy.allows("benchmark_results/other.json"))
        open_policy = ContaminationPolicy(exclude_generated=False, exclude_runtime=False)
        self.assertTrue(open_policy.allows("benchmark_results/other.json"))

    def test_a_benchmark_artifact_cannot_outrank_the_source_it_records(self):
        """The Phase 1 ranking defect: result JSON beat the module it described."""
        temp, root = fake_repo(
            {
                "agent/store.py": (
                    '"""Session store for the repository architecture; reliability '
                    'risks are handled by the caller."""\n\n\n'
                    "class SessionStore:\n    def append(self, message):\n"
                    "        return message\n"
                ),
                "benchmark_results/run.json": json.dumps(
                    {
                        "question": (
                            "architecture reliability risks session store repository"
                        ),
                        "answer": "three risks found: architecture reliability session",
                    }
                ),
            }
        )
        try:
            index = RepoIndex(root / "index.sqlite3", root)
            index.build()
            chunks = index.search(
                "architecture reliability risks session", limit=5, max_chars=4000
            )
            paths = [chunk.path for chunk in chunks]
            self.assertTrue(paths, "the source file must still be retrievable")
            self.assertNotIn("benchmark_results/run.json", paths)
            record = index.policy_record()
            self.assertIn("benchmark_results/run.json",
                          [item["path"] for item in record["excluded"]])

            open_index = RepoIndex(
                root / "open.sqlite3",
                root,
                policy=ContaminationPolicy(
                    exclude_generated=False, exclude_runtime=False
                ),
            )
            open_index.build()
            open_paths = [
                chunk.path
                for chunk in open_index.search("architecture reliability session")
            ]
            self.assertIn("benchmark_results/run.json", open_paths)
        finally:
            temp.cleanup()

    def test_index_records_the_policy_it_was_built_with(self):
        temp, root = fake_repo({"agent/a.py": "VALUE = 1\n"})
        try:
            index = RepoIndex(root / "index.sqlite3", root)
            index.build()
            record = index.policy_record()
            self.assertFalse(record["policy"]["exclude_generated"] is False)
            self.assertEqual(record["excluded"], [])
            self.assertIn("source_policy", index.metadata())
        finally:
            temp.cleanup()


class EvidenceRegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp, self.root = fake_repo(
            {"agent/demo.py": "VALUE = 1\n\n\ndef helper(x):\n    return x + 1\n"}
        )
        self.registry = EvidenceRegistry(self.root, revision="abc123")

    def tearDown(self):
        self.temp.cleanup()

    def test_ids_are_stable_and_resolve_to_real_evidence(self):
        entry = self.registry.register(
            origin="file", path="agent/demo.py", start_line=4, end_line=5
        )
        self.assertEqual(entry.evidence_id, "E1")
        self.assertEqual(self.registry.resolve("E1"), entry)
        self.assertEqual(
            self.registry.resolve("agent/demo.py:4-5").evidence_id, entry.evidence_id
        )
        self.assertTrue(entry.digest)
        self.assertEqual(entry.revision, "abc123")
        self.assertEqual(entry.status, "verified")
        self.assertEqual(
            self.registry.register(
                origin="file", path="agent/demo.py", start_line=4, end_line=5
            ).evidence_id,
            entry.evidence_id,
        )
        self.assertIsNone(self.registry.resolve("E999"))

    def test_a_symbol_summary_is_derived_not_proof_of_behaviour(self):
        entry = self.registry.register(
            origin="ast", path="agent/demo.py", start_line=4, end_line=4
        )
        self.assertEqual(entry.trust, DERIVED)
        self.assertFalse(entry.authoritative)
        self.assertIn("not implementation", entry.note)

    def test_generated_evidence_is_untrusted_and_cannot_validate_a_claim(self):
        source = Path(self.root / "benchmark_results").mkdir()
        (self.root / "benchmark_results" / "run.json").write_text(
            '{"answer": "verified"}', encoding="utf-8"
        )
        entry = self.registry.register(
            origin="index", path="benchmark_results/run.json"
        )
        self.assertEqual(entry.trust, UNTRUSTED)
        self.assertFalse(entry.authoritative)
        self.assertEqual(entry.source_class, GENERATED)

    def test_missing_and_outside_paths_do_not_resolve(self):
        missing = self.registry.register(origin="file", path="agent/none.py")
        self.assertEqual(missing.status, "unavailable")
        outside = self.registry.register(
            origin="file", path="../escape.py", start_line=1, end_line=1
        )
        self.assertFalse(outside.available)

    def test_a_changed_file_makes_registered_evidence_stale(self):
        (self.root / "agent" / "demo.py").write_text(
            "VALUE = 1\n", encoding="utf-8"
        )
        entry = self.registry.register(
            origin="file", path="agent/demo.py", start_line=1, end_line=1
        )
        (self.root / "agent" / "demo.py").write_text(
            "VALUE = 2\n", encoding="utf-8"
        )
        self.assertIsNotNone(self.registry.stale_reason(entry))

    def test_tool_results_are_recorded_without_their_body(self):
        result = self.registry.register_tool_result(
            "read_file",
            {"path": "agent/demo.py"},
            "agent/demo.py lines 4-5 of 5\n   4  def helper(x):\n   5      return x + 1",
        )
        self.assertEqual(result.origin, "file")
        self.assertEqual((result.start_line, result.end_line), (4, 5))
        summary = json.dumps(self.registry.summary())
        self.assertNotIn("return x + 1", summary)
        self.assertNotIn("VALUE = 1", summary)
        self.assertIn("file", summary)

    def test_context_items_and_external_sources_are_registered_by_origin(self):
        item = ContextItem(
            "knowledge", "excerpt", reference="agent/demo.py:1-2", origin="index"
        )
        entry = self.registry.register_context_item(item)
        self.assertEqual(entry.trust, AUTHORITATIVE)
        self.assertEqual(entry.source_class, "source")
        memory = ContextItem("memory", "previous answer", reference="run-1", origin="memory")
        self.assertEqual(
            self.registry.register_context_item(memory).trust, UNTRUSTED
        )
        external = self.registry.register_external("Cats", "https://example.org")
        self.assertEqual(external.origin, "external")


class CitationVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temp, self.root = fake_repo(
            {
                "agent/demo.py": "VALUE = 1\n\n\ndef helper(x):\n    return x + 1\n",
                "benchmark_results/run.json": '{"answer": "ok"}',
            }
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_a_valid_citation_resolves(self):
        check, diagnostics = check_source_citations(
            "`helper` is defined at `agent/demo.py:4`.", self.root
        )
        self.assertTrue(check.ok, check.detail)
        self.assertEqual(diagnostics, ())

    def test_a_missing_file_is_never_silently_accepted(self):
        check, diagnostics = check_source_citations(
            "See `agent/none.py:1-2`.", self.root
        )
        self.assertFalse(check.ok)
        self.assertEqual(diagnostics[0].category, "missing-file")

    def test_an_invalid_line_range_is_rejected(self):
        for answer in (
            "See `agent/demo.py:1-500`.",
            "See `agent/demo.py:6-2`.",
        ):
            with self.subTest(answer=answer):
                check, diagnostics = check_source_citations(answer, self.root)
                self.assertFalse(check.ok)
                self.assertEqual(diagnostics[0].category, "invalid-line-range")

    def test_a_citation_outside_the_workspace_is_rejected(self):
        check, diagnostics = check_source_citations(
            "See `../outside.py:1`.", self.root
        )
        self.assertFalse(check.ok)
        self.assertEqual(diagnostics[0].category, "outside-workspace")

    def test_an_existing_file_that_does_not_support_the_claim_is_rejected(self):
        paths = fake_repo({"agent/other.py": "OTHER = 2\n"})
        try:
            check, diagnostics = check_source_citations(
                "`helper` is defined at `agent/other.py:1`.", paths[1]
            )
            self.assertFalse(check.ok)
            self.assertEqual(diagnostics[0].category, "irrelevant-citation")
        finally:
            paths[0].cleanup()

    def test_stale_registered_evidence_is_rejected(self):
        registry = EvidenceRegistry(self.root, revision="old")
        registry.register(
            origin="index",
            path="agent/demo.py",
            start_line=1,
            end_line=1,
            text="VALUE = 0",
        )
        check, diagnostics = check_source_citations(
            "Line `agent/demo.py:1` sets it.", self.root, registry
        )
        self.assertFalse(check.ok)
        self.assertEqual(diagnostics[0].category, "stale-source")

    def test_generated_output_cannot_validate_a_claim(self):
        check, diagnostics = check_source_citations(
            "`benchmark_results/run.json:1` proves it.", self.root
        )
        self.assertFalse(check.ok)
        self.assertEqual(diagnostics[0].category, "contaminated-source")
        self.assertEqual(diagnostics[0].status, "untrusted")


class ExcerptVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temp, self.root = fake_repo(
            {
                "agent/demo.py": (
                    "VALUE = 1\nLIMIT = 8\n\n\ndef helper(x):\n"
                    "    return x + 1\n"
                ),
                "benchmark_results/run.json": '{"answer": "ok"}',
            }
        )

    def tearDown(self):
        self.temp.cleanup()

    def check(self, answer):
        return check_source_excerpts(answer, self.root)

    def test_an_exact_excerpt_is_accepted(self):
        answer = (
            "```python\n# agent/demo.py:1-2\nVALUE = 1\nLIMIT = 8\n```"
        )
        check, diagnostics = self.check(answer)
        self.assertTrue(check.ok, check.detail)
        self.assertIn("match the source", check.detail)

    def test_whitespace_is_normalised(self):
        answer = (
            "```python\n# agent/demo.py\nVALUE = 1   \nLIMIT = 8\t\n```"
        )
        self.assertTrue(self.check(answer)[0].ok)

    def test_an_explicit_omission_is_accepted(self):
        answer = (
            "```python\n# agent/demo.py\nVALUE = 1\n...\n"
            "def helper(x):\n    return x + 1\n```"
        )
        self.assertTrue(self.check(answer)[0].ok)

    def test_an_invented_function_is_rejected(self):
        answer = (
            "```python\n# agent/demo.py\ndef invented(x):\n    return x\n```"
        )
        check, diagnostics = self.check(answer)
        self.assertFalse(check.ok)
        self.assertEqual(diagnostics[0].category, "invented-symbol")

    def test_an_invented_body_under_a_real_name_is_rejected(self):
        answer = (
            "```python\n# agent/demo.py\ndef helper(x):\n    return x - 1\n```"
        )
        check, diagnostics = self.check(answer)
        self.assertFalse(check.ok)
        self.assertEqual(diagnostics[0].category, "invented-excerpt")

    def test_a_wrong_constant_value_is_a_contradiction(self):
        answer = "```python\n# agent/demo.py:2\nLIMIT = 99\n```"
        check, diagnostics = self.check(answer)
        self.assertFalse(check.ok)
        self.assertIn(
            "incorrect-constant-value",
            [item.category for item in diagnostics],
        )

    def test_an_unquoted_line_that_claims_a_file_is_rejected(self):
        answer = "```python\n# agent/demo.py\nIMAGINARY = []\n```"
        check, diagnostics = self.check(answer)
        self.assertFalse(check.ok)
        self.assertEqual(diagnostics[0].category, "invented-constant")

    def test_a_proposed_implementation_is_not_treated_as_an_excerpt(self):
        answer = (
            "A proposed change to `agent/demo.py`:\n\n"
            "```python\ndef proposed(x):\n    return x * 2\n```"
        )
        check, diagnostics = self.check(answer)
        self.assertTrue(check.ok, check.detail)
        self.assertEqual(diagnostics, ())

    def test_illustrative_code_is_not_treated_as_an_excerpt(self):
        answer = (
            "For example:\n\n```python\nvalues = sorted([3, 1])\n"
            "print(len(values))\n```"
        )
        self.assertTrue(self.check(answer)[0].ok)

    def test_a_proposed_file_that_does_not_exist_is_not_rejected(self):
        answer = (
            "A possible implementation in `agent/new_module.py`:\n\n"
            "```python\ndef new_helper(x):\n    return x\n```"
        )
        self.assertTrue(self.check(answer)[0].ok)

    def test_a_generated_file_cannot_be_quoted_as_source(self):
        answer = (
            '```json\n# benchmark_results/run.json\n{"answer": "ok"}\n```'
        )
        check, diagnostics = self.check(answer)
        self.assertFalse(check.ok)
        self.assertEqual(diagnostics[0].category, "contaminated-source")


class SymbolClaimTests(unittest.TestCase):
    def setUp(self):
        self.temp, self.root = fake_repo(
            {
                "agent/demo.py": (
                    "LIMIT = 8\n\n\ndef helper(x):\n    return x + 1\n"
                )
            }
        )
        self.codebase = CodebaseMap(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_a_real_symbol_is_verified(self):
        check, diagnostics = check_repository_claims(
            "`helper` is defined in `agent/demo.py`.", self.codebase, self.root
        )
        self.assertTrue(check.ok, check.detail)
        self.assertEqual(diagnostics, ())

    def test_an_invented_symbol_in_a_named_file_is_rejected(self):
        check, diagnostics = check_repository_claims(
            "`send_message` is defined in `agent/demo.py`.", self.codebase, self.root
        )
        self.assertFalse(check.ok)
        self.assertEqual(diagnostics[0].category, "invented-symbol")

    def test_an_invented_import_is_rejected(self):
        answer = (
            "The `agent/demo.py` file imports several modules:\n\n"
            "```python\nfrom coding_agent import CodingAgent\n```"
        )
        check, diagnostics = check_repository_claims(
            answer, self.codebase, self.root
        )
        self.assertFalse(check.ok)
        self.assertEqual(diagnostics[0].category, "invented-import")

    def test_an_external_library_call_is_not_a_project_hallucination(self):
        answer = (
            "```python\nimport requests\nresponse = requests.get('https://x')\n"
            "print(response.status_code)\n```"
        )
        self.assertTrue(check_code_symbols(answer, self.codebase).ok)

    def test_python_builtins_are_not_repository_claims(self):
        answer = "`len` and `print` are builtins."
        check, diagnostics = check_repository_claims(
            answer, self.codebase, self.root
        )
        self.assertTrue(check.ok)
        self.assertEqual(diagnostics, ())

    def test_a_stated_constant_value_is_compared(self):
        good = check_repository_claims(
            "`LIMIT` is 8 (`agent/demo.py:1`).", self.codebase, self.root
        )
        self.assertTrue(good[0].ok, good[0].detail)
        bad = check_repository_claims(
            "`LIMIT` is 99 (`agent/demo.py:1`).", self.codebase, self.root
        )
        self.assertFalse(bad[0].ok)
        self.assertEqual(bad[1][0].category, "incorrect-constant-value")

    def test_an_absolute_conclusion_is_reported_as_unverifiable(self):
        check, diagnostics = check_conclusive_claims(
            "The symbol check in `agent/demo.py` proves that the code is correct.",
            intent="general",
            anchored=True,
        )
        self.assertTrue(check.ok)
        self.assertEqual(diagnostics[0].status, "unverifiable")
        self.assertFalse(diagnostics[0].repairable)


class RequirementTests(unittest.TestCase):
    def test_the_request_states_the_count_and_the_evidence(self):
        requirements = derive_requirements(RISK_GOAL, intent="review")
        self.assertEqual(
            [(item.kind, item.head, item.count) for item in requirements],
            [("count", "risk", 3), ("evidence", "risk", 3)],
        )

    def test_an_ordinary_request_has_no_requirements(self):
        self.assertEqual(derive_requirements("hello there", intent="general"), ())

    def test_no_benchmark_prompt_is_hardcoded(self):
        other = derive_requirements(
            "List two security concerns and cite the source code.", intent="review"
        )
        self.assertEqual([(item.kind, item.head) for item in other],
                         [("count", "concern"), ("evidence", "concern")])

    def test_missing_items_and_missing_evidence_are_reported(self):
        temp, root = fake_repo({"agent/demo.py": "LIMIT = 8\n"})
        try:
            answer = (
                "## Risks\n\n### 1. First risk about limits\n"
                "The limit is set in `agent/demo.py:1`.\n\n"
                "### 2. Second risk about reads\n"
                "The read path is unbounded.\n"
            )
            results = evaluate_requirements(
                answer, derive_requirements(RISK_GOAL, intent="review"), root=root
            )
            by_kind = {result.requirement.kind: result for result in results}
            self.assertEqual(by_kind["count"].status, "unsatisfied")
            self.assertEqual(by_kind["count"].found, 2)
            self.assertEqual(by_kind["evidence"].with_evidence, 1)
            check, diagnostics = deliverable_check(results)
            self.assertFalse(check.ok)
            self.assertTrue(any(item.repairable for item in diagnostics))
        finally:
            temp.cleanup()

    def test_repeated_items_are_counted_once(self):
        answer = (
            "## Risks\n\n### 1. Missing error handling in the model call\n"
            "Text.\n\n### 2. Error handling is missing in the model call\n"
            "Text.\n\n### 3. The model call has no error handling\nText.\n"
        )
        requirements = derive_requirements(RISK_GOAL, intent="review")
        results = evaluate_requirements(answer, requirements)
        count = [r for r in results if r.requirement.kind == "count"][0]
        self.assertEqual(count.found, 1)
        self.assertGreaterEqual(count.duplicates, 1)

    def test_evidence_is_unknown_without_a_repository(self):
        answer = (
            "## Risks\n\n### 1. Missing error handling\nNo handler is installed.\n"
        )
        requirements = derive_requirements("Identify one reliability risk.", intent="review")
        results = evaluate_requirements(answer, requirements, root=None)
        evidence = [r for r in results if r.requirement.kind == "evidence"]
        if evidence:
            self.assertEqual(evidence[0].status, "unknown")
        check, _ = deliverable_check(results)
        self.assertTrue(check.ok, "an undecidable requirement is not a failure")


class CompletionSemanticsTests(unittest.TestCase):
    def test_evaluation_separates_execution_from_correctness(self):
        evaluation = assess(
            completed=False,
            plan_followed=True,
            tool_calls=3,
            tool_failures=0,
            replans=0,
            tests_passed=None,
            citations_verified=None,
            errors=["final: invented-excerpt"],
            evidence_status="invalid",
            deliverables_status="unsatisfied",
            failure_reasons=("invented-excerpt:agent/demo.py",),
            outcome="failed",
        )
        record = evaluation.as_dict()
        self.assertFalse(record["task_completed"])
        self.assertTrue(record["execution_completed"])
        self.assertEqual(record["evidence_valid"], False)
        self.assertEqual(record["deliverables_satisfied"], False)
        self.assertEqual(record["outcome"], "failed")
        self.assertEqual(record["correctness"], "failed")
        self.assertIn("invented-excerpt:agent/demo.py", record["failure_reasons"])
        for key in (
            "execution_completed",
            "plan_completed",
            "verification_completed",
            "evidence_valid",
            "deliverables_satisfied",
            "correctness",
            "outcome",
            "failure_reasons",
            "repair",
        ):
            self.assertIn(key, record)

    def test_verified_is_the_only_successful_outcome(self):
        verified = assess(
            completed=True, plan_followed=True, tool_calls=1, tool_failures=0,
            replans=0, tests_passed=None, citations_verified=None, errors=[],
        )
        self.assertTrue(verified.task_completed)
        self.assertEqual(verified.outcome, "verified")
        self.assertEqual(verified.correctness, "verified")
        unverified = assess(
            completed=True, plan_followed=True, tool_calls=1, tool_failures=0,
            replans=0, tests_passed=None, citations_verified=None, errors=[],
            evidence_status="unverifiable",
        )
        self.assertFalse(unverified.task_completed)
        self.assertEqual(unverified.outcome, "unverified")

    def test_a_fabricated_answer_is_not_a_completed_task(self):
        temp, root = fake_repo(
            {"agent/demo.py": "LIMIT = 8\n\n\ndef helper(x):\n    return x\n"}
        )
        try:
            answer = "```python\n# agent/demo.py\ndef invented(x):\n    return x\n```"
            report, summary = final_report(
                answer,
                goal="Summarise this project for a new reader.",
                codebase=CodebaseMap(root),
                root=root,
            )
            self.assertFalse(report.ok)
            self.assertEqual(summary["outcome"], "failed")
            self.assertEqual(summary["evidence_status"], "invalid")
            self.assertTrue(
                any(
                    code.startswith("invented-symbol")
                    for code in summary["failure_reasons"]
                )
            )
        finally:
            temp.cleanup()

    def test_a_source_backed_answer_is_verified(self):
        temp, root = fake_repo(
            {"agent/demo.py": "LIMIT = 8\n\n\ndef helper(x):\n    return x\n"}
        )
        try:
            report, summary = final_report(
                "`helper` is defined at `agent/demo.py:4`.",
                goal="Summarise this project for a new reader.",
                codebase=CodebaseMap(root),
                root=root,
            )
            self.assertTrue(report.ok, report.summary())
            self.assertEqual(summary["outcome"], "verified")
        finally:
            temp.cleanup()

    def test_structural_checks_cannot_turn_a_missing_deliverable_into_a_pass(self):
        temp, root = fake_repo({"agent/demo.py": "LIMIT = 8\n"})
        try:
            answer = (
                "## Architecture\n\nThe project is small and readable. It has one "
                "module and a short test suite. The code is easy to follow and each "
                "function has a clear purpose. A reader can start at the entry point "
                "and follow the calls from there without any special knowledge.\n\n"
                "## Summary\n\nThe design is simple and consistent.\n"
            )
            report, summary = final_report(
                answer, goal=RISK_GOAL, codebase=CodebaseMap(root),
                root=root, intent="review",
            )
            self.assertFalse(report.ok)
            self.assertEqual(summary["deliverables_status"], "unsatisfied")
            self.assertIn("missing-deliverable", " ".join(summary["failure_reasons"]))
        finally:
            temp.cleanup()

    def test_a_non_repairable_failure_does_not_request_a_repair(self):
        check, diagnostics = check_conclusive_claims(
            "The retriever in `agent/demo.py` guarantees that the code is correct.",
            intent="general",
            anchored=True,
        )
        from agent.harness.verify import Check, VerificationReport

        report = VerificationReport((check,), diagnostics)
        decision = quality_gate(report, retries_remaining=1)
        self.assertFalse(decision.retry)
        self.assertFalse(decision.repairable)
        self.assertTrue(report.ok, "an unverifiable conclusion is not a hard failure")


class HarnessIntegrationTests(unittest.TestCase):
    def test_a_fabricated_final_answer_is_recorded_as_a_failed_task(self):
        temp, root = fake_repo(
            {"agent/demo.py": "LIMIT = 8\n\n\ndef helper(x):\n    return x\n"}
        )
        try:
            answer = "```python\n# agent/demo.py\ndef invented(x):\n    return x\n```"
            harness, _ = make_harness(root, [json.dumps({"final": answer})])
            result = harness.run("Summarise this project for a new reader.")
            self.assertFalse(result.completed)
            self.assertEqual(result.evaluation.outcome, "failed")
            self.assertFalse(result.evaluation.evidence_valid)
            self.assertTrue(result.evaluation.failure_reasons)
            self.assertIn("diagnostics", result.evaluation.as_dict())
            registry = json.dumps((result.evidence or {}).get("registry", {}))
            self.assertNotIn("LIMIT = 8", registry)
            self.assertIn("entries", registry)
        finally:
            temp.cleanup()

    def test_a_source_backed_final_answer_is_completed(self):
        temp, root = fake_repo(
            {"agent/demo.py": "LIMIT = 8\n\n\ndef helper(x):\n    return x\n"}
        )
        try:
            answer = "`helper` is defined at `agent/demo.py:4`."
            harness, _ = make_harness(root, [json.dumps({"final": answer})])
            result = harness.run("Summarise this project for a new reader.")
            self.assertTrue(result.completed, result.verification.summary())
            self.assertEqual(result.evaluation.outcome, "verified")
            registry = (result.evidence or {})["registry"]
            self.assertGreaterEqual(registry["entries"], 1)
            self.assertEqual(registry["untrusted"], 0)
        finally:
            temp.cleanup()

    def test_repair_runs_at_most_once_and_is_recorded(self):
        temp, root = fake_repo(
            {"agent/demo.py": "LIMIT = 8\n\n\ndef helper(x):\n    return x\n"}
        )
        try:
            answer = "```python\n# agent/demo.py\ndef invented(x):\n    return x\n```"
            harness, client = make_harness(
                root,
                [json.dumps({"final": answer})],
                config=HarnessConfig(
                    synthesise=True, run_tests=False, max_steps=2
                ),
            )
            result = harness.run("Summarise this project for a new reader.")
            repair = result.evaluation.repair
            self.assertTrue(repair["eligible"])
            self.assertTrue(repair["attempted"])
            self.assertTrue(repair["invoked"])
            self.assertFalse(result.completed)
            self.assertLessEqual(client.calls, 6)
        finally:
            temp.cleanup()

    def test_existing_form_checks_still_reject_broken_python(self):
        self.assertFalse(verify_answer("```python\ndef broken(:\n```").ok)


class AdversarialSuiteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codebase = CodebaseMap(ROOT)
        cls.cases = load_cases(CASES)

    def test_the_dataset_is_large_labelled_and_held_out(self):
        self.assertGreaterEqual(len(self.cases), 60)
        heldout = [case for case in self.cases if case.split == "heldout"]
        self.assertGreaterEqual(len(heldout), 20)
        expectations = {case.expect for case in self.cases}
        self.assertEqual(expectations, {"accept", "reject", "unverified"})
        groups = {case.group for case in self.cases}
        self.assertGreaterEqual(len(groups), 6)

    def test_every_label_matches_including_the_held_out_half(self):
        for split in ("all", "dev", "heldout"):
            with self.subTest(split=split):
                record = evaluate(self.cases, ROOT, split=split)
                self.assertEqual(
                    record["failures"], [], json.dumps(record["failures"][:3])
                )

    def test_every_fixture_citation_resolves_against_this_tree(self):
        pattern = re.compile(r"([\w./-]+\.(?:py|json|md)):(\d+)(?:-(\d+))?")
        for case in self.cases:
            for path, start, end in pattern.findall(case.answer):
                with self.subTest(case=case.id, path=path):
                    target = ROOT / path
                    if not target.is_file():
                        self.assertIn(
                            path,
                            {
                                "agent/nonexistent.py",
                                "agent/harness/verification.py",
                            },
                            f"{case.id} cites a missing file",
                        )
                        continue
                    total = len(target.read_text(encoding="utf-8").splitlines())
                    start, end = int(start), int(end or start)
                    if start > total:
                        self.assertIn(case.id, {"neg-invalid-range-large",
                                                "neg-invalid-range-tools"})
                        continue
                    if start > end:
                        self.assertEqual(case.id, "neg-invalid-range-reversed")
                        continue
                    self.assertLessEqual(end, total, f"{case.id} range is invalid")

    def test_metrics_report_both_error_directions(self):
        record = evaluate(self.cases, ROOT, split="all")
        for key in (
            "fabrication_detection_recall",
            "fabrication_detection_precision",
            "citation_validation_accuracy",
            "excerpt_verification_accuracy",
            "deliverable_detection_accuracy",
            "false_acceptance_rate",
            "false_rejection_rate",
            "unverifiable_claim_rate",
            "verification_coverage",
            "verification_latency_ms",
            "confusion_matrix",
        ):
            self.assertIn(key, record)
        self.assertNotIn("accuracy", record)
        self.assertEqual(record["false_acceptance_rate"], 0.0)
        self.assertEqual(record["false_rejection_rate"], 0.0)

    def test_a_synthetic_failure_moves_the_confusion_matrix(self):
        positive = next(case for case in self.cases if case.expect == "accept")
        results = [run_case(positive, ROOT, self.codebase)]
        before = metrics(results)
        self.assertEqual(before["false_rejection_rate"], 0.0)
        results[0].outcome = "reject"
        results[0].matched = False
        after = metrics(results)
        self.assertEqual(after["confusion_matrix"]["accept"]["reject"], 1)
        self.assertEqual(after["false_rejection_rate"], 1.0)


class FrozenPhase1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.codebase = CodebaseMap(ROOT)

    def test_the_frozen_legacy_path_reproduces_the_recorded_verdicts(self):
        comparison = compare_phase1(PHASE1, ROOT, self.codebase)
        self.assertEqual(comparison["summary"]["runs"], 6)
        self.assertEqual(comparison["summary"]["legacy_reproduces_recorded"], 6)
        for row in comparison["runs"]:
            with self.subTest(run=row["run"]):
                record = json.loads(Path(row["artifact"]).read_text(encoding="utf-8"))
                ok, _failures = legacy_final_report(
                    record["goal"], record["answer"], self.codebase
                )
                self.assertEqual(ok, row["recorded_verification_ok"])

    def test_no_fabricated_phase1_answer_is_completed_by_the_new_verifier(self):
        comparison = compare_phase1(PHASE1, ROOT, self.codebase)
        summary = comparison["summary"]
        self.assertEqual(summary["fabricated_runs"], 5)
        self.assertEqual(summary["false_completions_legacy"], 3)
        self.assertEqual(summary["false_completions_new"], 0)
        self.assertEqual(summary["fabricated_evidence_detected_by_new"], 5)
        for row in comparison["runs"]:
            with self.subTest(run=row["run"]):
                self.assertFalse(row["new_ok"])
                self.assertTrue(row["new_failure_reasons"])


if __name__ == "__main__":
    unittest.main()
