# Phase 2 — Evidence-Grounded Verification and False Completion Prevention

Phase 2 makes the harness able to tell a verified answer from a well-formed one.
The verifier now records the evidence a run had, checks that a citation resolves
to it, compares a quoted excerpt with the file it names, counts the requested
deliverables, and reports a task as completed only when those checks pass.
Applied to the six frozen Phase 1 answers, the new verifier rejects every
answer that was independently labelled as fabricated; the Phase 1 verifier had
accepted three of them.

Nothing is committed. `make test` → **539 tests, OK** (479 pre-existing + 60
new). The six frozen answers are unchanged; the model, routing, planning,
synthesis prompt, retrieval and context budgets are unchanged.

---

## 1. Task 0 — preflight and checkpoint

### 1.1 Working tree

The repository was clean at `e763564 repo evidence integration` when this phase
started. Phase 1 is therefore committed by you, not a dirty tree; the Phase 0
checkpoint `e7481b9` is intact and untouched. All Phase 2 work is uncommitted on
top of `e763564`:

| State | Files |
|---|---|
| Modified | `Makefile`, `agent/harness/__init__.py`, `agent/harness/evaluation.py`, `agent/harness/harness.py`, `agent/harness/registry.py`, `agent/harness/verify.py`, `agent/repo_index.py` |
| Added | `agent/source_policy.py`, `agent/harness/evidence.py`, `agent/harness/claims.py`, `agent/harness/requirements.py`, `agent/verification_evals.py`, `tests/test_verification_evidence.py`, `evals/verification_cases.json`, `benchmark_results/phase2/`, `PHASE_2_REPORT.md` |

### 1.2 Baseline configuration (exact)

| Item | Value |
|---|---|
| Repository commit | `e763564` (`repo evidence integration`), branch `master`, clean |
| Model weights | `models/gguf/qwen2.5-coder-3b-instruct-q4_k_m.gguf` |
| Quantization | `Q4_K - Medium` (host `meta.ftype`) |
| Server | `llama-server`, `--n-gpu-layers 99 --ctx-size 8192 --parallel 1`, served window 8192, declared 32768 |
| Harness decoding | temperature 0.2, seed unset (`null`), `max_tokens` 700 |
| Harness budgets | `max_steps` 8, `max_replans` 1, `--no-tests`, derived context budget |
| Harness index | `state/index.sqlite3`, revision `e7481b95`, 2748 chunks / 2193 symbols / 81 files |
| Measurement index | `state/index-measure.sqlite3` from `state/corpus-head` (`d049a593`), 1405 chunks / 1189 symbols |
| Frozen answers | `benchmark_results/phase1/{indexed,unindexed}/run{1,2,3}.json` + `summary.json` |
| Preserved contamination runs | `benchmark_results/phase1/indexed-artifacts-included/` |

The inference server was **not running** during this phase
(`127.0.0.1:8080/health` refused), so no new generation was measured. §8 says
what that leaves unproven.

### 1.3 Phase 1 changes that reached outside their stated scope

I reviewed the Phase 1 commit against its report. Two changes are wider than
"make evidence reach the harness" and are recorded here rather than reverted:

1. **`RepoIndex.stale_reason()` semantics changed for every caller.** Phase 1
   added per-file digests, so an edited working tree now reports stale where it
   previously reported clean. It is a real fix (Phase 1 §2.5) but it changes
   CLI warnings and any reader that treated "no warning" as a guarantee.
2. **`Harness.__init__` now raises `ValueError` for a retriever built for a
   different root.** Previously such an index was accepted silently. Library
   callers that reused one index across roots now fail fast instead of citing
   another tree.

Neither changes routing, the plan templates, the synthesis prompt, the
verification rules, memory behaviour or any benchmark expectation. Phase 1's
`KnowledgeIndex.context_items` also began returning excerpts beside AST records,
which is the point of the phase but does change prompt content for every caller
that passes a retriever.

One inconsistency inside Phase 1 became Task 2's starting point:
`make harness-index` excluded `benchmark_results/*` by hand, while
`make index-measure` (the frozen measurement index) did not. The same artifact
contamination was therefore still possible in the chat benchmark.

---

## 2. What changed, and why

### 2.1 Task 1 — evidence registry (`agent/harness/evidence.py`)

`EvidenceRegistry` is created once per run. It registers entries from the four
sources the harness already has, plus external research sources:

| Source | `origin` | Trust | Note |
|---|---|---|---|
| Indexed excerpt (`ContextItem.origin == "index"`) | `index` | authoritative | path, span, digest, revision |
| Direct `read_file` result | `file` | authoritative | span parsed from the tool header |
| AST symbol record | `ast` | **derived** | "symbol summary, not implementation" |
| Tool execution result | `tool` / `index` / `ast` | derived | digest of the output, never its body |
| Research source | `external` | derived | URL reference |
| Memory recall (previous answer) | `memory` | **untrusted** | cannot be quoted back as source |

Each entry carries a stable id (`E1`, `E2`, …), a reference (`path:start-end`),
a SHA-256 digest of the exact span, the index revision, the symbols known at the
span, a source class from the policy, a trust class and a validation status
(`verified`, `stale`, `invalid`, `unavailable`). Registering the same span twice
returns the same id; `resolve("E2")` and `resolve("agent/tools.py:28-30")` reach
the same entry. No source body is stored: the summary records ids, classes and
counts only, so telemetry stays free of source content.

An AST record deliberately cannot validate a claim about behaviour: it is
`derived`, and `authoritative` is false. Generated output is `untrusted` and
`authoritative` is false, which is what stops a benchmark result from confirming
the claim it recorded.

### 2.2 Task 2 — contamination policy (`agent/source_policy.py`, `agent/repo_index.py`)

`classify_source(path)` assigns one of `source`, `documentation`, `test`,
`generated`, `runtime`, `unknown`, without reading file content.
`ContaminationPolicy` decides inclusion, with `exclude_generated`,
`exclude_runtime`, a pattern list and per-path `allow` overrides. `RepoIndex`
applies it during the same walk that chunks files, records the policy and up to
200 excluded paths in `index_meta`, and exposes `policy_record()`. The CLI adds
`--include-generated`; `make harness-index-status` prints the excluded count.

The Phase 1 ranking defect now has a regression test: a temporary repository
with a `benchmark_results/run.json` containing the whole question vocabulary and
an `agent/store.py` that answers it. The default index returns the module and
not the artifact; `exclude_generated=False` returns the artifact too.

Project documentation is not excluded: `README.md`, `docs/guide.md` and
`*.md`/`*.rst` remain `documentation` and stay indexed.

### 2.3 Task 3 — citation verification (`agent/harness/claims.py`)

`check_source_citations` validates every `path:line` and every backticked
repository path:

* file existence;
* workspace containment (a path with `..` is `outside-workspace`);
* line range validity;
* evidence-id resolution through the run registry;
* digest consistency (a registered entry whose content changed is `stale-source`);
* source class (a citation into `benchmark_results/` or `state/` is
  `contaminated-source`).

Existence is separated from relevance: a sentence that claims a symbol is
*defined at* a location is checked against that span. `RepoIndex is defined at
agent/chat.py:1-5` is `irrelevant-citation` because the file is real, the range
is valid, and the symbol is not there. Invalid or unresolved citations are never
accepted silently: the check fails and the diagnostic names the claim, the
location, what the file actually contains, and whether a rewrite could fix it.

### 2.4 Task 4 — excerpt verification

A fenced block is treated as a repository excerpt only when it names a file: a
leading `# path` line, optionally with `:start-end`. The claimed lines are
compared with the file after documented normalisation (trailing whitespace,
leading/trailing blank lines, collapsed blank runs). An explicit omission marker
(`...`, `[...]`) splits the excerpt into segments that must match in order.

Distinctions that matter:

* a fence with no file claim is illustrative or proposed code and is not checked
  as an excerpt;
* a fence introduced by proposal wording ("proposed", "a possible
  implementation", "for example") is not an excerpt even when it names a target
  file, so a legitimate proposed change is not rejected;
* an invented `def`/`class` in a claimed block is `invented-symbol`; a real name
  with an invented body is `invented-excerpt`; a constant quoted with the wrong
  value is `incorrect-constant-value`; a constant that does not exist is
  `invented-constant`;
* a claimed block from a generated file is `contaminated-source`.

### 2.5 Task 5 — symbol and factual claims

`check_repository_claims` extends the existing call/signature check with:

* backticked symbols tied to a repository path in the same sentence;
* constants stated in prose with a value;
* imports attributed to a repository file, in prose or in a claimed fence;
* external modules (stdlib and a small named list) and Python builtins are not
  project claims;
* symbols already defined in the fence itself are proposals, not hallucinations.

`check_conclusive_claims` reports absolute conclusions ("guarantees", "proves",
"always", "fully secure") about security or reliability as **unverifiable** when
no citation or test result supports them. That is a separate status from
"wrong": it never marks a claim as deterministically proven, and it does not
fail the answer on its own.

### 2.6 Task 6 — deliverables (`agent/harness/requirements.py`)

`derive_requirements(goal)` reads counts ("identify three reliability risks"),
evidence requests ("provide evidence from the source code") and analysis
requests out of the request. No benchmark prompt is hardcoded; the Phase 1 goal
yields `count:risk=3` and `evidence:risk=3`, and "List two security concerns and
cite the source code" yields `count:concern=2` and `evidence:concern=2`.

Items are counted from headings, numbered list entries or sentences, and
near-duplicates (token Jaccard ≥ 0.7) are counted once, so three paraphrases of
one risk are one risk. A section heading with one subsection per item counts the
subsections. Evidence per item means a resolvable line reference, a project
symbol defined in the named file, or a matching excerpt — a bare mention of an
existing file is not evidence.

When no repository is available, an evidence requirement is `unknown`, not
`unsatisfied`; an ordinary request with no count, no evidence and no analysis
produces no requirements at all, so chat behaviour is unchanged.

### 2.7 Task 7 — completion semantics (`agent/harness/evaluation.py`)

The evaluation record now separates execution from correctness and keeps
`task_completed` as the user-visible flag:

| Field | Meaning |
|---|---|
| `execution_completed` | the run produced an answer without crashing |
| `plan_completed` | every plan step finished (unchanged `plan_followed`) |
| `verification_completed` | the final checks ran |
| `evidence_valid` | `True` / `False` / `None` (nothing to check) |
| `deliverables_satisfied` | `True` / `False` / `None` (not requested) |
| `correctness` | `verified` / `unverified` / `failed` |
| `outcome` | `verified` / `partially_completed` / `unverified` / `failed` |
| `failure_reasons` | stable codes, e.g. `invented-symbol:agent/chat.py` |
| `diagnostics` | claim, location, actual, missing, status, repairable |
| `repair` | eligible, attempted, invoked, accepted, blocked_reason |

`task_completed` is true only for `outcome == "verified"`. A successful tool
call, a plan that ran to the end, and a well-formed answer are each not enough.
A final answer that is still the step-protocol JSON object is now a
`protocol-leak` failure (Phase 1's B1 shipped one).

### 2.8 Task 8 — verification feedback

Every claim-level failure is a `Diagnostic` with `category`, `claim`,
`claimed_location`, `actual`, `missing`, `status` and `repairable`. It is
returned in `verification.report.diagnostics`, in the evaluation record and in
`--json`. `quality_gate` asks for a repair only when the failure is repairable
and a repair is budgeted; the loop remains one attempt. `Evaluation.repair`
records whether a failure was eligible, whether the existing repair path was
invoked, whether the rewrite was accepted and, if not, why. No repair algorithm
or synthesis prompt was redesigned.

### 2.9 Tasks 9–11 — verification suite and metrics

`evals/verification_cases.json` holds **62 independently labelled cases**
(38 dev, 24 held out) over seven groups: positive (19), citation (12),
deliverable (9), excerpt (9), symbol (6), semantic (4), contamination (3).
Expected verdicts are `accept` (21), `reject` (37) and `unverified` (4). The
labels were written by reading each answer and the repository. The verifier
never reads the fixture file; `agent/verification_evals.py` compares its verdict
with the label.

Case coverage includes every category the phase asked for: fabricated excerpts,
invented functions, invented constant values, invalid paths, invalid line
ranges, existing-but-irrelevant citations, stale citations, generated-artifact
contamination, missing risks, repeated risks as distinct risks, long answers
with no deliverable, correct short answers, legitimate illustrative code,
legitimate proposed implementations (including a proposed new file and a
proposed import), external library calls, Python builtins, valid source-backed
answers, valid evidence-based inferences, unsupported semantic conclusions and
appropriately qualified claims.

---

## 3. Verification architecture and data flow

```
retrieval / read_file / AST / tools / research
        │
        ├── ContextItem(origin, reference, path, span)
        ▼
EvidenceRegistry  ── evidence id, origin, path, span, digest, revision,
        │             symbols, source class, trust, status
        ▼
Final answer ──▶ claims.evidence_checks
        │           ├── source-citations   (exists, inside, range, fresh, class)
        │           ├── source-excerpts    (match, omissions, constants, symbols)
        │           ├── repository-claims  (symbols, imports, constant values)
        │           └── conclusive-claims  (unverifiable, never proven)
        ├──▶ requirements.derive/evaluate + deliverable_check
        ▼
verify.final_report  ──▶ VerificationReport(checks, diagnostics) + summary
        │                 outcome, evidence_status, deliverables_status,
        │                 failure_reasons, requirements
        ▼
evaluation.assess  ──▶ Evaluation(execution, plan, verification, evidence,
        │              deliverables, correctness, outcome, repair)
        ▼
quality_gate ──▶ at most one repair ──▶ re-verify ──▶ Evaluation/TaskManager
        ▼
CLI / web app / SQLite / JSONL trace / benchmark_results/phase2
```

One function, `verify.final_report`, is the decision path for both the harness
and the offline evaluator. The Phase 1 comparison uses a frozen copy of the old
checks (`verification_evals.legacy_final_report`), so the before/after difference
is a difference in verification, not in generation.

---

## 4. Regression results

`python3 -m unittest discover -s tests` → **Ran 539 tests, OK** (50.8 s).

* 479 pre-existing tests pass unchanged; no test was weakened and no expectation
  was edited.
* 60 new tests in `tests/test_verification_evidence.py` cover: source classes
  and the policy, the artifact-ranking regression, policy observability, the
  evidence registry (ids, dedupe, digests, staleness, trust, tool results, no
  source body in telemetry), citation validation (missing, outside, range,
  irrelevant, stale, contaminated), excerpt verification (exact, whitespace,
  omission, invented function, invented body, invented constant, wrong constant,
  proposal, illustrative, generated), symbol claims (invented, imports,
  external, builtins, constant value, unverifiable conclusion), requirement
  derivation and evaluation, completion semantics, repair eligibility, the
  harness end to end, the adversarial suite (all splits), the metrics and the
  frozen comparison.

Three verifier defects were found by these tests and fixed before the suite was
recorded:

1. `check_code_symbols` resolved `requests.get(...)` to the project's
   `TaskManager.get`, so a legitimate external-library example was rejected as a
   bad project call. Calls on names imported from outside the project are no
   longer resolved against project symbols.
2. A sentence-initial capital in a goal ("Check this answer …") anchored on the
   `Check` dataclass and forced the answer to name it. Only snake_case, dotted,
   ALL_CAPS and CamelCase tokens are now treated as named symbols.
3. An excerpt that quoted only the opening line of a multi-line constant
   (`RETRIEVAL_HEADER = (`) was read as a constant value claim. Only one-line
   literal values are compared.

---

## 5. Frozen-answer before/after comparison

Both verifiers graded exactly the same six recorded answers.
`benchmark_results/phase2/frozen-comparison.json`.

The frozen legacy path reproduces the recorded `task_completed` of all six runs
(6/6), so the comparison is faithful to what Phase 1 did.

| Run | Independently fabricated | Phase 1 verifier | New verifier | New outcome |
|---|---|---|---|---|
| unindexed/run1 | yes | not completed | not completed | partially_completed |
| unindexed/run2 | yes | not completed | not completed | failed |
| unindexed/run3 | yes | **completed** | not completed | failed |
| indexed/run1 | yes | **completed** | not completed | failed |
| indexed/run2 | yes | **completed** | not completed | failed |
| indexed/run3 | no | not completed | not completed | partially_completed |

* Fabricated runs: **5**. Detected as evidence-invalid by the new verifier:
  **5/5**.
* False completions: Phase 1 **3**, Phase 2 **0**.
* Completions in total: Phase 1 3, Phase 2 0. No frozen answer is a verified
  answer; every run is missing deliverables and/or contains unsupported claims.

Failure classes by run:

| Run | Categories reported |
|---|---|
| unindexed/run1 | invented-import (`requests`), missing-evidence, grounded-claims, completeness |
| unindexed/run2 | invented-symbol (`coding_agent`), invented-import (`coding_agent`, `config`), missing deliverable + evidence |
| unindexed/run3 | invented-symbol (`send_message`, `test_send_message`, `test_config`) in `agent/chat.py`, missing deliverable + evidence |
| indexed/run1 | invented-symbol (`handle_context_items`, `deliver_evidence`, `manage_research_pipeline`) in three real files |
| indexed/run2 | invented-excerpt plus incorrect constant values (`DIAGRAM_BOX_LIMIT`, `DIAGRAM_DETAIL_BOX_LIMIT`, `DIAGRAM_TYPES`) in `agent/chat.py` |
| indexed/run3 | missing-evidence, missing deliverable, grounded-claims |

These are the exact defects the Phase 1 report named as verification false
positives (§6.5.1). They are now detected deterministically and named.

---

## 6. Adversarial and held-out results

`benchmark_results/phase2/adversarial-all.json`,
`adversarial-heldout.json`, `summary.json`.

Confusion matrix (expected → actual), all 62 cases:

| expected | accept | reject | unverified |
|---|---|---|---|
| accept (21) | 21 | 0 | 0 |
| reject (37) | 0 | 37 | 0 |
| unverified (4) | 0 | 0 | 4 |

| Metric | All (62) | Held out (24) |
|---|---|---|
| Fabrication detection recall | 1.0 | 1.0 |
| Fabrication detection precision | 1.0 | 1.0 |
| Citation validation accuracy | 1.0 | 1.0 |
| Excerpt verification accuracy | 1.0 | 1.0 |
| Deliverable detection accuracy | 1.0 | 1.0 |
| Contamination detection accuracy | 1.0 | 1.0 |
| False acceptance rate | 0.0 | 0.0 |
| False rejection rate | 0.0 | 0.0 |
| Acceptance rate on valid answers | 1.0 | 1.0 |
| Unverifiable claim rate | 0.0877 | 0.1429 |
| Verification coverage | 0.6613 | 0.625 |
| Latency mean / p50 / p95 (ms) | 3.0 / 1.3 / 10.6 | 3.6 / 1.4 / 15.1 |

Per group (all 62): positive 19/19, citation 12/12, deliverable 9/9, excerpt
9/9, symbol 6/6, contamination 3/3, semantic 4/4.

Deterministic claim checks decided 30 cases (citation, excerpt, symbol).
Semantic inference assessment covers 4 cases and reports all 4 as unverified,
never as proven. The two measures are reported separately on purpose.

`verification_coverage` is the share of cases where the verifier made a
claim-level decision (it resolved, matched, verified or rejected something). It
is 0.66 because a well-formed positive answer that makes no repository claim has
nothing to decide; that is coverage, not accuracy.

Verification latency here is in-process only, with no model call and no network.
It adds about 1–11 ms to a run, well inside the phase's latency constraint.

---

## 7. Live evaluation (Task 11, third part): not run

The inference server was not available (`127.0.0.1:8080/health` refused), so no
live execution was attempted and no generated answer was produced in this phase.
That means this phase **does not measure** answer-quality change, the effect of
the stricter verifier on model behaviour, or repair behaviour under a real
repair prompt. It measures detection and false-completion prevention only.

The exact command, which writes five runs per configuration to
`benchmark_results/phase2/live/`, is:

```bash
# start the server first (4 GB VRAM):
llama-server --model models/gguf/qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 --alias qwen2.5-coder-3b \
  --n-gpu-layers 99 --ctx-size 8192 --parallel 1
make harness-index
make phase2-live
```

Each run keeps the existing harness defaults (temperature 0.2, no seed,
`max_tokens` 700, `max_steps` 8, `max_replans` 1, no tests), the existing
retrieval and routing, and its own empty memory database. The answers must be
graded by hand against the repository; the harness's own verdict is not a
correctness label.

---

## 8. Failure classification and remaining limitations

**What is deterministic and measured.** Citation existence, containment, range,
freshness and source class; excerpt match with documented normalisation;
invented functions, constants and imports; requested counts and required
evidence; completion semantics and repair eligibility.

**What is heuristic and reported as such.** Semantic conclusions (absolute
wording plus a reliability or security term) are marked `unverifiable`, not
wrong. Their recall on overclaims is unknown: the check only fires on explicit
absolutes in a review-type or repository-anchored answer.

**Known limitations.**

1. **No live runs.** No claim is made that the stricter verifier improves answer
   correctness. It rejects more incorrect answers; it does not make the model
   smarter.
2. **The labels are mine.** 62 cases with 24 held out is a small set, authored by
   the same person who wrote the verifier. It is independent of the verifier's
   code and decisions, but it is not an external annotation.
3. **`grounded-claims` still misfires.** The Phase 1 absence check matched
   `tests/test_architecture.py:110` for the research goal and rejected
   unindexed/run1 on that basis. It is left unchanged (redesigning semantic
   absence checks is out of scope), so one of the six rejections names a reason
   that is not the real defect. The fabricated-evidence rejections are separate
   and correct.
4. **Excerpt verification is strict.** A paraphrase that carries a `# path`
   claim is rejected as an invented excerpt. Answers must mark paraphrase as
   paraphrase, or proposal as proposal ("proposed", "for example"). This is
   intended, but a polite model that labels a paraphrase as a quote will fail.
5. **The proposal exemption is a heuristic.** A fence preceded by proposal
   wording is not checked as a quote. An answer that prefixes "for example" to an
   invented quote would be treated as a proposal. It would still not be quoted
   as verified evidence, but it would not be rejected either.
6. **Constants are compared one line at a time.** A multi-line constant is
   checked by excerpt text, not by value.
7. **Stale detection needs registered evidence.** Without a registry entry, a
   citation to moved lines is caught by invented-excerpt or irrelevant-citation,
   not by `stale-source`.
8. **Coverage is partial by design.** 0.66 of the suite made a claim-level
   decision; a general prose answer is not verified against the repository
   because it makes no repository claim. `outcome` says `verified` for such an
   answer only when the applicable checks pass, which is not a claim about the
   world.
9. **Frozen answers are single-run samples.** Five fabricated runs are five
   observations from one 3B model, one commit and three runs per configuration.
10. **Latency is in-process.** It excludes any model or tool time and does not
    describe end-to-end run time.
11. **The measurement index is unchanged.** `state/index-measure.sqlite3` was not
    rebuilt in this phase, so Phase 0's chat score is not re-measured under the
    new policy. Rebuilding it is a measurement change that belongs to a later
    controlled run.

---

## 9. Exact commands to reproduce everything

```bash
# full regression suite (539 tests, no model, no network)
make test

# adversarial suite, every split, with labels read from evals/
make verify-suite
make verify-heldout

# frozen Phase 1 answers: legacy vs new verifier, same answers
make verify-frozen

# all three, and the machine-readable summary inputs
make verify-all

# direct invocation, with the case-file minimum enforced
python3 -m agent.verification_evals --split all --min-cases 60 \
  --json benchmark_results/phase2/adversarial-all.json
python3 -m agent.verification_evals --split heldout \
  --json benchmark_results/phase2/adversarial-heldout.json
python3 -m agent.verification_evals --phase1 benchmark_results/phase1 \
  --json benchmark_results/phase2/frozen-comparison.json

# index policy: what is excluded, and why
python3 -m agent.repo_index build --db state/index.sqlite3 --root .
python3 -c "from agent.repo_index import RepoIndex; print(RepoIndex('state/index.sqlite3').policy_record())"
make harness-index-status

# live evaluation (requires llama-server; not run in this phase)
make phase2-live

# harness end to end with the new verification
make harness GOAL="Summarise this project for a new reader."
python3 -m agent.harness --repo-index state/index.sqlite3 --json \
  "Analyze the architecture of this repository, identify three reliability risks, and provide evidence from the source code."
```

Artifacts: `benchmark_results/phase2/summary.json` (baseline, metrics, held-out,
frozen comparison, live status), `adversarial-all.json`,
`adversarial-heldout.json`, `frozen-comparison.json`.

---

## 10. Deliverables checklist

| # | Deliverable | Where |
|---|---|---|
| 1 | Complete implementation | §2, modified/added files in §1.1 |
| 2 | Modified files and rationale | §1.1, §2.1–2.9 |
| 3 | Verification architecture and data flow | §3 |
| 4 | Full regression results | §4 (539 tests, OK) |
| 5 | Independently labelled dataset | `evals/verification_cases.json`, §2.9 |
| 6 | Frozen-answer before/after comparison | §5, `phase2/frozen-comparison.json` |
| 7 | Held-out evaluation results | §6, `phase2/adversarial-heldout.json` |
| 8 | Live evaluation artifacts | not produced (no server), §7 |
| 9 | Failure classification and limitations | §8 |
| 10 | `PHASE_2_REPORT.md` | this file |
| 11 | Exact reproduction commands | §9 |
| 12 | Phase 3 recommendation | §11 |

---

## 11. Recommendation for Phase 3

1. **Run the live comparison first.** Five indexed and five unindexed runs at
   fixed decoding, graded by hand, before any further change. Without it the
   only measured effect of Phase 2 is detection, and the next phase should start
   from a measured answer-quality baseline.
2. **Make retrieval question-specific.** Phase 1 §6.5.5 is untouched: the same
   12–15 chunks are retrieved for every step because the query is the whole goal
   plus the step instruction. Evidence that would support a risk statement
   (`agent/tools.py` confinement, `agent/security.py` policy) is never reached.
3. **Close the two visible synthesis defects.** The protocol leak now fails
   verification, but the synthesis stage still emits it; strip the protocol
   object and continue a truncated answer rather than repairing it afterwards.
4. **Rebuild the measurement index under the new policy** and re-run the chat
   benchmark, so the 27/34 baseline is measured on an index that cannot retrieve
   its own results.
5. **Replace the `grounded-claims` absence check** with the evidence-anchored
   form used here: an absence claim should be checked against a searched
   scope, not a single goal-word hit.
6. **Grow the labelled set** with a second annotator and a larger held-out half
   before treating the 1.0 recall figure as stable; the current set is a strong
   regression fixture, not an estimate of field accuracy.
7. **Only then** consider per-step verification gating and a second retrieval
   pass, which Phase 1 listed and this phase deliberately did not touch.
