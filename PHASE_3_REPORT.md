# Phase 3 — Synthesis, Structured Execution and Protocol Reliability

Phase 3 separates structured execution from the user-facing deliverable. An
intermediate step now returns compact findings instead of a full report. One
synthesis stage writes the answer. The protocol parser recovers a fenced or
reasoning-wrapped object, rejects a truncated or ambiguous one, and never turns
an ambiguous reply into a tool call. A truncated synthesis is continued once,
and a failed answer gets one targeted repair.

Nothing is committed. `make test` → **569 tests, OK** (539 pre-existing + 30
new). The model, routing, retrieval, context budgets and verification policy are
unchanged.

**The live baseline was not run.** No inference server answered on
`127.0.0.1:8080/health` during this phase. The Phase 2 live baseline and the
Phase 3 live comparison are therefore **missing**, not zero. §7 says exactly
what that leaves unmeasured. The protocol suite and the pipeline comparison are
deterministic and do not use a model.

---

## 1. Task 0 — preflight

### 1.1 Working tree

The tree was clean at `ced229f evidence verification/false completion prevention`
(Phase 2 committed by you). Phase 3 work is uncommitted on top of it.

| State | Files |
|---|---|
| Modified | `Makefile`, `agent/agent_loop.py`, `agent/harness/__init__.py`, `agent/harness/harness.py`, `agent/harness/verify.py`, `agent/llm_client.py`, `evals/verification_cases.json`, `benchmark_results/phase2/*.json` |
| Added | `agent/harness/protocol.py`, `agent/harness/findings.py`, `agent/harness/calls.py`, `agent/protocol_evals.py`, `agent/phase3_evals.py`, `evals/protocol_cases.json`, `tests/test_phase3_protocol.py`, `benchmark_results/phase3/`, `PHASE_3_REPORT.md` |

`evals/verification_cases.json` changed only its line numbers for one excerpt
fixture (`agent/harness/verify.py:350-353`). The expected verdict is unchanged;
the excerpt moved because Phase 3 added two checks above `check_citations`.

### 1.2 Baseline configuration (unchanged)

| Item | Value |
|---|---|
| Model weights | `models/gguf/qwen2.5-coder-3b-instruct-q4_k_m.gguf` |
| Quantization | `Q4_K - Medium` |
| Server | `llama-server`, `--n-gpu-layers 99 --ctx-size 8192 --parallel 1` |
| Harness decoding | temperature 0.2, seed unset, `max_tokens` 700 |
| Harness budgets | `max_steps` 8, `max_replans` 1, `--no-tests` |
| Harness index | `state/index.sqlite3`, revision `e7481b95` |
| Frozen answers | `benchmark_results/phase1/{indexed,unindexed}/run{1,2,3}.json` |

### 1.3 Preflight results

* `python3 -m unittest discover -s tests` → **569 tests, OK**.
* `make verify-all` → 62/62 adversarial cases, 0 mismatches; frozen comparison
  still 5 fabricated detected and 3 → 0 false completions.
* `curl http://127.0.0.1:8080/health` → connection refused. No live run was
  attempted and no live result is reported.

### 1.4 Phase 2 review

No Phase 2 regression was found. The two new final checks (`evidence-references`
and `complete-output`) pass on every existing fixture, so the 62-case verdicts
and the frozen comparison are unchanged. Verification latency rose from a mean
of 3.0 ms to about 8 ms because two checks now run on every answer; that is
still well inside the phase's latency constraint.

---

## 2. Task 1 — generation pipeline audit

### 2.1 Before (Phase 2)

```
goal
 └─ classify + deterministic plan                       (no model call)
     └─ for each plan step:
         ├─ retrieve context (index / AST / memory)      (no model call)
         └─ SpecialistRunner -> CodingAgent loop
             ├─ model call: {"tool": ...} or {"final": "<full report>"}
             ├─ tool call -> observation -> model call ...
             └─ step answer = the whole report for that step
     └─ synthesis model call: concatenate every step report, ask for a report
     └─ final checks
     └─ one repair model call: "rewrite the final deliverable"
```

Every step was asked for "the result of this step, complete enough to use".
A 3B model therefore wrote the same material twice: once as a step report and
again in synthesis. The step report was also the only place a protocol object
could leak into the answer.

### 2.2 After (Phase 3)

```
goal
 └─ classify + deterministic plan                       (no model call)
     └─ for each plan step:
         ├─ retrieve context                            (no model call)
         └─ SpecialistRunner -> CodingAgent loop
             ├─ model call: {"tool": ...} or
             │              {"findings": [...], "summary": "..."}
             ├─ tool call -> observation -> model call ...
             └─ FindingStore validates each finding against the evidence registry
     └─ ONE synthesis model call:
         goal + requirements + authoritative evidence ids +
         generated findings + execution results + contradictions
     └─ final checks (including evidence-id and truncation checks)
     └─ at most one targeted repair model call
```

The step protocol still accepts `{"final": ...}` as a legacy compact result, so
existing plan templates, specialists and tests keep working. The prompt asks for
findings, and the parser accepts either.

---

## 3. Tasks 2–8 — what changed and why

### 3.1 Task 2 — execution protocol separated from deliverable (`harness.py`)

* The specialist prompt now asks for compact findings, not a report.
* `_synthesise` is the only stage that writes the user-facing deliverable.
* `synthesise=False` still returns the last step answer, for callers that want
  the old shape.
* A bare JSON object is still a valid final answer when the user asked for JSON:
  `strip_protocol_leak` unwraps only the `final` key, so `{"summary": ...}`
  survives unchanged.

### 3.2 Task 3 — structured findings (`agent/harness/findings.py`)

`Finding` carries a stable id (`F1`), a kind, a claim, evidence ids, source
locations, a status, requirement ids and contradictions. `FindingStore` assigns
ids and validates each finding against the run's `EvidenceRegistry`:

| Finding state | Meaning |
|---|---|
| `supported` | at least one cited evidence id resolves to an authoritative entry |
| `unverified` | no evidence id, or only derived evidence |
| `unsupported` | evidence ids were given but none resolve |

A finding cannot validate itself: the registry holds tool and context evidence,
never findings. Findings are rendered into the synthesis prompt under a separate
"not authoritative facts" heading.

### 3.3 Task 4 — robust protocol handling (`agent/harness/protocol.py`)

`parse_protocol` handles:

* a valid object, a fenced object, and a reasoning-wrapped object;
* unknown fields (ignored) and missing required fields (invalid);
* invalid tool arguments (invalid);
* truncated JSON (invalid, `truncated=True`);
* two competing protocol objects (invalid, `ambiguous=True`);
* plain prose (a final answer unless structured output is required);
* a bare non-protocol object (invalid) versus an object embedded in prose (the
  prose is the answer).

A tool call is returned only when exactly one complete protocol object was
found. `agent_loop.parse_action` now delegates to this parser, so the CLI loop
and the harness agree. `strip_protocol_leak` removes a protocol object that
leaked into a prose deliverable.

### 3.4 Task 5 — output budget and truncation (`llm_client.py`, `harness.py`, `verify.py`)

* `LLMResponse` and `ChatStream` now carry `finish_reason`; `None` means the
  host did not say, which is not the same as `stop`.
* `HarnessConfig.synthesis_max_tokens` gives synthesis its own budget (zero
  means `max_tokens`).
* If synthesis stops with `finish_reason == "length"`, one continuation call is
  made. `merge_continuation` drops paragraphs already present.
* `check_complete_output` fails a truncated answer with category
  `truncated-output`, so a truncated answer is never reported as verified.
* A truncated step reply is an invalid protocol object and is never executed.

### 3.5 Task 6 — evidence-aware synthesis (`harness.py`)

The synthesis prompt has separate blocks for the goal, explicit requirements,
authoritative evidence ids, generated findings, execution results and
contradictions. It says a finding marked unverified or unsupported must be
presented as uncertain. `check_evidence_references` fails an answer that cites
an `E<n>` id the run does not have.

### 3.6 Task 7 — targeted repair (`harness.py`)

The repair prompt now names the failed claim, its category, the claimed
location, the actual value and the missing deliverable, and lists the valid
evidence ids. It asks for a correction, not a new report. The loop stays at one
attempt. `Evaluation.repair` records `before_failures`, `after_failures`,
`improved`, `accepted` and `blocked_reason`. A repair reply that contains the
repair instructions is rejected as `repair prompt leaked into the answer`.

### 3.7 Task 8 — observability (`agent/harness/calls.py`)

`CallLog` records one `ModelCall` per model call: id, stage, requested format,
actual format, prompt and completion tokens, requested maximum, finish reason,
wall time, protocol result, recovery, truncation, continuation and repair. A
field the server did not report is `None`, never `0`; `tokens_unavailable`
counts those calls. The run record and `--json` output include
`model_calls`, `findings` and `truncated`. No source body is logged.

---

## 4. Task 9 — regression and adversarial testing

`python3 -m unittest discover -s tests` → **Ran 569 tests, OK** (54 s).

* 539 pre-existing tests pass unchanged; no test was weakened and no benchmark
  expectation was edited.
* 30 new tests in `tests/test_phase3_protocol.py` cover: valid and invalid
  protocol objects, fenced and reasoning replies, truncated JSON, truncated
  prose, two competing objects, plain prose, findings, unknown evidence ids,
  evidence preservation through synthesis, explicit JSON, protocol leakage,
  bounded continuation, duplicate continuation content, targeted repair,
  repair-prompt leakage, ambiguous tool calls, read-only writes and failed
  outcome propagation.

The tests use scripted clients. No live inference is required.

---

## 5. Task 10 — controlled evaluation

### 5.1 Protocol adversarial suite

`evals/protocol_cases.json` holds **31 hand-labelled cases** (19 dev, 12 held
out) and 4 leak cases. The parser never reads the labels.
`benchmark_results/phase3/protocol-adversarial.json`,
`protocol-heldout.json`.

| Metric | All (31) | Held out (12) |
|---|---|---|
| Protocol accuracy | 1.0 | 1.0 |
| Mismatches | 0 | 0 |
| Unsafe execution (invalid → tool) | 0 | 0 |
| Truncation detected | 4/4 | 1/1 |
| Ambiguity detected | 3/3 | 1/1 |
| Recoveries | 27 | 10 |
| Leak cases correct | 4/4 | 2/2 |

Groups: valid 8/8, fenced 3/3, reasoning 3/3, malformed 5/5, truncated 4/4,
ambiguous 3/3, prose 3/3, findings 2/2.

### 5.2 Scripted pipeline comparison

`benchmark_results/phase3/pipeline-comparison.json`. **This is not a live model
measurement.** The server was unavailable, so replies are scripted and the
correctness of each deliverable is known by construction. Token counts are
estimates from the text, not server usage.

Six tasks: repository explanation, architecture analysis, debugging, code
modification, evidence review and explicit JSON. Four configurations:

| Config | Calls | Prompt tok. | Completion tok. | Verified | Correct | False completion | False rejection | Repairs accepted |
|---|---|---|---|---|---|---|---|---|
| A Phase 2 full report | 21 | 12,821 | 1,613 | 2/6 | 5/6 | 0 | 3 | 0 |
| B single synthesis | 31 | 16,341 | 1,328 | 3/6 | 6/6 | 0 | 3 | 0 |
| C B + protocol recovery | 31 | 16,341 | 1,346 | 3/6 | 6/6 | 0 | 3 | 0 |
| D C + targeted repair | 34 | 17,072 | 1,421 | 3/6 | 6/6 | 0 | 3 | 6/6 |

What the numbers say, and what they do not:

* **Completion tokens fall 18%** (1,613 → 1,328) because a step writes findings,
  not a report. **Total estimated tokens rise 22%** (14,434 → 17,669) because
  synthesis is an extra call with a larger prompt. The change removes duplicate
  report writing; it does not reduce total tokens in this fixture.
* **Correctness is 6/6 in B, C and D**, and 5/6 in A. A fails the explicit-JSON
  task because the step protocol rejects a bare JSON object; the synthesis
  stage preserves it.
* **False completion is 0 in every configuration.**
* **False rejection is 3/6 in every configuration.** The verifier rejects three
  correct scripted answers on requirement or completeness grounds
  (`architecture-analysis`, `evidence-review`, `repository-explanation`). This
  is verifier strictness, not a generation defect, and it is the main remaining
  failure to address.
* **Protocol recovery adds no model call** in C: a fenced reply is still one
  call. It changes the parse result, not the call count.
* **Targeted repair accepted 6/6** in D and did not remove correct content.

### 5.3 Phase 2 verification, re-run

`make verify-all` → 62/62 cases, 0 mismatches. Fabrication recall and precision
1.0, false acceptance 0.0, false rejection 0.0, coverage 0.6613. Frozen
comparison: 5 fabricated answers, legacy false completions 3, new 0. The Phase 2
metrics are unchanged; only latency rose (mean about 8 ms, p50 about 3.4 ms,
p95 about 29 ms).

### 5.4 Live evaluation — not run

The inference server was not available. There is **no** Phase 2 live baseline
and **no** Phase 3 live comparison. No claim is made that Phase 3 improves
answer correctness on the real model. The exact command is in §9.

---

## 6. Independent correctness assessment

The protocol suite is labelled by hand and independent of the parser. The
pipeline comparison's correctness is checked by comparing the final answer with
the known-good deliverable, not by trusting the harness verdict. Both are
deterministic fixtures, not a field measurement. The live correctness of the 3B
model under the new pipeline is unmeasured.

---

## 7. Remaining failure analysis and limitations

1. **No live baseline.** The central Phase 3 question — does one synthesis
   improve real answer quality? — is unanswered. The server must be started and
   the commands in §9 run before that claim can be made.
2. **False rejection of correct answers.** Three of six correct scripted
   deliverables are rejected by requirement or completeness checks. The
   verifier is stricter than the deliverable. This is the clearest regression
   risk of the phase and the first thing to fix.
3. **Total tokens rise in the fixture.** Removing duplicate report writing cuts
   completion tokens but adds a synthesis prompt. A real model may behave
   differently; this is not measured.
4. **Continuation is one attempt.** A second truncation is reported as
   `truncated-output`, not retried.
5. **`finish_reason` depends on the host.** A host that does not report it
   leaves truncation detection to the balanced-fence and completeness checks.
6. **Findings are model-generated.** A finding with authoritative evidence is
   `supported`, but that means the evidence exists, not that the claim is
   correct. The synthesis prompt says so; the verifier does not prove it.
7. **The protocol suite is small and authored here.** 31 cases with 12 held out
   is a regression fixture, not an estimate of field accuracy.
8. **The scripted comparison is not a model measurement.** Its token counts are
   estimates and its answers are fixed.
9. **`grounded-claims` still misfires** on the research goal, as recorded in
   Phase 2. It was not changed.
10. **The measurement index was not rebuilt.** `state/index-measure.sqlite3` is
    unchanged, so the Phase 0 chat score is not re-measured.

---

## 8. Deliverables checklist

| # | Deliverable | Where |
|---|---|---|
| 1 | Complete implementation | §3, modified files in §1.1 |
| 2 | Before-and-after generation architecture | §2 |
| 3 | Modified files and rationale | §1.1, §3 |
| 4 | Full regression results | §4 (569 tests, OK) |
| 5 | Protocol adversarial evaluation | §5.1, `phase3/protocol-adversarial.json` |
| 6 | Phase 2 live baseline artifacts | **missing** (no server), §5.4 |
| 7 | Phase 3 comparative evaluation artifacts | §5.2, `phase3/pipeline-comparison.json` |
| 8 | Per-stage model-call and token metrics | §3.7, `phase3/pipeline-comparison.json` |
| 9 | Independent correctness assessment | §6 |
| 10 | Remaining failure analysis | §7 |
| 11 | `PHASE_3_REPORT.md` | this file |
| 12 | Exact reproduction commands | §9 |
| 13 | Recommendation for Phase 4 | §10 |

---

## 9. Exact reproduction commands

```bash
# full regression suite (569 tests, no model, no network)
make test

# Phase 2 verification, unchanged
make verify-all

# Phase 3 protocol adversarial suite (31 cases, 12 held out)
make protocol-suite
make protocol-heldout

# scripted pipeline comparison (not a live model measurement)
make phase3-eval
make phase3-all

# direct invocation
python3 -m agent.protocol_evals --split all \
  --json benchmark_results/phase3/protocol-adversarial.json
python3 -m agent.protocol_evals --split heldout \
  --json benchmark_results/phase3/protocol-heldout.json
python3 -m agent.phase3_evals \
  --json benchmark_results/phase3/pipeline-comparison.json

# live baseline and comparison (requires llama-server; NOT run in this phase)
llama-server --model models/gguf/qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 --alias qwen2.5-coder-3b \
  --n-gpu-layers 99 --ctx-size 8192 --parallel 1
make harness-index
make phase2-live
```

Artifacts: `benchmark_results/phase3/summary.json`,
`protocol-adversarial.json`, `protocol-heldout.json`,
`pipeline-comparison.json`.

---

## 10. Recommendation for Phase 4

1. **Run the live baseline first.** Start `llama-server`, run `make phase2-live`
   and a Phase 3 live comparison on the same six tasks, and grade the answers by
   hand. Without it, the effect of one synthesis on real answer quality is
   unknown.
2. **Fix the false rejections.** Three of six correct scripted answers were
   rejected. Separate "the deliverable is missing" from "the answer is shorter
   than a word floor", and re-check the requirement derivation on the
   architecture and evidence-review tasks.
3. **Measure real token and latency changes.** The scripted comparison cannot
   show whether one synthesis is cheaper end to end. Record server usage per
   stage on the live run.
4. **Test continuation on the real model.** The one-attempt continuation is
   deterministic in tests; its real truncation rate is unmeasured.
5. **Grow the protocol suite** with a second annotator and more held-out cases
   before treating 1.0 accuracy as stable.
6. **Only then** consider per-step verification gating and a second retrieval
   pass. Neither was touched in this phase.
