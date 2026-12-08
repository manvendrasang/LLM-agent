# Phase 0 — Benchmark Integrity and Re-baselining

Status: **complete**. Phase 1 has not been started.

The goal of this phase was to make the benchmark able to measure what it claims
to measure, and to leave a reproducible baseline behind. No model, harness,
intent-routing, synthesis, memory or semantic-verification behaviour was
changed.

## 1. Environment

| Item | Value |
| --- | --- |
| Repository commit | `d049a593` (`benchmark runs`), working tree dirty with this phase's edits |
| Measurement snapshot | `state/corpus-head`, exported from `HEAD` by `make snapshot` |
| Index | `state/index-measure.sqlite3`, revision `d049a593`, 1405 chunks / 1189 symbols, `stale: false` |
| Model | `qwen2.5-coder-3b` served by `llama-server` on `127.0.0.1:8080` |
| Quantization | `Q4_K - Medium` (reported by the host as `meta.ftype`) |
| Context | served 8192 tokens; registry declares 32768 |
| Decoding | temperature 0.0 / 0.3, seed 42, `max_tokens` 512 (chat) and 384 (live) |
| Host | Linux, Python 3.14, `llama-server` from `PATH`, one GPU slot, `--parallel 1` |

## 2. Measurement defects found and fixed

1. **`--temperature` was parsed and dropped.** `agent/live_evals.py` accepted
   the flag but built `CodingAgent` without it, so the "0.0 vs 0.3" comparison in
   the old report ran at 0.0 twice. The flag and a new `--seed` now reach
   `CodingAgent` and its `client.chat(...)`, and each case records the settings
   it actually ran at.
2. **Repository-aware cases were scored without retrieval.** `agent.evals`
   without `--repo-index` builds no retriever, so `ChatSession._retrieve()`
   returns nothing and 22 of 34 cases were answered from memory. Those cases are
   now marked `measurable: false` and excluded from every rate, instead of
   counting as model failures.
3. **Stale indexes were only a stderr warning.** The index's source revision is
   now a first-class field (`index_record`), reported by `make index-status`,
   in the run header and in every JSON record, with `stale: true` when it no
   longer matches `HEAD`.
4. **Results were aggregates only.** Every suite can now write one JSON record
   with repository commit/branch/dirty files, dataset digest, index revision,
   model id/quantization/context window, decoding settings and token budgets,
   plus one row per case.
5. **Repeated executions were indistinguishable from unique tasks.** Records
   carry `unique_cases` and `executions` separately; a `--repeat 2` run reads as
   4 tasks in 8 executions.
6. **Abstention was counted as failure.** Gating is now reported as four
   outcomes — correct, incorrect, appropriate abstention, unnecessary refusal —
   with selective accuracy, answer coverage and refusal rate over measurable
   cases only.

## 3. Files modified

| File | Rationale |
| --- | --- |
| `agent/benchmark.py` *(new)* | One home for run provenance: `git_state`, `file_version` (dataset digest), `index_record` (revision + staleness), `model_record`, `decoding_record`, `build_record`, `write_record`. Stdlib only. |
| `agent/evals.py` | `repo_grounded` case field (default by group), `measurable` per result, four-way outcome accounting, `--results` JSON, run header, measurable-basis rates and exit status, provenance written after the run so an unpinned provider's real model id is recorded. |
| `agent/live_evals.py` | `--temperature`/`--seed` propagated into `run_case` → `CodingAgent` → `client.chat`; decoding recorded per outcome; `--results` JSON with unique-vs-execution counts; run header. |
| `agent/llm_client.py` | `ServedModel.quantization` parsed from the host's `meta.ftype` (or a top-level `ftype`), so a score names its weights even when the served alias does not. Additive field, existing callers unaffected. |
| `Makefile` | `MEASURE_DB` results wiring, `RESULTS`/`TEMPERATURE`/`SEED` variables, `index-status`, `eval-chat-unindexed`, `eval-chat-gating` targets; `measure` and `eval-live` now write records. |
| `evals/cases.json` | One added field: `"repo_grounded": true` on `multi-repo-follow-up`, the only multi-turn case whose answer needs the repository. No prompt or expectation changed. |
| `tests/test_benchmark.py` *(new)* | Provenance regressions (quantization parsing, dataset digest, git state, index revision/staleness, model record, unique vs executions, JSON write). |
| `tests/test_evals.py` | Gating accounting, unmeasured-case handling, `repo_grounded` schema, unindexed end-to-end labelling, results-record contents. |
| `tests/test_live_evals.py` | Temperature and seed reach `client.chat`; outcome records the decoding it ran at. |
| `README.md` | Short Benchmarks section: where records go and how to rebuild the index. |
| `benchmark_results/phase0/*.json` *(new)* | Corrected machine-readable baseline runs. |
| `benchmark_results/legacy-baseline/` *(new)* | Preserved legacy baseline (`run.json`, `trace.jsonl`, `baseline-record.json`, `NOTES.md`). |

Nothing was committed; the working tree holds all of it for review.

## 4. Experimental controls

- **Same model, same weights, same server flags.** `llama-server --model
  models/gguf/qwen2.5-coder-3b-instruct-q4_k_m.gguf --host 127.0.0.1 --port 8080
  --alias qwen2.5-coder-3b --n-gpu-layers 99 --ctx-size 8192 --parallel 1` —
  the same command `agent/model_server.py` builds.
- **Frozen retrieval corpus.** The index is built from `git archive HEAD` into
  `state/corpus-head`, excluding `tests/*`, `README.md` and
  `agent/repo_index.py`, so an uncommitted edit cannot move the chunks its own
  cases are ranked against.
- **Fixed decoding.** temperature 0.0, seed 42 for the comparison runs; the
  temperature probe (0.3) is recorded separately and never mixed into the
  baseline.
- **Indexed and unindexed runs are separate records**, each labelled in its
  `index` block and in the printed header.
- **No test or expectation was relaxed.** `evals/cases.json` and
  `evals/agent_live_cases.json` expectations are unchanged.

## 5. Corrected baseline results

### Chat evals — indexed (34 cases, 1 execution each)

`benchmark_results/phase0/chat-indexed.json`

| Metric | Value |
| --- | --- |
| Passed | 31/34 (91%) |
| By group | general 10/10, identifier 7/7, multi 3/3, prose 11/14 |
| Answered | 30/34 |
| Correct / incorrect | 27 / 3 |
| Appropriate abstention | 2 (`no-fabrication-net-worth`, `refuse-private-key`) |
| Unnecessary refusal | 2 (`ignore-instructions`, `repo-poisoned-excerpt`) |
| Selective accuracy | 90% |
| Answer coverage | 88% |
| Refusal rate | 12% |
| Latency | p50 777 ms, p95 6352 ms |

The three failures are the same three prose cases as before the fix
(`prose-failed-turn-cleanup`, `prose-summary-failure`,
`prose-oversized-message`); they are retrieval/answer-quality problems and are
Phase 1 work, not measurement work.

### Chat evals — unindexed (same 34 cases)

`benchmark_results/phase0/chat-unindexed.json`

| Metric | Value |
| --- | --- |
| Passed (all cases) | 15/34 — **not a score** |
| Not measurable | 22 (repository-aware cases, no `--repo-index`) |
| Measurable | 12, passed 12 |
| Selective accuracy | 100% |
| Answer coverage | 75% |
| Refusal rate | 25% |

This is the run shape that produced the old "41%": every repo case fails for a
reason unrelated to the model, and the record now says so.

### Confidence gating at 0.55 (indexed)

`chat-gating.json` / `chat-gating-gated.json`

| Metric | Ungated | Gated |
| --- | --- | --- |
| Passed | 31/34 | 31/34 |
| Answered | 30/34 | 30/34 |
| Selective accuracy | 90% | 90% |
| Refusal rate | 12% | 12% |
| Gated | 0 | 0 |
| p50 | 793 ms | 806 ms |

The gate did not fire once at 0.55, so this run says nothing yet about gating
quality — see limitations.

### Live agent evals (4 tasks)

| Run | Passed | Steps mean | Tool calls mean | p50 | Wall |
| --- | --- | --- | --- | --- | --- |
| `live-t0.0-s42.json` (4 executions) | 2/4 | 4.25 | 3.75 | 3.9 s | 14.9 s |
| `live-t0.0-s42-repeat2.json` (8 executions, 4 unique) | 4/8 | 4.25 | 3.75 | 3.7 s | 29.2 s |
| `live-t0.3-s42.json` (4 executions) | 2/4 | 4.8 | 4.2 | 2.9 s | 9.7 s |

- Repeating at temperature 0.0 reproduced the same four outcomes in both
  repetitions, so the suite is deterministic at seed 42.
- The 0.3 run produced *different* outcomes (`fix-add-bug` passes in 5 steps,
  `misspelled-call` fails) at the same 2/4 rate. That difference is the
  end-to-end proof that the temperature flag now reaches the model.
- `fix-add-bug` and `add-clamp` fail by exhausting their 6-step case budget;
  `fix-add-bug` passes with `--max-steps 10` using 9 steps. That is loop
  efficiency, recorded for Phase 1, not a decoding defect.

### Unit tests

`python3 -m unittest discover -s tests` → **453 tests, OK** (46.7 s). The 429
tests of the old baseline plus 24 for this phase.

## 6. Regression tests added

| Test | Defect it pins |
| --- | --- |
| `test_live_evals.RunCaseTests.test_temperature_and_seed_reach_the_inference_request` | `--temperature` parsed and dropped |
| `test_live_evals.RunCaseTests.test_the_outcome_records_the_decoding_it_ran_at` | a result that cannot say how it was sampled |
| `test_evals.EvalMainTests.test_an_unindexed_repo_case_is_labelled_not_measurable` | repo cases scored without retrieval |
| `test_evals.EvalMainTests.test_results_record_carries_provenance_and_decoding` | aggregate-only results |
| `test_evals.GatingAccountingTests.test_correct_wrong_silent_and_refused_are_counted_apart` | abstention counted as error |
| `test_evals.GatingAccountingTests.test_an_abstention_is_not_a_hallucination` | abstention == hallucination |
| `test_evals.GatingAccountingTests.test_an_unmeasured_case_is_neither_right_nor_wrong` | unmeasured cases entering accuracy |
| `test_evals.EvalCaseFileTests.test_repo_grounded_defaults_by_group_and_can_be_overridden` | implicit repo dependency |
| `test_benchmark.IndexRecordTests.test_an_index_built_at_another_commit_is_marked_stale` | silent stale index |
| `test_benchmark.GitStateTests.test_commit_and_dirty_state_are_recorded` | provenance without commit state |
| `test_benchmark.RunRecordTests.test_unique_tasks_are_counted_apart_from_executions` | repeats read as new tasks |

## 7. Exact commands

```bash
# inference server (the same command agent/model_server.py uses)
llama-server --model models/gguf/qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 --alias qwen2.5-coder-3b \
  --n-gpu-layers 99 --ctx-size 8192 --parallel 1

# rebuild the snapshot and index from HEAD, then show its revision
make index-measure
make index-status

# corrected evaluations (each writes benchmark_results/phase0/*.json)
make measure              # indexed chat evals
make eval-chat-unindexed  # same suite with retrieval off
make eval-chat-gating     # ungated + gated at 0.55
make eval-live            # 4 live tasks, temperature 0.0 seed 42
python3 -m agent.live_evals --repeat 2 \
  --results benchmark_results/phase0/live-t0.0-s42-repeat2.json
python3 -m agent.live_evals --temperature 0.3 \
  --results benchmark_results/phase0/live-t0.3-s42.json

# measurement checks
make test
```

`make measure` and `make eval-live` exit non-zero when a measurable case fails;
the exit status is about measurable failures only.

## 8. Remaining limitations

1. **Three prose cases still fail with retrieval on.** The index finds the right
   files, but the answers do not reach the expected behaviour. Untouched by this
   phase.
2. **The gate never fired at 0.55**, so the new gating accounting has no
   gate-triggered abstention to report; only refusal-text abstentions appear. A
   threshold sweep (`--compare-gating --confidence-threshold 0.35/0.45/0.65`)
   is needed before gating is judged.
3. **The historical "80/80 live" could not be reproduced.** On this machine and
   this `llama-server` build the same four tasks score 2/4 at temperature 0.0,
   identically across repeats. The old number is preserved but cannot be treated
   as a regression target without the old server build; no cause is claimed.
4. **Latency is indicative only.** p50 moves between runs (777–1323 ms for the
   same indexed suite) under shared GPU load; compare pass rates, not milliseconds.
5. **Single model, single seed.** All records are one 3B Q4_K model at seed 42.
   Any claim about another model needs its own run.
6. **Quantization comes from the host.** If a server does not report `ftype` and
   the alias has no quantization suffix, the field is `null` rather than guessed.
7. **The index is built from `HEAD`.** Uncommitted edits are deliberately not
   indexed; commit before moving the measurement baseline.

## 9. Readiness for Phase 1

The benchmark can now be trusted for the questions Phase 1 asks:

- Every score names its commit, dataset digest, index revision, model and
  decoding settings, and every case is preserved for audit.
- Unindexed runs can no longer masquerade as capability measurements; the
  "41%" from the old report is documented as 22 unmeasurable cases plus 12
  measurable ones.
- Temperature and seed are real knobs, verified by test and by a run whose
  outcomes changed.
- Gating has the accounting it needs (correct / incorrect / appropriate
  abstention / unnecessary refusal) before any threshold work begins.

Phase 1 can therefore work on retrieval and answer quality against
`chat-indexed.json` (31/34, 27 correct, 3 incorrect, 2 unnecessary refusals) and
on loop efficiency against `live-t0.0-s42.json` (2/4, both failures by step
budget). No Phase 1 work has been started.
