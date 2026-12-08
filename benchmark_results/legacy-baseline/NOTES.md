# Legacy baseline (pre-Phase-0)

These are the results the project reported before the measurement defects were
fixed. They are kept for history, not as a comparison target: the numbers below
came from a harness that could not measure what it claimed to measure.

`baseline-record.json` holds the numbers in machine-readable form, with
`comparable: false` and the reasons. `run.json` and `trace.jsonl` are unchanged
copies of `benchmark_results/run.json` and `benchmark_results/trace.jsonl`.

## What was measured

| Suite | Reported | Actually measured |
| --- | --- | --- |
| Chat evals (34 cases) | 14/34 (41%) | 12/34 cases: the 10 `general` cases plus 2 of 3 `multi`; the 22 repository-aware cases had no index |
| Chat gating at 0.55 | 14/34, 4 gated, refusal 26% | same 12 measurable cases; 4 of 4 gated cases would have failed anyway |
| Live agent evals | 80/80 at 0.0 and 80/80 at 0.3 | 80/80 at 0.0 twice: `--temperature` was parsed and dropped, so both runs used 0.0 / seed 42 |
| Unit tests | 429 OK | 429 OK (measurement was correct; the suite has since grown) |
| Harness run (`run.json`) | 8/9 checks, `task_completed: false` | correct as recorded, but against a 583-token context with no repository excerpts |

## Why it is not a baseline

1. **No index.** `agent.evals --repo-index` was not passed, and
   `ChatSession._retrieve()` returns nothing when no retriever is configured. A
   repository question answered with no excerpts is a guess, so 22 cases scored
   zero for a reason that had nothing to do with the model.
2. **Temperature was not applied.** `agent/live_evals.py` accepted
   `--temperature` and never passed it to `run_case` or `CodingAgent`. Two runs
   that differ only in a dropped flag cannot support a claim about temperature.
3. **The index was stale.** `state/index-measure.sqlite3` was built at
   `a810703` (214 chunks) while the tree was at `5a56c1a`. The rebuilt index at
   `d049a59` holds 1405 chunks, so the older run was also measuring a partial
   corpus.
4. **Only aggregates survived.** No per-case rows, commit, dataset digest,
   index revision or decoding settings were saved, so the numbers cannot be
   re-derived or audited.

## What replaced it

`benchmark_results/phase0/` holds the corrected runs, each with repository
commit, dirty state, dataset digest, index revision, model id, quantization,
context window, temperature, seed and token budgets plus one row per case. See
`PHASE_0_REPORT.md` at the project root.
