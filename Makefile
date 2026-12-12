PYTHON ?= python3
MEASURE_DB ?= state/index-measure.sqlite3
EVAL_DB ?= data/evals-measure.sqlite3
HARNESS_DB ?= state/harness.sqlite3
# The index the harness retrieves from: a working-tree index, unlike the frozen
# measurement index, because a harness run reads the tree it is pointed at.
HARNESS_INDEX ?= state/index.sqlite3
GOAL ?=
# Retrieval budget per turn; overrides the library default so the suite can be
# swept over budgets (make measure MEASURE_LIMIT=3).
MEASURE_LIMIT ?= 6
# Every eval writes a JSON run record here: commit, dataset digest, index
# revision, model, decoding settings, per-case rows and aggregates.
RESULTS ?= benchmark_results/phase0
# Decoding settings for the live suite; passed to CodingAgent and recorded.
TEMPERATURE ?= 0.0
SEED ?= 42
# The corpus is exported from the last commit, not read from the working tree:
# the eval asks about this repository's own code, so indexing the live tree made
# every edit to agent/chat.py (or agent/repo_index.py) move the chunks its own
# cases are ranked against. A snapshot cannot move under an edit.
SNAPSHOT ?= state/corpus-head
# Phase 2: offline verification records, and live runs when a server is up.
PHASE2_RESULTS ?= benchmark_results/phase2
PHASE2_GOAL ?= Analyze the architecture of this repository, identify three reliability risks, and provide evidence from the source code.
# Phase 3: deterministic protocol suite and the scripted pipeline comparison.
PHASE3_RESULTS ?= benchmark_results/phase3

.PHONY: help index-measure index-status snapshot measure eval-offline eval-live eval-chat-unindexed eval-chat-gating harness harness-indexed harness-index harness-index-status harness-unindexed harness-status ui test clean-index verify-suite verify-heldout verify-frozen verify-all phase2-live protocol-suite protocol-heldout phase3-eval phase3-all

help:
	@echo "make index-measure  rebuild the frozen measurement index from HEAD"
	@echo "make index-status    the index's source revision and whether it is stale"
	@echo "make snapshot      refresh state/corpus-head from HEAD"
	@echo "make measure        rebuild it, then run the eval suite against it"
	@echo "make eval-offline    scripted agent cases (no network or model)"
	@echo "make eval-live       four real tasks against the running model"
	@echo "make eval-chat-unindexed  the same suite with retrieval off (labels repo cases)"
	@echo "make eval-chat-gating     gated and ungated runs, both recorded"
	@echo "make harness GOAL=\"...\"  plan, execute and verify one task"
	@echo "make harness-indexed GOAL=\"...\"  the same task with repository excerpts"
	@echo "make harness-index      rebuild the harness index from the working tree"
	@echo "make harness-status  recent harness runs and their evaluations"
	@echo "make verify-all     adversarial suite, held-out split, frozen comparison"
	@echo "make phase2-live    five live runs per configuration (needs llama-server)"
	@echo "make protocol-suite deterministic protocol adversarial suite"
	@echo "make phase3-eval    scripted Phase 3 pipeline comparison"
	@echo "make phase3-all     protocol suite, held-out split, pipeline comparison"
	@echo "make ui              browser UI on http://127.0.0.1:8765/; starts llama-server too"
	@echo "make test           unit tests (no network or model)"

# tests/ and README.md name the answers to the repo-grounded cases, so they stay
# out; the retriever's own source is also out because it is tooling, not product.
index-measure: snapshot
	$(PYTHON) -m agent.repo_index build --db $(MEASURE_DB) --root $(SNAPSHOT) \
		--exclude 'tests/*' --exclude 'README.md' \
		--exclude 'agent/repo_index.py'

# Prints the index's own source revision next to the repository's, so a stale
# index is caught before a run rather than inferred from a flat score.
index-status:
	$(PYTHON) -c "import json; from agent.benchmark import index_record; \
		print(json.dumps(index_record('$(MEASURE_DB)'), indent=2))"

# Committing is what moves the measurement baseline: the snapshot is the tree
# at HEAD, so an uncommitted edit cannot change what the eval is measured on.
snapshot:
	rm -rf $(SNAPSHOT)
	mkdir -p $(SNAPSHOT)
	git archive HEAD | tar -x -C $(SNAPSHOT)

measure: index-measure
	$(PYTHON) -m agent.evals --repo-index $(MEASURE_DB) --db $(EVAL_DB) \
		--retrieval-limit $(MEASURE_LIMIT) \
		--results $(RESULTS)/chat-indexed.json

# The same suite with retrieval off. Repo-grounded cases are reported as not
# measurable instead of being scored as model failures.
eval-chat-unindexed:
	$(PYTHON) -m agent.evals --db $(EVAL_DB) \
		--retrieval-limit $(MEASURE_LIMIT) \
		--results $(RESULTS)/chat-unindexed.json

# Confidence gating at the default threshold; writes both runs.
eval-chat-gating: index-measure
	$(PYTHON) -m agent.evals --repo-index $(MEASURE_DB) --db $(EVAL_DB) \
		--retrieval-limit $(MEASURE_LIMIT) --compare-gating \
		--results $(RESULTS)/chat-gating.json

eval-offline:
	$(PYTHON) -m agent.agent_evals

# Needs llama-server running; see README. Prints pass rate, steps, tools, time.
eval-live:
	$(PYTHON) -m agent.live_evals --temperature $(TEMPERATURE) --seed $(SEED) \
		--results $(RESULTS)/live-t$(TEMPERATURE)-s$(SEED).json

# Needs llama-server (make ui starts one). Prints steps, checks and evaluation.
harness:
	$(PYTHON) -m agent.harness --db $(HARNESS_DB) "$(GOAL)"

# The same run with indexed evidence. Both print the index revision and how
# many tokens of excerpts actually reached the model.
harness-indexed:
	$(PYTHON) -m agent.harness --db $(HARNESS_DB) \
		--repo-index $(HARNESS_INDEX) "$(GOAL)"

# Benchmark artifacts are excluded: they are run output, not product source,
# and a query about the architecture used to rank a results JSON above the
# modules it describes.
# Generated and runtime artifacts are excluded by the source policy now, so
# this target needs no per-directory exclusion. Use --include-generated to
# override it for an index that really should contain a report.
harness-index:
	$(PYTHON) -m agent.repo_index build --db $(HARNESS_INDEX) --root .

harness-index-status:
	$(PYTHON) -c "from agent.repo_index import RepoIndex; \
		i = RepoIndex('$(HARNESS_INDEX)'); m = i.metadata(); p = i.policy_record(); \
		print('commit', m.get('commit', '?')[:8], 'chunks', m.get('chunks'), \
			'files', m.get('files')); print('excluded:', p['excluded_count']); \
		print('stale:', i.stale_reason())"

# Phase 2 verification. The labels live in evals/verification_cases.json and
# the verifier never reads them; these targets only record the comparison.
verify-suite:
	$(PYTHON) -m agent.verification_evals --split all --min-cases 60 \
		--json $(PHASE2_RESULTS)/adversarial-all.json

verify-heldout:
	$(PYTHON) -m agent.verification_evals --split heldout \
		--json $(PHASE2_RESULTS)/adversarial-heldout.json

verify-frozen:
	$(PYTHON) -m agent.verification_evals --phase1 benchmark_results/phase1 \
		--json $(PHASE2_RESULTS)/frozen-comparison.json

verify-all: verify-suite verify-heldout verify-frozen

# Five live executions per configuration, same task, same model, same budgets.
# Needs llama-server on 127.0.0.1:8080; every answer is written as a JSON
# record so it can be graded by hand afterwards. A non-zero exit from the
# harness means the task was not verified, which is a result, not a crash.
phase2-live:
	@mkdir -p $(PHASE2_RESULTS)/live
	@for n in 1 2 3 4 5; do \
		$(PYTHON) -m agent.harness --root . --db state/phase2-u$$n.sqlite3 \
			--no-tests --json \
			--trace $(PHASE2_RESULTS)/live/unindexed-$$n.trace.jsonl \
			"$(PHASE2_GOAL)" > $(PHASE2_RESULTS)/live/unindexed-$$n.json || true; \
		$(PYTHON) -m agent.harness --root . --db state/phase2-i$$n.sqlite3 \
			--no-tests --json --repo-index $(HARNESS_INDEX) \
			--trace $(PHASE2_RESULTS)/live/indexed-$$n.trace.jsonl \
			"$(PHASE2_GOAL)" > $(PHASE2_RESULTS)/live/indexed-$$n.json || true; \
	done
	@echo "wrote $(PHASE2_RESULTS)/live"

harness-status:
	$(PYTHON) -m agent.harness --db $(HARNESS_DB) --status

# Phase 3: no model and no network. The labels live in evals/protocol_cases.json
# and the parser never reads them.
protocol-suite:
	$(PYTHON) -m agent.protocol_evals --split all \
		--json $(PHASE3_RESULTS)/protocol-adversarial.json

protocol-heldout:
	$(PYTHON) -m agent.protocol_evals --split heldout \
		--json $(PHASE3_RESULTS)/protocol-heldout.json

# Scripted pipeline comparison: not a live model measurement. See the module
# docstring and PHASE_3_REPORT.md.
phase3-eval:
	$(PYTHON) -m agent.phase3_evals --json $(PHASE3_RESULTS)/pipeline-comparison.json

phase3-all: protocol-suite protocol-heldout phase3-eval

ui:
	$(PYTHON) -m agent.webapp

test:
	$(PYTHON) -m unittest discover -s tests

clean-index:
	rm -rf $(MEASURE_DB) $(EVAL_DB) $(SNAPSHOT)
