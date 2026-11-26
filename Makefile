PYTHON ?= python3
MEASURE_DB ?= state/index-measure.sqlite3
EVAL_DB ?= data/evals-measure.sqlite3
HARNESS_DB ?= state/harness.sqlite3
GOAL ?=
# Retrieval budget per turn; overrides the library default so the suite can be
# swept over budgets (make measure MEASURE_LIMIT=3).
MEASURE_LIMIT ?= 6
# The corpus is exported from the last commit, not read from the working tree:
# the eval asks about this repository's own code, so indexing the live tree made
# every edit to agent/chat.py (or agent/repo_index.py) move the chunks its own
# cases are ranked against. A snapshot cannot move under an edit.
SNAPSHOT ?= state/corpus-head

.PHONY: help index-measure snapshot measure eval-offline eval-live harness harness-status ui test clean-index

help:
	@echo "make index-measure  rebuild the frozen measurement index from HEAD"
	@echo "make snapshot      refresh state/corpus-head from HEAD"
	@echo "make measure        rebuild it, then run the eval suite against it"
	@echo "make eval-offline    scripted agent cases (no network or model)"
	@echo "make eval-live       four real tasks against the running model"
	@echo "make harness GOAL=\"...\"  plan, execute and verify one task"
	@echo "make harness-status  recent harness runs and their evaluations"
	@echo "make ui              browser UI on http://127.0.0.1:8765/; starts llama-server too"
	@echo "make test           unit tests (no network or model)"

# tests/ and README.md name the answers to the repo-grounded cases, so they stay
# out; the retriever's own source is also out because it is tooling, not product.
index-measure: snapshot
	$(PYTHON) -m agent.repo_index build --db $(MEASURE_DB) --root $(SNAPSHOT) \
		--exclude 'tests/*' --exclude 'README.md' \
		--exclude 'agent/repo_index.py'

# Committing is what moves the measurement baseline: the snapshot is the tree
# at HEAD, so an uncommitted edit cannot change what the eval is measured on.
snapshot:
	rm -rf $(SNAPSHOT)
	mkdir -p $(SNAPSHOT)
	git archive HEAD | tar -x -C $(SNAPSHOT)

measure: index-measure
	$(PYTHON) -m agent.evals --repo-index $(MEASURE_DB) --db $(EVAL_DB) \
		--retrieval-limit $(MEASURE_LIMIT)

eval-offline:
	$(PYTHON) -m agent.agent_evals

# Needs llama-server running; see README. Prints pass rate, steps, tools, time.
eval-live:
	$(PYTHON) -m agent.live_evals

# Needs llama-server (make ui starts one). Prints steps, checks and evaluation.
harness:
	$(PYTHON) -m agent.harness --db $(HARNESS_DB) "$(GOAL)"

harness-status:
	$(PYTHON) -m agent.harness --db $(HARNESS_DB) --status

ui:
	$(PYTHON) -m agent.webapp

test:
	$(PYTHON) -m unittest discover -s tests

clean-index:
	rm -rf $(MEASURE_DB) $(EVAL_DB) $(SNAPSHOT)
