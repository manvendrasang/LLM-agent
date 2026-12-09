# LLM-agent

A local coding model assistant running GGUF models via llama.cpp. Stdlib-only Python stack for code work: chat, tasks, harness, and repo-aware retrieval.

## Folder Layout

| Path | Responsibility |
|---|---|
| `agent/llm_client.py` | Sync `/v1/chat/completions` over urllib, stdlib only |
| `agent/providers.py` | `ModelProvider` interface, capability registry, per-stage router, OpenAI-compatible adapters |
| `agent/task_store.py` | SQLite task records (queued/running/completed/failed) + JSON checkpoints |
| `agent/runner.py` | Drives stored tasks through model calls, checkpointing every step |
| `agent/chat.py` | Streaming chat turns with budgeted context window and per-turn timings |
| `agent/session_store.py` | Sessions and messages tables for chat history |
| `agent/documents.py` | Text extraction: PDF, Word, ODF, EPUB, RTF, spreadsheets, plain text |
| `agent/webapp.py` | Loopback http.server JSON+SSE API; UI for chat and harness |
| `agent/model_server.py` | Adopts or starts `llama-server` for the UI |
| `agent/web/` | One HTML file, one stylesheet, one vanilla-JS script |
| `agent/db.py` | Shared SQLite connection/transaction helpers |
| `agent/tools.py` | Workspace: read/write/search/list + allowlisted run_command (confined to root) |
| `agent/repo_index.py` | Chunked SQLite index, BM25 ranking, symbol lookup, relevance gate |
| `agent/agent_loop.py` | CodingAgent: JSON tool protocol, observation feedback, context trimming, verification |
| `agent/evals.py` | Model eval runner: per-case checks, group summary, p50/p95, exit codes |
| `agent/agent_evals.py` | Scripted offline agent cases: tools and loop without a model |
| `agent/live_evals.py` | Four real tasks against a running model |
| `agent/reliability.py` | RetryPolicy, Deadline, cancellation and retrying client wrapper |
| `agent/security.py` | Policy (read-only), write globs, command scope, AuditLog, approval gate |
| `agent/migrations.py` | PRAGMA user_version schema versions for SQLite files |
| `agent/trace.py` | JSONL run traces and p50/p95 summary |
| `agent/harness/` | Modular harness: task lifecycle, context planner, knowledge index, specialists, tool registry, memory, validation, telemetry, research |
| `tests/` | unittest suite (no network or model) |
| `models/gguf/` | Local GGUF weights (gitignored) |
| `state/` | SQLite databases (tasks, chat, harness) |
| `evals/` | Eval case files (offline, agent, live) |
| `data/` | Evaluation data and fixtures |
| `logs/` | Hardware/build/throughput baseline captures |

## Requirements

- Python 3.10+
- `llama-server` from llama.cpp on `PATH`
- GGUF model: `models/gguf/qwen2.5-coder-3b-instruct-q4_k_m.gguf`

## Run It

```bash
make ui          # starts llama-server + web UI on http://127.0.0.1:8765/
# or:
python3 -m agent.webapp
```

To start server yourself:
```bash
llama-server \
  --model models/gguf/qwen2.5-coder-3b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --alias qwen2.5-coder-3b \
  --n-gpu-layers 99 \
  --ctx-size 8192 \
  --parallel 1
```

Then:
```bash
python3 -m agent.webapp --no-model     # or agent.chat / agent.agent_loop
```

Check: `curl -s http://127.0.0.1:8080/v1/models`

Environment vars:
- `LLM_BASE_URL` — default `http://127.0.0.1:8080`
- `LLM_MODEL` — auto-discovered from `/v1/models`
- `LLM_API_KEY` — bearer token, only needed for a hosted OpenAI-compatible API

Swap the host or model without touching code: `--provider {local,ollama,openai}`
selects the adapter on `agent.chat`, `agent.webapp` and `agent.harness`; `--model`
pins a served model, and the web chat's model picker switches it per conversation.

## Install

Stdlib only, so nothing is fetched at install time:

```bash
python3 -m pip install --user .   # or: pipx install .
agent doctor                     # Python, llama-server, GGUF, model server
agent ui                         # same as make ui
agent "add a clamp helper to agent/tools.py and a test"
agent-ui                         # the browser UI on its own
```

`agent` is the multiplexer: `agent chat`, `agent harness`, `agent doctor`, and
the bare `agent TASK` runs the coding loop. `agent-ui` starts the browser UI.

## Configuration

Defaults can live in `agent.json` at the project root (or the file named by
`--config PATH` / `$LLM_AGENT_CONFIG`). Every key is optional and a command-line
flag always wins:

```json
{
  "root": ".",
  "provider": "local",
  "base_url": "http://127.0.0.1:8080",
  "model": "qwen2.5-coder-3b",
  "model_path": "models/gguf/qwen2.5-coder-3b-instruct-q4_k_m.gguf",
  "gpu_layers": 99,
  "port": 8765,
  "max_steps": 8,
  "verify": "make test",
  "approve_writes": false
}
```


Every key is honoured by the CLI and the UI, and means the same thing in both:

- `root`, `db`, `provider`, `base_url`, `model`, `model_path`, `model_port`,
  `gpu_layers`, `context_tokens`, `port`, `host`, `max_steps`, `temperature`,
  `max_tokens`, `timeout` — storage, connection and budget defaults.
- `verify` — the command run after the agent's final answer.
- `approve_writes` — ask before each write in the UI.
- `read_only`, `allow_write`, `deny`, `allow_programs` — the tool policy: no
  writes at all, write globs, denied globs, and extra command programs. The
  three glob/program keys take a string or a list of strings.
- `audit`, `trace` — a JSONL tool-call log and a JSONL run trace.

Unknown keys are an error rather than a silent typo. `agent doctor` checks the
same settings a run needs before it starts: Python 3.10+, `llama-server` on
PATH, the GGUF file, and a `/v1/models` answer.

## The Coding Agent

`agent.agent_loop.CodingAgent` is the single tool loop. It is what the CLI runs,
what the browser's **Agent** tab streams, and what each harness specialist step
runs — the harness supplies its own prompt and tool allowlist instead of keeping
a second copy of the loop.

- **Protocol** — one JSON action per turn. A host that supports native tool
  calling gets the schemas on the first turn and may answer with `tool_calls`;
  anything else falls back to `{"tool": ..., "arguments": ...}` in prose.
- **Budget** — `max_steps` tool steps, plus a turn budget of `2 * max_steps` so
  a correction or a repeated call costs a turn, never a step. A run that keeps
  answering without doing the work ends unfinished instead of being believed.
- **Checkpoints** — every turn is saved to the task store, so `--task-id` (CLI)
  or **Resume** (UI) continues an interrupted run where it stopped.
- **Verification** — `--verify "make test"` runs the command and feeds the first
error back; the UI has the same field.
- **Commands** — `run_command` accepts a project's own tests without extra
  permission: `make test`, `pytest`, `npm`/`pnpm`/`yarn test`,
  `cargo {test,check,build,clippy}` and `go {test,build,vet}`, plus `python3`
  and read-only `git`. Anything else is opt-in per run: `--allow-program ruff`
  on the CLI, or `"allow_programs": ["ruff"]` in the config file. The runner's
  shape is checked, so `npm install`, `cargo fmt` and `cargo publish` stay
  refused even when `npm` or `cargo` is available for tests.

### Browser run panel

The **Agent** tab streams every step and its output. Three additions sit on top
of the loop:

- **Approval** — with *Ask before each write* checked, a `write_file` pauses and
  the page shows the unified diff with **Approve write**, **Approve all** and
  **Deny**. A denial goes back to the model as a refused tool call, not a crash.
- **Diff** — every write is shown as a `difflib` unified diff, live and again at
  the end of the run.
- **Revert** — each run records the files it wrote (and their previous content)
  in `state/agent-changes/<task_id>.json`; **Revert** restores them or deletes
  the ones the run created.
- **Resume / Stop** — a checkpointed run can be resumed from the run list; Stop
  cancels between steps and keeps the checkpoint.

The harness keeps its own plan/verify pipeline but runs every specialist step
through the same loop, so protocol fixes and budget rules apply in both places.

### Repository evidence in the harness

A harness run reads repository evidence from two places. The AST code map gives
one-line symbol records (`class ChatSession at agent/chat.py:459`). The FTS index
gives real source excerpts with their paths and line ranges. Without an index a
run still works, but it only has the symbol records — so it can name a function
and cannot quote it.

```bash
make harness-index                      # build state/index.sqlite3 from the tree
make harness-index-status               # commit, chunk count and staleness
make harness GOAL="..."                 # AST records only (no index)
make harness-indexed GOAL="..."         # the same task with source excerpts
```

The CLI takes the index explicitly:

```bash
python3 -m agent.harness --repo-index state/index.sqlite3 "where is the session turn lock defined"
```

`--repo-index` is validated before the first model call: a missing, empty or
out-of-date index is an error, never a silent fallback to the AST map, and an
index built for a different root is refused rather than quoted. The run prints
the index revision and warns when the working tree changed since it was built.
Every run ends with an `Evidence:` line (candidates, excerpts selected, tokens
injected and dropped, budget used); `--json` carries the same numbers under
`evidence`, and the web app's start and done events include them too.

The web app reuses its `--repo-index` retriever for harness runs whose root it
covers, and reports `index.enabled: false` with a reason for any other root.
`ContextItem.origin` records where each item came from (`ast`, `index`, ...), so
a package of symbol names is never mistaken for a package of source excerpts.

## Benchmarks

The eval suites write a JSON record of every run to
`benchmark_results/phase0/`: repository commit and dirty files, dataset digest,
index revision, model id, quantization, context window, temperature, seed, token
budgets, one row per case, and aggregates. `unique_cases` and `executions` are
reported separately, so a `--repeat` run is not mistaken for more tasks.

```bash
make index-measure      # snapshot HEAD and rebuild the measurement index
make index-status       # its source revision, and whether it is stale
make measure            # chat evals against this repository
make eval-chat-unindexed  # the same suite with retrieval off
make eval-chat-gating   # ungated and gated at confidence 0.55
make eval-live          # four real tasks at temperature 0.0, seed 42
```

A chat case whose answer needs the repository is only measured when the run has
an index; otherwise it is reported as not measurable rather than as a model
failure. `python3 -m agent.evals --help` and `python3 -m agent.live_evals --help`
list `--results`, `--temperature` and `--seed`. `PHASE_0_REPORT.md` documents the
baseline these commands produced.

## Test Suite

```bash
make test        # runs unittest discover -s tests
```