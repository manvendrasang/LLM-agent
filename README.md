# LLM-agent

A local coding model assistant running GGUF models via llama.cpp. Stdlib-only Python stack for code work: chat, tasks, harness, and repo-aware retrieval.

## Folder Layout

| Path | Responsibility |
|---|---|
| `agent/llm_client.py` | Sync `/v1/chat/completions` over urllib, stdlib only |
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

## Test Suite

```bash
make test        # runs unittest discover -s tests
```