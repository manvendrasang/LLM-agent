# attic

Code written in an earlier pass, tested when it was written, and parked here
because nothing in the project calls it. It is not imported by `agent/`, not
covered by `tests/`, and not described in the main README.

| File | What it did |
| --- | --- |
| `config.py` | One JSON config file, environment overrides, strict validation |
| `serve.py` | Built and ran the llama-server command from that config |
| `doctor.py` | Checked python, config, storage, index, tokenizer and server |
| `server.py` | Threaded JSON API: `/health`, `/v1/chat`, `/v1/agent`, `/v1/sessions` |
| `maintenance.py` | `status`, `export`, `backup`, `prune`, `vacuum` |
| `pyproject.toml` | Package metadata and six `llm-agent*` console scripts |

To bring one back: move the file into `agent/` (or the root, for
`pyproject.toml`), move it back into the imports of whatever should use it, and
restore its tests. The modules were moved unchanged, so their `from agent.x
import ...` lines still resolve once they are back in `agent/`.

`server.py` and `serve.py`/`doctor.py` depend on `config.py`; `maintenance.py`
depends on `agent.migrations`. Nothing else here depends on anything external.
