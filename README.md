# PYTHON-RagClient

**RAG client**: an interactive chat loop in which a **LangGraph ReAct** agent
(`ChatOpenAI` + tools) invokes the knowledge-base tools exposed by an
**MCP** server (`PYTHON-RagMcpServer`) over HTTP / SSE / stdio. Per-turn
metrics are persisted best-effort (Postgres or a JSONL file).

The service is **self-contained**: it imports no code from any other service
in the platform. It talks to the MCP server only over the network (or stdio,
for a local subprocess).

---

## Architecture

```
   user (stdin/stdout)
            │
            ▼
   ┌──────────────────────────────────────────────┐
   │  rag_client  (LangGraph ReAct agent)         │
   │  ┌──────────┐        ┌────────────────────┐  │
   │  │ client.py│───────▶│ tools/rag_metrics  │  │
   │  │ (loop)   │        │ metrics/ (Stack A) │  │
   │  └────┬─────┘        └────────────────────┘  │
   └───────┼───────────────────────────────────────┘
           │ MCP (http / sse / stdio)
           ▼
   MCP knowledge-base server  (PYTHON-RagMcpServer)
```

- `client.py` — `run_chat_loop()`: connects to MCP, fetches the tools, builds
  the ReAct agent, drives the chat loop.
- `tools/rag_metrics.py` + `metrics/` — persists per-turn metrics (graceful:
  a missing database does not interrupt the chat).

## Requirements

- Python **≥ 3.12**
- [`uv`](https://docs.astral.sh/uv/)
- A running LLM — `CHAT_BASE_URL`, `CHAT_MODEL`
- A running MCP server (`PYTHON-RagMcpServer`) — default `http://localhost:8011`

## Setup

```bash
cp .env.example .env      # set CHAT_BASE_URL / CHAT_MODEL
uv sync
```

## Running (locally)

```bash
uv run python -m rag_client
```

The client connects to `http://localhost:8011` (transport `http`). Other
transports / addresses: `MCP_TRANSPORT` (`http` | `sse` | `stdio`), `MCP_HOST`,
`MCP_PORT` — see `.env.example` (implementation: `init_session` in
`rag_client/client.py`).

> **Note:** `stdio` starts the server as a local subprocess — by default the
> sibling project `PYTHON-RagMcpServer` (entry script
> `PYTHON-RagMcpServer/rag_mcp_server/main.py`, run in that project's own
> `.venv` when present; path overridable via `MCP_STDIO_SCRIPT`).
> In network mode (`http`/`sse`) the client connects to a separately started
> `PYTHON-RagMcpServer`.

## Docker

```bash
docker build -t python-ragclient .
docker run --rm -it \
  --env-file .env \
  --network host \
  python-ragclient
```

(`-it` for the interactive loop; `--network host` so `localhost:8011` is
reachable — or change host/port.)

## Tests & quality gate

```bash
make check      # ruff format --check + ruff check + mypy --strict + pytest
                # (unit + IMetricsRepository port contract tests;
                #  coverage gate >= 90% on the pure modules:
                #  config, clock, metrics.models)
make test-live  # Postgres contracts — requires a running DB; never in CI
uv run pytest   # equivalent to the `make check` tests, without the coverage gate
```

- Tests marked `live` (real Postgres) are deselected by default
  (`addopts = "-m 'not live'"`), the same in CI.
- Layout: `tests/unit/` (pure logic), `tests/contracts/` (the shared contract
  suite for the `IMetricsRepository` port — always run against the file
  implementation, and against Postgres with the `live` flag).

## Configuration

Key variables — see [`.env.example`](.env.example):

- `CHAT_BASE_URL`, `CHAT_MODEL`, `CHAT_API_KEY` — **required** for the agent to
  run (defaults exist, so the process still starts without them)
- `CHAT_PROVIDER` — provider label (`local` by default)
- `MCP_TRANSPORT` (`http` | `sse` | `stdio`), `MCP_HOST`, `MCP_PORT`,
  `MCP_STDIO_SCRIPT`
- `METRICS_STORAGE_TYPE` (`postgres` | `file`) + `METRICS_DB_*` / `RAG_METRICS_FILE`
- `COST_INPUT_PER_MTOKEN`, `COST_OUTPUT_PER_MTOKEN` — pricing (0.0 = no cost)
- `LOG_LEVEL` — library log level
- `AWS_CA_BUNDLE` — CA bundle path (consumed by the TLS layer via env / the
  Dockerfile — not read by `config.py`)

Every value the *application* reads is validated in one place —
`rag_client/config.py` (pydantic-settings, `Settings`); no other module reads
`os.environ`.

---

## CI / SonarQube

The `sonarqube` job in `.github/workflows/ci.yml` is **conditional**: it runs
only when the repository has a non-empty `SONAR_HOST_URL` variable **and** a
`SONAR_TOKEN` secret (Settings → Secrets and variables → Actions). If either is
missing, the whole job is skipped (shown as *skipped* in the Actions UI) and
does not block a merge:

```yaml
sonarqube:
  if: vars.SONAR_HOST_URL != '' && secrets.SONAR_TOKEN != ''
```

## Provenance

Extracted from the donor project `PYTHON-Agent-MCP`
(`testscripts/test_script_client_for_MCP.py` + `tools/rag_metrics.py` +
`metrics/`) — duplicated code, no shared wheel. Imports remapped
`buissnes_agent.*` → `rag_client.*`.

## License

MIT — see [LICENSE](LICENSE) for the full text.
