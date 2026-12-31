# Quality gate (CLAUDE.md): ruff = lint AND format (single tool), mypy strict,
# pytest with a coverage floor for the pure-logic modules. `make check` is the
# single quality gate; CI mirrors the same steps.
#
# Coverage rule (CLAUDE.md): 90% lines for pure-logic modules — here:
#   rag_client/config.py          (validated settings — the config-loading layer)
#   rag_client/clock.py           (pure time helpers)
#   rag_client/metrics/models.py  (pydantic/dataclass data contracts)
# Feature logic (client loop, repository glue) is judged by behavior, not %.

COV_ARGS := --cov=rag_client.config \
            --cov=rag_client.clock \
            --cov=rag_client.metrics.models \
            --cov-report=term-missing \
            --cov-fail-under=90

.PHONY: sync check lint format format-check typecheck test test-live

sync: ## Install/refresh dependencies (uv)
	uv sync

check: format-check lint typecheck test ## The single quality gate

lint: ## Lint (ruff)
	uv run ruff check .

format: ## Format (ruff)
	uv run ruff format .

format-check: ## Format check (ruff)
	uv run ruff format --check .

typecheck: ## Type check (mypy --strict)
	uv run mypy .

test: ## Unit + contract tests (fast, no external services) with coverage gate
	uv run pytest $(COV_ARGS)

test-live: ## Postgres-backed contract tests (real DB required; never in CI)
	uv run pytest -m live
