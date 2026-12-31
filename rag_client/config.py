"""Validated application settings.

This module is the ONLY place in the package that reads ``os.environ``
(and the local ``.env`` file). Every other module obtains configuration
through :func:`get_settings`, so all values are validated once, at
startup: a misconfiguration fails fast with a clear error instead of
surfacing later as a ``None`` deep in a call stack.

Environment variables are documented in ``.env.example``. Secrets are
never stored in the repository — they are injected via the environment
at runtime.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Load the local .env file once, here, for the whole package.
load_dotenv()

# Project root (the repo) — used for the default stdio server script path.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

McpTransport = Literal["http", "sse", "stdio"]
MetricsStorage = Literal["postgres", "file"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """All environment configuration, validated in one place."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM (agentic ReAct generation) -----------------------------------
    chat_provider: str = "local"
    chat_api_key: str = ""
    chat_base_url: str = "http://localhost:1234/v1"
    chat_model: str = ""

    # --- MCP knowledge-base server (PYTHON-RagMcpServer) ------------------
    mcp_transport: McpTransport = "http"
    mcp_host: str = "localhost"
    mcp_port: int = Field(default=8011, ge=1, le=65535)
    # stdio transport: entry script of the sibling PYTHON-RagMcpServer project
    # (started as a subprocess; that project's own venv is used when present).
    mcp_stdio_script: Path = (
        _PROJECT_ROOT.parent / "PYTHON-RagMcpServer" / "rag_mcp_server" / "main.py"
    )

    # --- Metrics storage (Stack A) -----------------------------------------
    metrics_storage_type: MetricsStorage = "file"
    rag_metrics_file: Path = Path("rag_metrics.jsonl")

    # --- Postgres (metrics) -------------------------------------------------
    metrics_db_host: str = "localhost"
    metrics_db_port: int = Field(default=5432, ge=1, le=65535)
    metrics_db_name: str = "rag_metrics"
    metrics_db_user: str = "postgres"
    metrics_db_password: str = ""
    metrics_db_pool_min: int = Field(default=1, ge=1)
    metrics_db_pool_max: int = Field(default=10, ge=1)

    # --- Token cost (USD per 1M tokens) --------------------------------------
    cost_input_per_mtoken: float = Field(default=0.0, ge=0.0)
    cost_output_per_mtoken: float = Field(default=0.0, ge=0.0)

    # --- Observability ---------------------------------------------------------
    # Fail fast on an unknown level (e.g. LOG_LEVEL=VERBOSE) instead of
    # silently falling back to INFO in log.py.
    log_level: LogLevel = "INFO"

    @field_validator("mcp_transport", "metrics_storage_type", mode="before")
    @classmethod
    def _normalize_token(cls, value: object) -> object:
        """Accept env values case-insensitively (e.g. ``METRICS_STORAGE_TYPE=FILE``)."""
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().upper()
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the cached, validated settings (created once per process)."""
    return Settings()


def reset_settings() -> None:
    """Drop the cached settings (tests: after monkeypatching the environment)."""
    get_settings.cache_clear()
