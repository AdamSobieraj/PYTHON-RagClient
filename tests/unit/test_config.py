"""Unit tests for the settings layer — the single reader of ``os.environ``.

Determinism: ``Settings(_env_file=None)`` builds the model from the process
environment and defaults only — never from a local ``.env`` file. The
autouse fixture clears every RAG environment variable so no test depends
on the developer's shell environment.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_client.config import Settings, get_settings, reset_settings

ALL_SETTING_ENV_VARS = (
    "CHAT_PROVIDER",
    "CHAT_API_KEY",
    "CHAT_BASE_URL",
    "CHAT_MODEL",
    "MCP_TRANSPORT",
    "MCP_HOST",
    "MCP_PORT",
    "MCP_STDIO_SCRIPT",
    "METRICS_STORAGE_TYPE",
    "RAG_METRICS_FILE",
    "METRICS_DB_HOST",
    "METRICS_DB_PORT",
    "METRICS_DB_NAME",
    "METRICS_DB_USER",
    "METRICS_DB_PASSWORD",
    "METRICS_DB_POOL_MIN",
    "METRICS_DB_POOL_MAX",
    "COST_INPUT_PER_MTOKEN",
    "COST_OUTPUT_PER_MTOKEN",
    "LOG_LEVEL",
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ALL_SETTING_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    reset_settings()
    yield
    reset_settings()


def build(**overrides: object) -> Settings:
    """Fresh settings from env + defaults only (no ``.env`` file)."""
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


class TestDefaults:
    def test_mcp_defaults(self):
        s = build()
        assert s.mcp_transport == "http"
        assert s.mcp_host == "localhost"
        assert s.mcp_port == 8011

    def test_metrics_storage_defaults_to_file(self):
        s = build()
        assert s.metrics_storage_type == "file"
        assert s.rag_metrics_file == Path("rag_metrics.jsonl")

    def test_stdio_script_points_to_sibling_server(self):
        s = build()
        assert s.mcp_stdio_script.name == "main.py"
        assert "PYTHON-RagMcpServer" in s.mcp_stdio_script.parts

    def test_postgres_defaults(self):
        s = build()
        assert s.metrics_db_host == "localhost"
        assert s.metrics_db_port == 5432
        assert s.metrics_db_name == "rag_metrics"
        assert s.metrics_db_user == "postgres"
        assert s.metrics_db_password == ""
        assert s.metrics_db_pool_min == 1
        assert s.metrics_db_pool_max == 10

    def test_chat_defaults(self):
        s = build()
        assert s.chat_provider == "local"
        assert s.chat_api_key == ""
        assert s.chat_base_url == "http://localhost:1234/v1"
        assert s.chat_model == ""

    def test_cost_prices_default_to_zero(self):
        s = build()
        assert s.cost_input_per_mtoken == 0.0
        assert s.cost_output_per_mtoken == 0.0

    def test_log_level_default(self):
        assert build().log_level == "INFO"


class TestEnvNormalization:
    def test_mcp_transport_case_and_whitespace(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("MCP_TRANSPORT", " SSE ")
        assert get_settings().mcp_transport == "sse"

    def test_metrics_storage_type_case_insensitive(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("METRICS_STORAGE_TYPE", "FILE")
        assert get_settings().metrics_storage_type == "file"

    def test_log_level_uppercased(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("LOG_LEVEL", "debug")
        assert get_settings().log_level == "DEBUG"

    def test_ports_and_paths_from_env(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("MCP_PORT", "9000")
        monkeypatch.setenv("METRICS_DB_PORT", "6432")
        monkeypatch.setenv("RAG_METRICS_FILE", "custom/metrics.jsonl")
        s = get_settings()
        assert s.mcp_port == 9000
        assert s.metrics_db_port == 6432
        assert s.rag_metrics_file == Path("custom/metrics.jsonl")

    def test_cost_prices_from_env(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("COST_INPUT_PER_MTOKEN", "1.5")
        monkeypatch.setenv("COST_OUTPUT_PER_MTOKEN", "2.5")
        s = get_settings()
        assert s.cost_input_per_mtoken == 1.5
        assert s.cost_output_per_mtoken == 2.5


class TestValidation:
    def test_invalid_mcp_transport_rejected(self):
        with pytest.raises(ValidationError):
            build(mcp_transport="websocket")

    def test_invalid_storage_type_rejected(self):
        with pytest.raises(ValidationError):
            build(metrics_storage_type="redis")

    def test_mcp_port_out_of_range(self):
        with pytest.raises(ValidationError):
            build(mcp_port=0)
        with pytest.raises(ValidationError):
            build(mcp_port=70000)

    def test_negative_cost_price_rejected(self):
        with pytest.raises(ValidationError):
            build(cost_input_per_mtoken=-1.0)

    def test_empty_log_level_rejected(self):
        with pytest.raises(ValidationError):
            build(log_level="")

    def test_unknown_log_level_rejected(self):
        # Fail fast on a value that logging would not understand
        # (previously it slipped through and silently fell back to INFO).
        with pytest.raises(ValidationError):
            build(log_level="VERBOSE")


class TestCaching:
    def test_get_settings_is_cached_until_reset(self, monkeypatch: pytest.MonkeyPatch):
        s1 = get_settings()
        assert s1 is get_settings()

        monkeypatch.setenv("MCP_HOST", "changed-host")
        # Cache hit — the environment is NOT re-read until reset_settings().
        assert get_settings() is s1
        assert get_settings().mcp_host == "localhost"

        reset_settings()
        assert get_settings().mcp_host == "changed-host"

    def test_settings_is_a_settings_instance(self):
        assert isinstance(get_settings(), Settings)
