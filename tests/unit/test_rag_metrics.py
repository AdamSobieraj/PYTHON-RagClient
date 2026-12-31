"""Regression tests for ``rag_client.tools.rag_metrics``.

- importing the module must be side-effect free (no Postgres pool, no
  metrics file touched) — the repository is created lazily on first use;
- the recency-window helpers must understand BOTH storage timestamp
  formats (ISO strings from the file backend, datetimes from Postgres).
"""

import os
import subprocess
import sys
from datetime import datetime, timedelta

import pytest

from rag_client.clock import utc_now
from rag_client.metrics import MetricsRepositoryFactory
from rag_client.tools.rag_metrics import MetricsCollector, _is_fresh, _row_timestamp

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestImportSideEffects:
    def test_import_does_not_create_metrics_file(self, tmp_path):
        # A fresh interpreter in an empty CWD: importing the module must NOT
        # touch the filesystem (previously: get_repository() ran at import,
        # touching rag_metrics.jsonl / opening a Postgres pool).
        env = dict(os.environ)
        env["METRICS_STORAGE_TYPE"] = "file"
        env["PYTHONPATH"] = PROJECT_ROOT
        result = subprocess.run(
            [sys.executable, "-c", "import rag_client.tools.rag_metrics"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stderr
        assert not (tmp_path / "rag_metrics.jsonl").exists()

    def test_repository_created_lazily_on_first_use(
        self, tmp_path, monkeypatch: pytest.MonkeyPatch
    ):
        from rag_client import config as config_module

        monkeypatch.setenv("METRICS_STORAGE_TYPE", "file")
        monkeypatch.setenv("RAG_METRICS_FILE", str(tmp_path / "lazy.jsonl"))
        MetricsCollector._instance = None
        config_module.reset_settings()
        MetricsRepositoryFactory.reset_singleton()

        try:
            collector = MetricsCollector()
            assert collector._repository is None
            assert not (tmp_path / "lazy.jsonl").exists()

            repository = collector.repository  # first use triggers creation
            assert repository is not None
            assert (tmp_path / "lazy.jsonl").exists()
        finally:
            MetricsCollector._instance = None
            config_module.reset_settings()
            MetricsRepositoryFactory.reset_singleton()


class TestRowTimestamp:
    def test_iso_string_with_offset_parsed(self):
        dt = _row_timestamp({"timestamp": "2026-12-31T10:00:00+00:00"})
        assert dt is not None
        assert dt.replace(tzinfo=None) == datetime(2026, 12, 31, 10, 0)

    def test_naive_iso_string_parsed_as_instant(self):
        # Naive values follow the clock contract (presumed local time) —
        # here we only require that they parse into an aware datetime.
        dt = _row_timestamp({"timestamp": "2026-12-31T10:00:00"})
        assert dt is not None
        assert dt.tzinfo is not None

    def test_datetime_passthrough(self):
        now = utc_now()
        dt = _row_timestamp({"timestamp": now})
        assert dt is not None
        assert abs((dt - now).total_seconds()) < 1

    def test_missing_or_invalid(self):
        assert _row_timestamp({}) is None
        assert _row_timestamp({"timestamp": None}) is None
        assert _row_timestamp({"timestamp": "not-a-date"}) is None
        assert _row_timestamp({"timestamp": 12345}) is None

    def test_fresh_window(self):
        now = utc_now()
        assert _is_fresh({"timestamp": now}, now) is True
        assert _is_fresh({"timestamp": now - timedelta(minutes=4)}, now) is True
        assert _is_fresh({"timestamp": now - timedelta(minutes=10)}, now) is False
        assert _is_fresh({}, now) is False
