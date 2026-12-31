"""Unit tests for MetricsRepositoryFactory — settings-driven selection + singleton."""

import pytest

from rag_client.config import reset_settings
from rag_client.metrics.repository_factory import MetricsRepositoryFactory
from rag_client.metrics.repository_file import FileMetricsRepository


@pytest.fixture(autouse=True)
def _reset_state():
    # Settings are cached (lru_cache) — drop the cache so each test sees
    # the freshly monkeypatched environment.
    MetricsRepositoryFactory.reset_singleton()
    reset_settings()
    yield
    MetricsRepositoryFactory.reset_singleton()
    reset_settings()


def test_unknown_storage_type_raises():
    with pytest.raises(ValueError, match="Nieznany typ storage"):
        MetricsRepositoryFactory.create("mongodb")


def test_file_storage_uses_explicit_path(tmp_path):
    repo = MetricsRepositoryFactory.create("file", file_path=str(tmp_path / "m.jsonl"))
    assert isinstance(repo, FileMetricsRepository)
    assert str(repo.file_path) == str(tmp_path / "m.jsonl")


def test_file_storage_from_env(tmp_path, monkeypatch):
    path = tmp_path / "env.jsonl"
    monkeypatch.setenv("METRICS_STORAGE_TYPE", "file")
    monkeypatch.setenv("RAG_METRICS_FILE", str(path))
    repo = MetricsRepositoryFactory.create()
    assert isinstance(repo, FileMetricsRepository)
    assert str(repo.file_path) == str(path)


def test_env_storage_type_is_case_insensitive(tmp_path, monkeypatch):
    monkeypatch.setenv("METRICS_STORAGE_TYPE", "FILE")
    repo = MetricsRepositoryFactory.create()
    assert isinstance(repo, FileMetricsRepository)


def test_default_without_env_is_file(tmp_path, monkeypatch):
    monkeypatch.delenv("METRICS_STORAGE_TYPE", raising=False)
    monkeypatch.delenv("RAG_METRICS_FILE", raising=False)
    repo = MetricsRepositoryFactory.create()
    assert isinstance(repo, FileMetricsRepository)
    assert repo.file_path.name == "rag_metrics.jsonl"


def test_singleton_returns_same_instance(tmp_path, monkeypatch):
    monkeypatch.setenv("METRICS_STORAGE_TYPE", "file")
    monkeypatch.setenv("RAG_METRICS_FILE", str(tmp_path / "s.jsonl"))
    first = MetricsRepositoryFactory.get_singleton()
    second = MetricsRepositoryFactory.get_singleton()
    assert first is second


def test_reset_singleton_recreates(tmp_path, monkeypatch):
    monkeypatch.setenv("METRICS_STORAGE_TYPE", "file")
    monkeypatch.setenv("RAG_METRICS_FILE", str(tmp_path / "s.jsonl"))
    first = MetricsRepositoryFactory.get_singleton()
    MetricsRepositoryFactory.reset_singleton()
    second = MetricsRepositoryFactory.get_singleton()
    assert first is not second
