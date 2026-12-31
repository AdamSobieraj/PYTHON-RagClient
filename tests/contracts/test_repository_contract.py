"""Contract tests for the ``IMetricsRepository`` port.

One shared suite, parameterized over every implementation of the port
(file, Postgres, …): the same behavioral expectations apply to each.

- ``file`` — runs in every environment (no dependencies).
- ``postgres-live`` — needs a real PostgreSQL reachable via the
  ``METRICS_DB_*`` environment variables; marked ``live`` and therefore
  excluded from the default gate (``-m "not live"``) — CI never runs it.

Robustness against a shared live database: every assertion looks up OUR
row by a unique per-run marker (uuid) instead of asserting exact table
contents, so the suite passes against a non-empty database.
"""

import uuid
from pathlib import Path

import pytest

from rag_client.clock import utc_now_iso
from rag_client.metrics.models import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    MetricsStats,
    RetrievalMetrics,
)
from rag_client.metrics.repository_file import FileMetricsRepository
from rag_client.metrics.repository_interface import IMetricsRepository
from rag_client.metrics.repository_postgres import PostgresMetricsRepository

# Unique per test session: identifies this suite's rows in any backend.
MARK = uuid.uuid4().hex[:12]

COLLECTION = f"contract-coll-{MARK}"
EXPERIMENT = f"contract-exp-{MARK}"
SECTION = f"contract-sec-{MARK}"
QUERY = f"contract-query-{MARK}"


def make_retrieval() -> RetrievalMetrics:
    return RetrievalMetrics(
        query=QUERY,
        collection_name=COLLECTION,
        num_results=3,
        top_scores=[0.9, 0.8, 0.7],
        avg_score=0.8,
        latency_ms=42,
        timestamp=utc_now_iso(),
        strategy="dense",
        retrieved_ids=["p1", "p2", "p3"],
    )


def make_generation() -> GenerationMetrics:
    return GenerationMetrics(
        query=QUERY,
        answer=f"contract-answer-{MARK}",
        context_length=1200,
        tokens_used=77,
        latency_ms=1500,
        timestamp=utc_now_iso(),
    )


def make_chunking() -> ChunkingRunMetrics:
    return ChunkingRunMetrics(
        experiment_id=EXPERIMENT,
        strategy="agentic",
        source=f"contract-doc-{MARK}.md",
        num_chunks=17,
        timestamp=utc_now_iso(),
        chunk_size=1000,
        llm_calls=3,
    )


def make_cost() -> CostMetrics:
    return CostMetrics(
        model="contract-model",
        section=SECTION,
        input_tokens=100,
        output_tokens=50,
        total_tokens=150,
        cost_input=0.15,
        cost_output=0.25,
        cost_total=0.40,
        provider="contract-provider",
        metadata={"run": MARK},
    )


@pytest.fixture(
    params=[
        pytest.param("file", id="file"),
        pytest.param("postgres", id="postgres-live", marks=pytest.mark.live),
    ]
)
def repo(request: object, tmp_path: Path) -> IMetricsRepository:
    kind = request.param  # type: ignore[union-attr]
    if kind == "file":
        return FileMetricsRepository(tmp_path / "contract_metrics.jsonl")
    return PostgresMetricsRepository()


@pytest.fixture
def retrieval_id(repo: IMetricsRepository) -> int:
    """A retrieval row this suite owns (FK target for generation rows)."""
    rid = repo.insert_retrieval_metrics(make_retrieval())
    assert rid is not None
    return rid


class TestConnection:
    def test_initialize_schema(self, repo: IMetricsRepository):
        assert repo.initialize_schema() is True

    def test_connection(self, repo: IMetricsRepository):
        assert repo.test_connection() is True


class TestRetrievalMetrics:
    def test_insert_returns_id(self, repo: IMetricsRepository):
        assert repo.insert_retrieval_metrics(make_retrieval()) is not None

    def test_roundtrip_by_marker(self, repo: IMetricsRepository):
        m = make_retrieval()
        repo.insert_retrieval_metrics(m)

        rows = repo.get_retrieval_metrics(limit=500, collection_name=COLLECTION)
        row = next(r for r in rows if r.get("query") == QUERY)
        assert row["collection_name"] == COLLECTION
        assert row["num_results"] == 3
        assert row["avg_score"] == pytest.approx(0.8)
        assert row["latency_ms"] == 42
        assert row["strategy"] == "dense"
        assert [float(s) for s in row["top_scores"]] == pytest.approx([0.9, 0.8, 0.7])
        assert [str(i) for i in (row["retrieved_ids"] or [])] == ["p1", "p2", "p3"]

    def test_collection_filter_excludes_other_collections(self, repo: IMetricsRepository):
        repo.insert_retrieval_metrics(make_retrieval())
        rows = repo.get_retrieval_metrics(limit=500, collection_name="some-other-coll")
        assert not any(r.get("query") == QUERY for r in rows)


class TestGenerationMetrics:
    def test_roundtrip_with_linked_retrieval(self, repo: IMetricsRepository, retrieval_id: int):
        m = make_generation()
        gid = repo.insert_generation_metrics(m, retrieval_id=retrieval_id)
        assert gid is not None

        rows = repo.get_generation_metrics(limit=500)
        row = next(r for r in rows if r.get("query") == QUERY)
        assert row["answer"] == m.answer
        assert row["context_length"] == 1200
        assert row["tokens_used"] == 77


class TestFullMetrics:
    def test_insert_returns_id(self, repo: IMetricsRepository):
        full = FullRAGMetrics(
            retrieval=make_retrieval(),
            generation=make_generation(),
            total_latency_ms=1337,
        )
        assert repo.insert_full_metrics(full) is not None


class TestChunkingMetrics:
    def test_production_roundtrip(self, repo: IMetricsRepository):
        m = make_chunking()
        assert repo.insert_chunking_metrics(m) is not None

        rows = repo.get_chunking_metrics(limit=500, experiment_id=EXPERIMENT)
        row = next(r for r in rows if r.get("experiment_id") == EXPERIMENT)
        assert row["strategy"] == "agentic"
        assert row["num_chunks"] == 17
        assert row["chunk_size"] == 1000

    def test_manual_roundtrip(self, repo: IMetricsRepository):
        m = make_chunking()
        assert repo.insert_chunking_metrics_manual(m) is not None

        rows = repo.get_chunking_metrics_manual(limit=500, experiment_id=EXPERIMENT)
        row = next(r for r in rows if r.get("experiment_id") == EXPERIMENT)
        assert row["strategy"] == "agentic"
        assert row["num_chunks"] == 17

    def test_manual_rows_are_separate_from_production(self, repo: IMetricsRepository):
        repo.insert_chunking_metrics_manual(make_chunking())
        rows = repo.get_chunking_metrics(limit=500, experiment_id=EXPERIMENT)
        assert not any(r.get("experiment_id") == EXPERIMENT and r.get("manual") for r in rows)


class TestCostMetrics:
    def test_roundtrip_by_marker(self, repo: IMetricsRepository):
        m = make_cost()
        assert repo.insert_cost_metrics(m) is not None

        rows = repo.get_cost_metrics(limit=500, section=SECTION)
        row = next(r for r in rows if r.get("section") == SECTION)
        assert row["model"] == "contract-model"
        assert row["input_tokens"] == 100
        assert row["output_tokens"] == 50
        assert row["total_tokens"] == 150
        assert row["cost_total"] == pytest.approx(0.40)


class TestFullTurnCycle:
    """A real RAG turn writes retrieval + generation + full metrics to ONE
    store (file backend: a single shared JSONL file). The retrieval reader
    must still return ONLY retrieval rows, and stats must not be all-zero."""

    def test_retrieval_reader_ignores_other_metric_rows(
        self, repo: IMetricsRepository, retrieval_id: int
    ):
        generation = make_generation()
        gid = repo.insert_generation_metrics(generation, retrieval_id=retrieval_id)
        assert gid is not None

        full = FullRAGMetrics(
            retrieval=make_retrieval(),
            retrieval_id=retrieval_id,
            generation=generation,
            generation_id=gid,
            total_latency_ms=42,
        )
        assert repo.insert_full_metrics(full) is not None

        # The reader must not let generation/full rows into retrieval results.
        rows = repo.get_retrieval_metrics(limit=500, collection_name=COLLECTION)
        assert rows, "expected at least the retrieval row this suite inserted"
        assert all("num_results" in r for r in rows)
        assert all("retrieval" not in r for r in rows)

    def test_stats_with_hours_none(self, repo: IMetricsRepository, retrieval_id: int):
        repo.insert_generation_metrics(make_generation(), retrieval_id=retrieval_id)
        # hours=None means "all rows" — must work on BOTH backends
        # (previously: broken on file, SQL error hidden on Postgres).
        stats = repo.get_aggregated_stats(hours=None, collection_name=COLLECTION)
        assert stats.total_queries >= 1
        assert stats.avg_latency_ms > 0


class TestAggregatedStats:
    def test_stats_include_own_rows(self, repo: IMetricsRepository, retrieval_id: int):
        stats = repo.get_aggregated_stats(hours=48)
        assert isinstance(stats, MetricsStats)
        # At least the retrieval row we just inserted falls inside the window.
        assert stats.total_queries >= 1


class TestLifecycle:
    def test_close_is_safe(self, repo: IMetricsRepository):
        repo.close()
