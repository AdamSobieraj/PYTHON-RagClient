"""Unit tests for FileMetricsRepository (JSONL storage) — tmp_path only."""

import json
from datetime import datetime, timedelta

import pytest

from rag_client.metrics.models import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    RetrievalMetrics,
)
from rag_client.metrics.repository_file import FileMetricsRepository


def ts(hours_ago: float = 0.0) -> str:
    return (datetime.now() - timedelta(hours=hours_ago)).isoformat()


def retrieval(
    query="q", collection="iso-docs", strategy="dense", hours_ago=0.0, num_results=3, latency=100
) -> RetrievalMetrics:
    return RetrievalMetrics(
        query=query,
        collection_name=collection,
        num_results=num_results,
        top_scores=[0.5] * num_results,
        avg_score=0.5,
        latency_ms=latency,
        timestamp=ts(hours_ago),
        strategy=strategy,
        retrieved_ids=[f"id-{i}" for i in range(num_results)],
    )


@pytest.fixture
def repo(tmp_path):
    return FileMetricsRepository(file_path=str(tmp_path / "metrics.jsonl"))


def test_constructor_creates_missing_file(repo, tmp_path):
    assert (tmp_path / "metrics.jsonl").is_file()


def test_test_connection_and_initialize_schema(repo):
    assert repo.test_connection() is True
    assert repo.initialize_schema() is True


def test_insert_and_get_retrieval_metrics(repo):
    rid = repo.insert_retrieval_metrics(retrieval(query="pierwsze"))
    assert isinstance(rid, int)
    rows = repo.get_retrieval_metrics(limit=10)
    assert len(rows) == 1
    assert rows[0]["query"] == "pierwsze"
    assert rows[0]["collection_name"] == "iso-docs"


def test_get_retrieval_filters_by_collection(repo):
    repo.insert_retrieval_metrics(retrieval(collection="a"))
    repo.insert_retrieval_metrics(retrieval(collection="b"))
    assert len(repo.get_retrieval_metrics(collection_name="a")) == 1
    assert len(repo.get_retrieval_metrics(collection_name="b")) == 1
    assert len(repo.get_retrieval_metrics(collection_name="c")) == 0


def test_get_retrieval_filters_by_strategy(repo):
    repo.insert_retrieval_metrics(retrieval(strategy="dense"))
    repo.insert_retrieval_metrics(retrieval(strategy="hybrid"))
    assert len(repo.get_retrieval_metrics(strategy="hybrid")) == 1
    assert len(repo.get_retrieval_metrics(strategy="dense")) == 1


def test_get_retrieval_filters_by_hours_window(repo):
    repo.insert_retrieval_metrics(retrieval(hours_ago=0.1))  # recent
    repo.insert_retrieval_metrics(retrieval(hours_ago=48))  # old
    recent = repo.get_retrieval_metrics(hours=24)
    assert len(recent) == 1
    assert recent[0]["query"] == "q"


def test_get_retrieval_sorted_desc_and_limited(repo):
    for i in range(5):
        repo.insert_retrieval_metrics(
            RetrievalMetrics(
                query=f"q{i}",
                collection_name="c",
                num_results=1,
                top_scores=[0.1],
                avg_score=0.1,
                latency_ms=1,
                timestamp=ts(hours_ago=-i),  # increasing timestamps
            )
        )
    rows = repo.get_retrieval_metrics(limit=3)
    assert [r["query"] for r in rows] == ["q4", "q3", "q2"]


def test_generation_metrics_insert_and_read(repo):
    repo.insert_generation_metrics(
        GenerationMetrics(query="q", answer="a", context_length=1000, tokens_used=50),
        retrieval_id=42,
    )
    rows = repo.get_generation_metrics()
    assert len(rows) == 1
    assert rows[0]["answer"] == "a"
    assert rows[0]["retrieval_id"] == 42


def test_generation_read_does_not_pick_up_retrieval_rows(repo):
    repo.insert_retrieval_metrics(retrieval())
    assert repo.get_generation_metrics() == []


def test_full_metrics_roundtrip(repo):
    full = FullRAGMetrics(retrieval=retrieval(), total_latency_ms=900)
    repo.insert_full_metrics(full)
    # The wrapper row is stored as one JSONL line…
    with open(repo.file_path, encoding="utf-8") as f:
        lines = [ln for ln in f if ln.strip()]
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["total_latency_ms"] == 900
    assert row["retrieval"]["collection_name"] == "iso-docs"
    # …and the retrieval-type filter does not match it (no top-level
    # collection_name on the wrapper row) — the two row types stay apart.
    assert repo.get_retrieval_metrics(collection_name="iso-docs") == []


def test_chunking_metrics_separate_production_from_manual(repo):
    prod = ChunkingRunMetrics(
        experiment_id="E1",
        strategy="fixed",
        source="local",
        num_chunks=10,
        timestamp=ts(),
    )
    manual = ChunkingRunMetrics(
        experiment_id="E2",
        strategy="semantic",
        source="s3",
        num_chunks=20,
        timestamp=ts(),
    )
    repo.insert_chunking_metrics(prod)
    repo.insert_chunking_metrics_manual(manual)

    prod_rows = repo.get_chunking_metrics()
    manual_rows = repo.get_chunking_metrics_manual()
    assert [r["experiment_id"] for r in prod_rows] == ["E1"]
    assert [r["experiment_id"] for r in manual_rows] == ["E2"]
    assert prod_rows[0].get("manual") in (None, False)
    assert manual_rows[0]["manual"] is True


def test_chunking_metrics_filters(repo):
    for exp, strat in (("E1", "fixed"), ("E1", "semantic"), ("E2", "fixed")):
        repo.insert_chunking_metrics(
            ChunkingRunMetrics(
                experiment_id=exp,
                strategy=strat,
                source="local",
                num_chunks=1,
                timestamp=ts(),
            )
        )
    assert len(repo.get_chunking_metrics(experiment_id="E1")) == 2
    assert len(repo.get_chunking_metrics(strategy="fixed")) == 2
    assert len(repo.get_chunking_metrics(experiment_id="E1", strategy="semantic")) == 1


def test_cost_metrics_roundtrip_and_filters(repo):
    repo.insert_cost_metrics(
        CostMetrics(
            model="gemma",
            section="embedding",
            input_tokens=10,
            output_tokens=0,
            total_tokens=10,
            cost_total=0.001,
        )
    )
    repo.insert_cost_metrics(
        CostMetrics(
            model="gemma",
            section="agent_generation",
            input_tokens=5,
            output_tokens=5,
            total_tokens=10,
            cost_total=0.002,
        )
    )
    assert len(repo.get_cost_metrics()) == 2
    assert len(repo.get_cost_metrics(section="embedding")) == 1
    assert len(repo.get_cost_metrics(model="other")) == 0


def test_aggregated_stats_math(repo):
    # 6 rows, latencies [100, 100, 200, 300, 400, 500] (last row has an
    # empty answer). The percentile helper is linear interpolation over
    # the sorted list (index (n-1)*p):
    #   p50: k=2.5  -> 200*0.5 + 300*0.5 = 250
    #   p95: k=4.75 -> 400*0.25 + 500*0.75 = 475
    #   p99: k=4.95 -> 400*0.05 + 500*0.95 = 495
    for lat in (100, 200, 300, 400, 500):
        repo.insert_retrieval_metrics(retrieval(latency=lat))
    repo.insert_retrieval_metrics(retrieval(num_results=0, latency=100))

    stats = repo.get_aggregated_stats(hours=24)
    assert stats.total_queries == 6
    assert stats.avg_latency_ms == pytest.approx(1600 / 6)
    assert stats.p50_latency_ms == pytest.approx(250.0)
    assert stats.p95_latency_ms == pytest.approx(475.0)
    assert stats.p99_latency_ms == pytest.approx(495.0)
    assert stats.avg_score == pytest.approx(0.5)
    assert stats.queries_no_results == 1


def test_aggregated_stats_empty_file(repo):
    stats = repo.get_aggregated_stats()
    assert stats.total_queries == 0
    assert stats.avg_latency_ms == 0


def test_malformed_line_skipped_without_crash(repo):
    # A line that is not valid JSON is skipped (with a warning) — it must
    # NOT abort the read: the valid rows are still returned.
    with open(repo.file_path, "a", encoding="utf-8") as f:
        f.write("this is not json\n")
    repo.insert_retrieval_metrics(retrieval())
    rows = repo.get_retrieval_metrics()
    assert len(rows) == 1
    assert rows[0]["query"] == "q"
    # …and the repository is still usable for writes afterwards.
    assert repo.insert_retrieval_metrics(retrieval(query="ponownie")) is not None


def test_close_is_noop(repo):
    repo.close()  # must not raise
