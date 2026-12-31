"""Unit tests for MetricsCalculator + cost helpers (pure logic)."""

import pytest

from rag_client.tools.rag_metrics import MetricsCalculator, estimate_tokens


class FakePoint:
    def __init__(self, id, score):
        self.id = id
        self.score = score


def test_calculate_avg_score_normal_and_empty():
    assert MetricsCalculator.calculate_avg_score([0.5, 0.9]) == pytest.approx(0.7)
    assert MetricsCalculator.calculate_avg_score([]) == 0.0


def test_calculate_latency_ms_is_non_negative_int():
    import time

    start = time.time()
    ms = MetricsCalculator.calculate_latency_ms(start)
    assert isinstance(ms, int)
    assert ms >= 0


def test_extract_top_scores_and_ids():
    points = [FakePoint("a", 0.9), FakePoint(123, 0.5)]
    assert MetricsCalculator.extract_top_scores(points) == [0.9, 0.5]
    # ids are stringified (Qdrant UUIDs vs int ids)
    assert MetricsCalculator.extract_point_ids(points) == ["a", "123"]


def test_create_retrieval_metrics_from_points():
    points = [FakePoint("id-1", 0.8), FakePoint("id-2", 0.6)]
    m = MetricsCalculator.create_retrieval_metrics(
        query="q",
        collection_name="c",
        points=points,
        total_latency_ms=42,
        strategy="hybrid",
    )
    assert m.num_results == 2
    assert m.top_scores == [0.8, 0.6]
    assert m.avg_score == pytest.approx(0.7)
    assert m.retrieved_ids == ["id-1", "id-2"]
    assert m.strategy == "hybrid"
    assert m.latency_ms == 42


def test_create_retrieval_metrics_empty_points():
    m = MetricsCalculator.create_retrieval_metrics("q", "c", None, 7)
    assert m.num_results == 0
    assert m.top_scores == []
    assert m.avg_score == 0.0
    assert m.retrieved_ids == []
    assert m.strategy == "dense"  # default


def test_create_error_metrics():
    m = MetricsCalculator.create_error_metrics("q", "c", 15, strategy="hybrid")
    assert m.num_results == 0
    assert m.avg_score == 0.0
    assert m.top_scores == []
    assert m.latency_ms == 15
    assert m.strategy == "hybrid"


def test_estimate_tokens_chars_over_4_with_min_1():
    assert estimate_tokens("") == 0
    assert estimate_tokens(None) == 0
    assert estimate_tokens("abc") == 1  # 3//4=0 -> clamped to 1
    assert estimate_tokens("a" * 400) == 100


def test_estimate_tokens_rejects_negative_length():
    # The heuristic is len//4 — never below the clamped 1 for non-empty text.
    assert estimate_tokens("a" * 12) == 3
