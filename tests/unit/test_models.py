"""Unit tests for rag_client.metrics.models — pure data (no I/O)."""

import json

from rag_client.metrics.models import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    RetrievalMetrics,
)


def make_retrieval(**overrides: object) -> RetrievalMetrics:
    base = {
        "query": "co to jest ISO 20022?",
        "collection_name": "iso-docs",
        "num_results": 3,
        "top_scores": [0.9, 0.8, 0.7],
        "avg_score": 0.8,
        "latency_ms": 120,
        "timestamp": "2026-12-27T12:00:00",
    }
    base.update(overrides)
    return RetrievalMetrics(**base)


def test_retrieval_defaults_dense_strategy_and_no_ids():
    m = make_retrieval()
    assert m.strategy == "dense"
    assert m.retrieved_ids is None
    assert m.embedding_latency_ms is None


def test_retrieval_to_dict_has_all_fields():
    m = make_retrieval(retrieved_ids=["id-1", "id-2"], strategy="hybrid")
    d = m.to_dict()
    assert d["query"] == "co to jest ISO 20022?"
    assert d["collection_name"] == "iso-docs"
    assert d["num_results"] == 3
    assert d["top_scores"] == [0.9, 0.8, 0.7]
    assert d["strategy"] == "hybrid"
    assert d["retrieved_ids"] == ["id-1", "id-2"]


def test_retrieval_to_json_roundtrip():
    m = make_retrieval()
    d = json.loads(m.to_json())
    assert d == m.to_dict()


def test_generation_metrics_optional_fields_default_none():
    m = GenerationMetrics(query="q", answer="a")
    assert m.context_length is None
    assert m.tokens_used is None
    d = m.to_dict()
    assert d["query"] == "q"
    assert d["answer"] == "a"
    json.loads(m.to_json())  # must serialize


def test_full_rag_metrics_with_and_without_generation():
    retrieval = make_retrieval()
    full = FullRAGMetrics(retrieval=retrieval, total_latency_ms=250)
    d = full.to_dict()
    assert d["generation"] is None
    assert d["total_latency_ms"] == 250
    assert d["retrieval"]["collection_name"] == "iso-docs"

    gen = GenerationMetrics(query="q", answer="a", tokens_used=10)
    full2 = FullRAGMetrics(
        retrieval=retrieval,
        generation=gen,
        total_latency_ms=300,
        retrieval_id=7,
        generation_id=8,
    )
    d2 = full2.to_dict()
    assert d2["generation"]["tokens_used"] == 10
    assert d2["retrieval_id"] == 7
    assert d2["generation_id"] == 8


def test_cost_metrics_defaults_and_dict():
    m = CostMetrics(
        model="gemma-4-31b",
        section="embedding",
        input_tokens=1000,
        output_tokens=0,
        total_tokens=1000,
    )
    assert m.cost_input is None
    assert m.metadata is None
    d = m.to_dict()
    assert d["model"] == "gemma-4-31b"
    assert d["section"] == "embedding"
    assert d["total_tokens"] == 1000
    # timestamp is auto-generated ISO-8601
    _assert_iso(m.timestamp)
    json.loads(m.to_json())


def _assert_iso(ts: str) -> None:
    from datetime import datetime

    datetime.fromisoformat(ts)  # raises if not ISO-8601


def test_chunking_run_metrics_reproducibility_fields_serialized():
    m = ChunkingRunMetrics(
        experiment_id="E1",
        strategy="fixed",
        source="local",
        num_chunks=42,
        timestamp="2026-12-27T12:00:00",
        chunk_size=512,
        chunk_overlap=64,
        embedding_model="bge-m3",
        python_version="3.12",
    )
    d = m.to_dict()
    assert d["experiment_id"] == "E1"
    assert d["num_chunks"] == 42
    assert d["chunk_size"] == 512
    assert d["python_version"] == "3.12"
    assert d["avg_chunk_len"] is None  # unset stays None
    json.loads(m.to_json())


def test_to_json_outputs_are_valid_json_objects():
    for obj in (
        make_retrieval(),
        GenerationMetrics(query="q", answer="a"),
        CostMetrics("m", "embedding", 1, 0, 1),
    ):
        parsed = json.loads(obj.to_json())
        assert isinstance(parsed, dict)
