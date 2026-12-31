import logging
import time
from collections.abc import Sequence
from dataclasses import fields
from datetime import datetime
from typing import Any, Protocol

from ..clock import to_utc, utc_now, utc_now_iso
from ..config import get_settings
from ..metrics import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    IMetricsRepository,
    RetrievalMetrics,
    get_repository,
)

logger = logging.getLogger(__name__)


class _PointLike(Protocol):
    """Structural type for a retrieved point (e.g. qdrant ScoredPoint)."""

    id: object
    score: float


# ==============================================================================
# METRIC CALCULATORS
# ==============================================================================
# Note: metrics are always active (no enabling flag).
# The only guard: as long as the metrics repository is available
# (e.g. Postgres is up) - see MetricsCollector.is_enabled().


class MetricsCalculator:
    """Class with methods that calculate metrics"""

    @staticmethod
    def calculate_avg_score(scores: Sequence[float]) -> float:
        if not scores:
            return 0.0
        return sum(scores) / len(scores)

    @staticmethod
    def calculate_latency_ms(start_time: float) -> int:
        return int((time.time() - start_time) * 1000)

    @staticmethod
    def extract_top_scores(points: Sequence[_PointLike]) -> list[float]:
        return [point.score for point in points]

    @staticmethod
    def extract_point_ids(points: Sequence[_PointLike]) -> list[str]:
        """IDs of the retrieved points (for post-hoc Recall@k evaluation)."""
        return [str(point.id) for point in points]

    @staticmethod
    def create_retrieval_metrics(
        query: str,
        collection_name: str,
        points: Sequence[_PointLike] | None = None,
        total_latency_ms: int = 0,
        embedding_latency_ms: int | None = None,
        search_latency_ms: int | None = None,
        strategy: str = "dense",
    ) -> RetrievalMetrics:
        """Factory method for RetrievalMetrics"""
        top_scores = MetricsCalculator.extract_top_scores(points) if points else []
        avg_score = MetricsCalculator.calculate_avg_score(top_scores)

        return RetrievalMetrics(
            query=query,
            collection_name=collection_name,
            num_results=len(points) if points else 0,
            top_scores=top_scores,
            avg_score=avg_score,
            latency_ms=total_latency_ms,
            embedding_latency_ms=embedding_latency_ms,
            search_latency_ms=search_latency_ms,
            strategy=strategy,
            retrieved_ids=MetricsCalculator.extract_point_ids(points) if points else [],
            timestamp=utc_now_iso(),
        )

    @staticmethod
    def create_error_metrics(
        query: str,
        collection_name: str,
        latency_ms: int,
        strategy: str = "dense",
    ) -> RetrievalMetrics:
        """Factory method for error metrics"""
        return RetrievalMetrics(
            query=query,
            collection_name=collection_name,
            num_results=0,
            top_scores=[],
            avg_score=0.0,
            latency_ms=latency_ms,
            strategy=strategy,
            timestamp=utc_now_iso(),
        )


# ==============================================================================
# METRICS COLLECTOR (uses the interface)
# ==============================================================================


class MetricsCollector:
    """
    Singleton for collecting metrics.

    Uses IMetricsRepository - it doesn't know which concrete database it is!
    """

    _instance: "MetricsCollector | None" = None
    # Class-level defaults (re-set in __new__); the repository itself is
    # created lazily on first access — see the ``repository`` property.
    _repository: IMetricsRepository | None = None
    _init_failed: bool = False

    def __new__(cls: type["MetricsCollector"]) -> "MetricsCollector":
        if cls._instance is None:
            instance = super().__new__(cls)
            # Lazy: the repository (and its I/O — Postgres pool / metrics file)
            # is created on FIRST USE, never at import time.
            instance._repository = None
            instance._init_failed = False
            cls._instance = instance
        return cls._instance

    @property
    def repository(self) -> IMetricsRepository | None:
        """The bound repository, created lazily on first access."""
        if self._repository is None and not self._init_failed:
            try:
                # We use a factory - we don't know whether it's Postgres or File!
                self._repository = get_repository()
                logger.info("Metrics collector initialized")
            except Exception as e:
                self._init_failed = True
                logger.error(f"Could not initialize repository: {e}")
        return self._repository

    def is_enabled(self) -> bool:
        """Metrics are always active - enabled as long as the repository is available"""
        return self.repository is not None

    def log_retrieval(self, metrics: RetrievalMetrics) -> None:
        """Save retrieval metrics (via the interface!)"""
        repository = self.repository
        if repository is None:
            return

        try:
            record_id = repository.insert_retrieval_metrics(metrics)

            if record_id:
                logger.info(
                    f"[Retrieval Metrics] "
                    f"Query: '{metrics.query[:50]}...', "
                    f"Results: {metrics.num_results}, "
                    f"Avg Score: {metrics.avg_score:.3f}, "
                    f"Latency: {metrics.latency_ms}ms"
                )
            else:
                logger.warning("Failed to save retrieval metrics")

        except Exception as e:
            logger.error(f"Error saving metrics: {e}")

    def log_generation(
        self,
        metrics: GenerationMetrics,
        retrieval_id: int | None = None,
    ) -> int | None:
        """
        Save generation metrics (via the interface!).
        retrieval_id: optional link to the retrieval row (Stack B).
        Returns the id of the saved row (None on failure).
        """
        repository = self.repository
        if repository is None:
            return None

        try:
            record_id = repository.insert_generation_metrics(metrics, retrieval_id)

            if record_id:
                logger.info(
                    f"[Generation Metrics] "
                    f"Query: '{metrics.query[:50]}...', "
                    f"Latency: {metrics.latency_ms}ms"
                )
            else:
                logger.warning("Failed to save generation metrics")

            return record_id

        except Exception as e:
            logger.error(f"Error saving generation metrics: {e}")
            return None

    def log_full_rag(self, metrics: FullRAGMetrics) -> None:
        """Save full RAG metrics (via the interface!)"""
        repository = self.repository
        if repository is None:
            return

        try:
            record_id = repository.insert_full_metrics(metrics)

            if record_id:
                logger.info(f"[Full RAG Metrics] Total Latency: {metrics.total_latency_ms}ms")
            else:
                logger.warning("Failed to save full metrics")

        except Exception as e:
            logger.error(f"Error saving metrics: {e}")

    def log_chunking(self, metrics: ChunkingRunMetrics) -> None:
        """Save chunking metrics (via the interface!)"""
        repository = self.repository
        if repository is None:
            return

        try:
            record_id = repository.insert_chunking_metrics(metrics)

            if record_id:
                logger.info(
                    f"[Chunking Metrics] "
                    f"Exp: {metrics.experiment_id}, "
                    f"Strategy: {metrics.strategy}, "
                    f"Source: {metrics.source}, "
                    f"Chunks: {metrics.num_chunks}, "
                    f"Total: {metrics.total_ms}ms"
                )
            else:
                logger.warning("Failed to save chunking metrics")

        except Exception as e:
            logger.error(f"Error saving chunking metrics: {e}")

    def close(self) -> None:
        """Close connections (a no-op if the repository was never created)"""
        if self._repository is not None:
            self._repository.close()


# Singleton instance
metrics_collector = MetricsCollector()


# ==============================================================================
# FULL METRICS FOR A RAG TURN (shared helper for Stacks A and B)
# ==============================================================================
def _row_timestamp(row: dict[str, Any]) -> datetime | None:
    """Normalize a stored retrieval timestamp (datetime or ISO string) to UTC.

    The file backend stores ISO strings; the Postgres backend returns
    datetimes — both must work in the recency window below.
    """
    value = row.get("timestamp")
    if isinstance(value, datetime):
        return to_utc(value)
    if isinstance(value, str):
        try:
            return to_utc(datetime.fromisoformat(value))
        except ValueError:
            return None
    return None


def _is_fresh(row: dict[str, Any], now: datetime) -> bool:
    """True if the row was written within the last 5 minutes."""
    timestamp = _row_timestamp(row)
    return timestamp is not None and (now - timestamp).total_seconds() < 300


def log_full_rag_for_turn(
    query: str,
    answer: str,
    context_chars: int | None,
    total_latency_ms: int | None,
) -> None:
    """
    Complete saving of the RAG turn's metrics (shared by Stacks A and B):
    1. finds the freshest retrieval row for the same query
       (saved by the MCP server in tool_iso_rag),
    2. saves generation - with a retrieval_id link if the row exists,
    3. if a retrieval row exists: inserts rag_full_metrics with links to both.

    No retrieval row (question without the DB) => generation only, no full.
    Best-effort: silently skipped if the repository is missing, never breaks the app.
    """
    repository = metrics_collector.repository
    if repository is None:
        return

    try:
        row: dict[str, Any] | None = None
        try:
            # NOTE: the query in the retrieval row is the AGENT's query (the LLM
            # rewrites it for the tool), not the user's literal question -
            # so matching by text rarely hit. Instead:
            # the freshest retrieval row from a 5-minute window (the turn ended
            # just now) + a fallback to exact matching.
            rows = repository.get_retrieval_metrics(limit=20)
            now = utc_now()
            # NOTE: with the file backend timestamps come back as ISO strings
            # (not datetimes) — _is_fresh normalizes both storage formats.
            row = next(
                (r for r in rows if r.get("query") == query or _is_fresh(r, now)),
                None,
            )
        except Exception as e:
            logger.debug("Failed to read retrieval metrics: %s", e)

        retrieval_id = row.get("id") if row else None

        # 2) generation (with a retrieval link, if one exists)
        generation = GenerationMetrics(
            query=query,
            answer=answer,
            context_length=context_chars,
            latency_ms=total_latency_ms,
            timestamp=utc_now_iso(),
        )
        generation_id = metrics_collector.log_generation(generation, retrieval_id)

        # 3) full metrics - only if the turn queried the database
        if row is None:
            logger.debug(
                "No retrieval row for query '%s' - skipping full metrics",
                query,
            )
            return

        valid = {f.name for f in fields(RetrievalMetrics)}
        retrieval = RetrievalMetrics(**{k: v for k, v in row.items() if k in valid})

        full = FullRAGMetrics(
            retrieval=retrieval,
            retrieval_id=retrieval_id,
            generation=generation,
            generation_id=generation_id,
            total_latency_ms=total_latency_ms,
        )
        metrics_collector.log_full_rag(full)

    except Exception as e:
        logger.error(f"Error saving RAG turn metrics: {e}")


# ==============================================================================
# COST USAGE (token usage + cost per model/section -> rag_cost_metrics)
# ==============================================================================
#
# Prices come from the validated Settings (USD per 1M tokens):
#     COST_INPUT_PER_MTOKEN / COST_OUTPUT_PER_MTOKEN
#
# Sections:
#     embedding          - LocalEmbeddingClient (input tokens only)
#     chunking_agentic   - LLM calls in NewAgenticStrategy
#     agent_generation   - final answer generation (AnalysisAgent)


def estimate_tokens(text: str | None) -> int:
    """
    Rough token estimate (chars/4) for use when the provider does not
    report usage. Industry-standard heuristic - good enough for costing.
    """
    if not text:
        return 0
    return max(1, len(text) // 4)


def log_cost_usage(
    model: str,
    section: str,
    input_tokens: int = 0,
    output_tokens: int = 0,
    provider: str | None = None,
    metadata: dict[str, Any] | None = None,
    estimated: bool = False,
) -> None:
    """
    Log token usage + cost for one model usage in one system section.

    Costs (USD) are ALWAYS computed from the validated Settings
    (COST_INPUT_PER_MTOKEN / COST_OUTPUT_PER_MTOKEN) - also when the
    token counts are estimated (estimated=True, stored in metadata).
    Never raises - metrics must not break the pipeline.
    Rows land in the rag_cost_metrics table.
    """
    try:
        input_tokens = int(input_tokens or 0)
        output_tokens = int(output_tokens or 0)
        if input_tokens <= 0 and output_tokens <= 0:
            return  # nothing to measure and nothing to estimate

        if estimated:
            metadata = dict(metadata or {})
            metadata["estimated"] = True

        settings = get_settings()
        cost_in = round(input_tokens / 1_000_000.0 * settings.cost_input_per_mtoken, 8)
        cost_out = round(output_tokens / 1_000_000.0 * settings.cost_output_per_mtoken, 8)

        metrics = CostMetrics(
            model=model or "unknown",
            section=section,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
            cost_input=cost_in,
            cost_output=cost_out,
            cost_total=round(cost_in + cost_out, 8),
            provider=provider,
            metadata=metadata,
        )
        repo = get_repository()
        repo.insert_cost_metrics(metrics)
        logger.debug(
            "Cost usage zapisane: section=%s model=%s tokens=%d/%d estimated=%s",
            section,
            model,
            input_tokens,
            output_tokens,
            estimated,
        )
    except Exception as e:
        logger.warning(f"Saving cost usage failed (non-fatal): {e}")
