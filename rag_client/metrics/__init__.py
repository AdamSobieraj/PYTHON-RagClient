from .models import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    MetricsStats,
    RetrievalMetrics,
)
from .repository_factory import MetricsRepositoryFactory
from .repository_interface import IMetricsRepository


def get_repository(storage_type: str | None = None) -> IMetricsRepository:
    """Get the repository (singleton).

    storage_type: "postgres" | "file" | None (fall back to Settings).
    """
    return MetricsRepositoryFactory.get_singleton(storage_type)


def create_repository(
    storage_type: str | None = None,
    file_path: str | None = None,
) -> IMetricsRepository:
    """Create a new repository instance (does not use the singleton)."""
    return MetricsRepositoryFactory.create(storage_type, file_path=file_path)


__all__ = [
    "RetrievalMetrics",
    "GenerationMetrics",
    "FullRAGMetrics",
    "ChunkingRunMetrics",
    "CostMetrics",
    "MetricsStats",
    "IMetricsRepository",
    "MetricsRepositoryFactory",
    "get_repository",
    "create_repository",
]
