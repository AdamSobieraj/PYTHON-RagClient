"""Composition root for the metrics-storage port: picks the concrete
repository implementation based on the validated settings
(``metrics_storage_type``) — swapping the backend is a config change,
not a code change."""

from pathlib import Path

from ..config import get_settings
from .repository_file import FileMetricsRepository
from .repository_interface import IMetricsRepository
from .repository_postgres import PostgresMetricsRepository


class MetricsRepositoryFactory:
    """
    Factory for creating the appropriate repository based on the settings.

    Supported types:
    - postgres: PostgreSQL
    - file: JSONL file storage
    - (extensible: mysql, mongodb, redis, etc.)
    """

    _instance: IMetricsRepository | None = None

    @classmethod
    def create(
        cls,
        storage_type: str | None = None,
        file_path: str | Path | None = None,
    ) -> IMetricsRepository:
        """
        Create a repository based on the storage type

        Args:
            storage_type: Storage type ("postgres", "file") or None (from settings)
            file_path: Path of the JSONL file (file storage only)

        Returns:
            IMetricsRepository: Instance of the appropriate repository

        Raises:
            ValueError: If the storage type is unknown
        """
        if storage_type is None:
            storage_type = get_settings().metrics_storage_type

        if storage_type == "postgres":
            return PostgresMetricsRepository()

        if storage_type == "file":
            resolved_path = Path(file_path) if file_path else get_settings().rag_metrics_file
            return FileMetricsRepository(resolved_path)

        raise ValueError(f"Nieznany typ storage: {storage_type}. Wspierane: postgres, file")

    @classmethod
    def get_singleton(cls, storage_type: str | None = None) -> IMetricsRepository:
        """
        Get the singleton repository instance.

        On the first call it creates the instance, later calls return the same one.
        """
        if cls._instance is None:
            cls._instance = cls.create(storage_type)
        return cls._instance

    @classmethod
    def reset_singleton(cls) -> None:
        """Force a singleton reset (useful in tests)"""
        if cls._instance:
            cls._instance.close()
        cls._instance = None
