import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from ..clock import to_utc, utc_now
from .models import (
    ChunkingRunMetrics,
    CostMetrics,
    FullRAGMetrics,
    GenerationMetrics,
    MetricsStats,
    RetrievalMetrics,
)
from .repository_interface import IMetricsRepository

logger = logging.getLogger(__name__)


def _millis_id() -> int:
    """Current time in milliseconds — "ID" returned by the file-backed inserts."""
    return int(utc_now().timestamp() * 1000)


class FileMetricsRepository(IMetricsRepository):
    """Repository implementation for a JSONL file"""

    def __init__(self, file_path: str | Path = "rag_metrics.jsonl"):
        self.file_path = Path(file_path)
        self._ensure_file_exists()

    def _ensure_file_exists(self) -> None:
        """Ensure the file exists"""
        if not self.file_path.exists():
            self.file_path.touch()
            logger.info(f"Metrics file created: {self.file_path}")

    def initialize_schema(self) -> bool:
        """Implementation: a file has no schema"""
        self._ensure_file_exists()
        return True

    def test_connection(self) -> bool:
        """Implementation: check whether we can write to the file"""
        try:
            self._ensure_file_exists()
            return self.file_path.exists() and self.file_path.is_file()
        except Exception as e:
            logger.error(f"Test file connection failed: {e}")
            return False

    def insert_retrieval_metrics(self, metrics: RetrievalMetrics) -> int | None:
        """Implementation: append to the JSONL file"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(metrics.to_json() + "\n")
            # For a file, we return the timestamp as the "ID"
            return _millis_id()
        except Exception as e:
            logger.error(f"Error writing to file: {e}")
            return None

    def insert_generation_metrics(
        self,
        metrics: GenerationMetrics,
        retrieval_id: int | None = None,
    ) -> int | None:
        """Implementation: append generation metrics"""
        try:
            data = {
                **metrics.to_dict(),
                "retrieval_id": retrieval_id,
            }
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(data) + "\n")
            return _millis_id()
        except Exception as e:
            logger.error(f"Error saving generation metrics: {e}")
            return None

    def insert_full_metrics(self, metrics: FullRAGMetrics) -> int | None:
        """Implementation: append full metrics"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(metrics.to_json() + "\n")
            return _millis_id()
        except Exception as e:
            logger.error(f"Error saving full metrics: {e}")
            return None

    def get_retrieval_metrics(
        self,
        limit: int = 100,
        collection_name: str | None = None,
        hours: int | None = None,
        strategy: str | None = None,
    ) -> list[dict[str, Any]]:
        """Implementation: read from the file with filtering"""
        metrics: list[dict[str, Any]] = []

        try:
            with open(self.file_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue

                    # A malformed line must be skipped, not abort the whole read
                    # (the file accumulates rows from many runs).
                    try:
                        data = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        logger.warning(f"Skipping malformed metrics row: {line[:80]}...")
                        continue
                    if not isinstance(data, dict):
                        continue

                    # The file is shared between metric kinds — a retrieval row
                    # is the only one carrying both ``query`` and ``num_results``.
                    # Generation/full/cost/chunking rows are skipped here.
                    if "num_results" not in data or "query" not in data:
                        continue

                    # Filter by collection_name
                    if collection_name and data.get("collection_name") != collection_name:
                        continue

                    # Filter by retrieval strategy (dense/hybrid, E5)
                    if strategy and data.get("strategy") != strategy:
                        continue

                    # Filter by time (stored values may be legacy naive-local);
                    # a row without a valid timestamp is skipped, not fatal.
                    if hours is not None:
                        timestamp = self._parse_timestamp(data.get("timestamp"))
                        if timestamp is None:
                            logger.warning("Skipping metrics row without a valid timestamp")
                            continue
                        cutoff = utc_now() - timedelta(hours=hours)
                        if timestamp < cutoff:
                            continue

                    metrics.append(data)

            # Sort by timestamp (DESC) and limit
            metrics.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
            return metrics[:limit]

        except FileNotFoundError:
            logger.warning(f"Metrics file does not exist: {self.file_path}")
            return []
        except Exception as e:
            logger.error(f"Error reading metrics: {e}")
            return []

    @staticmethod
    def _parse_timestamp(value: Any) -> datetime | None:
        """Parse a stored timestamp (ISO string or datetime) to aware UTC."""
        if isinstance(value, datetime):
            return to_utc(value)
        if isinstance(value, str):
            try:
                return to_utc(datetime.fromisoformat(value))
            except ValueError:
                return None
        return None

    def get_aggregated_stats(
        self,
        hours: int | None = 24,
        collection_name: str | None = None,
    ) -> MetricsStats:
        """Implementation: compute statistics from the file"""
        metrics = self.get_retrieval_metrics(
            limit=10000,  # Get all
            collection_name=collection_name,
            hours=hours,
        )

        if not metrics:
            return MetricsStats(
                total_queries=0,
                avg_latency_ms=0,
                p50_latency_ms=0,
                p95_latency_ms=0,
                p99_latency_ms=0,
                avg_score=0,
                avg_results=0,
                queries_no_results=0,
            )

        # Compute statistics
        latencies = sorted(float(m["latency_ms"]) for m in metrics)
        scores = [float(m["avg_score"]) for m in metrics]
        results = [int(m["num_results"]) for m in metrics]

        def percentile(data: list[float], p: float) -> float:
            k = (len(data) - 1) * p
            f = int(k)
            c = min(f + 1, len(data) - 1)
            if f == c:
                return data[f]
            return data[f] * (c - k) + data[c] * (k - f)

        return MetricsStats(
            total_queries=len(metrics),
            avg_latency_ms=sum(latencies) / len(latencies),
            p50_latency_ms=percentile(latencies, 0.5),
            p95_latency_ms=percentile(latencies, 0.95),
            p99_latency_ms=percentile(latencies, 0.99),
            avg_score=sum(scores) / len(scores),
            avg_results=sum(results) / len(results),
            queries_no_results=sum(1 for r in results if r == 0),
        )

    def insert_chunking_metrics(self, metrics: ChunkingRunMetrics) -> int | None:
        """Implementation: append chunking metrics to the JSONL file"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(metrics.to_json() + "\n")
            return _millis_id()
        except Exception as e:
            logger.error(f"Error saving chunking metrics: {e}")
            return None

    def get_chunking_metrics(
        self,
        limit: int = 100,
        experiment_id: str | None = None,
        strategy: str | None = None,
    ) -> list[dict[str, Any]]:
        """Implementation: read chunking metrics with filtering"""
        records: list[dict[str, Any]] = []
        try:
            with open(self.file_path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    # File shared with other metric types -
                    # fetch only production chunking records
                    # (manual rows carry the "manual" marker)
                    if "experiment_id" not in data or data.get("manual"):
                        continue
                    if experiment_id and data.get("experiment_id") != experiment_id:
                        continue
                    if strategy and data.get("strategy") != strategy:
                        continue
                    records.append(data)
        except FileNotFoundError:
            logger.warning(f"Metrics file does not exist: {self.file_path}")
            return []
        except Exception as e:
            logger.error(f"Error reading chunking metrics: {e}")
            return []

        records.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return records[:limit]

    def insert_chunking_metrics_manual(self, metrics: ChunkingRunMetrics) -> int | None:
        """Implementation: append manual chunking metrics to the JSONL file"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                # "manual" marker separates manual rows from production rows
                f.write(json.dumps({**metrics.to_dict(), "manual": True}) + "\n")
            return _millis_id()
        except Exception as e:
            logger.error(f"Error saving manual chunking metrics: {e}")
            return None

    def get_chunking_metrics_manual(
        self,
        limit: int = 100,
        experiment_id: str | None = None,
        strategy: str | None = None,
    ) -> list[dict[str, Any]]:
        """Implementation: read manual chunking metrics with filtering"""
        records: list[dict[str, Any]] = []
        try:
            with open(self.file_path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if "experiment_id" not in data or not data.get("manual"):
                        continue
                    if experiment_id and data.get("experiment_id") != experiment_id:
                        continue
                    if strategy and data.get("strategy") != strategy:
                        continue
                    records.append(data)
        except FileNotFoundError:
            logger.warning(f"Metrics file does not exist: {self.file_path}")
            return []
        except Exception as e:
            logger.error(f"Error reading manual chunking metrics: {e}")
            return []

        records.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return records[:limit]

    def insert_cost_metrics(self, metrics: CostMetrics) -> int | None:
        """Implementation: append cost metrics to the JSONL file"""
        try:
            with open(self.file_path, "a", encoding="utf-8") as f:
                f.write(metrics.to_json() + "\n")
            return _millis_id()
        except Exception as e:
            logger.error(f"Error saving cost metrics: {e}")
            return None

    def get_generation_metrics(self, limit: int = 100) -> list[dict[str, Any]]:
        """Implementation: read generation metrics from the JSONL file"""
        records: list[dict[str, Any]] = []
        try:
            with open(self.file_path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    # File shared with other metric types -
                    # fetch only generation records
                    if "context_length" not in data:
                        continue
                    records.append(data)
        except FileNotFoundError:
            logger.warning(f"Metrics file does not exist: {self.file_path}")
            return []
        except Exception as e:
            logger.error(f"Error reading generation metrics: {e}")
            return []

        records.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return records[:limit]

    def get_cost_metrics(
        self,
        limit: int = 100,
        section: str | None = None,
        model: str | None = None,
    ) -> list[dict[str, Any]]:
        """Implementation: read cost metrics with filtering"""
        records: list[dict[str, Any]] = []
        try:
            with open(self.file_path, encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    # File shared with other metric types -
                    # fetch only cost records
                    if "section" not in data:
                        continue
                    if section and data.get("section") != section:
                        continue
                    if model and data.get("model") != model:
                        continue
                    records.append(data)
        except FileNotFoundError:
            logger.warning(f"Metrics file does not exist: {self.file_path}")
            return []
        except Exception as e:
            logger.error(f"Error reading cost metrics: {e}")
            return []

        records.sort(key=lambda x: str(x.get("timestamp", "")), reverse=True)
        return records[:limit]

    def close(self) -> None:
        """Implementation: nothing to close for a file"""
        pass
