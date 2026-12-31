"""Logging setup for the CLI entry points.

Library modules create standard module loggers and never configure the
root logger themselves; the entry points (``python -m rag_client`` and
``python -m rag_client.metrics.init_metrics_db``) call
:func:`configure_logging` exactly once at startup.
"""

import logging
import sys


def configure_logging(level_name: str = "INFO") -> None:
    """Configure the root logger (idempotent — safe to call twice)."""
    level = getattr(logging, level_name.upper(), logging.INFO)
    logging.basicConfig(
        level=level,
        format="[%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )
