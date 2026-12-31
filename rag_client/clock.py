"""Single source of "now" for the package.

Feature logic must never call ``datetime.now()`` directly:

- "now" goes through :func:`utc_now` / :func:`utc_now_iso`,
- stored timestamps are always UTC (ISO-8601 with offset),
- :func:`to_utc` normalizes legacy naive values (presumed local) so they
  can be compared with aware instants safely.
"""

from datetime import UTC, datetime


def utc_now() -> datetime:
    """The current instant as a timezone-aware UTC datetime."""
    return datetime.now(UTC)


def utc_now_iso() -> str:
    """UTC "now" as an ISO-8601 string (the format used for stored timestamps)."""
    return datetime.now(UTC).isoformat()


def to_utc(value: datetime) -> datetime:
    """Normalize to aware UTC; naive values are presumed to be local time."""
    if value.tzinfo is None:
        return value.astimezone(UTC)
    return value.astimezone(UTC)
