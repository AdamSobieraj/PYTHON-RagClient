"""Unit tests for the clock module — the single source of "now"."""

import os
import time
from datetime import UTC, datetime, timedelta, timezone

from rag_client.clock import to_utc, utc_now, utc_now_iso


class TestUtcNow:
    def test_is_aware_utc(self):
        now = utc_now()
        assert now.tzinfo is not None
        assert now.utcoffset() == timedelta(0)

    def test_is_current_instant(self):
        delta = abs((datetime.now(UTC) - utc_now()).total_seconds())
        assert delta < 1


class TestUtcNowIso:
    def test_roundtrips_to_aware_utc_datetime(self):
        parsed = datetime.fromisoformat(utc_now_iso())
        assert parsed.tzinfo is not None
        assert parsed.utcoffset() == timedelta(0)

    def test_is_current_instant(self):
        parsed = datetime.fromisoformat(utc_now_iso())
        delta = abs((datetime.now(UTC) - parsed).total_seconds())
        assert delta < 1


class TestToUtc:
    def test_aware_utc_passthrough(self):
        dt = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
        assert to_utc(dt) == dt

    def test_aware_other_offset_converts_to_utc(self):
        plus_two = timezone(timedelta(hours=2))
        dt = datetime(2026, 1, 2, 3, 4, 5, tzinfo=plus_two)
        assert to_utc(dt) == datetime(2026, 1, 2, 1, 4, 5, tzinfo=UTC)

    def test_naive_value_is_presumed_local(self):
        # POSIX TZ semantics: Etc/GMT-2 => local time = UTC+2.
        # tzset() is available on POSIX (the supported platform);
        # restore the previous timezone afterwards.
        original_tz = os.environ.get("TZ")
        os.environ["TZ"] = "Etc/GMT-2"
        time.tzset()
        try:
            naive = datetime(2026, 1, 2, 12, 0, 0)  # local 12:00 in UTC+2
            assert to_utc(naive) == datetime(2026, 1, 2, 10, 0, 0, tzinfo=UTC)
        finally:
            if original_tz is None:
                os.environ.pop("TZ", None)
            else:
                os.environ["TZ"] = original_tz
            time.tzset()
