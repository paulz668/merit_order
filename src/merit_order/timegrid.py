"""Delivery days, quarter-hours and the day-ahead decision time.

Timestamps are stored in UTC, because local time is ambiguous for one hour every October
and skips one every March. The market, however, trades *local* calendar days, so a delivery
day has 96 quarter-hours, except 92 and 100 on the two days the clocks change.
"""

from datetime import date, timedelta

import numpy as np
import pandas as pd

TZ = "Europe/Berlin"
QUARTER_HOUR = pd.Timedelta("15min")


def _local_midnight(day: date) -> pd.Timestamp:
    return pd.Timestamp(day).tz_localize(TZ)


def delivery_day_index(day: date) -> pd.DatetimeIndex:
    """UTC start times of every quarter-hour in the local delivery day."""
    start = _local_midnight(day).tz_convert("UTC")
    end = _local_midnight(day + timedelta(days=1)).tz_convert("UTC")
    return pd.date_range(start, end, freq=QUARTER_HOUR, inclusive="left")


def gate_closure(day: date) -> pd.Timestamp:
    """Latest moment at which a bid for `day` can be changed: 12:00 local time on the day before.

    Every leakage rule is anchored here: a forecast for `day` may only use values that were
    published before this time.
    """
    # Build noon as wall-clock time. Adding 12 hours to midnight would be wrong on DST days.
    noon = pd.Timestamp(day - timedelta(days=1)) + pd.Timedelta(hours=12)
    return noon.tz_localize(TZ).tz_convert("UTC")


def local_day(ts: pd.DatetimeIndex) -> np.ndarray:
    """Delivery day (local calendar date) of each UTC timestamp."""
    return ts.tz_convert(TZ).date


def local_qh_of_day(ts: pd.DatetimeIndex) -> np.ndarray:
    """Position of each quarter-hour in its delivery day: 0..95, or up to 91/99 on DST days."""
    # Elapsed time since local midnight, not wall-clock time, so the repeated hour in
    # October gets its own positions.
    midnight = ts.tz_convert(TZ).normalize().tz_convert("UTC")
    return np.asarray((ts - midnight) // QUARTER_HOUR)
