"""Synthetic 15-minute panels for tests that need whole days of every panel column."""

from collections.abc import Callable
from datetime import date, timedelta

import numpy as np
import pandas as pd

from merit_order.data.availability import AVAILABILITY
from merit_order.data.switch import SWITCH_DATE
from merit_order.timegrid import TZ, local_day, local_qh_of_day


def local_quarter_hours(first: date, last: date) -> pd.DatetimeIndex:
    """UTC start of every quarter-hour from local midnight of `first` to the end of `last`."""
    start = pd.Timestamp(first).tz_localize(TZ)
    end = pd.Timestamp(last + timedelta(days=1)).tz_localize(TZ)
    return pd.date_range(start, end, freq="15min", inclusive="left").tz_convert("UTC")


def synthetic_panel(
    first: date = date(2024, 5, 1),
    last: date = date(2024, 6, 30),
    price: Callable[[pd.DatetimeIndex], np.ndarray] | None = None,
) -> pd.DataFrame:
    """Every AVAILABILITY column filled with distinct, finite values.

    Default price: day ordinal * 1000 + position in the day, so every value says which day and
    quarter-hour it came from. Before the switch, prices are constant within each hour, as the
    hourly product was.
    """
    index = local_quarter_hours(first, last)
    days = local_day(index)
    position = local_qh_of_day(index)
    ordinal = np.array([d.toordinal() for d in days], dtype=float)
    hourly = days < SWITCH_DATE
    panel = pd.DataFrame(index=index)
    for i, column in enumerate(AVAILABILITY):
        panel[column] = ordinal * 10 + i + position / 1000
    if price is None:
        slot = np.where(hourly, position - position % 4, position)
        panel["price"] = ordinal * 1000 + slot
    else:
        panel["price"] = price(index)
    panel["product_resolution"] = np.where(hourly, 60, 15)
    panel["price_filled"] = False
    return panel


def poison_after(panel: pd.DataFrame, cutoff: pd.Timestamp, value: float) -> pd.DataFrame:
    """Overwrite every cell that becomes public at or after `cutoff` with `value`."""
    poisoned = panel.copy()
    for column, rule in AVAILABILITY.items():
        if column in poisoned:
            late = rule(poisoned.index) >= cutoff
            poisoned[column] = poisoned[column].astype(float)
            poisoned.loc[late, column] = value
    return poisoned
