"""When each panel value becomes public: the `available_at` rule of every column.

A value may be used to forecast delivery day D only if it is available before gate closure
(12:00 Berlin on D-1). Each rule maps the UTC start of a quarter-hour to the moment its value
becomes known. Decisions behind the forecast rules: D-003 and D-004 in docs/decisions.md.
"""

from collections.abc import Callable

import pandas as pd

from merit_order.timegrid import QUARTER_HOUR, TZ


def _previous_day_at(hour: int) -> Callable[[pd.DatetimeIndex], pd.DatetimeIndex]:
    """Wall-clock `hour`:00 Berlin on the day before each delivery day."""

    def rule(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
        local_midnight = index.tz_convert(TZ).tz_localize(None).normalize()
        moment = local_midnight - pd.Timedelta(days=1) + pd.Timedelta(hours=hour)
        return moment.tz_localize(TZ).tz_convert("UTC")

    return rule


def _hour_after_period_end(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    # Actuals are due one hour after the period ends (Reg. 543/2013, Art. 6.1(a) and 16.1(b)).
    return index + QUARTER_HOUR + pd.Timedelta(hours=1)


def _always_known(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex([pd.Timestamp.min.tz_localize("UTC")] * len(index))


AVAILABILITY: dict[str, Callable[[pd.DatetimeIndex], pd.DatetimeIndex]] = {
    # Auction results come out around 12:45-13:00 on D-1.
    "price": _previous_day_at(13),
    # Whether the price was filled is known as soon as the price is.
    "price_filled": _previous_day_at(13),
    # Due two hours before gate closure. Later revisions cannot be ruled out (D-004).
    "load_fc": _previous_day_at(10),
    # ENTSO-E wind and solar forecasts are due by 18:00 on D-1, after gate closure (D-003).
    "wind_on_fc": _previous_day_at(18),
    "wind_off_fc": _previous_day_at(18),
    "solar_fc": _previous_day_at(18),
    # Our own forecast (Task 5b): fixed an hour before gate closure (D-010).
    "wind_on_fc_own": _previous_day_at(11),
    "wind_off_fc_own": _previous_day_at(11),
    "solar_fc_own": _previous_day_at(11),
    "load_act": _hour_after_period_end,
    "wind_on_act": _hour_after_period_end,
    "wind_off_act": _hour_after_period_end,
    "solar_act": _hour_after_period_end,
    # Fixed by the market design, known in advance.
    "product_resolution": _always_known,
}
