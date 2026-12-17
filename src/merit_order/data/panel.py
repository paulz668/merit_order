"""All inputs on one 15-minute UTC grid, one column per quantity.

Values published per hour (hourly prices before the switch, some older forecasts) are repeated
in the four quarter-hours of their own hour: an hourly product settles at one price for the
whole hour (decision D-006). A missing value stays missing; nothing is filled across a gap.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from merit_order.data.switch import SWITCH_DATE
from merit_order.timegrid import QUARTER_HOUR, TZ, local_day

# (dataset, column in the raw frame) -> panel column
SOURCES = {
    ("price", "price"): "price",
    ("load_forecast", "Forecasted Load"): "load_fc",
    ("load_actual", "Actual Load"): "load_act",
    ("wind_solar_forecast", "Wind Onshore"): "wind_on_fc",
    ("wind_solar_forecast", "Wind Offshore"): "wind_off_fc",
    ("wind_solar_forecast", "Solar"): "solar_fc",
    ("generation_actual", "Wind Onshore|Actual Aggregated"): "wind_on_act",
    ("generation_actual", "Wind Offshore|Actual Aggregated"): "wind_off_act",
    ("generation_actual", "Solar|Actual Aggregated"): "solar_act",
}


OWN_FORECAST_COLUMNS = ["wind_on_fc_own", "wind_off_fc_own", "solar_fc_own"]


def build_panel(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Combine raw frames from `fetch_dataset` into the 15-minute panel."""
    grid = _grid(raw)
    panel = pd.DataFrame(index=grid)
    for (dataset, column), name in SOURCES.items():
        if dataset in raw and column in raw[dataset]:
            panel[name] = _to_quarter_hours(raw[dataset][column], grid)
        else:
            panel[name] = np.nan
    # Our own wind and solar forecast (Task 5b) is added later; missing until then.
    for name in OWN_FORECAST_COLUMNS:
        panel[name] = np.nan
    days = local_day(grid)
    panel["product_resolution"] = np.where(days < SWITCH_DATE, 60, 15)
    # True where a missing ENTSO-E price was filled from the second source (price_checks.py).
    panel["price_filled"] = False
    return panel


def mask_unavailable(panel: pd.DataFrame, cutoff: pd.Timestamp) -> pd.DataFrame:
    """Copy of `panel` with every value that is not public before `cutoff` set to NaN."""
    from merit_order.data.availability import AVAILABILITY

    masked = panel.copy()
    for column, rule in AVAILABILITY.items():
        if column in masked:
            hidden = rule(masked.index) >= cutoff
            if hidden.any():
                masked[column] = masked[column].astype(float)
                masked.loc[hidden, column] = np.nan
    return masked


def save_panel(panel: pd.DataFrame, path: Path = Path("data/processed/panel.parquet")) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    panel.to_parquet(partial)
    partial.replace(path)


def load_panel(path: Path = Path("data/processed/panel.parquet")) -> pd.DataFrame:
    return pd.read_parquet(path)


def _grid(raw: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """Every quarter-hour from the first to the last local delivery day in the data."""
    starts = [f.index.min() for f in raw.values() if len(f)]
    ends = [f.index.max() for f in raw.values() if len(f)]
    first = min(starts).tz_convert(TZ).tz_localize(None).normalize()
    last = max(ends).tz_convert(TZ).tz_localize(None).normalize() + pd.Timedelta(days=1)
    return pd.date_range(first.tz_localize(TZ), last.tz_localize(TZ), freq=QUARTER_HOUR, inclusive="left").tz_convert("UTC")


def _to_quarter_hours(series: pd.Series, grid: pd.DatetimeIndex) -> pd.Series:
    """Spread each value over the quarter-hours of its own period.

    A value's period length is the usual spacing on its local day (one hour or 15 minutes),
    so a missing value leaves its own quarter-hours empty instead of being filled from a
    neighbour.
    """
    series = series.dropna().sort_index()
    days = pd.Series(local_day(series.index), index=series.index)
    spacing = series.index.to_series().diff().groupby(days.values).transform("median")
    spacing = spacing.fillna(spacing.bfill()).fillna(QUARTER_HOUR)
    # Never stretch a value beyond one hour, e.g. on a day with only a few points.
    quarters = (spacing.clip(upper=pd.Timedelta(hours=1)) // QUARTER_HOUR).astype(int)
    parts = [
        pd.Series(series.values[quarters.values > k], index=series.index[quarters.values > k] + k * QUARTER_HOUR)
        for k in range(int(quarters.max()))
    ]
    spread = pd.concat(parts)
    spread = spread[~spread.index.duplicated(keep="first")]
    return spread.reindex(grid)
