"""Day-level model inputs: everything a model may know about delivery day D at 12:00 on D-1.

Models see each day as vectors of 96 quarter-hour slots in local wall-clock time, as the
epftoolbox models do with 24 hours. Inputs (decision D-014):

- prices of D-1, D-2, D-3 and D-7, all 96 slots (the price of D is never an input);
- exogenous forecasts for D, D-1 and D-7: the load forecast, plus our own wind
  (onshore + offshore) and solar forecasts where they exist;
- the day of the week, as 7 dummies (Monday first);
- the product flag: 0 for the hourly product before the switch, 1 for quarter-hours.

Every input is read from the panel after `mask_unavailable` at gate closure of D, so a value
published at or after 12:00 on D-1 cannot reach a model. Only the target, the price of D, is
read from the unmasked panel.

Clock-change days (decision D-013): the 92-period spring day fills the missing hour's slots
with the hour before it; on the 100-period autumn day the repeated hour's two occurrences are
averaged, and `from_slots` writes the slot value back to both.
"""

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from merit_order.data.availability import AVAILABILITY
from merit_order.data.panel import mask_unavailable
from merit_order.timegrid import TZ, delivery_day_index, gate_closure

N_SLOTS = 96
PRICE_LAGS = [1, 2, 3, 7]  # days before D
EXOG_DAYS = [0, 1, 7]  # D, D-1, D-7

# Inputs built from several panel columns: each is the sum of its parts. A missing part makes
# the sum missing, so the day is skipped rather than silently using half of the wind.
DERIVED = {"wind_fc_own": ["wind_on_fc_own", "wind_off_fc_own"]}

EXOG_WITHOUT_RES = ["load_fc"]
EXOG_WITH_RES = ["load_fc", "wind_fc_own", "solar_fc_own"]


@dataclass
class DayInputs:
    day: date
    price_lags: np.ndarray  # (4, 96): D-1, D-2, D-3, D-7
    exog: np.ndarray  # (n_exog, 3, 96): column, then D, D-1, D-7
    weekday: np.ndarray  # (7,) one-hot, Monday first
    product_flag: int  # 0 hourly product, 1 quarter-hourly
    target: np.ndarray | None  # (96,) price of D, only when asked for


def _wall_clock_slots(index: pd.DatetimeIndex) -> np.ndarray:
    local = index.tz_convert(TZ)
    return np.asarray(local.hour * 4 + local.minute // 15)


def to_slots(values: pd.Series, day: date) -> np.ndarray:
    """The real periods of `day` (92, 96 or 100) as 96 local wall-clock slots."""
    index = delivery_day_index(day)
    if not values.index.equals(index):
        raise ValueError(f"values are not the {len(index)} periods of {day}")
    by_slot = pd.Series(values.to_numpy(dtype=float)).groupby(_wall_clock_slots(index)).mean()
    slots = by_slot.reindex(range(N_SLOTS)).to_numpy(copy=True)
    # Spring: the skipped hour copies the hour before it, quarter by quarter.
    missing = np.flatnonzero(~np.isin(np.arange(N_SLOTS), by_slot.index))
    slots[missing] = slots[missing - 4]
    return slots


def from_slots(slots: np.ndarray, day: date) -> pd.Series:
    """96 slot values back on the real UTC periods of `day`."""
    index = delivery_day_index(day)
    return pd.Series(np.asarray(slots)[_wall_clock_slots(index)], index=index)


def _column(window: pd.DataFrame, name: str) -> pd.Series:
    parts = DERIVED.get(name, [name])
    for part in parts:
        if part not in AVAILABILITY:
            # mask_unavailable only masks columns it has a rule for; without one, a value
            # from the future would pass straight through.
            raise KeyError(f"{part!r} has no availability rule")
    return window[parts].sum(axis=1, min_count=len(parts)).where(window[parts].notna().all(axis=1))


def _day_slots(series: pd.Series, day: date) -> np.ndarray:
    return to_slots(series.reindex(delivery_day_index(day)), day)


def day_inputs(
    panel: pd.DataFrame,
    day: date,
    with_target: bool = False,
    exog_columns: list[str] = EXOG_WITH_RES,
) -> DayInputs | None:
    """Inputs for delivery day `day`, or None if any of them is missing."""
    first = delivery_day_index(day - timedelta(days=max(PRICE_LAGS)))[0]
    last = delivery_day_index(day)[-1]
    # Mask only the days needed, not the whole history: same result, far less work.
    window = mask_unavailable(panel.loc[first:last], gate_closure(day))

    price_lags = np.stack(
        [_day_slots(window["price"], day - timedelta(days=k)) for k in PRICE_LAGS]
    )
    exog = np.stack(
        [
            [_day_slots(_column(window, name), day - timedelta(days=k)) for k in EXOG_DAYS]
            for name in exog_columns
        ]
    ).reshape(len(exog_columns), len(EXOG_DAYS), N_SLOTS)
    flag = window["product_resolution"].reindex(delivery_day_index(day))
    target = _day_slots(panel["price"], day) if with_target else None

    parts = [price_lags, exog, flag.to_numpy(dtype=float)]
    if target is not None:
        parts.append(target)
    if any(np.isnan(p).any() for p in parts):
        return None
    weekday = np.zeros(7)
    weekday[day.weekday()] = 1.0
    return DayInputs(
        day=day,
        price_lags=price_lags,
        exog=exog,
        weekday=weekday,
        product_flag=int((flag == 15).all()),
        target=target,
    )


def daily_inputs_table(
    panel: pd.DataFrame, days: list[date], exog_columns: list[str] = EXOG_WITH_RES
) -> tuple[list[DayInputs], list[date]]:
    """Inputs with targets for `days`, and the days skipped because something was missing."""
    inputs, skipped = [], []
    for day in days:
        x = day_inputs(panel, day, with_target=True, exog_columns=exog_columns)
        if x is None:
            skipped.append(day)
        else:
            inputs.append(x)
    return inputs, skipped


def feature_names(exog_columns: list[str]) -> list[str]:
    """Names of the columns of `stack`'s X, in order.

    price_d{lag}_s{slot} for each lag, then {column}_d{days back}_s{slot} for each exogenous
    column and day, then weekday_0..6 (Monday = 0), then product_flag.
    """
    names = [f"price_d{k}_s{s}" for k in PRICE_LAGS for s in range(N_SLOTS)]
    names += [f"{c}_d{k}_s{s}" for c in exog_columns for k in EXOG_DAYS for s in range(N_SLOTS)]
    names += [f"weekday_{i}" for i in range(7)] + ["product_flag"]
    return names


def stack(inputs: list[DayInputs]) -> tuple[np.ndarray, np.ndarray]:
    """Flat X (days x features, order of `feature_names`) and Y (days x 96)."""
    X = np.stack(
        [
            np.concatenate(
                [x.price_lags.ravel(), x.exog.ravel(), x.weekday, [float(x.product_flag)]]
            )
            for x in inputs
        ]
    )
    Y = np.stack([x.target for x in inputs])
    return X, Y
