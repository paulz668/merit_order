"""Walk-forward (rolling-origin) backtest: one forecast per delivery day, as made at 12:00 on D-1.

Recalibration days are start, start + k, start + 2k, ... At a recalibration day R a fresh model
is fitted on days before R (within its calibration window) and forecasts days R ... R+k-1, each
from that day's own inputs. Training on days before R is leak-free: the latest target, the price
of R-1, is published at 13:00 on R-2, before gate closure for R. Weekly recalibration (k = 7) is
the project default because of hardware limits; k = 1 is the paper's protocol (replication).

Each block (one recalibration and its forecasts) is independent, so blocks can run in parallel
and are cached one file per block.
"""

import time
from collections.abc import Callable
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from merit_order.features.day_inputs import EXOG_WITH_RES, DayInputs, day_inputs, from_slots
from merit_order.models.base import Model
from merit_order.timegrid import TZ, delivery_day_index

COLUMNS = ["ts", "day", "slot", "model", "recal_day", "y_true", "y_pred",
           "recal_seconds", "predict_seconds", "effective_window_days"]

# The DE-LU bidding zone starts here; earlier German prices belong to DE-AT-LU.
DE_LU_START = date(2018, 10, 1)


def run_backtest(
    make_model: Callable[[], Model],
    data: pd.DataFrame | list[DayInputs],
    start: date,
    end: date,
    recalibrate_every_days: int = 7,
    cache_dir: Path | None = Path("data/backtests"),
    n_jobs: int = 1,
    exog_columns: list[str] = EXOG_WITH_RES,
    history_policy: Literal["all_available", "skip"] = "all_available",
    skipped_path: Path | None = None,
) -> pd.DataFrame:
    """Forecast every delivery day from `start` up to but excluding `end`.

    `data` is the panel, or prepared inputs (the paper's benchmark data). Returns one row per
    real period (92/96/100 per day; one per slot for prepared inputs). Cost columns carry a time
    only on the first row of a day, so summing a column gives the total. Skipped days and their
    reasons are in `result.attrs["skipped"]`.

    `history_policy` applies when a model's window reaches back before the data starts:
    "all_available" trains on what exists and records `effective_window_days`; "skip" leaves
    those days out.
    """
    probe = make_model()
    window = probe.calibration_window
    on_panel = isinstance(data, pd.DataFrame)
    inputs, history_start = _inputs_by_day(data, start, end, window, exog_columns)

    blocks, skipped = [], []
    k = recalibrate_every_days
    recal_day = start
    while recal_day < end:
        block_days = [recal_day + timedelta(days=i) for i in range(k) if recal_day + timedelta(days=i) < end]
        lo = history_start if window is None else max(history_start, recal_day - timedelta(days=window))
        train = [x for d, x in inputs.items() if lo <= d < recal_day and x is not None]
        short = window is not None and recal_day - timedelta(days=window) < history_start
        reason = None
        if not train:
            reason = "no training data"
        elif short and history_policy == "skip":
            reason = "history shorter than calibration window"
        predict = []
        for d in block_days:
            if reason is not None:
                skipped.append((d, reason))
            elif inputs.get(d) is None:
                skipped.append((d, "inputs or target missing"))
            else:
                predict.append(inputs[d])
        if predict:
            truth = {x.day: _truth(data, x) for x in predict}
            blocks.append((recal_day, train, predict, truth))
        recal_day += timedelta(days=k)

    key = "+".join(exog_columns) if on_panel else "prepared"
    jobs = [
        delayed(_cached_block)(make_model, b, k, cache_dir and cache_dir / probe.name / f"k{k}" / key, on_panel)
        for b in blocks
    ]
    parts = Parallel(n_jobs=n_jobs)(jobs) if n_jobs > 1 else [job[0](*job[1], **job[2]) for job in jobs]

    result = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=COLUMNS)
    skipped_frame = pd.DataFrame(skipped, columns=["day", "reason"])
    skipped_frame.insert(1, "model", probe.name)
    result.attrs["skipped"] = skipped_frame
    if skipped_path is not None and not skipped_frame.empty:
        skipped_path.parent.mkdir(parents=True, exist_ok=True)
        skipped_frame.to_csv(skipped_path, mode="a", header=not skipped_path.exists(), index=False)
    return result


def _inputs_by_day(data, start, end, window, exog_columns) -> tuple[dict[date, DayInputs | None], date]:
    """Inputs with targets for every day a block may need, built once."""
    if not isinstance(data, pd.DataFrame):
        by_day = {x.day: x for x in data}
        return dict(sorted(by_day.items())), min(by_day)
    first_local = data.index[0].tz_convert(TZ).date()
    history_start = max(first_local, DE_LU_START)
    first = history_start if window is None else max(history_start, start - timedelta(days=window))
    days = [first + timedelta(days=i) for i in range((end - first).days)]
    return {d: day_inputs(data, d, with_target=True, exog_columns=exog_columns) for d in days}, history_start


def _truth(data, x: DayInputs) -> pd.Series:
    """Realised prices on the real periods (all 100 on the autumn day), or the target slots."""
    if isinstance(data, pd.DataFrame):
        return data.loc[delivery_day_index(x.day), "price"]
    return pd.Series(x.target)


def _cached_block(make_model, block, k, cache_dir: Path | None, on_panel: bool) -> pd.DataFrame:
    recal_day, _, predict, _ = block
    path = cache_dir / f"{recal_day}_{len(predict)}.parquet" if cache_dir else None
    if path is not None and path.exists():
        return pd.read_parquet(path)
    frame = _run_block(make_model, block, on_panel)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        frame.to_parquet(partial)
        partial.replace(path)
    return frame


def _run_block(make_model, block, on_panel: bool) -> pd.DataFrame:
    recal_day, train, predict, truth = block
    model = make_model()
    began = time.perf_counter()
    model.recalibrate(train)
    recal_seconds = time.perf_counter() - began
    effective = (recal_day - min(x.day for x in train)).days

    frames = []
    for i, x in enumerate(predict):
        began = time.perf_counter()
        # The model gets the day's inputs without the price it has to forecast.
        forecast = model.predict(replace(x, target=None))
        predict_seconds = time.perf_counter() - began

        y_true = truth[x.day]
        if on_panel:
            ts = y_true.index
            to_periods = lambda slots, d=x.day: from_slots(slots, d).to_numpy()  # noqa: E731
            slot = np.asarray(ts.tz_convert(TZ).hour * 4 + ts.tz_convert(TZ).minute // 15)
        else:
            ts = pd.DatetimeIndex([pd.NaT] * len(y_true))
            to_periods = np.asarray
            slot = np.arange(len(y_true))
        n = len(y_true)
        frame = pd.DataFrame(
            {
                "ts": ts,
                "day": x.day,
                "slot": slot,
                "model": model.name,
                "recal_day": recal_day,
                "y_true": y_true.to_numpy(),
                "y_pred": to_periods(forecast.point),
            }
        )
        for level, values in (forecast.quantiles or {}).items():
            frame[f"q_{level}"] = to_periods(values)
        frame["recal_seconds"] = np.r_[recal_seconds if i == 0 else 0.0, np.zeros(n - 1)]
        frame["predict_seconds"] = np.r_[predict_seconds, np.zeros(n - 1)]
        frame["effective_window_days"] = effective
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
