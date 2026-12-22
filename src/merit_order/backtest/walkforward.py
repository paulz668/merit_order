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
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from merit_order.features.day_inputs import EXOG_WITH_RES, day_inputs, from_slots, stack
from merit_order.models.base import Model
from merit_order.timegrid import TZ, delivery_day_index

COLUMNS = ["ts", "day", "slot", "model", "recal_day", "y_true", "y_pred",
           "fit_seconds", "predict_seconds", "effective_window_days"]

@dataclass
class Prepared:
    """Ready-made inputs, one row per day: the paper's benchmark data in its own feature order."""

    days: list[date]
    X: np.ndarray  # (days, features)
    Y: np.ndarray  # (days, periods)


# The DE-LU bidding zone starts here; earlier German prices belong to DE-AT-LU.
DE_LU_START = date(2018, 10, 1)


def run_backtest(
    make_model: Callable[[], Model],
    data: pd.DataFrame | Prepared,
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

    `data` is the panel, or prepared arrays (the paper's benchmark data). Returns one row per
    real period (92/96/100 per day; one per slot for prepared inputs). Cost columns carry a time
    only on the first row of a day, so summing a column gives the total. Skipped days and their
    reasons are in `result.attrs["skipped"]`, a list of {"day", "model", "reason"} records.

    `history_policy` applies when a model's window reaches back before the data starts:
    "all_available" trains on what exists and records `effective_window_days`; "skip" leaves
    those days out.
    """
    probe = make_model()
    window = probe.calibration_window
    on_panel = isinstance(data, pd.DataFrame)
    rows, history_start = _rows_by_day(data, start, end, window, exog_columns)

    blocks, skipped = [], []
    k = recalibrate_every_days
    recal_day = start
    while recal_day < end:
        block_days = [recal_day + timedelta(days=i) for i in range(k) if recal_day + timedelta(days=i) < end]
        lo = history_start if window is None else max(history_start, recal_day - timedelta(days=window))
        train = [d for d, row in rows.items() if lo <= d < recal_day and row is not None]
        short = window is not None and recal_day - timedelta(days=window) < history_start
        reason = None
        if not train and window != 0:  # a window of 0 days (naive models) learns nothing
            reason = "no training data"
        elif short and history_policy == "skip":
            reason = "history shorter than calibration window"
        predict = []
        for d in block_days:
            if reason is not None:
                skipped.append((d, reason))
            elif rows.get(d) is None:
                skipped.append((d, "inputs or target missing"))
            else:
                predict.append(d)
        if predict:
            # Models with a 0-day window get empty training arrays of the right width.
            x0, y0 = rows[predict[0]]
            blocks.append(
                Block(
                    recal_day=recal_day,
                    X_train=np.stack([rows[d][0] for d in train]) if train else np.empty((0, len(x0))),
                    Y_train=np.stack([rows[d][1] for d in train]) if train else np.empty((0, len(y0))),
                    first_train_day=train[0] if train else recal_day,
                    days=predict,
                    X=np.stack([rows[d][0] for d in predict]),
                    truth=[_truth(data, d, rows[d][1]) for d in predict],
                )
            )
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
    # Stored as plain records, not a DataFrame: pandas compares attrs when results of several
    # models are concatenated, and comparing DataFrames there raises an error.
    result.attrs["skipped"] = skipped_frame.to_dict("records")
    if skipped_path is not None and not skipped_frame.empty:
        skipped_path.parent.mkdir(parents=True, exist_ok=True)
        skipped_frame.to_csv(skipped_path, mode="a", header=not skipped_path.exists(), index=False)
    return result


@dataclass
class Block:
    """One fit and the days it forecasts."""

    recal_day: date
    X_train: np.ndarray
    Y_train: np.ndarray
    first_train_day: date
    days: list[date]
    X: np.ndarray
    truth: list[pd.Series]


def _rows_by_day(data, start, end, window, exog_columns):
    """(x, y) for every day a block may need, or None where something is missing; built once."""
    if isinstance(data, Prepared):
        rows = {d: (x, y) for d, x, y in zip(data.days, data.X, data.Y)}
        return dict(sorted(rows.items())), min(data.days)
    first_local = data.index[0].tz_convert(TZ).date()
    history_start = max(first_local, DE_LU_START)
    first = history_start if window is None else max(history_start, start - timedelta(days=window))
    rows = {}
    for i in range((end - first).days):
        d = first + timedelta(days=i)
        x = day_inputs(data, d, with_target=True, exog_columns=exog_columns)
        if x is None:
            rows[d] = None
        else:
            X, Y = stack([x])
            rows[d] = (X[0], Y[0])
    return rows, history_start


def _truth(data, day: date, y: np.ndarray) -> pd.Series:
    """Realised prices on the real periods (all 100 on the autumn day), or the target row."""
    if isinstance(data, pd.DataFrame):
        return data.loc[delivery_day_index(day), "price"]
    return pd.Series(y)


def _cached_block(make_model, block: Block, k, cache_dir: Path | None, on_panel: bool) -> pd.DataFrame:
    path = cache_dir / f"{block.recal_day}_{len(block.days)}.parquet" if cache_dir else None
    if path is not None and path.exists():
        return pd.read_parquet(path)
    frame = _run_block(make_model, block, on_panel)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        frame.to_parquet(partial)
        partial.replace(path)
    return frame


def _run_block(make_model, block: Block, on_panel: bool) -> pd.DataFrame:
    model = make_model()
    began = time.perf_counter()
    model.fit(block.X_train, block.Y_train)
    fit_seconds = time.perf_counter() - began
    effective = (block.recal_day - block.first_train_day).days

    frames = []
    for i, (day, x, y_true) in enumerate(zip(block.days, block.X, block.truth)):
        began = time.perf_counter()
        # One day at a time: each forecast uses only that day's own row of inputs.
        forecast = model.predict(x[None, :])
        predict_seconds = time.perf_counter() - began

        if on_panel:
            ts = y_true.index
            local = ts.tz_convert(TZ)
            slot = np.asarray(local.hour * 4 + local.minute // 15)
            to_periods = lambda values, d=day: from_slots(values, d).to_numpy()  # noqa: E731
        else:
            ts = pd.DatetimeIndex([pd.NaT] * len(y_true))
            slot = np.arange(len(y_true))
            to_periods = np.asarray
        n = len(y_true)
        frame = pd.DataFrame(
            {
                "ts": ts,
                "day": day,
                "slot": slot,
                "model": model.name,
                "recal_day": block.recal_day,
                "y_true": y_true.to_numpy(),
                "y_pred": to_periods(forecast.point[0]),
            }
        )
        for level, values in (forecast.quantiles or {}).items():
            frame[f"q_{level}"] = to_periods(values[0])
        frame["fit_seconds"] = np.r_[fit_seconds if i == 0 else 0.0, np.zeros(n - 1)]
        frame["predict_seconds"] = np.r_[predict_seconds, np.zeros(n - 1)]
        frame["effective_window_days"] = effective
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)
