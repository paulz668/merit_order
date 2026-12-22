"""Point-forecast error metrics, error breakdowns and the cost summary (Task 9).

All metrics work on backtest results (walkforward.COLUMNS): one row per model and real period.
A model is only ever compared with another over the periods both have, so a model that skips
days (for example while its calibration window fills) is not compared on easier or harder days.
"""

from datetime import date

import numpy as np
import pandas as pd

from merit_order.data.switch import SWITCH_DATE
from merit_order.timegrid import TZ

HOLDOUT_START = date(2025, 12, 1)  # headline period starts here; earlier days are development
NAIVE = "naive_seasonal"  # the paper's reference for rMAE
KEY = ["day", "slot"]  # identifies a period in the results


def mae(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(f))))


def rmse(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(f)) ** 2)))


def smape(y: np.ndarray, f: np.ndarray) -> float:
    """The paper's sMAPE, as a fraction: mean of 2|y - f| / (|y| + |f|).

    A term with y = f = 0 is 0/0 and counted as 0 (both are exactly right). With prices near
    zero the terms explode, which is why rMAE is the headline metric and sMAPE is only reported.
    """
    y, f = np.asarray(y, dtype=float), np.asarray(f, dtype=float)
    num, den = 2 * np.abs(y - f), np.abs(y) + np.abs(f)
    terms = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    return float(np.mean(terms))


def _paired(results: pd.DataFrame, model: str, reference: str) -> pd.DataFrame:
    """Rows of `model` with the reference's forecast for the same period, inner join."""
    a = results.loc[results.model == model, KEY + ["y_true", "y_pred"]]
    b = results.loc[results.model == reference, KEY + ["y_pred"]].rename(columns={"y_pred": "y_ref"})
    return a.merge(b, on=KEY, how="inner")


def rmae(results: pd.DataFrame, model: str, naive: str = NAIVE) -> float:
    """MAE of `model` divided by the MAE of the naive model over the same periods.

    Scale-free: an rMAE of 0.6 means 40% smaller errors than the naive forecast, whether prices
    are at 40 or 400 EUR/MWh. That makes regimes such as 2022 comparable with calm years.
    """
    p = _paired(results, model, naive)
    if p.empty:
        return float("nan")
    return mae(p.y_true, p.y_pred) / mae(p.y_true, p.y_ref)


def _with_keys(results: pd.DataFrame) -> pd.DataFrame:
    """Add the grouping keys: year, local hour, quarter-hour in the hour, product period, split.

    Hours are local (Berlin), so hour 18 is the evening peak in winter and in summer. Rows from
    prepared inputs (the paper's hourly datasets) have no timestamp; their slot is the hour.
    """
    out = results.copy()
    local = pd.DatetimeIndex(out["ts"]).tz_convert(TZ)
    has_ts = ~pd.isna(out["ts"]).to_numpy()
    out["hour"] = np.where(has_ts, local.hour, out["slot"]).astype(int)
    out["qh_in_hour"] = np.where(has_ts, local.minute // 15, 0).astype(int)
    days = pd.to_datetime(out["day"]).dt.date
    out["year"] = pd.to_datetime(out["day"]).dt.year
    out["period"] = np.where(days < SWITCH_DATE, "pre_switch", "post_switch")
    out["split"] = np.where(days < HOLDOUT_START, "development", "holdout")
    return out


def breakdown(results: pd.DataFrame, by: list[str], naive: str = NAIVE) -> pd.DataFrame:
    """MAE, RMSE, rMAE and sMAPE per model and group; keys from `_with_keys`.

    rMAE in each group compares with the naive model over the same periods in that group, and is
    NaN where the naive model is missing.
    """
    keyed = _with_keys(results)
    rows = []
    for group, part in keyed.groupby(by, sort=True):
        group = group if isinstance(group, tuple) else (group,)
        for model, m in part.groupby("model", sort=True):
            rows.append({
                **dict(zip(by, group)),
                "model": model,
                "mae": mae(m.y_true, m.y_pred),
                "rmse": rmse(m.y_true, m.y_pred),
                "rmae": rmae(part, model, naive) if (part.model == naive).any() else float("nan"),
                "smape": smape(m.y_true, m.y_pred),
                "n": len(m),
            })
    return pd.DataFrame(rows)


def cost_summary(results: pd.DataFrame, tuning_seconds: dict[str, float] | None = None) -> pd.DataFrame:
    """Compute cost per model.

    Fit cost is summed per recalibration (one fit or one ensemble of fits), prediction cost per
    delivery day. `backtest_hours` is the total of both. `tuning_hours` is the one-off search
    cost (D-018), given by the caller, NaN for models that weren't tuned.
    """
    tuning_seconds = tuning_seconds or {}
    rows = {}
    for model, m in results.groupby("model", sort=True):
        fits = m.groupby("recal_day")["fit_seconds"].sum()
        predicts = m.groupby("day")["predict_seconds"].sum()
        rows[model] = {
            "fit_seconds_mean": fits.mean(),
            "fit_seconds_median": fits.median(),
            "fit_seconds_p95": fits.quantile(0.95),
            "predict_seconds_mean": predicts.mean(),
            "predict_seconds_median": predicts.median(),
            "predict_seconds_p95": predicts.quantile(0.95),
            "n_fits": len(fits),
            "n_days": len(predicts),
            "backtest_hours": (fits.sum() + predicts.sum()) / 3600,
            "tuning_hours": tuning_seconds.get(model, float("nan")) / 3600,
        }
    return pd.DataFrame.from_dict(rows, orient="index")
