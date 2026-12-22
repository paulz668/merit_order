"""The paper's hourly benchmark datasets (Lago et al. 2021) and their inputs in the paper's order.

Datasets (Zenodo record 4624805): one CSV per market, hourly, columns price and two exogenous
day-ahead forecasts. The published forecasts are in the epftoolbox repository, folder
`forecasts/`. Both are cached in data/benchmark/.

The feature order copies epftoolbox's `LEAR._build_and_split_XYs`. LASSO is solved by
coordinate descent, whose result depends slightly on the order of the columns, so matching the
published forecasts to rounding needs the same order.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from merit_order.backtest.walkforward import Prepared

MARKETS = ["NP", "PJM", "BE", "FR", "DE"]
DATASET_URL = "https://zenodo.org/records/4624805/files/{market}.csv"
FORECASTS_URL = (
    "https://raw.githubusercontent.com/jeslago/epftoolbox/master/forecasts/"
    "Forecasts_{market}_DNN_LEAR_ensembles.csv"
)
CACHE = Path("data/benchmark")
PRICE_LAGS = [1, 2, 3, 7]
# The paper describes exogenous lags D-1 and D-7, and the current epftoolbox code uses them. The
# code that produced the published forecasts (2020) used D-1 and D-2; it was changed in 2024
# ("Fixes #8"). Replicating the published numbers therefore needs D-1 and D-2.
PAPER_EXOG_LAGS = (1, 7)
PUBLISHED_EXOG_LAGS = (1, 2)


def _cached(url: str, path: Path) -> Path:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = pd.read_csv(url, index_col=0)
        partial = path.with_suffix(".partial")
        frame.to_csv(partial)
        partial.replace(path)
    return path


def load_benchmark(market: str, cache: Path = CACHE) -> pd.DataFrame:
    """Hourly data: first column the price, the others the exogenous forecasts."""
    path = _cached(DATASET_URL.format(market=market), cache / "datasets" / f"{market}.csv")
    return pd.read_csv(path, index_col=0, parse_dates=True)


def load_published_forecasts(market: str, cache: Path = CACHE) -> pd.DataFrame:
    name = f"Forecasts_{market}_DNN_LEAR_ensembles.csv"
    path = _cached(FORECASTS_URL.format(market=market), cache / "forecasts" / name)
    return pd.read_csv(path, index_col=0, parse_dates=True)


def benchmark_arrays(data: pd.DataFrame, exog_lags: tuple[int, ...] = PUBLISHED_EXOG_LAGS) -> Prepared:
    """One row per day that has all lags: X in the paper's feature order, Y the day's 24 prices."""
    n_days = len(data) // 24
    values = data.to_numpy(dtype=float)[: n_days * 24].reshape(n_days, 24, -1)
    price, exog = values[:, :, 0], values[:, :, 1:]
    n_exog = exog.shape[2]
    first = max(PRICE_LAGS)
    rows = []
    for i in range(first, n_days):
        features = []
        for h in range(24):
            features += [price[i - k, h] for k in PRICE_LAGS]
        for h in range(24):
            for k in exog_lags:
                features += [exog[i - k, h, j] for j in range(n_exog)]
            features += [exog[i, h, j] for j in range(n_exog)]
        rows.append(features)
    days = list(pd.DatetimeIndex(data.index[::24][first:n_days]).date)
    dummies = np.eye(7)[[d.weekday() for d in days]]
    X = np.hstack([np.asarray(rows), dummies])
    return Prepared(days=days, X=X, Y=price[first:])
