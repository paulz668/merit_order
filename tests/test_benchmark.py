from datetime import date

import numpy as np
import pandas as pd

from merit_order.data.benchmark import benchmark_arrays


def hourly(days: int = 10) -> pd.DataFrame:
    index = pd.date_range("2016-01-04", periods=24 * days, freq="h")  # a Monday
    day = np.repeat(np.arange(days), 24)
    hour = np.tile(np.arange(24), days)
    return pd.DataFrame(
        {"Price": day * 100.0 + hour, "Exog A": 10_000 + day * 100.0 + hour, "Exog B": 20_000 + day * 100.0 + hour},
        index=index,
    )


def test_layout_follows_the_paper_code():
    p = benchmark_arrays(hourly(), exog_lags=(1, 7))
    assert p.days[0] == date(2016, 1, 11)  # first day with a D-7 lag
    assert p.X.shape == (3, 96 + 72 * 2 + 7) and p.Y.shape == (3, 24)
    x, d = p.X[0], 7  # day index 7 = 11 January
    # Prices, hour-major: for each hour the lags D-1, D-2, D-3, D-7.
    assert list(x[:4]) == [(d - 1) * 100, (d - 2) * 100, (d - 3) * 100, (d - 7) * 100]
    assert list(x[4:8]) == [(d - k) * 100 + 1 for k in (1, 2, 3, 7)]
    # Exogenous, hour-major: D-1 then D-7 (the paper's description) (each for every series), then D (every series).
    e = x[96:102]
    assert list(e) == [10_000 + (d - 1) * 100, 20_000 + (d - 1) * 100,
                       10_000 + (d - 7) * 100, 20_000 + (d - 7) * 100,
                       10_000 + d * 100, 20_000 + d * 100]
    assert x[102] == 10_000 + (d - 1) * 100 + 1  # next hour starts the same pattern
    # Weekday dummies last, Monday first.
    assert list(x[-7:]) == [1, 0, 0, 0, 0, 0, 0]
    assert list(p.Y[0]) == [d * 100 + h for h in range(24)]


def test_published_forecasts_used_exog_lags_d1_and_d2():
    x = benchmark_arrays(hourly()).X[0]
    d = 7
    assert list(x[96:100]) == [10_000 + (d - 1) * 100, 20_000 + (d - 1) * 100,
                               10_000 + (d - 2) * 100, 20_000 + (d - 2) * 100]
