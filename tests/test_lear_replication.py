"""LEAR against the authors' own 2020 code, on random test months of all five markets (D-017).

The reference forecasts are made by scripts/epftoolbox_reference.py with the libraries of 2020.
Run with: uv run pytest -m slow
"""

import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from merit_order.backtest.walkforward import run_backtest
from merit_order.data.benchmark import benchmark_arrays, load_benchmark
from merit_order.models.lear import LEAR

EVIDENCE = Path(__file__).parent / "evidence" / "epftoolbox_2020"
MONTHS = json.loads((EVIDENCE / "months.json").read_text())["months"]
WINDOWS = (56, 84, 1092, 1456)
# References are saved with 10 decimals; ours and theirs differ by about 1e-12.
TOLERANCE = 1e-8

CASES = [(m, w, month) for m, months in MONTHS.items() for month in months for w in WINDOWS]


@pytest.mark.slow
@pytest.mark.parametrize("market,window,month", CASES)
def test_lear_equals_authors_2020_code(market, window, month):
    reference = pd.read_csv(EVIDENCE / f"{market}_{window}_{month}.csv", index_col=0, parse_dates=True)
    period = pd.Period(month, freq="M")
    start, end = period.start_time.date(), period.end_time.date() + timedelta(days=1)
    prepared = benchmark_arrays(load_benchmark(market))
    # The paper's code trains on window - 7 days: its first week only supplies lags.
    result = run_backtest(lambda: LEAR(window - 7, n_unscaled=7), prepared, start, end,
                          recalibrate_every_days=1, cache_dir=None, n_jobs=8)
    assert len(result) == len(reference)
    assert np.abs(result.y_pred.to_numpy() - reference.forecast.to_numpy()).max() < TOLERANCE
