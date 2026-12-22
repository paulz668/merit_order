from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from merit_order.models.ensemble import average_members
from merit_order.models.lear import LEAR, invariant_scale, invariant_unscale
from merit_order.models.naive import NaiveD1, NaiveD7, SeasonalNaive

N = 96


def our_layout_row(weekday: int, lags: list[float]) -> np.ndarray:
    """One X row in `feature_names` order with load only: lags, exog, weekday, product flag."""
    prices = np.concatenate([np.full(N, v) for v in lags])  # D-1, D-2, D-3, D-7
    exog = np.zeros(3 * N)
    dummies = np.zeros(7)
    dummies[weekday] = 1.0
    return np.concatenate([prices, exog, dummies, [1.0]])


# --- naive --------------------------------------------------------------------


def test_seasonal_naive_rule():
    lags = [1.0, 2.0, 3.0, 7.0]
    X = np.stack([our_layout_row(wd, lags) for wd in range(7)])
    point = SeasonalNaive().predict(X).point
    # D-7 on Monday, Saturday and Sunday; D-1 otherwise.
    assert list(point[:, 0]) == [7.0, 1.0, 1.0, 1.0, 1.0, 7.0, 7.0]
    assert point.shape == (7, N)


def test_d1_and_d7_naive():
    X = our_layout_row(2, [1.0, 2.0, 3.0, 7.0])[None, :]
    assert (NaiveD1().predict(X).point == 1.0).all()
    assert (NaiveD7().predict(X).point == 7.0).all()


# --- scaling --------------------------------------------------------------------


def test_invariant_scaling_roundtrip_and_spikes():
    ref = np.r_[np.random.default_rng(0).normal(50, 10, 1000), -500, 4000][:, None]
    z = invariant_scale(ref, ref)
    assert np.allclose(invariant_unscale(z, ref), ref)
    assert np.abs(z).max() < 15  # spikes compressed


def test_invariant_scaling_uses_normal_consistent_mad():
    ref = np.array([[1.0], [2.0], [3.0], [4.0], [100.0]])
    # median 3, absolute deviations 2,1,0,1,97 -> MAD 1, divided by the normal quantile 0.6745.
    z = invariant_scale(np.array([[4.0]]), ref)
    assert np.isclose(z[0, 0], np.arcsinh(1 / (1 / 0.6744897501960817)))


# --- LEAR -----------------------------------------------------------------------


def linear_days(n_days: int, n_periods: int, seed: int = 0):
    """Each period's price is 3 x one feature + 5, plus small noise; other features are noise.

    A linear map stays exactly linear after the invariant scaling (the MAD scales with it), so a
    correct LEAR must recover it.
    """
    rng = np.random.default_rng(seed)
    X = rng.normal(50, 10, (n_days, 4 * n_periods))
    dummies = np.eye(7)[np.arange(n_days) % 7]
    X = np.hstack([X, dummies])
    noise = rng.normal(0, 0.01, (n_days, n_periods))
    Y = 3 * X[:, :n_periods] + 5 + noise
    return X, Y


def test_lear_recovers_linear_truth():
    X, Y = linear_days(300, 24)
    m = LEAR(calibration_window=250, n_unscaled=7)
    m.fit(X[:250], Y[:250])
    err = np.abs(m.predict(X[250:]).point - Y[250:]).mean()
    assert err < 0.1


def test_lear_fits_with_more_inputs_than_days():
    X, Y = linear_days(56, 24)  # 103 inputs, 56 days
    m = LEAR(calibration_window=56, n_unscaled=7)
    m.fit(X, Y)
    assert m.predict(X[:3]).point.shape == (3, 24)


def test_lear_parallel_equals_serial():
    X, Y = linear_days(120, 24)
    a, b = LEAR(84, n_unscaled=7, n_jobs=1), LEAR(84, n_unscaled=7, n_jobs=4)
    a.fit(X[:100], Y[:100])
    b.fit(X[:100], Y[:100])
    assert np.array_equal(a.predict(X[100:]).point, b.predict(X[100:]).point)


def test_lear_name_and_window():
    m = LEAR(1092)
    assert m.name == "lear_1092" and m.calibration_window == 1092


# --- ensemble -----------------------------------------------------------------


def member_rows(name: str, days: list[date], value: float, fit: float) -> pd.DataFrame:
    rows = []
    for d in days:
        for s in range(2):
            rows.append(
                dict(ts=pd.Timestamp(d, tz="UTC") + pd.Timedelta(minutes=15 * s), day=d, slot=s,
                     model=name, recal_day=d, y_true=10.0, y_pred=value,
                     fit_seconds=fit if s == 0 else 0.0, predict_seconds=0.1 if s == 0 else 0.0,
                     effective_window_days=56)
            )
    return pd.DataFrame(rows)


def test_ensemble_averages_members_that_exist():
    d1, d2 = date(2024, 6, 3), date(2024, 6, 4)
    results = pd.concat([
        member_rows("lear_56", [d1, d2], 1.0, 2.0),
        member_rows("lear_84", [d1, d2], 3.0, 4.0),
        member_rows("lear_1092", [d2], 8.0, 6.0),  # window full only from d2 (D-016)
    ])
    ens = average_members(results, ["lear_56", "lear_84", "lear_1092", "lear_1456"], "lear_ens")
    by_day = ens.groupby("day")
    assert by_day.y_pred.first().to_dict() == {d1: 2.0, d2: 4.0}
    assert by_day.n_members.first().to_dict() == {d1: 2, d2: 3}
    # Cost of the ensemble is the cost of all its members.
    assert by_day.fit_seconds.sum().to_dict() == {d1: 6.0, d2: 12.0}
    assert (ens.model == "lear_ens").all() and len(ens) == 4
