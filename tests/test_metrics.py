"""Tests for evaluation metrics, statistical tests and the cost summary (Task 9)."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from merit_order.evaluation.metrics import HOLDOUT_START, breakdown, cost_summary, mae, rmae, rmse, smape
from merit_order.evaluation.tests_stat import diebold_mariano, giacomini_white
from merit_order.timegrid import delivery_day_index


def toy_results(models, days=30, start=date(2024, 3, 1), same_errors=False, seed=0):
    """Backtest-shaped results: one row per model and real 15-minute period.

    `models` maps a model name to the size of its errors. With `same_errors`, every model gets
    exactly the same errors.
    """
    rng = np.random.default_rng(seed)
    frames = []
    shared = {}
    for k in range(days):
        day = start + timedelta(days=k)
        ts = delivery_day_index(day)
        y = 50 + 20 * np.sin(np.arange(len(ts)) / 15) + rng.normal(0, 5, len(ts))
        noise = rng.normal(size=len(ts))
        for i, (name, scale) in enumerate(models.items()):
            e = noise if same_errors else (noise if i == 0 else rng.normal(size=len(ts)))
            shared[(day, name)] = e
            frames.append(pd.DataFrame({
                "ts": ts, "day": day, "slot": np.arange(len(ts)), "model": name,
                "recal_day": start + timedelta(days=7 * (k // 7)), "y_true": y, "y_pred": y + scale * e,
                "fit_seconds": np.r_[2.0 if k % 7 == 0 else 0.0, np.zeros(len(ts) - 1)],
                "predict_seconds": np.r_[0.01, np.zeros(len(ts) - 1)],
                "effective_window_days": 56,
            }))
    return pd.concat(frames, ignore_index=True)


def test_point_metrics_known_values():
    y, f = np.array([1.0, 2.0, 3.0]), np.array([2.0, 2.0, 5.0])
    assert mae(y, f) == pytest.approx(1.0)
    assert rmse(y, f) == pytest.approx(np.sqrt(5 / 3))
    # The paper's sMAPE: mean of 2|y - f| / (|y| + |f|), a 0/0 term counted as 0.
    assert smape(np.array([0.0, 10.0]), np.array([0.0, 30.0])) == pytest.approx(0.5 * (0 + 2 * 20 / 40))


def test_rmae_of_naive_is_one():
    r = toy_results(models={"naive_seasonal": 1.0, "m": 0.5})
    assert rmae(r, "naive_seasonal") == pytest.approx(1.0)
    assert rmae(r, "m") < 1.0


def test_rmae_compares_only_the_periods_both_models_have():
    r = toy_results(models={"naive_seasonal": 1.0, "m": 1.0}, days=20, same_errors=True)
    # The naive model is much worse on days m doesn't cover: those days must not count.
    late = r.day >= date(2024, 3, 11)
    r.loc[late & (r.model == "naive_seasonal"), "y_pred"] += 100
    r = r[~(late & (r.model == "m"))]
    assert rmae(r, "m") == pytest.approx(1.0)


def test_breakdown_by_period_and_qh():
    r = toy_results(models={"naive_seasonal": 1.0, "m": 0.5}, days=10, start=date(2025, 9, 26))
    out = breakdown(r, by=["period", "qh_in_hour"])
    assert set(out["period"]) == {"pre_switch", "post_switch"} and set(out["qh_in_hour"]) == {0, 1, 2, 3}
    assert {"model", "mae", "rmse", "rmae", "smape", "n"} <= set(out.columns)
    naive = out[out.model == "naive_seasonal"]
    assert np.allclose(naive["rmae"], 1.0)


def test_breakdown_hours_are_local_and_split_follows_the_holdout():
    r = toy_results(models={"m": 1.0}, days=4, start=HOLDOUT_START - timedelta(days=2))
    out = breakdown(r, by=["split", "hour"])
    assert set(out["split"]) == {"development", "holdout"}
    assert set(out["hour"]) == set(range(24))
    # 23:00 UTC on 30 November is local midnight (CET), hour 0.
    first = r.iloc[[0]]
    assert first.ts.iloc[0] == pd.Timestamp("2025-11-28 23:00", tz="UTC")
    assert breakdown(first, by=["hour"])["hour"].tolist() == [0]


def test_breakdown_by_year_counts_the_autumn_day_once_per_real_period():
    r = toy_results(models={"m": 1.0}, days=1, start=date(2024, 10, 27))
    out = breakdown(r, by=["year"])
    assert out["n"].tolist() == [100]


def test_dm_and_gw_detect_better_model_and_not_identical():
    r = toy_results(models={"good": 1.0, "bad": 10.0}, days=300)
    assert diebold_mariano(r, "good", "bad")[1] < 0.01
    assert giacomini_white(r, "good", "bad")[1] < 0.01
    same = toy_results(models={"a": 1.0, "b": 1.0}, days=300, same_errors=True)
    assert diebold_mariano(same, "a", "b")[1] > 0.4


def test_tests_are_one_sided():
    # H0: "a is not better than b". When a is clearly worse, the test must not reject.
    r = toy_results(models={"good": 1.0, "bad": 10.0}, days=300)
    assert diebold_mariano(r, "bad", "good")[1] > 0.99
    assert giacomini_white(r, "bad", "good")[1] > 0.99


def test_dm_uses_one_loss_per_day():
    # Multivariate DM (paper): one loss differential per day, the mean over its periods.
    r = toy_results(models={"good": 1.0, "bad": 2.0}, days=50)
    stat, _ = diebold_mariano(r, "good", "bad")
    err = r.assign(e=(r.y_true - r.y_pred).abs()).pivot_table(index="day", columns="model", values="e", aggfunc="mean")
    d = err["bad"] - err["good"]
    assert stat == pytest.approx(d.mean() / np.sqrt(d.var(ddof=0) / len(d)))


def test_cost_summary_columns():
    out = cost_summary(toy_results(models={"m": 1.0}), tuning_seconds={"m": 3600.0})
    assert {"fit_seconds_mean", "fit_seconds_median", "fit_seconds_p95", "predict_seconds_mean",
            "backtest_hours", "tuning_hours"} <= set(out.columns)
    row = out.loc["m"]
    # 30 days with a fit every 7 days: 5 fits of 2 s, and 30 predictions of 0.01 s.
    assert row.fit_seconds_mean == pytest.approx(2.0)
    assert row.backtest_hours == pytest.approx((5 * 2.0 + 30 * 0.01) / 3600)
    assert row.tuning_hours == pytest.approx(1.0)


def test_dm_and_gw_match_the_epftoolbox_code():
    # p-values from the authors' code on the same data (tests/evidence/, made by running their
    # _dm.py and _gw.py once; their code is not copied into this repo).
    import json
    from pathlib import Path

    ref = json.loads((Path(__file__).parent / "evidence" / "epftoolbox_eval_pvalues.json").read_text())
    rng = np.random.default_rng(3)
    y = rng.normal(50, 10, (200, 24))
    p1 = y + rng.normal(0, 3, (200, 24)) * rng.uniform(0.5, 2, (200, 1))
    p2 = y + rng.normal(0, 3.3, (200, 24))
    days, slot = np.repeat(np.arange(200), 24), np.tile(np.arange(24), 200)
    r = pd.concat([pd.DataFrame({"day": days, "slot": slot, "model": m, "y_true": y.ravel(), "y_pred": p.ravel()})
                   for m, p in [("one", p1), ("two", p2)]])
    for norm in (1, 2):
        assert diebold_mariano(r, "two", "one", norm)[1] == pytest.approx(ref[f"dm_norm{norm}"], rel=1e-9)
        assert giacomini_white(r, "two", "one", norm)[1] == pytest.approx(ref[f"gw_norm{norm}"], rel=1e-9)


def test_tests_refuse_models_without_shared_days():
    r = toy_results(models={"a": 1.0, "b": 1.0}, days=10)
    r = r[~((r.model == "b") & (r.day < date(2024, 3, 20)))]  # b has no days at all now
    for test in (diebold_mariano, giacomini_white):
        with pytest.raises(ValueError, match="shared days"):
            test(r, "a", "b")
