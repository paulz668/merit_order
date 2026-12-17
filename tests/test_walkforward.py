from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd
from conftest import poison_after, synthetic_panel

from merit_order.backtest.walkforward import run_backtest
from merit_order.features.day_inputs import EXOG_WITHOUT_RES, DayInputs, daily_inputs_table, stack
from merit_order.models.base import Forecast
from merit_order.timegrid import delivery_day_index, gate_closure

EXOG = EXOG_WITHOUT_RES


def panel() -> pd.DataFrame:
    return synthetic_panel(date(2024, 5, 1), date(2024, 6, 30))


def run(make_model, data, start, end, **kwargs):
    kwargs.setdefault("cache_dir", None)
    return run_backtest(make_model, data, start, end, exog_columns=EXOG, **kwargs)


# --- stub models ------------------------------------------------------------


@dataclass
class SpyModel:
    """Records the training days of each recalibration and the inputs of each forecast."""

    calibration_window: int | None = None
    name: str = "spy"
    recal_calls: list = field(default_factory=list)
    predict_inputs: list = field(default_factory=list)

    def recalibrate(self, train: list[DayInputs]) -> None:
        self.recal_calls.append([x.day for x in train])

    def predict(self, x: DayInputs) -> Forecast:
        self.predict_inputs.append(x)
        return Forecast(point=x.price_lags[0], quantiles=None)


class LstsqStub:
    """Least squares from all inputs to all 96 prices: real fitting, real timings."""

    name = "lstsq"
    calibration_window = None

    def recalibrate(self, train):
        X, Y = stack(train)
        self.W = np.linalg.lstsq(X, Y, rcond=None)[0]

    def predict(self, x):
        X, _ = stack([_with_dummy_target(x)])
        return Forecast(point=(X @ self.W)[0], quantiles=None)


def _with_dummy_target(x: DayInputs) -> DayInputs:
    return DayInputs(x.day, x.price_lags, x.exog, x.weekday, x.product_flag, np.zeros(96))


class QuantileStub(LstsqStub):
    name = "quantile"

    def predict(self, x):
        point = super().predict(x).point
        return Forecast(point=point, quantiles={q: point + (q - 0.5) for q in (0.1, 0.5, 0.9)})


class CountingFactory:
    def __init__(self):
        self.recalibrations = 0

    def __call__(self):
        factory = self

        class Counting(LstsqStub):
            name = "counting"

            def recalibrate(self, train):
                factory.recalibrations += 1
                super().recalibrate(train)

        return Counting()


class Cheater(LstsqStub):
    name = "cheater"

    def predict(self, x):
        assert x.target is None, "the model was shown the price it has to forecast"
        return super().predict(x)


# --- tests ------------------------------------------------------------------


def spy_run(spy, start, end, **kwargs):
    return run(lambda: spy, panel(), start, end, **kwargs)


def test_weekly_recalibration_forecasts_every_day_from_strictly_past():
    spy = SpyModel()
    r = spy_run(spy, date(2024, 6, 3), date(2024, 6, 17))
    assert sorted(set(r.recal_day)) == [date(2024, 6, 3), date(2024, 6, 10)]
    assert sorted(r.day.unique()) == [date(2024, 6, k) for k in range(3, 17)]
    for recal_day, train_days in zip(sorted(set(r.recal_day)), spy.recal_calls):
        assert max(train_days) < recal_day


def test_daily_recalibration_mode_for_replication():
    spy = SpyModel()
    spy_run(spy, date(2024, 6, 3), date(2024, 6, 6), recalibrate_every_days=1)
    assert len(spy.recal_calls) == 3


def test_days_between_recalibrations_use_their_own_inputs():
    spy = SpyModel()
    spy_run(spy, date(2024, 6, 3), date(2024, 6, 10))
    assert [x.day for x in spy.predict_inputs] == [date(2024, 6, k) for k in range(3, 10)]


def test_model_never_sees_the_target():
    r = run(Cheater, panel(), date(2024, 6, 3), date(2024, 6, 5))
    assert len(r) == 2 * 96


def test_calibration_window_limits_history():
    spy = SpyModel(calibration_window=14)
    spy_run(spy, date(2024, 6, 3), date(2024, 6, 4))
    train_days = spy.recal_calls[0]
    assert min(train_days) >= date(2024, 6, 3) - timedelta(days=14)
    assert len(train_days) == 14


def test_effective_window_recorded_when_history_short():
    data = synthetic_panel(date(2019, 12, 1), date(2020, 1, 10))
    spy = SpyModel(calibration_window=1456)
    r = run(lambda: spy, data, date(2020, 1, 6), date(2020, 1, 7))
    # The first day with all lags is 8 December 2019: 29 days before 6 January.
    assert (r["effective_window_days"] == 29).all()


def test_short_history_can_skip_instead():
    data = synthetic_panel(date(2019, 12, 1), date(2020, 1, 10))
    r = run(lambda: SpyModel(calibration_window=1456), data, date(2020, 1, 6), date(2020, 1, 7),
            history_policy="skip")
    assert r.empty
    assert r.attrs["skipped"]["day"].tolist() == [date(2020, 1, 6)]


def test_skipped_days_reported():
    data = panel()
    data.loc[delivery_day_index(date(2024, 6, 5)), "price"] = np.nan
    r = run(LstsqStub, data, date(2024, 6, 5), date(2024, 6, 14))
    # 5 June lacks its target; 6, 7, 8 and 12 June lack it as a lag.
    expected = [date(2024, 6, d) for d in (5, 6, 7, 8, 12)]
    assert r.attrs["skipped"]["day"].tolist() == expected
    assert sorted(set(r.day)) == [date(2024, 6, d) for d in (9, 10, 11, 13)]


def test_poisoned_future_does_not_change_predictions():
    data, d = panel(), date(2024, 6, 3)
    a = run(LstsqStub, data, d, d + timedelta(days=1))
    b = run(LstsqStub, poison_after(data, gate_closure(d), 9_999.0), d, d + timedelta(days=1))
    assert np.allclose(a.y_pred, b.y_pred)


def test_timings_recorded_once_per_day():
    r = run(LstsqStub, panel(), date(2024, 6, 3), date(2024, 6, 10))
    per_day = r.groupby("day")[["recal_seconds", "predict_seconds"]].sum()
    assert per_day.loc[date(2024, 6, 3), "recal_seconds"] > 0
    assert (per_day.loc[date(2024, 6, 4):, "recal_seconds"] == 0).all()
    assert (per_day.predict_seconds > 0).all()
    # Only the first row of each day carries a time, so column sums give total cost.
    assert (r.groupby("day").predict_seconds.apply(lambda s: (s > 0).sum()) == 1).all()


def test_quantiles_carried_through():
    r = run(QuantileStub, panel(), date(2024, 6, 3), date(2024, 6, 4))
    assert {"q_0.1", "q_0.5", "q_0.9"} <= set(r.columns)
    assert np.allclose(r["q_0.9"] - r["q_0.1"], 0.8)


def test_dst_day_predictions_have_real_length_and_real_truth():
    data = synthetic_panel(date(2024, 9, 1), date(2024, 10, 31))
    r = run(LstsqStub, data, date(2024, 10, 27), date(2024, 10, 28))
    assert len(r) == 100
    truth = data.loc[delivery_day_index(date(2024, 10, 27)), "price"].to_numpy()
    assert np.array_equal(r.sort_values("ts").y_true.to_numpy(), truth)


def test_prepared_inputs_instead_of_panel():
    days = [date(2024, 5, 8) + timedelta(days=i) for i in range(40)]
    inputs, _ = daily_inputs_table(panel(), days, exog_columns=EXOG)
    r = run_backtest(LstsqStub, inputs, date(2024, 6, 3), date(2024, 6, 5), cache_dir=None)
    assert len(r) == 2 * 96 and r.ts.isna().all()


def test_parallel_equals_serial_and_cache_reused(tmp_path):
    data = panel()
    a = run(LstsqStub, data, date(2024, 6, 3), date(2024, 6, 24), n_jobs=1)
    b = run(LstsqStub, data, date(2024, 6, 3), date(2024, 6, 24), n_jobs=3)
    assert np.allclose(a.sort_values("ts").y_pred, b.sort_values("ts").y_pred)
    f = CountingFactory()
    for _ in range(2):
        run(f, data, date(2024, 6, 3), date(2024, 6, 10), cache_dir=tmp_path)
    assert f.recalibrations == 1
