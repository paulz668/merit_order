from datetime import date

import numpy as np
import pandas as pd
import pytest

from merit_order.decisions.battery import (
    BatteryParams,
    capture_ratio,
    daily_battery_pnl,
    dispatch,
    settle,
    summarise,
)

NO_WEAR = BatteryParams(degradation_eur_per_mwh=0.0)


def test_buys_low_sells_high():
    prices = np.array([10.0] * 48 + [100.0] * 48)
    s = dispatch(prices)
    assert s.charge_mw[:48].sum() > 0 and s.discharge_mw[48:].sum() > 0
    assert settle(s, prices) > 0


def test_flat_prices_and_small_spread_no_trade():
    assert np.allclose(dispatch(np.full(96, 50.0), NO_WEAR).discharge_mw, 0)
    # 54/50 < 1/0.9: the spread doesn't cover the efficiency losses.
    assert np.allclose(dispatch(np.array([50.0] * 48 + [54.0] * 48), NO_WEAR).discharge_mw, 0)


def test_wear_cost_stops_spreads_it_does_not_cover():
    # 50 -> 64 covers the losses (break-even ~55.6) but not losses plus EUR 12 wear (~67.0).
    prices = np.array([50.0] * 48 + [64.0] * 48)
    assert dispatch(prices, NO_WEAR).discharge_mw.sum() > 0
    assert np.allclose(dispatch(prices, BatteryParams(degradation_eur_per_mwh=12.0)).discharge_mw, 0)


def test_negative_prices_are_charged_into():
    assert dispatch(np.array([-200.0] * 16 + [30.0] * 80)).charge_mw[:16].sum() > 0


def test_never_charges_and_discharges_in_the_same_period():
    # At negative prices a plain LP would charge and discharge at once to burn energy for money.
    prices = np.array([-300.0] * 40 + [20.0] * 56)
    s = dispatch(prices, NO_WEAR)
    assert (np.minimum(s.charge_mw, s.discharge_mw) < 1e-9).all()


def test_constraints_hold_for_dst_lengths_and_all_durations():
    rng = np.random.default_rng(0)
    for energy in (1.0, 2.0, 4.0):
        p = BatteryParams(energy_mwh=energy)
        for n in (92, 96, 100):
            s = dispatch(rng.normal(60, 40, n), p)
            assert len(s.charge_mw) == n and len(s.soc_mwh) == n + 1
            assert s.soc_mwh[0] == pytest.approx(energy / 2) and s.soc_mwh[-1] == pytest.approx(energy / 2)
            assert (s.soc_mwh >= -1e-9).all() and (s.soc_mwh <= energy + 1e-9).all()
            assert (s.charge_mw <= 1 + 1e-9).all() and (s.discharge_mw <= 1 + 1e-9).all()
            assert (s.discharge_mw * 0.25).sum() <= 2 * energy + 1e-9


def test_soc_follows_one_way_efficiency():
    prices = np.array([10.0] * 48 + [100.0] * 48)
    s = dispatch(prices)
    eta = np.sqrt(0.9)
    expected = s.soc_mwh[0] + np.cumsum(0.25 * (eta * s.charge_mw - s.discharge_mw / eta))
    assert np.allclose(s.soc_mwh[1:], expected)


def test_two_daily_swings_use_a_second_cycle():
    # Night low, morning peak, midday low, evening peak: 1 h battery should cycle twice.
    prices = np.array([20.0] * 24 + [150.0] * 24 + [10.0] * 24 + [160.0] * 24)
    s = dispatch(prices, BatteryParams(energy_mwh=1.0))
    # Starting and ending at half charge, two swings discharge ~1.42 MWh; one cycle would be <= 1.
    assert (s.discharge_mw * 0.25).sum() > 1.2


def test_perfect_foresight_is_upper_bound():
    rng = np.random.default_rng(1)
    real = rng.normal(60, 40, 96)
    fc = real + rng.normal(0, 20, 96)
    assert settle(dispatch(real), real) >= settle(dispatch(fc), real) - 1e-9


def test_settle_charges_wear():
    prices = np.array([10.0] * 48 + [100.0] * 48)
    s = dispatch(prices, NO_WEAR)
    gross = settle(s, prices, NO_WEAR)
    wear = settle(s, prices, BatteryParams(degradation_eur_per_mwh=12.0))
    assert gross - wear == pytest.approx(12.0 * (s.discharge_mw * 0.25).sum())


def _results(days, model, rng, noise):
    rows = []
    for d in days:
        y = rng.normal(60, 40, 96)
        for slot in range(96):
            rows.append({"day": d, "slot": slot, "model": model, "y_true": y[slot],
                         "y_pred": y[slot] + rng.normal(0, noise)})
    return pd.DataFrame(rows)


def test_daily_pnl_and_perfect_model():
    days = [date(2025, 3, 3), date(2025, 3, 4)]
    r = _results(days, "perfect", np.random.default_rng(2), noise=0.0)
    daily = daily_battery_pnl(r)
    assert {"model", "day", "pnl", "pf_pnl", "cycles"} <= set(daily.columns) and len(daily) == 2
    assert np.allclose(daily.pnl, daily.pf_pnl)
    assert capture_ratio(daily)["perfect"] == pytest.approx(1.0)


def test_daily_pnl_keeps_period_order_and_day_lengths():
    # Rows shuffled, and a 92-period day: results must still be optimised in slot order.
    rng = np.random.default_rng(3)
    r = _results([date(2025, 3, 3)], "m", rng, noise=0.0)
    r = r[r.slot < 92].sample(frac=1, random_state=0)
    daily = daily_battery_pnl(r)
    ordered = r.sort_values("slot").y_true.to_numpy()
    assert daily.pf_pnl.iloc[0] == pytest.approx(settle(dispatch(ordered), ordered))


def test_capture_ratio():
    daily = pd.DataFrame({"model": ["m", "m"], "pnl": [5.0, 3.0], "pf_pnl": [10.0, 10.0]})
    assert capture_ratio(daily)["m"] == pytest.approx(0.4)


def test_summary_annualises_per_mw_and_reports_downside():
    daily = pd.DataFrame({"model": ["m"] * 4, "day": pd.date_range("2025-01-01", periods=4).date,
                          "pnl": [10.0, -5.0, 20.0, 15.0], "pf_pnl": [20.0, 10.0, 30.0, 20.0],
                          "cycles": [1.0, 0.5, 2.0, 1.5]})
    s = summarise(daily, power_mw=1.0).loc["m"]
    assert s.eur_per_mw_year == pytest.approx(40.0 / 4 * 365.25)
    assert s.capture_ratio == pytest.approx(40.0 / 80.0)
    assert s.share_losing_days == pytest.approx(0.25)
    assert s.worst_day == pytest.approx(-5.0)
    assert s.mean_cycles_per_day == pytest.approx(1.25)
