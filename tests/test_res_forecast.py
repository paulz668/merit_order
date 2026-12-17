from datetime import date

import numpy as np
import pandas as pd
import pytest

from merit_order.features.res_forecast import (
    calibration_factor,
    hub_speed,
    solar_capacity_factor,
    to_quarter_hours,
    wind_capacity_factor,
)
from merit_order.timegrid import delivery_day_index


# --- wind ---------------------------------------------------------------------------------


def test_wind_is_zero_without_wind_and_full_in_a_storm_below_cut_out():
    cf = wind_capacity_factor(np.array([0.0, 2.0, 16.0]), specific_power=300.0)
    assert cf[0] == pytest.approx(0, abs=1e-3)
    assert cf[1] < 0.02
    assert cf[2] > 0.95


def test_wind_rises_with_speed():
    cf = wind_capacity_factor(np.arange(3.0, 13.0, 0.5), specific_power=300.0)
    assert (np.diff(cf) > 0).all()


def test_turbines_stop_far_above_cut_out():
    assert wind_capacity_factor(np.array([35.0]), specific_power=300.0)[0] < 0.02


def test_low_wind_turbines_reach_a_higher_share_at_moderate_speed():
    # Lower specific power (larger rotor for the same generator) means more output at 7 m/s.
    low, high = (wind_capacity_factor(np.array([7.0]), specific_power=sp)[0] for sp in (200.0, 450.0))
    assert low > high


def test_hub_speed_uses_the_shear_between_10_and_100_metres():
    assert hub_speed(np.array([5.0]), np.array([5.0]), np.array([150.0]))[0] == pytest.approx(5.0)
    assert hub_speed(np.array([4.0]), np.array([6.0]), np.array([100.0]))[0] == pytest.approx(6.0)
    assert hub_speed(np.array([4.0]), np.array([6.0]), np.array([150.0]))[0] > 6.0


# --- solar --------------------------------------------------------------------------------


def _clear_june_day():
    # Radiation is the mean of the preceding hour, as Open-Meteo reports it.
    times = pd.date_range("2024-06-21 01:00", periods=24, freq="h", tz="UTC")
    hours = (times - pd.Timedelta(minutes=30)).hour + 0.5
    ghi = np.clip(900 * np.sin(np.pi * (hours - 3.5) / 16), 0, None)
    return times, ghi, 0.85 * ghi, 0.15 * ghi


def test_solar_is_zero_at_night():
    times, ghi, direct, diffuse = _clear_june_day()
    cf = solar_capacity_factor(times, 51.0, 10.0, ghi, direct, diffuse, np.full(24, 20.0), azimuth=180, tilt=30)
    assert cf[times.hour == 1][0] == 0


def test_south_facing_panels_peak_near_solar_noon_on_a_clear_day():
    times, ghi, direct, diffuse = _clear_june_day()
    cf = pd.Series(solar_capacity_factor(times, 51.0, 10.0, ghi, direct, diffuse, np.full(24, 20.0), 180, 30), times)
    peak = cf.idxmax() - pd.Timedelta(minutes=30)
    assert 10 <= peak.hour <= 12  # solar noon at 10° east is about 11:20 UTC
    assert 0.6 < cf.max() < 1.0


def test_hot_panels_produce_less():
    times, ghi, direct, diffuse = _clear_june_day()
    cool = solar_capacity_factor(times, 51.0, 10.0, ghi, direct, diffuse, np.full(24, 10.0), 180, 30)
    hot = solar_capacity_factor(times, 51.0, 10.0, ghi, direct, diffuse, np.full(24, 35.0), 180, 30)
    assert hot.max() < cool.max()


# --- calibration and timing ---------------------------------------------------------------


def _history():
    idx = pd.date_range("2024-04-01", "2024-07-01", freq="h", tz="UTC", inclusive="left")
    modelled = pd.Series(100.0, index=idx)
    actual = pd.Series(80.0, index=idx)
    return modelled, actual


def test_calibration_is_the_ratio_of_actual_to_modelled_output():
    modelled, actual = _history()
    assert calibration_factor(modelled, actual, pd.Timestamp("2024-06-20 10:00", tz="UTC")) == pytest.approx(0.8)


def test_calibration_ignores_actuals_not_yet_published_at_the_cut_off():
    modelled, actual = _history()
    cutoff = pd.Timestamp("2024-06-20 10:00", tz="UTC")
    poisoned = actual.copy()
    poisoned[poisoned.index >= cutoff - pd.Timedelta(hours=1, minutes=15)] = 1e6
    assert calibration_factor(modelled, poisoned, cutoff) == calibration_factor(modelled, actual, cutoff)


def test_calibration_uses_only_the_last_eight_weeks():
    modelled, actual = _history()
    cutoff = pd.Timestamp("2024-06-20 10:00", tz="UTC")
    old = actual.copy()
    old[old.index < cutoff - pd.Timedelta(weeks=8, hours=2)] = 1e6
    assert calibration_factor(modelled, old, cutoff) == pytest.approx(0.8)


@pytest.mark.parametrize("day, slots", [(date(2024, 6, 12), 96), (date(2024, 3, 31), 92), (date(2024, 10, 27), 100)])
def test_hourly_output_becomes_every_quarter_hour_of_the_day(day, slots):
    start = pd.Timestamp(day, tz="Europe/Berlin").tz_convert("UTC")
    hourly = pd.Series(np.arange(25.0), index=pd.date_range(start, periods=25, freq="h"))
    out = to_quarter_hours(hourly, day)
    assert out.index.equals(delivery_day_index(day))
    assert out.notna().all()
    # Linear between hourly values: the quarter-hour starting 30 minutes after a value lies
    # five-eighths of the way to the next one (its midpoint is 37.5 minutes on).
    assert out.iloc[2] == pytest.approx(hourly.iloc[0] + 0.625)


# --- daily forecast -----------------------------------------------------------------------

from merit_order.features.res_forecast import (  # noqa: E402
    calibrated,
    capacity_groups,
    modelled_day,
    prepare_units,
    weekly_cutoffs,
)
from merit_order.timegrid import gate_closure  # noqa: E402


def _register():
    return pd.DataFrame(
        {
            "unit_id": ["W1", "W2", "S1", "S2", "S3"],
            "technology": ["wind_on", "wind_on", "solar", "solar", "solar"],
            "point": ["51.5_9.5"] * 5,
            "capacity_mw": [3.0, 3.0, 0.01, 0.02, 0.01],
            "registered": pd.to_datetime(["2019-02-13", "2025-01-01", "2019-02-01", "2019-02-01", "2019-02-01"]),
            "commissioned": pd.to_datetime(["2017-09-01", "2023-01-01", "2007-07-20", "2010-01-01", "2010-01-01"]),
            "decommissioned": pd.to_datetime([None] * 5),
            "hub_height": [149.0, None, None, None, None],
            "rotor_diameter": [115.7, None, None, None, None],
            "azimuth": [None, None, 180.0, None, None],
            "tilt": [None, None, 30.0, None, None],
            "east_west": [False, False, False, True, False],
            "tracked": [False, False, False, False, False],
            "feed_in_limit": [1.0, 1.0, 0.7, 1.0, 1.0],
        }
    )


def test_groups_hold_only_units_visible_on_the_day():
    groups = capacity_groups(prepare_units(_register()), date(2024, 6, 12))
    assert groups.loc[groups["technology"] == "wind_on", "capacity_mw"].sum() == pytest.approx(3.0)


def test_east_west_systems_are_split_into_two_halves():
    groups = capacity_groups(prepare_units(_register()), date(2024, 6, 12))
    solar = groups[groups["technology"] == "solar"]
    assert solar.loc[solar["azimuth"] == 90, "capacity_mw"].sum() == pytest.approx(0.01)
    assert solar.loc[solar["azimuth"] == 270, "capacity_mw"].sum() == pytest.approx(0.01)
    # Missing orientation: south, 30 degrees, the most common class.
    assert solar.loc[(solar["azimuth"] == 180) & (solar["tilt"] == 30), "capacity_mw"].sum() == pytest.approx(0.02)


def _weather(day, wind=8.0, radiation=500.0):
    start = pd.Timestamp(day, tz="Europe/Berlin").tz_convert("UTC")
    times = pd.date_range(start, pd.Timestamp(day + pd.Timedelta(days=1), tz="Europe/Berlin").tz_convert("UTC"),
                          freq="h", inclusive="left")
    return pd.DataFrame(
        {
            "point": "51.5_9.5",
            "time": times,
            "wind_speed_10m": wind * 0.7,
            "wind_speed_100m": wind,
            "temperature_2m": 15.0,
            "shortwave_radiation": radiation,
            "direct_radiation": radiation * 0.7,
            "diffuse_radiation": radiation * 0.3,
        }
    )


def test_modelled_day_covers_every_quarter_hour_in_megawatts():
    day = date(2024, 6, 12)
    groups = capacity_groups(prepare_units(_register()), day)
    out = modelled_day(day, _weather(day), groups)
    assert out.index.equals(delivery_day_index(day))
    assert set(out.columns) == {"wind_on", "wind_off", "solar"}
    assert 0 < out["wind_on"].max() <= 3.0
    assert (out["wind_off"] == 0).all()


def test_calm_dark_weather_gives_no_output():
    day = date(2024, 6, 12)
    groups = capacity_groups(prepare_units(_register()), day)
    out = modelled_day(day, _weather(day, wind=0.0, radiation=0.0), groups)
    assert out.abs().max().max() < 1e-6


def test_weekly_cutoff_is_an_hour_before_the_first_gate_closure_of_the_week():
    days = [date(2024, 6, 10) + pd.Timedelta(days=i) for i in range(7)]  # Monday to Sunday
    cutoffs = weekly_cutoffs(days)
    assert set(cutoffs.values()) == {gate_closure(date(2024, 6, 10)) - pd.Timedelta(hours=1)}


def test_calibration_for_a_week_ignores_actuals_published_after_its_cutoff():
    idx = pd.date_range("2024-04-01", "2024-06-17", freq="15min", tz="UTC", inclusive="left")
    modelled = pd.DataFrame({t: 100.0 for t in ("wind_on", "wind_off", "solar")}, index=idx)
    actual = modelled * 0.8
    week = [date(2024, 6, 10) + pd.Timedelta(days=i) for i in range(7)]
    clean = calibrated(modelled, actual, week)
    poisoned = actual.copy()
    poisoned[poisoned.index >= gate_closure(date(2024, 6, 10)) - pd.Timedelta(hours=2)] = 1e6
    pd.testing.assert_frame_equal(clean, calibrated(modelled, poisoned, week))
    assert clean["wind_on"].iloc[0] == pytest.approx(80.0)


def test_calibration_is_neutral_when_nothing_was_modelled():
    modelled, actual = _history()
    assert calibration_factor(modelled * 0, actual, pd.Timestamp("2024-06-20 10:00", tz="UTC")) == 1.0


def test_turbines_with_impossible_sizes_are_left_out_and_cause_no_warnings():
    register = _register()
    register.loc[1, ["registered", "rotor_diameter"]] = [pd.Timestamp("2019-01-01"), 0.0]  # W2: no rotor
    register = pd.concat([register, register.iloc[[0]].assign(unit_id="W0", capacity_mw=0.0)])
    groups = capacity_groups(prepare_units(register), date(2024, 6, 12))
    wind = groups[groups["technology"] == "wind_on"]
    # W2 keeps its 3 MW with the median rotor; the zero-capacity W0 is gone.
    assert wind["capacity_mw"].sum() == pytest.approx(6.0)
    assert wind["specific_power"].between(100, 700).all()
    with __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("error", RuntimeWarning)  # e.g. division by zero
        modelled_day(date(2024, 6, 12), _weather(date(2024, 6, 12)), groups)
