from datetime import date
from pathlib import Path

import pandas as pd

from merit_order.data.availability import AVAILABILITY
from merit_order.data.price_checks import EVALUATION_EXCLUDED_DAYS, fill_missing_prices, flagged_days


def test_flags_days_with_a_price_difference():
    idx = pd.DatetimeIndex(["2024-06-26 02:00", "2024-06-26 03:00", "2021-01-14 10:00"], tz="UTC")
    diffs = pd.DataFrame({"entsoe": [1.0, 2.0, 3.0], "other": [5.0, 6.0, 4.0], "difference": [4.0, 4.0, 1.0]}, index=idx)
    assert flagged_days(diffs) == {date(2024, 6, 26), date(2021, 1, 14)}


def test_day_is_taken_in_berlin_time():
    # 23:30 UTC on 25 June is already 26 June in Berlin.
    idx = pd.DatetimeIndex(["2024-06-25 23:30"], tz="UTC")
    diffs = pd.DataFrame({"entsoe": [1.0], "other": [5.0], "difference": [4.0]}, index=idx)
    assert flagged_days(diffs) == {date(2024, 6, 26)}


def test_days_where_only_entsoe_is_missing_are_not_disputed():
    idx = pd.DatetimeIndex(["2026-11-21 10:00"], tz="UTC")
    diffs = pd.DataFrame({"entsoe": [None], "other": [5.0], "difference": [None]}, index=idx)
    assert flagged_days(diffs) == set()


def test_exclusion_list_matches_the_recorded_cross_check():
    # Disputed days and days filled from the second source are both left out of evaluation.
    recorded = pd.read_csv(Path(__file__).parent / "evidence/price-cross-check-days.csv", parse_dates=["delivery_day"])
    assert {d.date() for d in recorded["delivery_day"]} == EVALUATION_EXCLUDED_DAYS


def _panel_with_gap():
    idx = pd.date_range("2026-11-21 09:00", periods=4, freq="15min", tz="UTC")
    panel = pd.DataFrame({"price": [10.0, None, None, 40.0], "load_fc": 1.0}, index=idx)
    other = pd.Series([99.0, 20.0, 30.0, 99.0], index=idx)
    return panel, other


def test_fill_takes_missing_prices_from_the_second_source():
    panel, other = _panel_with_gap()
    filled = fill_missing_prices(panel, other)
    assert list(filled["price"]) == [10.0, 20.0, 30.0, 40.0]


def test_fill_marks_the_filled_quarter_hours():
    panel, other = _panel_with_gap()
    assert list(fill_missing_prices(panel, other)["price_filled"]) == [False, True, True, False]


def test_fill_never_overwrites_an_entsoe_price():
    panel, other = _panel_with_gap()
    filled = fill_missing_prices(panel, other)
    assert filled["price"].iloc[0] == 10.0 and filled["price"].iloc[3] == 40.0


def test_fill_marker_becomes_known_with_the_price():
    stamp = pd.DatetimeIndex(["2026-11-21 09:00"], tz="UTC")
    assert (AVAILABILITY["price_filled"](stamp) == AVAILABILITY["price"](stamp)).all()
