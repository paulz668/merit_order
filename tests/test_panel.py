from datetime import date, timedelta

import numpy as np
import pandas as pd

from merit_order.data.availability import AVAILABILITY
from merit_order.data.panel import build_panel, load_panel, mask_unavailable, save_panel
from merit_order.data.switch import SWITCH_DATE
from merit_order.timegrid import TZ, delivery_day_index, gate_closure

FORECAST_COLUMNS = {"Solar": 1.0, "Wind Offshore": 2.0, "Wind Onshore": 3.0}
ACTUAL_COLUMNS = {f"{name}|Actual Aggregated": value for name, value in FORECAST_COLUMNS.items()}


def local_range(first: date, last: date, freq: str) -> pd.DatetimeIndex:
    """UTC start times of every period from the start of `first` to the end of `last`, local days."""
    start = pd.Timestamp(first).tz_localize(TZ)
    end = pd.Timestamp(last + timedelta(days=1)).tz_localize(TZ)
    return pd.date_range(start, end, freq=freq, inclusive="left").tz_convert("UTC")


def frame(index: pd.DatetimeIndex, columns: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({name: value for name, value in columns.items()}, index=index)


def raw(first: date, last: date, price_freq: str = "h") -> dict[str, pd.DataFrame]:
    qh = local_range(first, last, "15min")
    prices = local_range(first, last, price_freq)
    return {
        "price": frame(prices, {"price": 0.0}).assign(price=np.arange(len(prices), dtype=float)),
        "load_forecast": frame(qh, {"Forecasted Load": 50_000.0}),
        "load_actual": frame(qh, {"Actual Load": 51_000.0}),
        "wind_solar_forecast": frame(qh, FORECAST_COLUMNS),
        "generation_actual": frame(qh, ACTUAL_COLUMNS),
    }


def raw_spanning_switch() -> dict[str, pd.DataFrame]:
    before = raw(SWITCH_DATE - timedelta(days=2), SWITCH_DATE - timedelta(days=1), "h")
    after = raw(SWITCH_DATE, SWITCH_DATE + timedelta(days=1), "15min")
    return {name: pd.concat([before[name], after[name]]) for name in before}


def test_hourly_price_fills_its_four_quarter_hours():
    data = raw(date(2024, 6, 11), date(2024, 6, 13))
    data["price"].loc[pd.Timestamp("2024-06-12 08:00", tz="UTC"), "price"] = 55.0
    p = build_panel(data)
    hour = p.loc["2024-06-12 08:00":"2024-06-12 08:45", "price"]  # 10:00-10:45 Berlin
    assert list(hour) == [55.0] * 4


def test_quarter_hourly_price_kept_after_switch():
    p = build_panel(raw(SWITCH_DATE, SWITCH_DATE + timedelta(days=1), "15min"))
    assert p.loc[delivery_day_index(SWITCH_DATE), "price"].nunique() > 24


def test_product_resolution_flag_flips_on_switch_date():
    p = build_panel(raw_spanning_switch())
    assert (p.loc[delivery_day_index(SWITCH_DATE - timedelta(days=1)), "product_resolution"] == 60).all()
    assert (p.loc[delivery_day_index(SWITCH_DATE), "product_resolution"] == 15).all()


def test_missing_periods_stay_nan():
    data = raw(date(2024, 6, 11), date(2024, 6, 13))
    data["price"] = data["price"].drop(pd.Timestamp("2024-06-12 08:00", tz="UTC"))
    p = build_panel(data)
    assert p.loc["2024-06-12 08:00":"2024-06-12 08:45", "price"].isna().all()
    assert p.loc["2024-06-12 09:00", "price"] == p.loc["2024-06-12 09:45", "price"]


def test_clock_change_days_have_the_right_length():
    p = build_panel(raw(date(2024, 10, 26), date(2024, 10, 28)))
    assert len(p.loc[delivery_day_index(date(2024, 10, 27))]) == 100
    assert p.loc[delivery_day_index(date(2024, 10, 27)), "price"].notna().all()
    p = build_panel(raw(date(2024, 3, 30), date(2024, 4, 1)))
    assert len(p.loc[delivery_day_index(date(2024, 3, 31))]) == 92


def test_columns_are_renamed_to_panel_names():
    p = build_panel(raw(date(2024, 6, 11), date(2024, 6, 11)))
    assert p.loc[:, "wind_on_fc"].eq(3.0).all() and p.loc[:, "solar_act"].eq(1.0).all()
    assert p.loc[:, "load_fc"].eq(50_000.0).all() and p.loc[:, "load_act"].eq(51_000.0).all()


def test_price_available_at_13_berlin_previous_day():
    idx = delivery_day_index(date(2024, 6, 12))
    assert (AVAILABILITY["price"](idx) == pd.Timestamp("2024-06-11 11:00", tz="UTC")).all()


def test_forecast_availability_follows_decisions():
    idx = delivery_day_index(date(2024, 6, 12))
    assert (AVAILABILITY["load_fc"](idx) == pd.Timestamp("2024-06-11 08:00", tz="UTC")).all()
    assert (AVAILABILITY["wind_on_fc"](idx) == pd.Timestamp("2024-06-11 16:00", tz="UTC")).all()


def test_every_panel_column_has_an_availability_rule():
    p = build_panel(raw(date(2024, 6, 11), date(2024, 6, 11)))
    assert set(p.columns) == set(AVAILABILITY)


def test_mask_hides_everything_not_yet_available():
    p = build_panel(raw(date(2024, 6, 10), date(2024, 6, 12)))
    m = mask_unavailable(p, gate_closure(date(2024, 6, 12)))
    assert m.loc[delivery_day_index(date(2024, 6, 12)), "price"].isna().all()
    assert m.loc[delivery_day_index(date(2024, 6, 11)), "price"].notna().all()
    assert m.loc[delivery_day_index(date(2024, 6, 11)), "solar_act"].iloc[-1:].isna().all()
    assert m.loc[delivery_day_index(date(2024, 6, 12)), "wind_on_fc"].isna().all()
    assert m.loc[delivery_day_index(date(2024, 6, 12)), "load_fc"].notna().all()


def test_save_and_load_round_trip(tmp_path):
    p = build_panel(raw(date(2024, 6, 11), date(2024, 6, 11)))
    save_panel(p, tmp_path / "panel.parquet")
    pd.testing.assert_frame_equal(load_panel(tmp_path / "panel.parquet"), p, check_freq=False)


def test_own_res_forecast_columns_exist_and_are_known_at_11():
    # Filled by the own wind and solar forecast (Task 5b); missing until it exists.
    p = build_panel(raw(date(2024, 6, 11), date(2024, 6, 12)))
    day = delivery_day_index(date(2024, 6, 12))
    for column in ["wind_on_fc_own", "wind_off_fc_own", "solar_fc_own"]:
        assert p[column].isna().all()
        known = AVAILABILITY[column](day)
        assert (known == pd.Timestamp("2024-06-11 11:00", tz=TZ).tz_convert("UTC")).all()
