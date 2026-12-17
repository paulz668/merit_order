from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
from conftest import poison_after, synthetic_panel

from merit_order.data.switch import SWITCH_DATE
from merit_order.features.day_inputs import (
    EXOG_WITH_RES,
    EXOG_WITHOUT_RES,
    N_SLOTS,
    daily_inputs_table,
    day_inputs,
    feature_names,
    from_slots,
    stack,
    to_slots,
)
from merit_order.timegrid import delivery_day_index, gate_closure

DAY = date(2024, 6, 12)  # a Wednesday
SPRING = date(2024, 3, 31)
AUTUMN = date(2024, 10, 27)


def series(day: date, values=None) -> pd.Series:
    index = delivery_day_index(day)
    data = np.arange(len(index), dtype=float) if values is None else values
    return pd.Series(data, index=index)


# --- 96 slots (D-013) -------------------------------------------------------


def test_slots_roundtrip_normal_and_dst_days():
    for d, n in [(DAY, 96), (SPRING, 92), (AUTUMN, 100)]:
        slots = to_slots(series(d), d)
        assert slots.shape == (N_SLOTS,)
        assert len(from_slots(slots, d)) == n
    s = series(DAY)
    assert np.array_equal(from_slots(to_slots(s, DAY), DAY).to_numpy(), s.to_numpy())


def test_spring_missing_hour_repeats_the_hour_before():
    slots = to_slots(series(SPRING), SPRING)
    # 02:00-02:45 does not exist; it copies 01:00-01:45, which are periods 4..7.
    assert list(slots[8:12]) == [4.0, 5.0, 6.0, 7.0]
    assert list(slots[12:16]) == [8.0, 9.0, 10.0, 11.0]  # 03:00 is the 9th real period


def test_autumn_repeated_hour_is_averaged_and_written_back_to_both():
    slots = to_slots(series(AUTUMN), AUTUMN)
    # Periods 8..11 are the first 02:00-02:45, periods 12..15 the second.
    assert list(slots[8:12]) == [10.0, 11.0, 12.0, 13.0]
    back = from_slots(slots, AUTUMN).to_numpy()
    assert list(back[8:16]) == [10.0, 11.0, 12.0, 13.0] * 2


def test_to_slots_rejects_values_from_another_day():
    with pytest.raises(ValueError):
        to_slots(series(DAY), DAY + timedelta(days=1))


# --- day inputs -------------------------------------------------------------


def test_shapes_and_calendar_inputs():
    x = day_inputs(synthetic_panel(), DAY, with_target=True, exog_columns=EXOG_WITH_RES)
    assert x.price_lags.shape == (4, 96)
    assert x.exog.shape == (len(EXOG_WITH_RES), 3, 96)
    assert x.target.shape == (96,)
    assert list(x.weekday) == [0, 0, 1, 0, 0, 0, 0]  # Monday first; 12 June 2024 is a Wednesday
    assert x.product_flag == 0  # hourly product before the switch


def test_target_only_when_asked():
    assert day_inputs(synthetic_panel(), DAY).target is None


def test_lag_order_is_d1_d2_d3_d7():
    x = day_inputs(synthetic_panel(), DAY)
    expected = [date(2024, 6, k).toordinal() * 1000 for k in (11, 10, 9, 5)]
    assert [x.price_lags[i, 0] for i in range(4)] == expected


def test_exog_day_order_is_d_d1_d7():
    panel = synthetic_panel()
    x = day_inputs(panel, DAY, exog_columns=["load_fc"])
    for k, d in enumerate([DAY, date(2024, 6, 11), date(2024, 6, 5)]):
        assert np.array_equal(x.exog[0, k], panel.loc[delivery_day_index(d), "load_fc"].to_numpy())


def test_wind_input_is_onshore_plus_offshore():
    panel = synthetic_panel()
    x = day_inputs(panel, DAY, exog_columns=["wind_fc_own"])
    on_off = panel.loc[delivery_day_index(DAY), ["wind_on_fc_own", "wind_off_fc_own"]].sum(axis=1)
    assert np.allclose(x.exog[0, 0], on_off.to_numpy())


def test_input_set_without_res_has_load_only():
    x = day_inputs(synthetic_panel(), DAY, exog_columns=EXOG_WITHOUT_RES)
    assert EXOG_WITHOUT_RES == ["load_fc"]
    assert x.exog.shape == (1, 3, 96)


def test_column_without_availability_rule_is_refused():
    panel = synthetic_panel().assign(mystery=1.0)
    with pytest.raises(KeyError):
        day_inputs(panel, DAY, exog_columns=["mystery"])


def test_poisoned_future_does_not_change_inputs():
    panel = synthetic_panel()
    clean = day_inputs(panel, DAY, exog_columns=EXOG_WITH_RES)
    poisoned = day_inputs(
        poison_after(panel, gate_closure(DAY), 9_999.0), DAY, exog_columns=EXOG_WITH_RES
    )
    assert np.array_equal(clean.price_lags, poisoned.price_lags)
    assert np.array_equal(clean.exog, poisoned.exog)


def test_same_day_price_never_in_inputs():
    panel = synthetic_panel()
    p2 = panel.copy()
    p2.loc[delivery_day_index(DAY), "price"] += 1000
    assert np.array_equal(day_inputs(panel, DAY).price_lags, day_inputs(p2, DAY).price_lags)


def test_switch_boundary_lags_are_hour_constant():
    panel = synthetic_panel(SWITCH_DATE - timedelta(days=10), SWITCH_DATE + timedelta(days=2))
    x = day_inputs(panel, SWITCH_DATE, exog_columns=EXOG_WITHOUT_RES)
    hours = x.price_lags[0].reshape(24, 4)
    assert np.allclose(hours, hours[:, :1])
    assert x.product_flag == 1


def test_missing_input_skips_day():
    panel = synthetic_panel()
    panel.loc[delivery_day_index(date(2024, 6, 5)), "price"] = np.nan
    days = [date(2024, 6, d) for d in range(6, 14)]
    inputs, skipped = daily_inputs_table(panel, days, exog_columns=EXOG_WITHOUT_RES)
    # 5 June is D-1 of the 6th, D-2 of the 7th, D-3 of the 8th and D-7 of the 12th.
    assert skipped == [date(2024, 6, 6), date(2024, 6, 7), date(2024, 6, 8), date(2024, 6, 12)]
    assert [x.day for x in inputs] == [d for d in days if d not in skipped]


def test_missing_target_skips_day():
    panel = synthetic_panel()
    panel.loc[delivery_day_index(DAY), "price"] = np.nan
    _, skipped = daily_inputs_table(panel, [DAY], exog_columns=EXOG_WITHOUT_RES)
    assert skipped == [DAY]


# --- stacking ---------------------------------------------------------------


def test_stack_follows_feature_names():
    panel = synthetic_panel()
    inputs, _ = daily_inputs_table(panel, [DAY, date(2024, 6, 13)], exog_columns=["load_fc"])
    X, Y = stack(inputs)
    names = feature_names(["load_fc"])
    assert X.shape == (2, len(names)) == (2, 4 * 96 + 3 * 96 + 7 + 1)
    assert Y.shape == (2, 96)
    first = inputs[0]
    assert X[0, names.index("price_d7_s95")] == first.price_lags[3, 95]
    assert X[0, names.index("load_fc_d1_s10")] == first.exog[0, 1, 10]
    assert X[0, names.index("weekday_2")] == 1.0
    assert X[0, names.index("product_flag")] == 0.0
    assert np.array_equal(Y[0], first.target)


def test_inputs_are_read_after_masking():
    # Every input used today is public before 12:00 on D-1, so the poisoned-future test would
    # still pass if the mask were removed. Actual load for D only exists after D, so it must
    # make the day unusable when it is requested as an input.
    assert day_inputs(synthetic_panel(), DAY, exog_columns=["load_act"]) is None
