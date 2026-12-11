from datetime import date

import pandas as pd

from merit_order.timegrid import delivery_day_index, gate_closure, local_day, local_qh_of_day


def test_normal_day_has_96_quarter_hours():
    idx = delivery_day_index(date(2024, 6, 12))
    assert len(idx) == 96
    assert idx[0] == pd.Timestamp("2024-06-11 22:00", tz="UTC")
    assert (idx[1] - idx[0]) == pd.Timedelta("15min")


def test_dst_days():
    assert len(delivery_day_index(date(2024, 3, 31))) == 92
    assert len(delivery_day_index(date(2024, 10, 27))) == 100


def test_gate_closure_is_noon_berlin_on_previous_day():
    assert gate_closure(date(2024, 6, 12)) == pd.Timestamp("2024-06-11 10:00", tz="UTC")
    assert gate_closure(date(2024, 1, 15)) == pd.Timestamp("2024-01-14 11:00", tz="UTC")


def test_gate_closure_on_the_day_the_clocks_change():
    # Noon on the changeover day itself is already on the new offset.
    assert gate_closure(date(2024, 4, 1)) == pd.Timestamp("2024-03-31 10:00", tz="UTC")
    assert gate_closure(date(2024, 10, 28)) == pd.Timestamp("2024-10-27 11:00", tz="UTC")


def test_local_day_and_qh_roundtrip():
    idx = delivery_day_index(date(2024, 10, 27))
    assert set(local_day(idx)) == {date(2024, 10, 27)}
    assert list(local_qh_of_day(idx)) == list(range(100))


def test_local_qh_does_not_depend_on_the_slice_starting_at_midnight():
    idx = delivery_day_index(date(2024, 3, 31))[10:].append(delivery_day_index(date(2024, 4, 1))[:3])
    assert list(local_qh_of_day(idx)) == list(range(10, 92)) + [0, 1, 2]
