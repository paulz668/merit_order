from datetime import date

import pandas as pd
import pytest

from merit_order.data.spot_price import (
    compare_prices,
    fetch_spot_prices,
    parse_spot_csv,
    to_quarter_hours,
)

HEADER = "Datum;von;Zeitzone von;bis;Zeitzone bis;Spotmarktpreis in ct/kWh\n"


def test_parse_converts_ct_per_kwh_to_eur_per_mwh_in_utc():
    text = HEADER + "25.06.2024;22:00;UTC;23:00;UTC;27,400\n25.06.2024;23:00;UTC;00:00;UTC;-0,512\n"
    frame = parse_spot_csv(text)
    assert list(frame["price"]) == [274.0, -5.12]
    assert frame.loc[0, "start"] == pd.Timestamp("2024-06-25 22:00", tz="UTC")
    # A period ending at midnight ends on the next day, although the row only carries one date.
    assert frame.loc[1, "end"] == pd.Timestamp("2024-06-26 00:00", tz="UTC")


def test_hourly_price_fills_its_four_quarter_hours():
    text = HEADER + "25.06.2024;22:00;UTC;23:00;UTC;27,400\n"
    series = to_quarter_hours(parse_spot_csv(text))
    assert list(series.index) == list(pd.date_range("2024-06-25 22:00", periods=4, freq="15min", tz="UTC"))
    assert (series == 274.0).all()


def test_quarter_hour_prices_stay_as_they_are():
    text = HEADER + "14.10.2025;22:00;UTC;22:15;UTC;12,026\n14.10.2025;22:15;UTC;22:30;UTC;11,000\n"
    series = to_quarter_hours(parse_spot_csv(text))
    assert list(series) == [120.26, 110.0]


def test_compare_flags_only_real_differences():
    idx = pd.date_range("2024-06-25 22:00", periods=8, freq="15min", tz="UTC")
    entsoe = pd.Series(100.0, index=idx)
    other = entsoe.copy()
    other.iloc[1] = 100.004  # rounding noise, not a difference
    other.iloc[5] = 2096.81
    diffs = compare_prices(entsoe, other)
    assert list(diffs.index) == [idx[5]]
    assert diffs.loc[idx[5], "difference"] == pytest.approx(1996.81)


def test_compare_reports_values_missing_in_either_source():
    idx = pd.date_range("2024-06-25 22:00", periods=4, freq="15min", tz="UTC")
    entsoe = pd.Series([1.0, None, 3.0, 4.0], index=idx)
    other = pd.Series([1.0, 2.0, 3.0], index=idx[:3])
    diffs = compare_prices(entsoe, other)
    assert list(diffs.index) == [idx[1], idx[3]]


class FakeSession:
    def __init__(self):
        self.calls = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, headers))
        start = url.split("/")[-2]
        stamp = pd.Timestamp(start, tz="UTC")
        row = f"{stamp:%d.%m.%Y};{stamp:%H:%M};UTC;{stamp + pd.Timedelta(hours=1):%H:%M};UTC;5,000\n"
        return FakeResponse(HEADER + row)


class FakeResponse:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def test_fetch_requests_local_months_with_bearer_token(tmp_path, monkeypatch):
    monkeypatch.setenv("NTP_TOKEN", "placeholder")
    s = FakeSession()
    fetch_spot_prices(date(2021, 1, 1), date(2021, 2, 1), s, tmp_path, today=date(2021, 6, 1))
    url, headers = s.calls[0]
    # January in Berlin starts at 23:00 UTC on 31 December.
    assert url.endswith("/Spotmarktpreise/2020-12-31T23:00:00/2021-01-31T23:00:00")
    assert headers == {"Authorization": "Bearer placeholder"}


def test_fetch_caches_only_settled_months(tmp_path, monkeypatch):
    monkeypatch.setenv("NTP_TOKEN", "placeholder")
    s = FakeSession()
    fetch_spot_prices(date(2021, 1, 1), date(2021, 3, 1), s, tmp_path, today=date(2021, 3, 20))
    # January ended long enough ago to be final; February may still be corrected.
    assert (tmp_path / "2021-01.parquet").exists()
    assert not (tmp_path / "2021-02.parquet").exists()
    fetch_spot_prices(date(2021, 1, 1), date(2021, 3, 1), s, tmp_path, today=date(2021, 3, 20))
    assert len(s.calls) == 3  # January from the cache the second time


def test_fetch_without_token_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.delenv("NTP_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="NTP_TOKEN"):
        fetch_spot_prices(date(2021, 1, 1), date(2021, 2, 1), FakeSession(), tmp_path)
