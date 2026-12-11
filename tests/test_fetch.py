from datetime import date

import pandas as pd
import pytest
import requests

from merit_order.data.entsoe_fetch import DATASETS, TokenInHeaderSession, fetch_dataset, make_client


class FakeError(Exception):
    pass


class FakeClient:
    """Stands in for entsoe-py: hourly prices, and like the real client includes the end point."""

    def __init__(self, fail_on_month=None):
        self.calls = 0
        self.fail_on_month = fail_on_month

    def query_day_ahead_prices(self, country_code, start, end):
        assert country_code == "DE_LU"
        if start.strftime("%Y-%m") == self.fail_on_month:
            raise FakeError
        self.calls += 1
        idx = pd.date_range(start, end, freq="h")
        return pd.Series(range(len(idx)), index=idx, dtype=float)

    def query_generation(self, country_code, start, end):
        idx = pd.date_range(start, end, freq="15min")
        columns = pd.MultiIndex.from_tuples([("Solar", "Actual Aggregated"), ("Solar", "Actual Consumption")])
        return pd.DataFrame(1.0, index=idx, columns=columns)


def test_months_are_cached_and_not_refetched(tmp_path):
    c = FakeClient()
    first = fetch_dataset("price", date(2024, 1, 1), date(2024, 3, 1), c, tmp_path, today=date(2024, 6, 1))
    second = fetch_dataset("price", date(2024, 1, 1), date(2024, 3, 1), c, tmp_path, today=date(2024, 6, 1))
    assert c.calls == 2  # January and February, fetched once each
    assert (tmp_path / "price" / "2024-01.parquet").exists()
    pd.testing.assert_frame_equal(first, second, check_freq=False)


def test_current_month_is_never_cached(tmp_path):
    fetch_dataset("price", date(2024, 6, 1), date(2024, 6, 15), FakeClient(), tmp_path, today=date(2024, 6, 15))
    assert not (tmp_path / "price" / "2024-06.parquet").exists()


def test_month_that_only_just_ended_is_not_cached_yet(tmp_path):
    # The last actuals of a month can arrive late, so it must not be frozen on the 1st.
    fetch_dataset("price", date(2024, 5, 1), date(2024, 6, 1), FakeClient(), tmp_path, today=date(2024, 6, 1))
    assert not (tmp_path / "price" / "2024-05.parquet").exists()


def test_partial_request_still_caches_the_whole_month(tmp_path):
    fetch_dataset("price", date(2024, 1, 10), date(2024, 1, 12), FakeClient(), tmp_path, today=date(2024, 6, 1))
    full = fetch_dataset("price", date(2024, 1, 1), date(2024, 2, 1), FakeClient(), tmp_path, today=date(2024, 6, 1))
    assert len(full) == 31 * 24


def test_failed_fetch_writes_nothing(tmp_path):
    c = FakeClient(fail_on_month="2024-02")
    with pytest.raises(FakeError):
        fetch_dataset("price", date(2024, 1, 1), date(2024, 3, 1), c, tmp_path, today=date(2024, 6, 1))
    assert (tmp_path / "price" / "2024-01.parquet").exists()
    assert not (tmp_path / "price" / "2024-02.parquet").exists()


def test_result_is_utc_clipped_and_has_no_duplicates(tmp_path):
    df = fetch_dataset("price", date(2024, 1, 10), date(2024, 2, 20), FakeClient(), tmp_path, today=date(2024, 6, 1))
    assert str(df.index.tz) == "UTC"
    assert df.index.min() == pd.Timestamp("2024-01-09 23:00", tz="UTC")
    assert df.index.max() == pd.Timestamp("2024-02-19 22:00", tz="UTC")
    assert df.index.is_unique
    assert list(df.columns) == ["price"]


def test_generation_column_levels_are_flattened(tmp_path):
    df = fetch_dataset("generation_actual", date(2024, 1, 1), date(2024, 2, 1), FakeClient(), tmp_path, today=date(2024, 6, 1))
    assert list(df.columns) == ["Solar|Actual Aggregated", "Solar|Actual Consumption"]


def test_all_planned_datasets_are_registered():
    assert set(DATASETS) == {"price", "load_forecast", "load_actual", "wind_solar_forecast", "generation_actual"}


def test_missing_token_raises(monkeypatch):
    monkeypatch.delenv("ENTSOE_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="ENTSOE_API_KEY"):
        make_client()


def test_token_is_sent_in_a_header_and_never_in_the_url(monkeypatch):
    sent = {}

    def capture(self, request, **kwargs):
        sent["url"], sent["headers"] = request.url, request.headers
        return requests.Response()

    monkeypatch.setattr(requests.Session, "send", capture)
    TokenInHeaderSession().get("https://example.test/api", params={"securityToken": "s3cret", "documentType": "A44"})
    assert "s3cret" not in sent["url"] and "documentType=A44" in sent["url"]
    assert sent["headers"]["SECURITY_TOKEN"] == "s3cret"
