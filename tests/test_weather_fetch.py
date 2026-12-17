import json
from datetime import date, timedelta
from urllib.parse import parse_qs, urlparse

import pandas as pd
import pytest

from merit_order.data.weather_fetch import COMPUTE_ALLOWANCE, run_for, weather_for_day
from merit_order.timegrid import gate_closure

POINTS = pd.DataFrame({"point": ["a", "b"], "lat": [53.0, 48.0], "lon": [9.0, 11.0]})


def test_day_uses_the_midnight_utc_run_of_the_day_before():
    assert run_for(date(2024, 6, 12)) == pd.Timestamp("2024-06-11 00:00", tz="UTC")


def test_run_is_finished_before_gate_closure_on_every_day():
    # Including both clock changes: the cut-off is 10:00 UTC in summer and 11:00 UTC in winter.
    day = date(2024, 3, 14)
    while day < date(2025, 3, 14):
        assert run_for(day) + COMPUTE_ALLOWANCE <= gate_closure(day)
        day += timedelta(days=1)


class FakeSession:
    """Open-Meteo single-runs API: 48 hourly values per point; `poison` runs return extreme values."""

    def __init__(self, poison=()):
        self.runs = []
        self.poison = {pd.Timestamp(r).tz_convert("UTC") for r in poison}

    def get(self, url, params=None, timeout=None):
        run = pd.Timestamp(params["run"], tz="UTC")
        self.runs.append(run)
        value = 999.0 if run in self.poison else 5.0
        times = [f"{t:%Y-%m-%dT%H:%M}" for t in pd.date_range(run, periods=48, freq="h")]
        hourly = {"time": times} | {v: [value] * 48 for v in params["hourly"].split(",")}
        return FakeResponse([{"hourly": hourly} for _ in params["latitude"].split(",")])


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def test_only_the_chosen_run_is_requested(tmp_path):
    s = FakeSession()
    weather_for_day(date(2024, 6, 12), POINTS, s, tmp_path)
    assert s.runs == [pd.Timestamp("2024-06-11 00:00", tz="UTC")]


def test_later_runs_cannot_change_the_weather_for_a_day(tmp_path):
    day = date(2024, 6, 12)
    clean = weather_for_day(day, POINTS, FakeSession(), tmp_path / "a")
    later_runs = [run_for(day) + pd.Timedelta(hours=h) for h in (6, 12, 18, 24, 36)]
    poisoned = weather_for_day(day, POINTS, FakeSession(poison=later_runs), tmp_path / "b")
    pd.testing.assert_frame_equal(clean, poisoned)


@pytest.mark.parametrize("day, hours", [(date(2024, 6, 12), 24), (date(2024, 3, 31), 23), (date(2024, 10, 27), 25)])
def test_covers_every_hour_of_the_local_delivery_day(tmp_path, day, hours):
    weather = weather_for_day(day, POINTS, FakeSession(), tmp_path)
    for _, frame in weather.groupby("point"):
        assert len(frame) == hours
        assert frame["time"].min() == pd.Timestamp(day, tz="Europe/Berlin").tz_convert("UTC")


def test_runs_are_cached(tmp_path):
    s = FakeSession()
    weather_for_day(date(2024, 6, 12), POINTS, s, tmp_path)
    weather_for_day(date(2024, 6, 12), POINTS, s, tmp_path)
    assert len(s.runs) == 1


class FailingSession(FakeSession):
    def __init__(self, missing):
        super().__init__()
        self.missing = pd.Timestamp(missing, tz="UTC")

    def get(self, url, params=None, timeout=None):
        if pd.Timestamp(params["run"], tz="UTC") == self.missing:
            self.runs.append(self.missing)
            return MissingResponse()
        return super().get(url, params, timeout)


class MissingResponse:
    status_code = 400

    def raise_for_status(self):
        import requests

        raise requests.HTTPError("400: run not available", response=self)


def test_archive_download_skips_cached_runs_and_survives_a_missing_run(tmp_path):
    from merit_order.data.weather_fetch import download_archive

    days = [date(2024, 6, 12), date(2024, 6, 13), date(2024, 6, 14)]
    weather_for_day(days[0], POINTS, FakeSession(), tmp_path)  # already cached
    s = FailingSession(missing="2024-06-12 00:00")
    failed = download_archive(days, POINTS, s, tmp_path, pause_seconds=0)
    assert s.runs == [pd.Timestamp("2024-06-12 00:00", tz="UTC"), pd.Timestamp("2024-06-13 00:00", tz="UTC")]
    assert failed == [date(2024, 6, 13)]


class FlakySession(FakeSession):
    """Drops the connection on the first request, then works."""

    def get(self, url, params=None, timeout=None):
        if not getattr(self, "dropped", False):
            self.dropped = True
            import requests

            raise requests.ConnectionError("connection reset")
        return super().get(url, params, timeout)


def test_archive_download_retries_after_a_dropped_connection(tmp_path, monkeypatch):
    import merit_order.data.weather_fetch as wf

    monkeypatch.setattr(wf, "NETWORK_RETRY_WAIT", 0)
    failed = wf.download_archive([date(2024, 6, 12)], POINTS, FlakySession(), tmp_path, pause_seconds=0)
    assert failed == []
    assert wf._cache_path(run_for(date(2024, 6, 12)), POINTS, tmp_path).exists()
