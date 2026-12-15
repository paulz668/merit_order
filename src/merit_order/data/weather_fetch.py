"""Archived ECMWF IFS weather forecasts from Open-Meteo's Single Runs API (decisions D-003, D-010).

Each delivery day D uses exactly one run: the one started at 00:00 UTC on D-1. It predicts the
day 22 to 47 hours ahead and is finished around 06:00-07:00 UTC, well before the cut-off at
12:00 Berlin time (10:00 UTC in summer, 11:00 UTC in winter). Later runs are never requested,
so they cannot leak into the forecast.

Open-Meteo's Historical Forecast API is not used: it stitches together the first hours of many
runs, values that were not known a day ahead.
"""

import hashlib
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from merit_order.timegrid import TZ

URL = "https://single-runs-api.open-meteo.com/v1/forecast"
MODEL = "ecmwf_ifs"
VARIABLES = [
    "wind_speed_10m",
    "wind_speed_100m",
    "temperature_2m",
    "shortwave_radiation",
    "direct_radiation",
    "diffuse_radiation",
]

# A run counts as available this long after it starts. ECMWF finishes the 00 UTC run within
# about 6-7 hours; the plan asks for an allowance of 4-6 hours, and the run still leaves margin.
COMPUTE_ALLOWANCE = pd.Timedelta(hours=6)
RUN_HOUR_UTC = 0
HOURS = 48


def run_for(day: date) -> pd.Timestamp:
    """The ECMWF run used for delivery day `day`: 00:00 UTC on the day before."""
    return pd.Timestamp(day - timedelta(days=1)).tz_localize("UTC") + pd.Timedelta(hours=RUN_HOUR_UTC)


def weather_for_day(
    day: date,
    points: pd.DataFrame,
    session: requests.Session | None = None,
    cache_dir: Path = Path("data/raw/weather"),
) -> pd.DataFrame:
    """Hourly weather at `points` (columns point, lat, lon) for the local delivery day `day`.

    Returns one row per point and hour, `time` in UTC, from the run chosen by `run_for`.
    """
    weather = fetch_run(run_for(day), points, session or requests.Session(), cache_dir)
    start = pd.Timestamp(day, tz=TZ).tz_convert("UTC")
    end = pd.Timestamp(day + timedelta(days=1), tz=TZ).tz_convert("UTC")
    return weather[(weather["time"] >= start) & (weather["time"] < end)].reset_index(drop=True)


def fetch_run(run: pd.Timestamp, points: pd.DataFrame, session: requests.Session, cache_dir: Path) -> pd.DataFrame:
    """All 48 hours of one run at `points`; a finished run never changes, so it is cached for good."""
    path = _cache_path(run, points, cache_dir)
    if path.exists():
        return pd.read_parquet(path)
    params = {
        "latitude": ",".join(f"{v:.4f}" for v in points["lat"]),
        "longitude": ",".join(f"{v:.4f}" for v in points["lon"]),
        "hourly": ",".join(VARIABLES),
        "models": MODEL,
        "run": f"{run:%Y-%m-%dT%H:%M}",
        "forecast_hours": HOURS,
        "wind_speed_unit": "ms",
        "timezone": "GMT",
    }
    response = session.get(URL, params=params, timeout=120)
    response.raise_for_status()
    payload = response.json()
    payload = payload if isinstance(payload, list) else [payload]
    frames = []
    for name, location in zip(points["point"], payload, strict=True):
        frame = pd.DataFrame(location["hourly"])
        frame["time"] = pd.to_datetime(frame["time"]).dt.tz_localize("UTC").dt.as_unit("us")
        frame.insert(0, "point", name)
        frames.append(frame)
    weather = pd.concat(frames, ignore_index=True)
    _write_atomically(weather, path)
    return weather


def _cache_path(run: pd.Timestamp, points: pd.DataFrame, cache_dir: Path) -> Path:
    return cache_dir / f"{run:%Y-%m-%dT%H}_{_points_key(points)}.parquet"


def _points_key(points: pd.DataFrame) -> str:
    # The cache file belongs to one set of points; changing the points must not reuse it.
    text = points[["point", "lat", "lon"]].to_csv(index=False)
    return hashlib.sha1(text.encode()).hexdigest()[:10]


def _write_atomically(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    frame.to_parquet(partial)
    partial.replace(path)


# Open-Meteo's free tier allows, as far as known, about 10,000 location-requests a day; one run at
# 66 points costs 66. One run every ten minutes stays below that (about 9,500 a day).
PAUSE_SECONDS = 600
RATE_LIMIT_WAIT = 3600
NETWORK_RETRY_WAIT = 300


def download_archive(
    days: list[date],
    points: pd.DataFrame,
    session: requests.Session | None = None,
    cache_dir: Path = Path("data/raw/weather"),
    pause_seconds: float = PAUSE_SECONDS,
) -> list[date]:
    """Fetch the run for each day that is not cached yet; return the days whose run is missing.

    Safe to stop and restart: cached runs are skipped without a request.
    """
    session = session or requests.Session()
    failed = []
    for day in days:
        if _cache_path(run_for(day), points, cache_dir).exists():
            continue
        while True:
            try:
                weather_for_day(day, points, session, cache_dir)
                break
            except requests.HTTPError as error:
                if getattr(error.response, "status_code", None) == 429:
                    print(f"{day}: rate limit, waiting {RATE_LIMIT_WAIT} s", flush=True)
                    time.sleep(RATE_LIMIT_WAIT)
                    continue
                print(f"{day}: {error}", flush=True)
                failed.append(day)
                break
            except (requests.ConnectionError, requests.Timeout) as error:
                print(f"{day}: {error}, retrying in {NETWORK_RETRY_WAIT} s", flush=True)
                time.sleep(NETWORK_RETRY_WAIT)
        print(f"{day}: done", flush=True)
        time.sleep(pause_seconds)
    return failed


def archive_days(first: date, last: date, priority_from: date) -> list[date]:
    """All days, newest first from `priority_from` on (the headline period plus calibration
    weeks), then the older days, also newest first."""
    span = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    recent = [d for d in span if d >= priority_from]
    older = [d for d in span if d < priority_from]
    return recent[::-1] + older[::-1]


if __name__ == "__main__":
    points = pd.read_parquet("data/processed/weather_points.parquet")
    # The first archived run is 2024-03-14 00 UTC, used for delivery day 2024-03-15. The
    # calibration needs eight weeks before the headline period starts on 2025-12-01.
    days = archive_days(date(2024, 3, 15), date.today(), priority_from=date(2025, 10, 1))
    failed = download_archive(days, points)
    print("missing runs:", failed, file=sys.stderr)
