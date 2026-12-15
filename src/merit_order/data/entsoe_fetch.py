"""Download ENTSO-E data for DE-LU and cache it as one parquet file per calendar month."""

import os
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests
from entsoe import EntsoePandasClient

from merit_order.timegrid import TZ

ZONE = "DE_LU"

# Actuals can be published or corrected late, so a month is only frozen in the cache once it
# has been over for this many days.
SETTLING_DAYS = 5

DATASETS: dict[str, Callable[[EntsoePandasClient, pd.Timestamp, pd.Timestamp], pd.DataFrame | pd.Series]] = {
    # entsoe-py returns the main European auction (SDAC) here. ENTSO-E also publishes a second,
    # separate DE-LU auction under the same document type.
    "price": lambda c, start, end: c.query_day_ahead_prices(ZONE, start=start, end=end).rename("price"),
    "load_forecast": lambda c, start, end: c.query_load_forecast(ZONE, start=start, end=end),
    "load_actual": lambda c, start, end: c.query_load(ZONE, start=start, end=end),
    "wind_solar_forecast": lambda c, start, end: c.query_wind_and_solar_forecast(ZONE, start=start, end=end),
    "generation_actual": lambda c, start, end: c.query_generation(ZONE, start=start, end=end),
}


class TokenInHeaderSession(requests.Session):
    """Sends the API token as a header; entsoe-py would put it in the URL, where it can end up in logs."""

    def get(self, url, *, params=None, headers=None, **kwargs):
        params, headers = dict(params or {}), dict(headers or {})
        if "securityToken" in params:
            headers["SECURITY_TOKEN"] = params.pop("securityToken")
        return super().get(url, params=params, headers=headers, **kwargs)


def make_client() -> EntsoePandasClient:
    token = os.environ.get("ENTSOE_API_KEY")
    if not token:
        raise RuntimeError("Set the environment variable ENTSOE_API_KEY to your ENTSO-E API token.")
    return EntsoePandasClient(api_key=token, session=TokenInHeaderSession(), retry_count=5, retry_delay=30, timeout=120)


def fetch_dataset(
    name: str,
    start: date,
    end: date,
    client: EntsoePandasClient,
    cache_dir: Path = Path("data/raw"),
    today: date | None = None,
) -> pd.DataFrame:
    """Return dataset `name` for the local days from `start` up to but excluding `end`.

    Whole months are downloaded and cached, so re-running only fetches what is missing.
    """
    today = today or date.today()
    frames = []
    month = start.replace(day=1)
    while month < end:
        next_month = (month + timedelta(days=32)).replace(day=1)
        path = cache_dir / name / f"{month:%Y-%m}.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
        else:
            frame = _download(name, month, next_month, client)
            if next_month + timedelta(days=SETTLING_DAYS) <= today:
                _write_atomically(frame, path)
        frames.append(frame)
        month = next_month
    return _clip(pd.concat(frames), start, end)


def _download(name: str, start: date, end: date, client: EntsoePandasClient) -> pd.DataFrame:
    data = DATASETS[name](client, pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ))
    frame = data.to_frame(name) if isinstance(data, pd.Series) else data.copy()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = ["|".join(levels) for levels in frame.columns]
    # A fixed time unit that parquet can store, so cached and fresh frames have identical indexes.
    frame.index = frame.index.tz_convert("UTC").as_unit("us")
    # entsoe-py includes the end point, which belongs to the next month.
    return _clip(frame, start, end)


def _clip(frame: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    return frame[(frame.index >= pd.Timestamp(start, tz=TZ)) & (frame.index < pd.Timestamp(end, tz=TZ))]


def _write_atomically(frame: pd.DataFrame, path: Path) -> None:
    # Write to a temporary name first, so an interrupted run never leaves a half-written month.
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    frame.to_parquet(partial)
    partial.replace(path)
