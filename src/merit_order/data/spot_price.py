"""Second source for DE-LU day-ahead prices: the grid operators' spot price (decision D-007).

The four German grid operators publish the spot price used for renewable subsidies (§ 3 No. 42a
EEG) on netztransparenz.de. Since 2021 they calculate it themselves from the prices and volumes
of every exchange, so it does not depend on ENTSO-E. On a normal day all exchanges clear at the
same coupled price and both sources agree; a difference points to a failed coupling (as on
26 June 2024) or a data error. The API serves nothing before 31.12.2020 23:00 UTC.

Authentication: the sandbox proxy swaps the placeholder in NTP_TOKEN for a real access token,
which a script on the author's machine fetches. The real token never enters this code.
"""

import io
import os
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from merit_order.timegrid import QUARTER_HOUR, TZ

URL = "https://ds.netztransparenz.de/api/v1/data/Spotmarktpreise/{start}/{end}"

# The grid operators check and correct the spot price monthly, so a month is only frozen in the
# cache once the correction for it has had time to arrive.
SETTLING_DAYS = 45

# ENTSO-E gives €/MWh with 2 decimals, this source ct/kWh with 3 (= €/MWh with 2), so equal prices
# can still differ by rounding. Anything above this counts as a real difference.
TOLERANCE_EUR = 0.006


def parse_spot_csv(text: str) -> pd.DataFrame:
    """Return one row per delivery period: start and end in UTC, price in €/MWh."""
    raw = pd.read_csv(io.StringIO(text), sep=";", decimal=",", dtype={"von": str, "bis": str})
    if not (raw["Zeitzone von"].eq("UTC").all() and raw["Zeitzone bis"].eq("UTC").all()):
        raise ValueError("Expected all times in UTC.")
    day = raw["Datum"]
    start = pd.to_datetime(day + " " + raw["von"], format="%d.%m.%Y %H:%M").dt.tz_localize("UTC")
    end = pd.to_datetime(day + " " + raw["bis"], format="%d.%m.%Y %H:%M").dt.tz_localize("UTC")
    # A row carries one date; a period ending at midnight ends on the following day.
    end = end.where(end > start, end + pd.Timedelta(days=1))
    price = raw["Spotmarktpreis in ct/kWh"].astype(float) * 10  # ct/kWh -> €/MWh
    return pd.DataFrame({"start": start.dt.as_unit("us"), "end": end.dt.as_unit("us"), "price": price.round(3)})


def to_quarter_hours(frame: pd.DataFrame) -> pd.Series:
    """Spread each period's price over the quarter-hours it covers (an hourly price fills four)."""
    parts = [
        pd.Series(row.price, index=pd.date_range(row.start, row.end, freq=QUARTER_HOUR, inclusive="left"))
        for row in frame.itertuples()
    ]
    series = pd.concat(parts).rename("price")
    series.index = series.index.as_unit("us")
    return series


def compare_prices(entsoe: pd.Series, other: pd.Series) -> pd.DataFrame:
    """Quarter-hours where the two sources differ, or where only one of them has a price."""
    both = pd.DataFrame({"entsoe": entsoe, "other": other})
    both["difference"] = both["other"] - both["entsoe"]
    missing = both["entsoe"].isna() | both["other"].isna()
    return both[missing | (both["difference"].abs() > TOLERANCE_EUR)]


def fetch_spot_prices(
    start: date,
    end: date,
    session: requests.Session | None = None,
    cache_dir: Path = Path("data/raw/spot_price"),
    today: date | None = None,
) -> pd.DataFrame:
    """Return the periods of the local months from `start` up to but excluding `end`.

    Like the ENTSO-E data, whole local months are downloaded and cached as parquet files.
    """
    token = os.environ.get("NTP_TOKEN")
    if not token:
        raise RuntimeError("Set NTP_TOKEN to the sandbox placeholder for the netztransparenz.de token.")
    session = session or requests.Session()
    today = today or date.today()
    frames = []
    month = start.replace(day=1)
    while month < end:
        next_month = (month + timedelta(days=32)).replace(day=1)
        path = cache_dir / f"{month:%Y-%m}.parquet"
        if path.exists():
            frame = pd.read_parquet(path)
        else:
            frame = _download(month, next_month, session, token)
            if next_month + timedelta(days=SETTLING_DAYS) <= today:
                _write_atomically(frame, path)
        frames.append(frame)
        month = next_month
    return pd.concat(frames, ignore_index=True)


def _download(start: date, end: date, session: requests.Session, token: str) -> pd.DataFrame:
    # Months are local (Berlin) months, sent to the API as UTC times.
    utc = [pd.Timestamp(d, tz=TZ).tz_convert("UTC") for d in (start, end)]
    url = URL.format(start=f"{utc[0]:%Y-%m-%dT%H:%M:%S}", end=f"{utc[1]:%Y-%m-%dT%H:%M:%S}")
    response = session.get(url, headers={"Authorization": f"Bearer {token}"}, timeout=120)
    response.raise_for_status()
    return parse_spot_csv(response.text)


def _write_atomically(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    frame.to_parquet(partial)
    partial.replace(path)
