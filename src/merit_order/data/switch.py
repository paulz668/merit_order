"""When the main day-ahead auction (SDAC) moved from hourly to 15-minute prices in DE-LU.

The date has to come from raw ENTSO-E responses. entsoe-py has it hard-coded and resamples
prices to hourly before it, so checking its output would only confirm its own assumption.
"""

import xml.etree.ElementTree as ET
from datetime import date

import pandas as pd

from merit_order.timegrid import TZ

# First delivery day with 15-minute prices. Confirmed from the raw responses recorded in
# tests/evidence/price-resolution-by-day.csv.
SWITCH_DATE = date(2025, 10, 1)


def raw_price_resolutions(xml: str) -> pd.Series:
    """Price resolution in minutes for each local delivery day in a raw ENTSO-E price response.

    The response must contain one auction only (sequence 1 is the main auction).
    """
    minutes = {}
    for period in ET.fromstring(xml).iterfind(".//{*}Period"):
        start = pd.Timestamp(period.findtext("{*}timeInterval/{*}start"))
        resolution = pd.Timedelta(period.findtext("{*}resolution"))
        minutes[start.tz_convert(TZ).date()] = int(resolution.total_seconds() // 60)
    return pd.Series(minutes).sort_index()


def detect_resolution_switch(minutes_by_day: pd.Series) -> date:
    """First delivery day with 15-minute prices; raises unless there is exactly one switch, 60 to 15."""
    ordered = minutes_by_day.sort_index()
    changes = ordered[ordered != ordered.shift()]
    if list(changes) != [60, 15]:
        raise ValueError(f"Expected one switch from 60 to 15 minutes, found: {changes.to_dict()}")
    return changes.index[1]
