from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest

from merit_order.data.switch import SWITCH_DATE, detect_resolution_switch, raw_price_resolutions

EVIDENCE = Path(__file__).parent.parent / "docs/investigations/price-resolution-by-day.csv"


def resolutions(*blocks: tuple[int, int]) -> pd.Series:
    """Resolution per delivery day, from (minutes, number of days) blocks starting 2025-09-28."""
    minutes = [m for m, days in blocks for _ in range(days)]
    return pd.Series(minutes, index=[date(2025, 9, 28) + timedelta(days=i) for i in range(len(minutes))])


def test_detects_switch_day():
    assert detect_resolution_switch(resolutions((60, 3), (15, 4))) == date(2025, 10, 1)


def test_rejects_switch_back():
    with pytest.raises(ValueError):
        detect_resolution_switch(resolutions((60, 3), (15, 2), (60, 1), (15, 2)))


def test_rejects_data_without_a_switch():
    with pytest.raises(ValueError):
        detect_resolution_switch(resolutions((60, 5)))
    with pytest.raises(ValueError):
        detect_resolution_switch(resolutions((15, 5)))


def test_reads_resolution_from_raw_response():
    def series(start, end, resolution):
        return (
            f"<TimeSeries><Period><timeInterval><start>{start}</start><end>{end}</end></timeInterval>"
            f"<resolution>{resolution}</resolution></Period></TimeSeries>"
        )

    xml = (
        '<Publication_MarketDocument xmlns="urn:example">'
        + series("2025-09-29T22:00Z", "2025-09-30T22:00Z", "PT60M")
        + series("2025-09-30T22:00Z", "2025-10-01T22:00Z", "PT15M")
        + "</Publication_MarketDocument>"
    )
    assert raw_price_resolutions(xml).to_dict() == {date(2025, 9, 30): 60, date(2025, 10, 1): 15}


def test_switch_date_matches_the_recorded_raw_responses():
    recorded = pd.read_csv(EVIDENCE, parse_dates=["delivery_day"])
    by_day = pd.Series(recorded["minutes"].values, index=recorded["delivery_day"].dt.date)
    assert detect_resolution_switch(by_day) == SWITCH_DATE
