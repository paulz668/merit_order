"""Delivery days whose ENTSO-E price is disputed or missing (decisions D-007, D-008, D-009).

Disputed days stay in the training data but are left out of every evaluation, so no model is scored
against a price that most of the market did not trade at. The evidence is in
docs/validation/price-cross-check.md; the per-day evidence is tests/evidence/price-cross-check-days.csv.
"""

from datetime import date

import pandas as pd

from merit_order.timegrid import local_day

EVALUATION_EXCLUDED_DAYS: set[date] = {
    # Unexplained differences of up to €0.95/MWh in 13 of 24 hours.
    date(2021, 1, 14),
    # Partial decoupling: ENTSO-E has the EXAA/Nord Pool price, EPEX cleared up to €2,096.81/MWh.
    date(2024, 6, 26),
    # No main-auction price at ENTSO-E; filled from the grid operators' price, which could not be
    # checked against anything on this day (D-009).
    date(2026, 11, 21),
}


def flagged_days(diffs: pd.DataFrame) -> set[date]:
    """Local delivery days on which both sources have a price and the prices differ."""
    disputed = diffs[diffs["difference"].notna()]
    return set(local_day(disputed.index))


def fill_missing_prices(panel: pd.DataFrame, other: pd.Series) -> pd.DataFrame:
    """Fill quarter-hours without an ENTSO-E price from the second source, and mark them.

    ENTSO-E prices are never overwritten. `price_filled` lets later code see which prices were
    filled; the days themselves are in EVALUATION_EXCLUDED_DAYS.
    """
    result = panel.copy()
    gap = result["price"].isna() & other.reindex(result.index).notna()
    result.loc[gap, "price"] = other.reindex(result.index)[gap]
    result["price_filled"] = gap
    return result
