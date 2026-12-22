"""Ensembles built from members' backtest results.

Each member is backtested on its own (with history_policy="skip", so a member whose calibration
window is not yet full produces nothing: decision D-016). The ensemble forecast of a period is
the mean of the members that exist on that day; its cost is the sum of their costs.
"""

import pandas as pd


def average_members(results: pd.DataFrame, members: list[str], name: str) -> pd.DataFrame:
    rows = results[results.model.isin(members)]
    grouped = rows.groupby(["day", "slot", "ts"], dropna=False, sort=True)
    ens = grouped.agg(
        recal_day=("recal_day", "first"),
        y_true=("y_true", "first"),
        y_pred=("y_pred", "mean"),
        n_members=("model", "nunique"),
        fit_seconds=("fit_seconds", "sum"),
        predict_seconds=("predict_seconds", "sum"),
        effective_window_days=("effective_window_days", "max"),
    ).reset_index()
    ens.insert(3, "model", name)
    return ens
