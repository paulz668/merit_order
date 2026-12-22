"""Naive benchmarks: tomorrow looks like a recent day.

X is in `feature_names` order: the first 4 x n_periods columns are the prices of D-1, D-2, D-3
and D-7, and the 7 weekday dummies sit just before the product flag at the end.
"""

import numpy as np

from merit_order.models.base import Forecast

LAG_BLOCK = {1: 0, 2: 1, 3: 2, 7: 3}  # days back -> position of that day's block in X
WEEKDAYS = slice(-8, -1)


class _Lag:
    calibration_window: int | None = 0  # nothing to learn
    lag: int

    def __init__(self, n_periods: int = 96):
        self.n_periods = n_periods

    def fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        pass

    def _block(self, X: np.ndarray, lag: int) -> np.ndarray:
        i = LAG_BLOCK[lag] * self.n_periods
        return X[:, i : i + self.n_periods]

    def predict(self, X: np.ndarray) -> Forecast:
        return Forecast(point=self._block(X, self.lag).copy())


class NaiveD1(_Lag):
    name = "naive_d1"
    lag = 1


class NaiveD7(_Lag):
    name = "naive_d7"
    lag = 7


class SeasonalNaive(_Lag):
    """The paper's naive: the same weekday last week for Monday, Saturday and Sunday (their
    neighbours are days of a different kind), yesterday for Tuesday to Friday."""

    name = "naive_seasonal"

    def predict(self, X: np.ndarray) -> Forecast:
        weekday = X[:, WEEKDAYS].argmax(axis=1)
        use_week_ago = np.isin(weekday, [0, 5, 6])[:, None]
        return Forecast(point=np.where(use_week_ago, self._block(X, 7), self._block(X, 1)))
