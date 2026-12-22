"""What every forecasting model provides to the walk-forward engine (decision D-015).

Models follow the scikit-learn convention: `fit(X, Y)` and `predict(X)`. X has one row per
delivery day with features in the order of `features.day_inputs.feature_names`; Y has one row
per day and one column per delivery period (96, or 24 for the paper's hourly benchmark data).
"""

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class Forecast:
    point: np.ndarray  # (days, periods)
    quantiles: dict[float, np.ndarray] | None = None  # level -> (days, periods)


class Model(Protocol):
    # Must identify the configuration: results are cached under this name.
    name: str
    # Days of history used at each fit; None means all available.
    calibration_window: int | None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> None: ...

    def predict(self, X: np.ndarray) -> Forecast: ...
