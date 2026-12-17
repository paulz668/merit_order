"""What every forecasting model provides to the walk-forward engine."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from merit_order.features.day_inputs import DayInputs


@dataclass
class Forecast:
    point: np.ndarray  # (96,) slots of the delivery day
    quantiles: dict[float, np.ndarray] | None = None  # level -> (96,)


class Model(Protocol):
    # Must identify the configuration: results are cached under this name.
    name: str
    # Days of history used at each recalibration; None means all available.
    calibration_window: int | None

    def recalibrate(self, train: list[DayInputs]) -> None: ...

    def predict(self, x: DayInputs) -> Forecast: ...
