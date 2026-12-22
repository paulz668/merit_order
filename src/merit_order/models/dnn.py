"""DNN of Lago et al. (2021), rebuilt in Keras 3 on the PyTorch backend (decision D-018).

Follows the 2020 epftoolbox code (commit 6e6cc7f1, `_dnn.py`):

- Feed-forward network, two hidden layers (a layer with fewer than 50 neurons is dropped, as
  in the paper's code), one linear output per delivery period.
- Tuned per model: neurons, activation, weight initialiser, batch normalisation, dropout,
  L1 penalty on all weights, learning rate, input and output scaling, and which input groups
  are used at all (the paper's feature selection).
- Training at every recalibration: 25% of the training days, drawn as whole weeks at random,
  are held out for early stopping. Adam (gradients clipped at 10,000), MAE loss, batch 192,
  at most 1,000 epochs. An epoch counts as an improvement if the validation loss or the
  validation MAE in prices beats its best; training stops after 20 epochs without one, and
  the weights of the last improving epoch are restored.

The inputs and outputs are scaled with scalers fitted on the training part only.

Randomness (weight initialisation, week shuffle, dropout, batch order) is fixed by the
hyperparameter `seed`, so a fit is reproducible on this machine. Keras/TensorFlow's random
streams in the paper cannot be reproduced, so forecasts only agree with the published ones
statistically (D-018).
"""

import os
import re
from collections.abc import Callable
from dataclasses import dataclass

os.environ.setdefault("KERAS_BACKEND", "torch")  # must be set before Keras is imported

import keras  # noqa: E402
import numpy as np  # noqa: E402

from merit_order.models.base import Forecast  # noqa: E402
from merit_order.models.lear import _median_mad  # noqa: E402

SCALINGS = ("No", "Norm", "Norm1", "Std", "Median", "Invariant")
ACTIVATIONS = ("relu", "softplus", "tanh", "selu", "LeakyReLU", "PReLU", "sigmoid")
INITIALISERS = ("Orthogonal", "lecun_uniform", "glorot_uniform", "glorot_normal", "he_uniform", "he_normal")
VALIDATION_SHARE = 0.25
BATCH_SIZE = 192
MIN_NEURONS = 50


@dataclass(frozen=True)
class DNNHyperparams:
    neurons_1: int
    neurons_2: int
    activation: str
    dropout: float
    batch_norm: bool
    learning_rate: float
    l1: float  # 0 = no penalty
    init: str
    scale_x: str
    scale_y: str
    input_groups: tuple[str, ...]  # names from `feature_groups` that are used
    seed: int


def feature_groups(names: list[str]) -> dict[str, np.ndarray]:
    """Column indices per input group, in order of first appearance.

    A group is a feature name without its trailing slot (`_s12`) or dummy index (`weekday_3`),
    e.g. `price_d1`, `load_fc_d0`, `weekday`, `product_flag`.
    """
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(names):
        key = re.sub(r"_s\d+$", "", name)
        key = re.sub(r"^weekday_\d$", "weekday", key)
        groups.setdefault(key, []).append(i)
    return {k: np.array(v) for k, v in groups.items()}


class Scaler:
    """The paper's six scaling options, per column, fitted on one array."""

    def __init__(self, kind: str):
        if kind not in SCALINGS:
            raise ValueError(f"unknown scaling {kind!r}")
        self.kind = kind

    def fit(self, data: np.ndarray) -> "Scaler":
        if self.kind in ("Norm", "Norm1"):
            self.lo = data.min(axis=0)
            span = data.max(axis=0) - self.lo
            self.span = np.where(span == 0, 1.0, span)  # constant column: leave its scale
        elif self.kind == "Std":
            self.mean = data.mean(axis=0)
            std = data.std(axis=0)
            self.std = np.where(std == 0, 1.0, std)
        elif self.kind in ("Median", "Invariant"):
            self.median, self.mad = _median_mad(data)
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        if self.kind == "Norm":
            return (data - self.lo) / self.span
        if self.kind == "Norm1":
            return 2 * (data - self.lo) / self.span - 1
        if self.kind == "Std":
            return (data - self.mean) / self.std
        if self.kind == "Median":
            return (data - self.median) / self.mad
        if self.kind == "Invariant":
            return np.arcsinh((data - self.median) / self.mad)
        return data

    def inverse(self, data: np.ndarray) -> np.ndarray:
        if self.kind == "Norm":
            return data * self.span + self.lo
        if self.kind == "Norm1":
            return (data + 1) / 2 * self.span + self.lo
        if self.kind == "Std":
            return data * self.std + self.mean
        if self.kind == "Median":
            return data * self.mad + self.median
        if self.kind == "Invariant":
            return np.sinh(data) * self.mad + self.median
        return data


def validation_split(n_days: int, seed: int) -> tuple[list[int], list[int]]:
    """Training and validation day indices, as in the paper's code.

    Days are grouped into weeks (0-6, 7-13, ...), the weeks are put in random order, and the
    first 25% of days in that order are the validation set. Whole weeks keep a validation day
    from having its neighbours, which are nearly identical, in the training set.
    """
    rng = np.random.RandomState(seed)  # legacy generator, as np.random.shuffle in the paper
    week_starts = np.arange(0, n_days, 7)
    rng.shuffle(week_starts)
    order = [s + i for s in week_starts for i in range(7) if s + i < n_days]
    n_val = int(VALIDATION_SHARE * n_days)
    return order[n_val:], order[:n_val]


class DNN:
    def __init__(
        self,
        params: DNNHyperparams,
        groups: dict[str, np.ndarray],
        calibration_window: int | None,
        max_epochs: int = 1000,
        patience: int = 20,
        name: str | None = None,
        split_seed: int | None = None,
        on_epoch: Callable[[int, float], None] | None = None,
    ):
        self.params = params
        self.calibration_window = calibration_window
        self.max_epochs = max_epochs
        self.patience = patience
        self.name = name or f"dnn_{params.seed}"
        # The hyperparameter search fixes the validation days for all trials (the paper uses
        # seed 7), so trials are compared on the same days; recalibration uses the model's seed.
        self.split_seed = params.seed if split_seed is None else split_seed
        # Called after every epoch with (epoch, validation MAE); the search uses it to report
        # progress and to stop unpromising trials early (Hyperband).
        self.on_epoch = on_epoch
        missing = set(params.input_groups) - set(groups)
        if missing:
            raise KeyError(f"unknown input groups {sorted(missing)}")
        self.columns = np.concatenate([groups[g] for g in groups if g in params.input_groups])
        self.n_inputs = len(self.columns)
        self.hidden_layers = [n for n in (params.neurons_1, params.neurons_2) if n >= MIN_NEURONS]

    def _build(self, n_outputs: int) -> keras.Model:
        p = self.params
        init = "lecun_normal" if p.activation == "selu" else p.init.lower()
        reg = keras.regularizers.L1(p.l1) if p.l1 > 0 else None
        inputs = keras.Input(shape=(self.n_inputs,))
        x = inputs
        for neurons in self.hidden_layers:
            if p.activation in ("LeakyReLU", "PReLU"):
                x = keras.layers.Dense(neurons, kernel_initializer=init, kernel_regularizer=reg)(x)
                x = (
                    keras.layers.LeakyReLU(negative_slope=0.001)(x)
                    if p.activation == "LeakyReLU"
                    else keras.layers.PReLU()(x)
                )
            else:
                x = keras.layers.Dense(
                    neurons, activation=p.activation, kernel_initializer=init, kernel_regularizer=reg
                )(x)
            if p.batch_norm:
                x = keras.layers.BatchNormalization()(x)
            if p.dropout > 0:
                drop = keras.layers.AlphaDropout if p.activation == "selu" else keras.layers.Dropout
                x = drop(p.dropout)(x)
        outputs = keras.layers.Dense(n_outputs, kernel_initializer=init, kernel_regularizer=reg)(x)
        model = keras.Model(inputs, outputs)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=p.learning_rate, clipvalue=10000),
            loss="mae",
        )
        return model

    def fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        p = self.params
        keras.utils.set_random_seed(p.seed)
        train, val = validation_split(len(X), self.split_seed)
        X = X[:, self.columns]
        self.x_scaler = Scaler(p.scale_x).fit(X[train])
        self.y_scaler = Scaler(p.scale_y).fit(Y[train])
        xt, yt = self.x_scaler.transform(X[train]), self.y_scaler.transform(Y[train])
        self._xv, self._yv = self.x_scaler.transform(X[val]), Y[val]
        yv_scaled = self.y_scaler.transform(Y[val])

        self.model = self._build(Y.shape[1])
        best_loss = best_mae = np.inf
        best_weights = self.model.get_weights()
        self.history: list[dict[str, float]] = []
        self.best_epoch = -1
        waited = 0
        for epoch in range(self.max_epochs):
            fit = self.model.fit(xt, yt, batch_size=BATCH_SIZE, epochs=1, shuffle=True, verbose=0)
            val_loss = float(self.model.evaluate(self._xv, yv_scaled, verbose=0))
            val_mae = self.validation_mae()
            self.history.append(
                {"train_loss": float(fit.history["loss"][0]), "val_loss": val_loss, "val_mae": val_mae}
            )
            if self.on_epoch is not None:
                self.on_epoch(epoch, val_mae)
            if val_loss < best_loss or val_mae < best_mae:
                best_loss, best_mae = min(best_loss, val_loss), min(best_mae, val_mae)
                best_weights = self.model.get_weights()
                self.best_epoch = epoch
                waited = 0
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.model.set_weights(best_weights)

    def validation_mae(self) -> float:
        """MAE in prices on the held-out validation days, with the current weights."""
        pred = self.y_scaler.inverse(self.model.predict(self._xv, verbose=0))
        return float(np.mean(np.abs(pred - self._yv)))

    def predict(self, X: np.ndarray) -> Forecast:
        scaled = self.model.predict(self.x_scaler.transform(X[:, self.columns]), verbose=0)
        return Forecast(point=self.y_scaler.inverse(scaled))
