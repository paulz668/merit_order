"""LEAR: LASSO-estimated autoregressive model (Lago et al. 2021), one LASSO per delivery period.

Re-implemented from the paper and the epftoolbox code, so that it reproduces the published
forecasts (decision D-016):

- Inputs (except the dummies at the end) and targets are scaled per column with the invariant
  transform asinh((x - median) / MAD), MAD made normal-consistent (divided by 0.6745), fitted on
  the training window only.
- For each period the penalty is chosen by AIC along the LARS path, then a LASSO with that
  penalty is fitted by coordinate descent (the paper's two steps).
- The paper's code ran on an older scikit-learn whose `LassoLarsIC` rescaled every input to unit
  length before choosing the penalty, and took the variance of the target as the noise variance.
  Current versions do neither (and refuse to choose a penalty when there are more inputs than
  days), so both are done by hand here. The penalty found on the rescaled inputs is then used,
  as in the paper's code, for a LASSO on the unrescaled inputs.
"""

import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LassoLarsIC

from merit_order.models.base import Forecast

MAD_TO_SD = 0.6744897501960817  # MAD of a standard normal: makes MAD comparable to a std dev
MAX_ITER = 2500


def _median_mad(ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    median = np.median(ref, axis=0)
    mad = np.median(np.abs(ref - median), axis=0) / MAD_TO_SD
    # A column that is constant over the window would divide by zero. The paper's code has no
    # rule for this; such a column carries no information, so it is left unscaled.
    return median, np.where(mad == 0, 1.0, mad)


def invariant_scale(values: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """asinh((values - median(ref)) / MAD(ref)), per column."""
    median, mad = _median_mad(ref)
    return np.arcsinh((values - median) / mad)


def invariant_unscale(scaled: np.ndarray, ref: np.ndarray) -> np.ndarray:
    median, mad = _median_mad(ref)
    return np.sinh(scaled) * mad + median


def _aic_alpha(X: np.ndarray, y: np.ndarray) -> float:
    """Penalty chosen by AIC exactly as the paper's scikit-learn version chose it."""
    centred = X - X.mean(axis=0)
    norms = np.sqrt((centred**2).sum(axis=0))
    norms[norms == 0] = 1.0
    selector = LassoLarsIC(criterion="aic", max_iter=MAX_ITER, noise_variance=np.var(y))
    return float(selector.fit(X / norms, y).alpha_)


def _fit_period(X: np.ndarray, y: np.ndarray) -> Lasso:
    # The paper's code ignores the coordinate-descent convergence warning (it often stops at
    # MAX_ITER); the result is reproduced including that stop, so the warning is silenced too.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return Lasso(alpha=_aic_alpha(X, y), max_iter=MAX_ITER).fit(X, y)


class LEAR:
    def __init__(self, calibration_window: int, n_unscaled: int = 8, n_jobs: int = 1):
        """`n_unscaled`: binary columns at the end of X that are not scaled (our layout: 7
        weekday dummies + product flag; the paper's: 7 dummies). `n_jobs`: periods in parallel."""
        self.calibration_window = calibration_window
        self.n_unscaled = n_unscaled
        self.n_jobs = n_jobs
        self.name = f"lear_{calibration_window}"

    def _scale_X(self, X: np.ndarray) -> np.ndarray:
        scaled = X.astype(float).copy()
        cut = X.shape[1] - self.n_unscaled
        scaled[:, :cut] = invariant_scale(X[:, :cut], self._X_ref)
        return scaled

    def fit(self, X: np.ndarray, Y: np.ndarray) -> None:
        self._X_ref = X[:, : X.shape[1] - self.n_unscaled].copy()
        self._Y_ref = Y.copy()
        Xs, Ys = self._scale_X(X), invariant_scale(Y, Y)
        jobs = (delayed(_fit_period)(Xs, Ys[:, h]) for h in range(Y.shape[1]))
        self.models = Parallel(n_jobs=self.n_jobs)(jobs) if self.n_jobs > 1 else [j[0](*j[1]) for j in jobs]

    def predict(self, X: np.ndarray) -> Forecast:
        Xs = self._scale_X(X)
        scaled = np.column_stack([m.predict(Xs) for m in self.models])
        return Forecast(point=invariant_unscale(scaled, self._Y_ref))
