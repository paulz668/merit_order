"""Diebold-Mariano and Giacomini-White tests as in Lago et al. (2021) / epftoolbox (Task 9).

Both are the paper's multivariate versions: a day-ahead forecast is one decision made once a
day for all of the day's periods, so the loss is compared per day, not per period. The daily
loss is the mean of |error|^norm over the day's periods (the mean, not the sum, so 92- and
100-period days weigh the same as others). The 96 periods of a day have strongly correlated
errors; collapsing them into one daily number avoids treating them as 96 independent tests.

Convention: `test(results, a, b)` tests H0 "a is not more accurate than b" against "a is more
accurate". A small p-value means a is significantly better. The differential is
d_t = loss_b,t - loss_a,t, positive on days when a does better.
"""

import numpy as np
import pandas as pd
from scipy import stats

KEY = ["day", "slot"]


def _daily_differential(results: pd.DataFrame, a: str, b: str, norm: int) -> np.ndarray:
    if norm not in (1, 2):
        raise ValueError("norm must be 1 or 2")
    ea = results.loc[results.model == a, KEY + ["y_true", "y_pred"]]
    eb = results.loc[results.model == b, KEY + ["y_pred"]].rename(columns={"y_pred": "y_b"})
    p = ea.merge(eb, on=KEY, how="inner")  # only the periods both models forecast
    p["loss_a"] = np.abs(p.y_true - p.y_pred) ** norm
    p["loss_b"] = np.abs(p.y_true - p.y_b) ** norm
    daily = p.groupby("day", sort=True)[["loss_a", "loss_b"]].mean()
    if len(daily) < 3:  # GW needs a lagged differential; neither test means anything on 1-2 days
        raise ValueError(f"{a} and {b} have {len(daily)} shared days; at least 3 needed")
    return (daily.loss_b - daily.loss_a).to_numpy()


def diebold_mariano(results: pd.DataFrame, model_a: str, model_b: str, norm: int = 1) -> tuple[float, float]:
    """Multivariate DM test; returns (statistic, one-sided p-value).

    As in epftoolbox: stat = mean(d) / sqrt(var(d) / N) with the population variance and no
    autocorrelation correction (the paper argues daily differentials of day-ahead forecasts are
    close to uncorrelated). If the two models make identical errors, the test is undefined; it
    returns (0, 0.5): no evidence either way.
    """
    d = _daily_differential(results, model_a, model_b, norm)
    var = d.var(ddof=0)
    if var == 0:
        return (0.0, 0.5) if d.mean() == 0 else (float(np.sign(d.mean()) * np.inf), float(d.mean() < 0))
    stat = d.mean() / np.sqrt(var / len(d))
    return float(stat), float(1 - stats.norm.cdf(stat))


def giacomini_white(results: pd.DataFrame, model_a: str, model_b: str, norm: int = 1) -> tuple[float, float]:
    """Giacomini-White conditional predictive ability test; returns (statistic, one-sided p-value).

    As in epftoolbox (one-step horizon): instruments h_t = (1, d_{t-1}). Regress a constant 1 on
    z_t = h_t * d_t without intercept; stat = T * R^2 (uncentred), chi-squared with 2 degrees of
    freedom under H0. Unlike DM, GW asks whether the better accuracy could have been predicted
    from yesterday's differential, i.e. whether it holds conditionally, not only on average.
    The paper makes the test one-sided by giving the statistic the sign of mean(d).
    """
    d = _daily_differential(results, model_a, model_b, norm)
    h = np.column_stack([np.ones(len(d) - 1), d[:-1]])
    d1 = d[1:]
    z = h * d1[:, None]
    T = len(d1)
    beta, *_ = np.linalg.lstsq(z, np.ones(T), rcond=None)
    resid = np.ones(T) - z @ beta
    stat = T * (1 - np.mean(resid**2))
    stat *= np.sign(np.mean(d1))
    return float(stat), float(1 - stats.chi2.cdf(stat, df=h.shape[1]))
