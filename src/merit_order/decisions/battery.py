"""Battery dispatch on a price forecast, settled at realised prices (decision value, D-019).

Each delivery day the battery's schedule for all of D's periods is optimised on the model's
forecast (made at 12:00 on D-1), then fixed and settled at the realised day-ahead prices. The same
optimisation on the realised prices is the perfect-foresight benchmark.

The battery (D-019):
- 1 MW, with 1, 2 or 4 MWh of storage (`SIZES`); 90% round-trip efficiency, split evenly as
  sqrt(0.9) on charging and on discharging.
- At most 2 full cycles a day: discharged energy <= 2 x capacity.
- Wear: a fixed cost per MWh discharged, EUR 12 by default (rack price ~EUR 85k/MWh over ~7,000
  full cycles). It keeps the problem linear.
- Starts and ends every day at 50% charge, so days are independent.
- Never charges and discharges in the same period. Only at prices <= 0 can doing both pay (it
  burns energy through the losses, and burning energy earns money at negative prices), so the
  binary that forbids it is only added for those periods. Everywhere else the LP never wants it.
- Grid fees, levies and exchange fees are ignored (large storage is, as far as we know, exempt
  from grid fees under §118 EnWG for now; unverified).

Solved as a MILP with scipy's HiGHS; one day takes milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

DT_H = 0.25
SIZES_MWH = (1.0, 2.0, 4.0)
WEAR_SENSITIVITIES = (6.0, 24.0)


@dataclass(frozen=True)
class BatteryParams:
    power_mw: float = 1.0
    energy_mwh: float = 2.0
    rt_efficiency: float = 0.9
    max_cycles_per_day: float = 2.0
    soc_start_frac: float = 0.5
    degradation_eur_per_mwh: float = 12.0


@dataclass
class Schedule:
    charge_mw: np.ndarray      # length n
    discharge_mw: np.ndarray   # length n
    soc_mwh: np.ndarray        # length n + 1 (charge before each period and at the end)


def dispatch(prices: np.ndarray, params: BatteryParams = BatteryParams(), dt_h: float = DT_H) -> Schedule:
    """Profit-maximising schedule for one day's prices (any length: 92, 96 or 100 periods)."""
    prices = np.asarray(prices, dtype=float)
    n = len(prices)
    P, E = params.power_mw, params.energy_mwh
    eta = np.sqrt(params.rt_efficiency)
    soc0 = params.soc_start_frac * E

    # Variables: charge c (n), discharge d (n), binary u (n), state of charge s (n + 1).
    ic, id_, iu, is_ = 0, n, 2 * n, 3 * n
    nv = 4 * n + 1
    cost = np.zeros(nv)
    cost[ic:ic + n] = dt_h * prices
    cost[id_:id_ + n] = dt_h * (params.degradation_eur_per_mwh - prices)

    rows, lo, hi = [], [], []

    def add(row, lower, upper):
        rows.append(row); lo.append(lower); hi.append(upper)

    for t in range(n):  # s[t+1] = s[t] + dt*(eta*c - d/eta)
        r = np.zeros(nv)
        r[is_ + t + 1], r[is_ + t] = 1.0, -1.0
        r[ic + t], r[id_ + t] = -dt_h * eta, dt_h / eta
        add(r, 0.0, 0.0)
    r = np.zeros(nv); r[id_:id_ + n] = dt_h
    add(r, -np.inf, params.max_cycles_per_day * E)

    binary = prices <= 0
    for t in np.flatnonzero(binary):  # c <= P*u, d <= P*(1 - u)
        r = np.zeros(nv); r[ic + t], r[iu + t] = 1.0, -P
        add(r, -np.inf, 0.0)
        r = np.zeros(nv); r[id_ + t], r[iu + t] = 1.0, P
        add(r, -np.inf, P)

    lower = np.zeros(nv)
    upper = np.concatenate([np.full(2 * n, P), binary.astype(float), np.full(n + 1, E)])
    lower[is_], upper[is_] = soc0, soc0
    lower[is_ + n], upper[is_ + n] = soc0, soc0
    integrality = np.zeros(nv)
    integrality[iu:iu + n] = binary

    res = milp(cost, constraints=LinearConstraint(np.array(rows), lo, hi),
               bounds=Bounds(lower, upper), integrality=integrality,
               options={"mip_rel_gap": 1e-9})
    if not res.success:
        raise RuntimeError(f"battery dispatch failed: {res.message}")
    x = res.x
    c = np.clip(x[ic:ic + n], 0, None)
    d = np.clip(x[id_:id_ + n], 0, None)
    return Schedule(charge_mw=c, discharge_mw=d, soc_mwh=x[is_:is_ + n + 1])


def settle(schedule: Schedule, realised: np.ndarray, params: BatteryParams = BatteryParams(),
           dt_h: float = DT_H) -> float:
    """Profit in EUR of a fixed schedule at realised prices, net of wear."""
    realised = np.asarray(realised, dtype=float)
    energy_out = dt_h * schedule.discharge_mw.sum()
    trade = dt_h * float(realised @ (schedule.discharge_mw - schedule.charge_mw))
    return trade - params.degradation_eur_per_mwh * energy_out


def _cycles(schedule: Schedule, params: BatteryParams, dt_h: float = DT_H) -> float:
    return float(dt_h * schedule.discharge_mw.sum() / params.energy_mwh)


def daily_battery_pnl(results: pd.DataFrame, params: BatteryParams = BatteryParams()) -> pd.DataFrame:
    """Per (model, day): profit when dispatching on y_pred, and perfect-foresight profit.

    Periods are optimised in slot order. Days with a missing forecast or price are left out.
    The perfect-foresight schedule depends only on the day, so it's solved once per day.
    """
    pf: dict = {}
    out = []
    for (model, day), g in results.groupby(["model", "day"], sort=True):
        g = g.sort_values("slot")
        y_true, y_pred = g.y_true.to_numpy(float), g.y_pred.to_numpy(float)
        if np.isnan(y_true).any() or np.isnan(y_pred).any():
            continue
        if day not in pf:
            s_pf = dispatch(y_true, params)
            pf[day] = (settle(s_pf, y_true, params), _cycles(s_pf, params))
        s = dispatch(y_pred, params)
        out.append({"model": model, "day": day, "pnl": settle(s, y_true, params),
                    "pf_pnl": pf[day][0], "cycles": _cycles(s, params), "pf_cycles": pf[day][1]})
    return pd.DataFrame(out, columns=["model", "day", "pnl", "pf_pnl", "cycles", "pf_cycles"])


def capture_ratio(daily: pd.DataFrame) -> pd.Series:
    """Pooled share of the perfect-foresight profit: sum(pnl) / sum(pf_pnl) per model."""
    g = daily.groupby("model")
    return g.pnl.sum() / g.pf_pnl.sum()


def summarise(daily: pd.DataFrame, power_mw: float = 1.0) -> pd.DataFrame:
    """Headline and supporting scores per model (D-019).

    eur_per_mw_year: mean daily profit x 365.25 / power. capture_ratio: pooled. Supporting:
    share of losing days, worst day, mean cycles a day (to compare with warranties).
    """
    g = daily.groupby("model")
    return pd.DataFrame({
        "eur_per_mw_year": g.pnl.mean() * 365.25 / power_mw,
        "capture_ratio": capture_ratio(daily),
        "share_losing_days": g.pnl.apply(lambda x: float((x < 0).mean())),
        "worst_day": g.pnl.min(),
        "mean_cycles_per_day": g.cycles.mean(),
        "n_days": g.size(),
    })
