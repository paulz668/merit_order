"""Own wind and solar forecast: physical conversion of ECMWF weather forecasts (D-003, D-010, D-011).

Wind: a generic power curve, scaled by each turbine group's specific power (rated power per rotor
area) and fed with the wind speed extrapolated to hub height. Solar: pvlib, using panel orientation
and tilt from the Marktstammdatenregister. Both give a capacity factor (output per MW installed).

A weekly calibration factor (actual / modelled output over the last eight weeks, using only
actuals published before the cut-off) absorbs what the physics leaves out: losses, availability,
curtailment and the coarse one-degree weather grid.
"""

from datetime import date

import numpy as np
import pandas as pd
import pvlib

from merit_order.data.mastr import visible_on
from merit_order.timegrid import QUARTER_HOUR, delivery_day_index, gate_closure

# --- wind ---------------------------------------------------------------------------------

AIR_DENSITY = 1.225  # kg/m³ at 15 °C; seasonal density swings (about ±5 %) are left to calibration
POWER_COEFFICIENT = 0.44  # share of the wind's power a modern turbine extracts below rated speed
CUT_IN, CUT_OUT = 3.0, 25.0  # m/s

# A one-degree weather cell holds turbines that see different winds. Averaging the curve over a
# normal spread of speeds around the forecast (wider at higher speeds) turns one turbine's sharp
# curve into the smoother curve of a whole region.
_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(21)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def _single_turbine(v: np.ndarray, specific_power: float) -> np.ndarray:
    cf = 0.5 * AIR_DENSITY * POWER_COEFFICIENT * np.clip(v, 0, None) ** 3 / specific_power
    return np.where((v >= CUT_IN) & (v <= CUT_OUT), np.minimum(cf, 1.0), 0.0)


def wind_capacity_factor(v_hub: np.ndarray, specific_power: float) -> np.ndarray:
    """Regional capacity factor for turbines of one specific power (W/m²) at hub-height speed v."""
    v_hub = np.asarray(v_hub, dtype=float)
    spread = 0.6 + 0.1 * v_hub
    speeds = v_hub[..., None] + spread[..., None] * _NODES
    return (_single_turbine(speeds, specific_power) * _WEIGHTS).sum(axis=-1)


def hub_speed(v10: np.ndarray, v100: np.ndarray, hub_height: np.ndarray) -> np.ndarray:
    """Wind speed at hub height, from the shear between 10 m and 100 m (power law)."""
    v10, v100 = np.asarray(v10, float), np.asarray(v100, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.log(v100 / v10) / np.log(10.0)
    # Near-calm or odd profiles give meaningless exponents; fall back to the textbook 1/7.
    alpha = np.where((v10 > 0.5) & (v100 > 0.5) & np.isfinite(alpha), np.clip(alpha, 0.0, 0.4), 1 / 7)
    return v100 * (np.asarray(hub_height, float) / 100.0) ** alpha


# --- solar --------------------------------------------------------------------------------

SYSTEM_LOSSES = 0.14  # wiring, inverter, soiling, mismatch: the PVWatts default
TEMPERATURE_COEFFICIENT = -0.004  # per °C above 25 °C cell temperature


def solar_capacity_factor(
    times: pd.DatetimeIndex,
    lat: float,
    lon: float,
    ghi: np.ndarray,
    direct_horizontal: np.ndarray,
    diffuse: np.ndarray,
    temp_air: np.ndarray,
    azimuth: float,
    tilt: float,
) -> np.ndarray:
    """Output per MW of panels facing `azimuth` (180 = south) at `tilt` degrees.

    Open-Meteo's radiation at time t is the mean of the hour before t, so the sun's position is
    taken in the middle of that hour.
    """
    middle = times - pd.Timedelta(minutes=30)
    sun = pvlib.solarposition.get_solarposition(middle, lat, lon)
    zenith = sun["apparent_zenith"].to_numpy()
    cos_zenith = np.cos(np.radians(zenith))
    # Direct radiation on a plane facing the sun; near the horizon the division is unstable.
    dni = np.where(zenith < 87, np.asarray(direct_horizontal) / np.maximum(cos_zenith, 1e-3), 0.0)
    poa = pvlib.irradiance.get_total_irradiance(
        tilt,
        azimuth,
        zenith,
        sun["azimuth"].to_numpy(),
        dni,
        np.asarray(ghi),
        np.asarray(diffuse),
        dni_extra=pvlib.irradiance.get_extra_radiation(middle).to_numpy(),
        model="haydavies",
    )["poa_global"]
    poa = np.nan_to_num(np.asarray(poa, dtype=float))
    cell = pvlib.temperature.pvsyst_cell(poa, np.asarray(temp_air, float))
    dc = pvlib.pvsystem.pvwatts_dc(poa, cell, pdc0=1.0, gamma_pdc=TEMPERATURE_COEFFICIENT)
    return np.clip(np.asarray(dc) * (1 - SYSTEM_LOSSES), 0.0, 1.0)


# --- calibration and timing ---------------------------------------------------------------

CALIBRATION_WINDOW = pd.Timedelta(weeks=8)
PUBLICATION_DELAY = pd.Timedelta(hours=1)  # actuals: within one hour after the period (Task 3)


def calibration_factor(modelled: pd.Series, actual: pd.Series, cutoff: pd.Timestamp) -> float:
    """Actual / modelled output over the eight weeks before `cutoff`.

    An actual value counts only if it was published before the cut-off: its period has ended
    and the publication delay has passed. This is the same rule as the panel's `*_act` columns.
    """
    period = pd.Series(actual.index).diff().median()
    published = actual.index + period + PUBLICATION_DELAY < cutoff
    recent = actual.index >= cutoff - CALIBRATION_WINDOW
    both = pd.DataFrame({"modelled": modelled, "actual": actual[published & recent]}).dropna()
    if both["modelled"].sum() <= 0:
        return 1.0  # nothing to compare against: leave the physics unscaled
    return float(both["actual"].sum() / both["modelled"].sum())


def to_quarter_hours(values: pd.Series, day: date) -> pd.Series:
    """Linear interpolation from instants to the midpoint of each quarter-hour of `day`.

    Before the first and after the last value, the nearest value is kept.
    """
    slots = delivery_day_index(day)
    # Both sides in the same time unit, or the integer times would not be comparable.
    targets = (slots + QUARTER_HOUR / 2).as_unit("ns").asi8
    source = values.dropna()
    return pd.Series(np.interp(targets, source.index.as_unit("ns").asi8, source.to_numpy()), index=slots)


# --- the daily forecast -------------------------------------------------------------------

TECHNOLOGIES = ["wind_on", "wind_off", "solar"]
DEFAULT_AZIMUTH, DEFAULT_TILT = 180.0, 30.0  # the most common class in the register
# The weekly calibration is fixed an hour before the week's first gate closure, so the forecast
# is complete strictly before every cut-off of the week (availability rule: 11:00 Berlin, D-1).
CALIBRATION_LEAD = pd.Timedelta(hours=1)


def prepare_units(units: pd.DataFrame) -> pd.DataFrame:
    """Per unit, the class it is modelled in; done once for the whole register.

    Wind: specific power (rated power per rotor area) in steps of 25 W/m² and hub height in
    steps of 10 m; missing values take the median of the same technology. Solar: orientation and
    tilt, south and 30 degrees where missing; tracking systems are treated as south-facing (a
    simplification, they are rare); east-west systems become two halves facing east and west.
    """
    prepared = units[units["capacity_mw"] > 0].copy()
    is_wind = prepared["technology"] != "solar"
    # A rotor of zero or implausible size (register errors) gets the median like a missing one.
    prepared.loc[is_wind & ~(prepared["rotor_diameter"] > 10), "rotor_diameter"] = np.nan
    for column in ("hub_height", "rotor_diameter"):
        medians = prepared[is_wind].groupby("technology")[column].transform("median")
        prepared.loc[is_wind, column] = prepared.loc[is_wind, column].fillna(medians)
    area = np.pi * (prepared["rotor_diameter"] / 2) ** 2
    specific = prepared["capacity_mw"] * 1e6 / area
    # Real turbines lie between about 150 and 600 W/m²; anything outside is a register error.
    specific = specific.clip(100, 700)
    prepared["specific_power"] = np.where(is_wind, (specific / 25).round() * 25, np.nan)
    prepared["hub_height"] = np.where(is_wind, (prepared["hub_height"] / 10).round() * 10, np.nan)

    solar = ~is_wind
    prepared.loc[solar, "azimuth"] = prepared.loc[solar, "azimuth"].fillna(DEFAULT_AZIMUTH)
    prepared.loc[solar, "tilt"] = prepared.loc[solar, "tilt"].fillna(DEFAULT_TILT)
    east_west = prepared[solar & prepared["east_west"]]
    halves = pd.concat(
        [east_west.assign(azimuth=90.0, capacity_mw=east_west["capacity_mw"] / 2),
         east_west.assign(azimuth=270.0, capacity_mw=east_west["capacity_mw"] / 2)]
    )
    prepared = pd.concat([prepared[~(solar & prepared["east_west"])], halves], ignore_index=True)
    columns = ["technology", "point", "capacity_mw", "registered", "commissioned", "decommissioned",
               "specific_power", "hub_height", "azimuth", "tilt", "feed_in_limit"]
    return prepared[columns]


def capacity_groups(prepared: pd.DataFrame, day: date) -> pd.DataFrame:
    """Installed capacity per point and class, counting only units visible on `day` (D-011)."""
    visible = prepared[visible_on(prepared, day)]
    keys = ["technology", "point", "specific_power", "hub_height", "azimuth", "tilt", "feed_in_limit"]
    return visible.groupby(keys, dropna=False, as_index=False)["capacity_mw"].sum()


def modelled_day(day: date, weather: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Uncalibrated output in MW per technology for every quarter-hour of `day`."""
    hourly = {t: [] for t in TECHNOLOGIES}
    for point, w in weather.groupby("point"):
        w = w.sort_values("time")
        times = pd.DatetimeIndex(w["time"])
        lat, lon = map(float, point.split("_"))
        here = groups[groups["point"] == point]
        for _, g in here[here["technology"] != "solar"].iterrows():
            v = hub_speed(w["wind_speed_10m"].to_numpy(), w["wind_speed_100m"].to_numpy(), g["hub_height"])
            mw = wind_capacity_factor(v, g["specific_power"]) * g["capacity_mw"]
            hourly[g["technology"]].append(pd.Series(mw, index=times))
        solar = here[here["technology"] == "solar"]
        for (azimuth, tilt), g in solar.groupby(["azimuth", "tilt"]):
            cf = solar_capacity_factor(
                times, lat, lon, w["shortwave_radiation"].to_numpy(), w["direct_radiation"].to_numpy(),
                w["diffuse_radiation"].to_numpy(), w["temperature_2m"].to_numpy(), azimuth, tilt,
            )
            mw = sum(np.minimum(cf, limit) * cap for limit, cap in zip(g["feed_in_limit"], g["capacity_mw"]))
            # Radiation is the mean of the hour before each time: centre it on that hour.
            hourly["solar"].append(pd.Series(mw, index=times - pd.Timedelta(minutes=30)))
    out = {}
    for t in TECHNOLOGIES:
        if hourly[t]:
            total = pd.concat(hourly[t], axis=1).sum(axis=1)
            out[t] = to_quarter_hours(total, day)
        else:
            out[t] = pd.Series(0.0, index=delivery_day_index(day))
    return pd.DataFrame(out)


def weekly_cutoffs(days: list[date]) -> dict[date, pd.Timestamp]:
    """For each delivery day: the time its calibration is fixed, an hour before the first gate
    closure of its week (weeks start on Monday)."""
    return {
        d: gate_closure(d - pd.Timedelta(days=d.weekday())) - CALIBRATION_LEAD
        for d in days
    }


def calibrated(modelled: pd.DataFrame, actual: pd.DataFrame, days: list[date]) -> pd.DataFrame:
    """Modelled output for `days`, scaled per technology by that week's calibration factor."""
    parts = []
    for day, cutoff in weekly_cutoffs(days).items():
        slots = delivery_day_index(day)
        factors = {t: calibration_factor(modelled[t], actual[t], cutoff) for t in TECHNOLOGIES}
        parts.append(modelled.loc[slots, TECHNOLOGIES] * pd.Series(factors))
    return pd.concat(parts)
