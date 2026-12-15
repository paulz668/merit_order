"""Wind and solar units from the Marktstammdatenregister (decisions D-010, D-011).

The register's full export is a zip of UTF-16 XML files. Only the wind file and the solar files
are read, element by element, so the 24 GB of solar XML never has to fit in memory.

Leakage: operators often register a unit weeks or months after it starts running. A unit
therefore only counts from the day after its registration, not from its commissioning date
(`visible_on`), so no forecast uses a unit nobody could have seen yet.

Known simplifications: temporary shutdowns are ignored; a feed-in limit of the class "other" is
treated as no limit; the register lists the state today, so later changes to a unit (for example
a corrected capacity) are applied to its whole history.
"""

import re
import xml.etree.ElementTree as ET
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = {
    "EinheitMastrNummer": "unit_id",
    "Postleitzahl": "postcode",
    "Breitengrad": "lat",
    "Laengengrad": "lon",
    "Registrierungsdatum": "registered",
    "Inbetriebnahmedatum": "commissioned",
    "DatumEndgueltigeStilllegung": "decommissioned",
    "Nettonennleistung": "capacity_kw",
    "WindAnLandOderAufSee": "wind_location",
    "Nabenhoehe": "hub_height",
    "Rotordurchmesser": "rotor_diameter",
    "Hauptausrichtung": "orientation",
    "HauptausrichtungNeigungswinkel": "tilt_class",
    "Leistungsbegrenzung": "limit_class",
}

# Code lists from the export's Katalogwerte.xml.
OFFSHORE = "889"
AZIMUTH = {"695": 0, "696": 45, "697": 90, "698": 135, "699": 180, "700": 225, "701": 270, "702": 315}
EAST_WEST = "704"  # modules facing east and west, modelled as two halves
TRACKED = "703"
TILT = {"3179": 2.5, "810": 12.5, "809": 30, "808": 50, "807": 75, "806": 90}
FEED_IN_LIMIT = {"803": 0.7, "804": 0.6, "805": 0.5}

GRID_STEP = 1.0  # degrees between weather points (D-011)


def read_units(export: Path) -> pd.DataFrame:
    """All wind and solar units with a commissioning date, one row per unit."""
    # Each file is tidied on its own: some 5 million units held as Python dicts would not fit
    # in memory, their compact table does.
    frames = []
    with zipfile.ZipFile(export) as z:
        for name in z.namelist():
            if name == "EinheitenWind.xml":
                tag = "EinheitWind"
            elif re.fullmatch(r"EinheitenSolar_\d+\.xml", name):
                tag = "EinheitSolar"
            else:
                continue
            raw = pd.DataFrame(_read_file(z, name, tag), columns=["kind", *FIELDS.values()])
            frames.append(_tidy(raw))
    return pd.concat(frames, ignore_index=True)


def _read_file(z: zipfile.ZipFile, name: str, tag: str) -> list[dict]:
    rows = []
    with z.open(name) as f:
        for _, element in ET.iterparse(f, events=("end",)):
            if element.tag != tag:
                continue
            row = {"kind": tag}
            for child in element:
                if child.tag in FIELDS:
                    row[FIELDS[child.tag]] = child.text
            rows.append(row)
            element.clear()
    return rows


def _tidy(raw: pd.DataFrame) -> pd.DataFrame:
    units = pd.DataFrame({"unit_id": raw["unit_id"]})
    is_wind = raw["kind"] == "EinheitWind"
    units["technology"] = np.where(
        is_wind, np.where(raw["wind_location"] == OFFSHORE, "wind_off", "wind_on"), "solar"
    )
    units["capacity_mw"] = pd.to_numeric(raw["capacity_kw"]) / 1000
    for column in ("registered", "commissioned", "decommissioned"):
        units[column] = pd.to_datetime(raw[column], format="%Y-%m-%d")
    units["postcode"] = raw["postcode"]
    for column in ("lat", "lon", "hub_height", "rotor_diameter"):
        units[column] = pd.to_numeric(raw[column])
    units["azimuth"] = raw["orientation"].map(AZIMUTH)
    units["east_west"] = raw["orientation"] == EAST_WEST
    units["tracked"] = raw["orientation"] == TRACKED
    units["tilt"] = raw["tilt_class"].map(TILT)
    units["feed_in_limit"] = raw["limit_class"].map(FEED_IN_LIMIT).fillna(1.0)
    return units[units["commissioned"].notna()].reset_index(drop=True)


def locate(units: pd.DataFrame, postcodes: pd.DataFrame) -> pd.DataFrame:
    """Fill missing coordinates with the mean position of the unit's postcode (GeoNames)."""
    centres = postcodes.groupby("postcode")[["lat", "lon"]].mean()
    located = units.copy()
    missing = located["lat"].isna() | located["lon"].isna()
    for column in ("lat", "lon"):
        located.loc[missing, column] = located.loc[missing, "postcode"].map(centres[column])
    return located


def read_postcodes(geonames_zip: Path) -> pd.DataFrame:
    """GeoNames' German postcode list (CC-BY 4.0): postcode, lat, lon; one row per place."""
    with zipfile.ZipFile(geonames_zip) as z, z.open("DE.txt") as f:
        table = pd.read_csv(f, sep="\t", header=None, dtype={1: str})
    return table.rename(columns={1: "postcode", 9: "lat", 10: "lon"})[["postcode", "lat", "lon"]]


def assign_points(units: pd.DataFrame) -> pd.DataFrame:
    """Give each unit the name of its nearest weather point on the one-degree grid.

    Points sit at cell centres (x.5 degrees), so the nearest point is the centre of the cell.
    """
    lat = np.floor(units["lat"] / GRID_STEP) * GRID_STEP + GRID_STEP / 2
    lon = np.floor(units["lon"] / GRID_STEP) * GRID_STEP + GRID_STEP / 2
    assigned = units.copy()
    assigned["point"] = lat.map("{:.1f}".format) + "_" + lon.map("{:.1f}".format)
    return assigned


def visible_on(units: pd.DataFrame, day: date) -> pd.Series:
    """Units running on `day` that someone could already see in the register the day before."""
    day = pd.Timestamp(day)
    running = (units["commissioned"] <= day) & ~(units["decommissioned"] <= day)
    return running & (units["registered"] < day)


def merge_small_points(units: pd.DataFrame, threshold: float = 0.005) -> pd.DataFrame:
    """Move units of cells holding less than `threshold` of every technology to the nearest kept cell.

    Each weather point costs one request per run, so near-empty border cells are not worth their
    own download (D-012). Distance is measured in degrees, with longitude shrunk by cos(latitude).
    """
    capacity = units.groupby(["point", "technology"])["capacity_mw"].sum().unstack(fill_value=0.0)
    share = capacity / capacity.sum()
    kept = share.index[share.max(axis=1) >= threshold]
    coords = {p: tuple(map(float, p.split("_"))) for p in capacity.index}

    def nearest(point: str) -> str:
        lat, lon = coords[point]
        scale = np.cos(np.radians(lat))
        return min(kept, key=lambda k: (coords[k][0] - lat) ** 2 + ((coords[k][1] - lon) * scale) ** 2)

    moves = {p: nearest(p) for p in capacity.index.difference(kept)}
    merged = units.copy()
    merged["point"] = merged["point"].replace(moves)
    return merged
