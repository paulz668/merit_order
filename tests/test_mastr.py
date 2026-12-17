import zipfile
from datetime import date

import pandas as pd
import pytest

from merit_order.data.mastr import assign_points, locate, read_units, visible_on

WIND = """<?xml version='1.0' encoding='UTF-16'?><EinheitenWind>
<EinheitWind><EinheitMastrNummer>W1</EinheitMastrNummer><Postleitzahl>34298</Postleitzahl>
<Laengengrad>9.739</Laengengrad><Breitengrad>51.270</Breitengrad>
<Registrierungsdatum>2019-02-13</Registrierungsdatum><Inbetriebnahmedatum>2017-09-01</Inbetriebnahmedatum>
<Nettonennleistung>3000.000</Nettonennleistung><WindAnLandOderAufSee>888</WindAnLandOderAufSee>
<Nabenhoehe>149.08</Nabenhoehe><Rotordurchmesser>115.71</Rotordurchmesser></EinheitWind>
<EinheitWind><EinheitMastrNummer>W2</EinheitMastrNummer>
<Laengengrad>6.5</Laengengrad><Breitengrad>54.2</Breitengrad>
<Registrierungsdatum>2024-05-01</Registrierungsdatum><Inbetriebnahmedatum>2024-01-10</Inbetriebnahmedatum>
<DatumEndgueltigeStilllegung>2025-06-30</DatumEndgueltigeStilllegung>
<Nettonennleistung>8000</Nettonennleistung><WindAnLandOderAufSee>889</WindAnLandOderAufSee></EinheitWind>
<EinheitWind><EinheitMastrNummer>W3</EinheitMastrNummer><Postleitzahl>10115</Postleitzahl>
<Registrierungsdatum>2026-01-01</Registrierungsdatum>
<Nettonennleistung>5000</Nettonennleistung><WindAnLandOderAufSee>888</WindAnLandOderAufSee></EinheitWind>
</EinheitenWind>"""

SOLAR = """<?xml version='1.0' encoding='UTF-16'?><EinheitenSolar>
<EinheitSolar><EinheitMastrNummer>S1</EinheitMastrNummer><Postleitzahl>48147</Postleitzahl>
<Registrierungsdatum>2019-02-01</Registrierungsdatum><Inbetriebnahmedatum>2007-07-20</Inbetriebnahmedatum>
<Nettonennleistung>3.960</Nettonennleistung><Leistungsbegrenzung>803</Leistungsbegrenzung>
<Hauptausrichtung>700</Hauptausrichtung><HauptausrichtungNeigungswinkel>809</HauptausrichtungNeigungswinkel></EinheitSolar>
</EinheitenSolar>"""


@pytest.fixture
def export(tmp_path):
    path = tmp_path / "export.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("EinheitenWind.xml", WIND.encode("utf-16"))
        z.writestr("EinheitenSolar_1.xml", SOLAR.encode("utf-16"))
        z.writestr("EinheitenBiomasse.xml", "<x/>".encode("utf-16"))
    return path


def test_reads_wind_and_solar_units(export):
    units = read_units(export).set_index("unit_id")
    assert list(units.index) == ["W1", "W2", "S1"]
    assert list(units["technology"]) == ["wind_on", "wind_off", "solar"]
    assert units.loc["W1", "capacity_mw"] == 3.0
    assert units.loc["W1", "hub_height"] == 149.08
    assert units.loc["W2", "decommissioned"] == pd.Timestamp("2025-06-30")


def test_translates_solar_codes(export):
    s1 = read_units(export).set_index("unit_id").loc["S1"]
    assert s1["azimuth"] == 225  # south-west
    assert s1["tilt"] == 30  # middle of the 21-40 degree class
    assert s1["feed_in_limit"] == 0.7


def test_units_without_a_commissioning_date_are_dropped(export):
    # W3 is registered but not yet built.
    assert "W3" not in set(read_units(export)["unit_id"])


def test_units_without_coordinates_get_their_postcode_centre():
    units = pd.DataFrame({"lat": [51.27, None], "lon": [9.74, None], "postcode": ["34298", "48147"]})
    postcodes = pd.DataFrame({"postcode": ["48147", "48147"], "lat": [51.9, 52.0], "lon": [7.6, 7.7]})
    located = locate(units, postcodes)
    assert located.loc[0, ["lat", "lon"]].tolist() == [51.27, 9.74]
    assert located.loc[1, ["lat", "lon"]].tolist() == pytest.approx([51.95, 7.65])


def test_units_go_to_the_nearest_point_of_a_one_degree_grid():
    units = pd.DataFrame({"lat": [51.27, 54.9], "lon": [9.74, 6.01]})
    points = assign_points(units)["point"].tolist()
    assert points == ["51.5_9.5", "54.5_6.5"]


def _units():
    return pd.DataFrame(
        {
            "technology": ["wind_on", "wind_on", "wind_on"],
            "capacity_mw": [3.0, 4.0, 5.0],
            "commissioned": pd.to_datetime(["2017-09-01", "2024-01-10", "2024-01-10"]),
            "registered": pd.to_datetime(["2019-02-13", "2024-01-20", "2024-09-01"]),
            "decommissioned": pd.to_datetime([None, "2024-06-30", None]),
        }
    )


def test_counts_only_units_registered_before_the_day():
    # The third unit ran from January 2024 but was registered only in September: nobody could
    # have counted it in March.
    assert visible_on(_units(), date(2024, 3, 1)).tolist() == [True, True, False]


def test_drops_decommissioned_units():
    assert visible_on(_units(), date(2024, 10, 1)).tolist() == [True, False, True]


def test_small_cells_are_merged_into_the_nearest_large_cell():
    from merit_order.data.mastr import merge_small_points

    units = pd.DataFrame(
        {
            "technology": ["solar", "solar", "solar", "wind_on"],
            "capacity_mw": [1000.0, 1000.0, 1.0, 50.0],
            "point": ["50.5_8.5", "52.5_13.5", "50.5_6.5", "52.5_13.5"],
        }
    )
    merged = merge_small_points(units, threshold=0.005)
    # 50.5_6.5 holds 0.05% of solar and no wind: it joins its nearest large neighbour.
    assert merged["point"].tolist() == ["50.5_8.5", "52.5_13.5", "50.5_8.5", "52.5_13.5"]


def test_a_cell_large_for_one_technology_is_kept():
    from merit_order.data.mastr import merge_small_points

    units = pd.DataFrame(
        {
            "technology": ["solar", "solar", "wind_off"],
            "capacity_mw": [1000.0, 1.0, 500.0],
            "point": ["50.5_8.5", "54.5_6.5", "54.5_6.5"],
        }
    )
    assert merge_small_points(units, threshold=0.005)["point"].tolist() == ["50.5_8.5", "54.5_6.5", "54.5_6.5"]
