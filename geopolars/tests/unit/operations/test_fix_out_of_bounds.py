"""Dropping or clamping the coordinates outside the CRS's bounds."""

from __future__ import annotations

import math

import polars as pl
import pytest
from polars.exceptions import ComputeError
from polars.testing import assert_frame_equal

import geopolars as geo
from geopolars.datatypes import (
    GeoArrowType,
    LineStringXY,
    LineStringXYZM,
    MultiLineStringXY,
    MultiPointXY,
    MultiPolygonXY,
    PointXY,
    PolygonXY,
)
from tests.unit.conftest import (
    BNG_ODN_WKT1_TOWGS84,
    BNG_WKT1_TOWGS84,
    LAEA_EUROPE_WKT1_GDAL,
)

WGS84 = "EPSG:4326"
UTM31N = "EPSG:32631"
# UTM zone 31N as ESRI writes it in WKT1, which has no area of use.
UTM31N_WKT1_ESRI = (
    'PROJCS["WGS_1984_UTM_Zone_31N",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
    'SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],'
    'UNIT["Degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["False_Easting",500000.0],PARAMETER["False_Northing",0.0],'
    'PARAMETER["Central_Meridian",3.0],PARAMETER["Scale_Factor",0.9996],'
    'PARAMETER["Latitude_Of_Origin",0.0],UNIT["Meter",1.0]]'
)
# NTF (Paris): latitude first, in grads.
NTF_PARIS = "EPSG:4807"

NAN, INF = float("nan"), float("inf")

Coord = dict[str, float]
Line = list[Coord]


def _line(*xy: tuple[float, float]) -> Line:
    return [{"x": x, "y": y} for x, y in xy]


def _frame(dtype: GeoArrowType, *rows: object) -> pl.DataFrame:
    """`rows`, relabelled as `dtype` without any checks."""
    storage = pl.Series("g", list(rows), dtype=dtype._geo_storage)
    return pl.DataFrame(storage.ext.to(dtype))


def _nan_as_str(value: object) -> object:
    """`value`, with every NaN as `"nan"`, so that lists of them compare equal."""
    if isinstance(value, float) and math.isnan(value):
        return "nan"
    if isinstance(value, list):
        return [_nan_as_str(item) for item in value]
    if isinstance(value, dict):
        return {key: _nan_as_str(item) for key, item in value.items()}
    return value


def _fix(dtype: GeoArrowType, *rows: object, **kwargs: object) -> list:
    out = _frame(dtype, *rows).select(geo.fix_out_of_bounds("g", **kwargs))
    return _nan_as_str(out.select(pl.col("g").ext.storage())["g"].to_list())  # type: ignore[return-value]


_A, _B = _line((1, 1)), _line((2, 2))
_NORTH, _EAST = _line((0, 95)), _line((200, 0))
_EMPTY = {"x": "nan", "y": "nan"}


def test_the_vertices_outside_are_dropped() -> None:
    out = _fix(LineStringXY(crs=WGS84), _A + _NORTH + _B + _EAST)

    assert out == [_A + _B]


def test_the_vertices_outside_are_clamped() -> None:
    out = _fix(LineStringXY(crs=WGS84), _A + _NORTH + _B + _EAST, action="clamp")

    assert out == [_A + _line((0, 90)) + _B + _line((180, 0))]


def test_the_vertices_outside_are_emptied() -> None:
    out = _fix(LineStringXY(crs=WGS84), _A + _NORTH + _B, action="set_empty")

    assert out == [[*_A, _EMPTY, *_B]]


def test_clamping_keeps_z_and_m() -> None:
    line = [{"x": 200.0, "y": -95.0, "z": 1.0, "m": 2.0}]

    out = _fix(LineStringXYZM(crs=WGS84), line, action="clamp")

    assert out == [[{"x": 180.0, "y": -90.0, "z": 1.0, "m": 2.0}]]


@pytest.mark.parametrize(
    ("action", "fixed"),
    [
        ("drop", _EMPTY),
        ("set_empty", _EMPTY),
        ("set_null", None),
        ("clamp", {"x": 0.0, "y": 90.0}),
    ],
)
def test_a_point_outside_is_fixed(action: str, fixed: Coord | None) -> None:
    rows = [*_A, *_NORTH, *_line((NAN, NAN)), None]

    assert _fix(PointXY(crs=WGS84), *rows, action=action) == [
        *_A,
        fixed,
        _EMPTY,
        None,
    ]


@pytest.mark.parametrize("action", ["drop", "clamp"])
@pytest.mark.parametrize("value", [NAN, INF, -INF])
def test_a_non_finite_value_beside_a_number_is_not_outside(
    value: float, action: str
) -> None:
    """`filter_coordinates` finds such a value instead."""
    line = _A + _line((value, 0)) + _B

    out = _fix(LineStringXY(crs=WGS84), line, action=action)

    assert out == [_nan_as_str(line)]


def test_a_finite_value_beside_an_infinity_is_still_clamped() -> None:
    out = _fix(PointXY(crs=WGS84), *_line((INF, -100)), action="clamp")

    assert out == _line((INF, -90))


def test_a_multipoint_can_lose_all_of_its_points() -> None:
    assert _fix(MultiPointXY(crs=WGS84), _A + _NORTH, _EAST) == [_A, []]


@pytest.mark.parametrize(
    ("short_lines", "expected"),
    [("null", None), ("keep", [_A + _B, _A]), ("empty", [_A + _B, []])],
)
def test_a_short_part_of_a_multilinestring(short_lines: str, expected: object) -> None:
    out = _fix(
        MultiLineStringXY(crs=WGS84), [_A + _B, _A + _NORTH], short_lines=short_lines
    )

    assert out == [expected]


_SQUARE = _line((0, 0), (4, 0), (4, 4), (0, 4), (0, 0))
_SPIKE = _line((0, 0), (4, 0), (4, 95), (0, 4), (0, 0))
_OVER_THE_POLE = _line((0, 95), (4, 0), (4, 4), (0, 4), (0, 95))


def test_a_ring_keeps_its_vertices_inside() -> None:
    out = _fix(PolygonXY(crs=WGS84), [_SPIKE])

    assert out == [[_line((0, 0), (4, 0), (0, 4), (0, 0))]]


@pytest.mark.parametrize(
    ("short_lines", "expected"),
    [
        ("null", None),
        ("keep", [_line((4, 0), (4, 4), (0, 4))]),
        ("empty", [[]]),
    ],
)
def test_a_ring_that_loses_its_ends_is_too_short(
    short_lines: str, expected: object
) -> None:
    assert _fix(PolygonXY(crs=WGS84), [_OVER_THE_POLE], short_lines=short_lines) == [
        expected
    ]


def test_a_clamped_ring_stays_closed() -> None:
    out = _fix(PolygonXY(crs=WGS84), [_OVER_THE_POLE], action="clamp")

    assert out == [[_line((0, 90), (4, 0), (4, 4), (0, 4), (0, 90))]]


def test_only_the_multipolygon_with_a_short_ring_becomes_null() -> None:
    out = _fix(MultiPolygonXY(crs=WGS84), [[_SQUARE], [_OVER_THE_POLE]], [[_SQUARE]])

    assert out == [None, [[_SQUARE]]]


def test_only_the_rows_with_a_vertex_outside_become_null() -> None:
    out = _fix(
        MultiPolygonXY(crs=WGS84),
        [[_SQUARE], [_SPIKE]],
        [[_SQUARE]],
        None,
        action="set_null",
    )

    assert out == [None, [[_SQUARE]], None]


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("drop", _line((270, 0), (360, 0))),
        ("clamp", _line((270, 0), (360, 0), (360, 0), (-180, 0))),
    ],
)
def test_a_wrapped_longitude_can_be_allowed(action: str, expected: Line) -> None:
    line = _line((270, 0), (360, 0), (361, 0), (-200, 0))

    out = _fix(
        LineStringXY(crs=WGS84),
        line,
        crs_bounds="crs_wrapped_longitude",
        action=action,
        short_lines="keep",
    )

    assert out == [expected]


def test_the_area_of_use_narrows_a_geographic_crs() -> None:
    """ETRS89 is meant for Europe only."""
    points = _line((5, 52), (-100, 40))

    out = _fix(PointXY(crs="EPSG:4258"), *points, crs_bounds="area_of_use")

    assert out == [points[0], _EMPTY]


def test_a_compound_crs_takes_the_area_of_use_of_its_horizontal_part() -> None:
    """PROJ knows no area of use for ETRS89 with EGM96 heights as a whole."""
    points = _line((5, 52), (-100, 40))

    out = _fix(PointXY(crs="EPSG:4258+5773"), *points, crs_bounds="area_of_use")

    assert out == [points[0], _EMPTY]


@pytest.mark.parametrize(
    "crs", ["EPSG:7405", BNG_ODN_WKT1_TOWGS84], ids=["with-area", "with-code"]
)
def test_a_compound_crs_goes_before_its_horizontal_part(crs: str) -> None:
    """EPSG:7405 only covers Great Britain onshore,
    while its horizontal part EPSG:27700 also covers the sea west of it, as at 8.5°W 55°N."""
    points = _line((400_000, 300_000), (-15_000, 590_000))

    out = _fix(PointXY(crs=crs), *points, crs_bounds="area_of_use")

    assert out == [points[0], _EMPTY]


def test_a_crs_without_an_area_of_use_takes_the_one_it_is_identified_as() -> None:
    """PROJ identifies this UTM zone 31N as EPSG:32631, which runs from 0°E to 6°E."""
    points = _line((500_000, 5_000_000), (2_000_000, 5_000_000))

    out = _fix(PointXY(crs=UTM31N_WKT1_ESRI), *points, crs_bounds="area_of_use")

    assert out == [points[0], _EMPTY]


def test_a_crs_without_an_area_of_use_takes_the_one_of_the_code_it_carries() -> None:
    """GDAL's WKT1 of LAEA Europe leaves out the axis order of EPSG:3035,
    so PROJ matches it at only 25, too low to take its area of use.
    That comes from the `AUTHORITY["EPSG","3035"]` it carries instead."""
    points = _line((4_321_000, 3_210_000), (-10_000_000, -10_000_000))

    out = _fix(PointXY(crs=LAEA_EUROPE_WKT1_GDAL), *points, crs_bounds="area_of_use")

    assert out == [points[0], _EMPTY]


def test_a_bound_crs_takes_the_area_of_use_of_the_crs_it_wraps() -> None:
    """A `TOWGS84` makes PROJ read the British National Grid as a bound CRS,
    whose area of use is that of EPSG:27700, up to about 2°E."""
    points = _line((400_000, 300_000), (2_000_000, 300_000))

    out = _fix(PointXY(crs=BNG_WKT1_TOWGS84), *points, crs_bounds="area_of_use")

    assert out == [points[0], _EMPTY]


# Lambert-93 as a PROJ string, which PROJ finds as close to IGNF:LAMB93 (from 5.5°W)
# as to EPSG:2154 (from 9.86°W).
LAMBERT_93_PROJ = (
    "+proj=lcc +lat_0=46.5 +lon_0=3 +lat_1=49 +lat_2=44 +x_0=700000 +y_0=6600000"
    " +ellps=GRS80 +units=m +type=crs"
)
# PNG94 / PNGMG94 zone 55 as a PROJ string, which PROJ finds as close to EPSG:5551 (Papua New Guinea)
# as to EPSG:7855 (Australia).
PNG94_ZONE_55_PROJ = (
    "+proj=utm +zone=55 +south +ellps=GRS80 +units=m +no_defs +type=crs"
)


@pytest.mark.parametrize(
    ("crs", "match"),
    [(LAMBERT_93_PROJ, "EPSG:2154"), (PNG94_ZONE_55_PROJ, "EPSG:5551")],
    ids=["lambert-93", "png94"],
)
def test_an_identified_crs_whose_matches_disagree_is_refused(
    crs: str, match: str
) -> None:
    """Picking one of them would bound the data by an area it may not be in."""
    with pytest.raises(ComputeError, match=rf"{match}.*areas of use differ"):
        _fix(PointXY(crs=crs), *_line((500_000, 5_000_000)), crs_bounds="area_of_use")


# WGS 84 / TM 6 NE (EPSG:2311) by name, but on 7°E rather than 6°E,
# which PROJ only matches to it with a confidence of 25.
TM_6_NE_ON_7E = (
    'PROJCS["WGS 84 / TM 6 NE",GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],'
    'UNIT["degree",0.0174532925199433]],PROJECTION["Transverse_Mercator"],'
    'PARAMETER["latitude_of_origin",0],PARAMETER["central_meridian",7],'
    'PARAMETER["scale_factor",0.9996],PARAMETER["false_easting",500000],'
    'PARAMETER["false_northing",0],UNIT["metre",1]]'
)


@pytest.mark.parametrize(
    "crs",
    [
        TM_6_NE_ON_7E,
        "+proj=tmerc +lat_0=0 +lon_0=7.5 +k=1 +x_0=0 +y_0=0 +ellps=GRS80 +units=m +type=crs",
    ],
    ids=["weak-match", "no-match"],
)
def test_a_crs_proj_cannot_identify_has_no_area_of_use(crs: str) -> None:
    with pytest.raises(ComputeError, match="PROJ knows no area of use"):
        _fix(PointXY(crs=crs), *_line((500_000, 500_000)), crs_bounds="area_of_use")


# WGS 84 with a made-up area of use of its own and no code, under EGM96 heights.
BENELUX_WGS84_EGM96_WKT2 = (
    'COMPOUNDCRS["Benelux lon/lat + EGM96 height",'
    'GEOGCRS["Benelux lon/lat",DATUM["World Geodetic System 1984",'
    'ELLIPSOID["WGS 84",6378137,298.257223563]],CS[ellipsoidal,2],'
    'AXIS["latitude",north,ANGLEUNIT["degree",0.0174532925199433]],'
    'AXIS["longitude",east,ANGLEUNIT["degree",0.0174532925199433]],'
    'USAGE[SCOPE["unknown"],AREA["Benelux"],BBOX[49,2,54,8]]],'
    'VERTCRS["EGM96 height",VDATUM["EGM96 geoid"],CS[vertical,1],'
    'AXIS["gravity-related height (H)",up,LENGTHUNIT["metre",1]]]]'
)


def test_the_own_area_of_use_of_a_horizontal_part_goes_before_identifying_it() -> None:
    """PROJ would identify the horizontal part as EPSG:4326, which covers the world."""
    points = _line((5, 52), (-100, 40))

    out = _fix(PointXY(crs=BENELUX_WGS84_EGM96_WKT2), *points, crs_bounds="area_of_use")

    assert out == [points[0], _EMPTY]


# Mollweide as ESRI writes it in WKT1, which has no area of use.
MOLLWEIDE_WKT1_ESRI = (
    'PROJCS["World_Mollweide",GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
    'SPHEROID["WGS_1984",6378137.0,298.257223563]],PRIMEM["Greenwich",0.0],'
    'UNIT["Degree",0.0174532925199433]],PROJECTION["Mollweide"],'
    'PARAMETER["False_Easting",0.0],PARAMETER["False_Northing",0.0],'
    'PARAMETER["Central_Meridian",0.0],UNIT["Meter",1.0]]'
)


def test_a_crs_only_esri_has_takes_the_area_of_use_of_its_esri_match() -> None:
    """PROJ identifies this as ESRI:54009, which no EPSG CRS matches, and which is meant for the world."""
    points = _line((0, 0), (30_000_000, 0))

    out = _fix(PointXY(crs=MOLLWEIDE_WKT1_ESRI), *points, crs_bounds="area_of_use")

    assert out == [points[0], _EMPTY]


# OSGB 1936 (EPSG:4277) as GDAL 2 writes it.
# Its `TOWGS84` makes PROJ read it as a bound CRS around the geographic one.
OSGB36_WKT1_TOWGS84 = (
    'GEOGCS["OSGB 1936",DATUM["OSGB_1936",'
    'SPHEROID["Airy 1830",6377563.396,299.3249646,AUTHORITY["EPSG","7001"]],'
    'TOWGS84[446.448,-125.157,542.06,0.15,0.247,0.842,-20.489],AUTHORITY["EPSG","6277"]],'
    'PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
    'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4277"]]'
)


def test_a_bound_geographic_crs_is_bounded_as_the_crs_it_wraps() -> None:
    points = _line((-2, 52), (0, 95))

    out = _fix(PointXY(crs=OSGB36_WKT1_TOWGS84), *points, crs_bounds="crs")

    assert out == [points[0], _EMPTY]


def test_the_bounds_are_in_the_unit_of_each_axis() -> None:
    """NTF (Paris) declares latitude first, in grads: `y` runs to ±100, `x` to ±200."""
    points = _line((0, 95), (0, 101), (210, 0))
    dtype = PointXY(crs=NTF_PARIS)

    assert _fix(dtype, *points, action="clamp") == _line((0, 95), (0, 100), (200, 0))
    valid = _frame(dtype, *points).select(
        geo.is_valid_geoarrow("g", out_of_bounds=geo.OutOfBounds())
    )
    assert valid["g"].to_list() == [True, False, False]


@pytest.mark.parametrize("action", ["drop", "clamp"])
def test_the_result_is_within_the_bounds(action: str) -> None:
    out_of_bounds = geo.OutOfBounds(action=action)  # type: ignore[arg-type]
    df = _frame(LineStringXY(crs=WGS84), _A + _NORTH + _B + _EAST, _A + _B)

    valid = df.select(
        geo.fix_out_of_bounds("g", action=action).geo.is_valid_geoarrow(  # type: ignore[arg-type]
            out_of_bounds=out_of_bounds
        )
    )

    assert valid["g"].to_list() == [True, True]


@pytest.mark.parametrize("dtype", [LineStringXY(), LineStringXY(crs=UTM31N)])
def test_without_bounds_the_input_is_returned(dtype: GeoArrowType) -> None:
    line = _line((1e7, 1e8), (-1e7, 0))

    assert _fix(dtype, line, action="clamp") == [line]


def test_a_null_row_stays_null() -> None:
    assert _fix(LineStringXY(crs=WGS84), None, _A + _NORTH + _B) == [None, _A + _B]


def test_the_crs_is_carried_over() -> None:
    df = _frame(PolygonXY(crs=WGS84), [_SPIKE])

    assert df.select(geo.fix_out_of_bounds("g")).schema == df.schema


def test_namespace_matches_the_functional_api() -> None:
    df = _frame(LineStringXY(crs=WGS84), _A + _NORTH + _B)

    assert_frame_equal(
        df.select(geo.col("g").geo.fix_out_of_bounds(action="clamp")),
        df.select(geo.fix_out_of_bounds("g", action="clamp")),
    )


@pytest.mark.parametrize(
    ("kwargs", "name"),
    [
        ({"crs_bounds": "off"}, "crs_bounds"),
        ({"action": "keep"}, "action"),
        ({"short_lines": "drop"}, "short_lines"),
    ],
)
def test_an_unknown_option_is_refused(kwargs: dict[str, str], name: str) -> None:
    with pytest.raises(ValueError, match=name):
        geo.fix_out_of_bounds("g", **kwargs)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=name):
        geo.OutOfBounds(**kwargs)  # type: ignore[arg-type]
