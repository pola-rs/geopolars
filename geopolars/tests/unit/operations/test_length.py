"""How long a linestring is: its segments, measured like `distance`, added up."""

from __future__ import annotations

import math
from typing import Literal

import polars as pl
import pyarrow as pa
import pytest
from polars.exceptions import ComputeError
from polars.testing import assert_series_equal

import geopolars as gpl
from geopolars import geo
from geopolars.datatypes import (
    GeoArrowType,
    LineStringType,
    LineStringXY,
    MultiLineStringXY,
    MultiPointXY,
    MultiPolygonXY,
    PointXY,
    PolygonXY,
)
from geopolars.geo import DistortionCheck
from tests.unit.conftest import (
    BNG_WKT1_TOWGS84,
    EQUATORIAL_MERCATOR_WKT2,
    LAEA_EUROPE_WKT1_GDAL,
    XY,
    Dimension,
)

WGS84 = "EPSG:4326"
UNIT_SPHERE = "+proj=longlat +R=1 +type=crs"
# Web Mercator (EPSG:3857) as GDAL and ESRI write it in WKT1, which has no area of use.
WEB_MERCATOR_WKT1_GDAL = (
    'PROJCS["WGS 84 / Pseudo-Mercator",GEOGCS["WGS 84",DATUM["WGS_1984",'
    'SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],'
    'AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
    'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]],'
    'PROJECTION["Mercator_1SP"],PARAMETER["central_meridian",0],PARAMETER["scale_factor",1],'
    'PARAMETER["false_easting",0],PARAMETER["false_northing",0],'
    'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Easting",EAST],AXIS["Northing",NORTH],'
    'AUTHORITY["EPSG","3857"]]'
)
WEB_MERCATOR_WKT1_ESRI = (
    'PROJCS["WGS_1984_Web_Mercator_Auxiliary_Sphere",GEOGCS["GCS_WGS_1984",'
    'DATUM["D_WGS_1984",SPHEROID["WGS_1984",6378137.0,298.257223563]],'
    'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],'
    'PROJECTION["Mercator_Auxiliary_Sphere"],PARAMETER["False_Easting",0.0],'
    'PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",0.0],'
    'PARAMETER["Standard_Parallel_1",0.0],PARAMETER["Auxiliary_Sphere_Type",0.0],'
    'UNIT["Meter",1.0]]'
)
# British National Grid with ODN heights, which PROJ reads as compound with a bound horizontal part.
BNG_ODN_WKT1_TOWGS84 = (
    'COMPD_CS["OSGB 1936 / British National Grid + ODN height",'
    f"{BNG_WKT1_TOWGS84},"
    'VERT_CS["ODN height",VERT_DATUM["Ordnance Datum Newlyn",2005,AUTHORITY["EPSG","5101"]],'
    'UNIT["metre",1,AUTHORITY["EPSG","9001"]],AXIS["Gravity-related height",UP],'
    'AUTHORITY["EPSG","5701"]],AUTHORITY["EPSG","7405"]]'
)
NEW_YORK = (-74.006, 40.7128)
LONDON = (-0.1278, 51.5074)

Line = list[tuple[float, float]] | None

_XY = pl.Struct({"x": pl.Float64, "y": pl.Float64})


def _rows(line: Line) -> list[dict[str, float]] | None:
    return None if line is None else [{"x": x, "y": y} for x, y in line]


def _lines(lines: list[Line], crs: str | None = None) -> pl.DataFrame:
    """A `line` column, with a null line where it says `None`."""
    storage = pl.Series("line", [_rows(line) for line in lines], dtype=pl.List(_XY))
    return pl.DataFrame(storage.ext.to(LineStringXY(crs=crs)))


def _multilines(
    multis: list[list[Line] | None], crs: str | None = None
) -> pl.DataFrame:
    rows = [None if m is None else [_rows(line) for line in m] for m in multis]
    storage = pl.Series("multi", rows, dtype=pl.List(pl.List(_XY)))
    return pl.DataFrame(storage.ext.to(MultiLineStringXY(crs=crs)))


def _lengths(
    df: pl.DataFrame,
    distance_method: Method = "auto",
    distortion: DistortionCheck | None = geo.DistortionCheck(),
) -> list:
    (name,) = df.columns
    out = df.select(
        geo.length(name, distance_method=distance_method, distortion=distortion)
    )
    return out.to_series().to_list()


def _segment_by_segment(df: pl.DataFrame, crs: str | None) -> list[float | None]:
    """The same lengths out of `distance`: every vertex measured against the
    next one, and added up per line."""
    coords = (
        df.with_row_index("line_id")
        .select("line_id", pl.col("line").ext.storage())
        .explode("line")
        .unnest("line")
    )
    z = "z" if "z" in coords.columns else None
    vertices = coords.select("line_id", point=geo.point("x", "y", z=z, crs=crs))
    following = pl.col("point").shift(-1).over("line_id")
    segments = vertices.select(
        "line_id", segment=geo.distance("point", following).fill_null(0.0)
    )
    return (
        segments.group_by("line_id", maintain_order=True)
        .agg(pl.col("segment").sum())["segment"]
        .to_list()
    )


def test_a_linestring_adds_up_its_segments() -> None:
    df = _lines([[(0.0, 0.0), (3.0, 4.0), (3.0, 5.0)], [(1.0, 1.0), (1.0, 3.0)]])

    assert _lengths(df) == [6.0, 2.0]


def test_z_counts_and_m_does_not(
    line_coords: pl.DataFrame, dimension: Dimension
) -> None:
    """Line `a` runs (1, 3, 10) -> (-2.5, 4.5, 20) -> (0, 0, 0);
    `b` (7, 9, 30) -> (8, 10, 40). Without a `z`, it is flat."""
    df = dimension.lines(line_coords)

    climb = 1.0 if dimension.has_z else 0.0
    expected = [
        math.hypot(3.5, 1.5, 10.0 * climb) + math.hypot(2.5, 4.5, 20.0 * climb),
        math.hypot(1.0, 1.0, 10.0 * climb),
    ]
    assert _lengths(df) == pytest.approx(expected)


def _line_with_heights(
    line: list[tuple[float, float, float]], crs: str | None
) -> pl.DataFrame:
    vertices = pl.DataFrame(line, schema=["x", "y", "z"], orient="row")
    point = geo.point("x", "y", "z", crs=crs).alias("point")
    return vertices.select(point.implode()).select(
        geo.line_string("point").alias("line")
    )


def test_with_a_crs_straight_up_and_down_is_the_climb() -> None:
    df = _line_with_heights(
        [(*NEW_YORK, 0.0), (*NEW_YORK, 100.0), (*NEW_YORK, 50.0)], crs=WGS84
    )

    assert _lengths(df) == pytest.approx([150.0])


def test_with_a_crs_in_feet_the_length_is_in_feet() -> None:
    # New York Long Island, in US survey feet: 5000 feet on the grid, then straight up.
    line = [
        (984_000.0, 200_000.0, 0.0),
        (987_000.0, 204_000.0, 0.0),
        (987_000.0, 204_000.0, 1000.0),
    ]
    df = _line_with_heights(line, "EPSG:2263")

    assert _lengths(df) == pytest.approx([6000.0], rel=1e-4)


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_with_z_it_is_the_distance_between_consecutive_vertices(
    crs: str | None,
) -> None:
    df = _line_with_heights(
        [(*NEW_YORK, 0.0), (*LONDON, 10_000.0), (4.9041, 52.3676, 3.0)], crs=crs
    )

    assert _lengths(df) == pytest.approx(_segment_by_segment(df, crs))


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_it_is_the_distance_between_consecutive_vertices(crs: str | None) -> None:
    df = _lines(
        [
            [(4.9041, 52.3676), (4.3571, 52.0116), (5.1214, 52.0907)],
            [(-74.006, 40.7128), (-0.1278, 51.5074)],
        ],
        crs=crs,
    )

    assert _lengths(df) == pytest.approx(_segment_by_segment(df, crs))


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_too_few_vertices_have_no_length(crs: str | None) -> None:
    df = _lines([[], [(1.0, 2.0)]], crs=crs)

    assert _lengths(df) == [0.0, 0.0]


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_with_ignore_nan_a_nan_vertex_is_skipped(crs: str | None) -> None:
    nan = math.nan
    line = [(4.9041, 52.3676), (4.3571, 52.0116), (5.1214, 52.0907)]
    with_nans = [(nan, nan), line[0], (nan, 1.0), line[1], (2.0, nan), line[2]]
    df = _lines([with_nans, [(nan, nan), (1.0, 2.0)]], crs=crs)

    lengths = df.select(geo.length("line", ignore_nan=True)).to_series().to_list()

    assert lengths == pytest.approx([*_lengths(_lines([line], crs=crs)), 0.0])


def test_without_ignore_nan_a_nan_vertex_makes_the_length_nan() -> None:
    df = _lines([[(0.0, 0.0), (math.nan, 1.0), (3.0, 4.0)]])

    assert math.isnan(_lengths(df)[0])


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_a_null_line_has_no_length(crs: str | None) -> None:
    df = _lines([[(0.0, 0.0), (3.0, 4.0)], None], crs=crs)

    assert _lengths(df)[1] is None


def test_with_a_crs_it_is_measured_along_its_ellipsoid() -> None:
    """On a unit sphere, a quarter of the equator is a quarter turn long,
    however many vertices it is drawn with."""
    df = _lines(
        [
            [(0.0, 0.0), (90.0, 0.0)],
            [(0.0, 0.0), (30.0, 0.0), (60.0, 0.0), (90.0, 0.0)],
        ],
        crs=UNIT_SPHERE,
    )

    assert _lengths(df) == pytest.approx([math.pi / 2, math.pi / 2])


def test_a_projected_crs_is_measured_on_its_own_ellipsoid() -> None:
    route = [(4.9041, 52.3676), (4.3571, 52.0116), (5.1214, 52.0907)]
    lonlat = _lines([route], crs="EPSG:4289")
    rd = lonlat.select(geo.to_crs("line", "EPSG:28992"))

    assert _lengths(rd, "geodesic") == pytest.approx(_lengths(lonlat), abs=1e-3)


@pytest.mark.parametrize("crs", [None, UNIT_SPHERE], ids=["planar", "geodesic"])
def test_a_multilinestring_is_the_sum_of_its_parts(crs: str | None) -> None:
    parts: list[Line] = [
        [(0.0, 0.0), (30.0, 0.0)],
        [(0.0, 10.0), (0.0, 20.0), (0.0, 50.0)],
        [],
    ]
    multi = _multilines([parts, parts[1:]], crs=crs)
    separate = _lengths(_lines(parts, crs=crs))

    got = _lengths(multi)

    assert got == [pytest.approx(sum(separate)), pytest.approx(sum(separate[1:]))]


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_a_multilinestring_without_parts_is_zero_long(crs: str | None) -> None:
    df = _multilines([[], [[]], None], crs=crs)

    assert _lengths(df) == [0.0, 0.0, None]


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_a_sliced_multilinestring_keeps_its_own_parts(crs: str | None) -> None:
    df = _multilines(
        [[[(0.0, 0.0), (3.0, 4.0)]], [[(0.0, 0.0), (0.0, 1.0)], [(0.0, 0.0)]]],
        crs=crs,
    )

    (got,) = _lengths(df.slice(1))

    assert got == pytest.approx(_lengths(df)[1])


def test_every_dimension_of_multilinestring_is_measured(
    ring_coords: pl.DataFrame, dimension: Dimension
) -> None:
    """The rings a polygon of 15.5 is made of, read as curves: the 4x4 square
    and two right triangles with legs of 1 and 2.
    Only the last ring changes height: 1 -> 2 -> 3 -> 1."""
    df = dimension.multilinestrings(ring_coords)

    climb = 1.0 if dimension.has_z else 0.0
    last_ring = (
        math.hypot(2.0, climb)
        + math.hypot(2.0, 2.0, climb)
        + math.hypot(2.0, 2.0 * climb)
    )
    assert _lengths(df) == pytest.approx([16.0 + 2.0 + math.sqrt(2.0), last_ring])


def test_metadata_without_a_crs_is_still_planar() -> None:
    spherical = LineStringType.ext_from_params(
        "geoarrow.linestring", LineStringXY().ext_storage(), '{"edges":"spherical"}'
    )
    df = _lines([[(0.0, 0.0), (3.0, 4.0)]]).select(
        pl.col("line").ext.storage().ext.to(spherical)
    )

    assert _lengths(df) == [5.0]


@pytest.mark.parametrize("distance_method", ["auto", "geodesic"])
def test_a_crs_not_on_longitude_latitude_is_refused_while_resolving_the_schema(
    distance_method: Method,
) -> None:
    """Earth-centred XYZ has no ellipsoid surface to measure a length on."""
    lf = _lines([[(0.0, 0.0), (3.0, 4.0)]], crs="EPSG:4978").lazy()
    length = geo.length("line", distance_method=distance_method)

    with pytest.raises(ComputeError, match="not defined on longitude/latitude"):
        lf.select(length).collect_schema()


def test_a_crs_not_on_longitude_latitude_is_measured_on_the_plane_when_asked() -> None:
    df = _lines([[(0.0, 0.0), (3.0, 4.0)]], crs="EPSG:4978")

    assert _lengths(df, "planar") == [5.0]


Method = Literal["auto", "planar", "geodesic"]

_ALL_METHODS = pytest.mark.parametrize("method", ["auto", "planar", "geodesic"])


def _declaring(
    df: pl.DataFrame, dtype: type[GeoArrowType], crs: str | None
) -> pl.DataFrame:
    """`df`'s only column, declaring `crs`."""
    (name,) = df.columns
    return df.select(pl.col(name).ext.storage().ext.to(dtype(crs=crs)))


def _non_lines(
    crs: str | None,
    coords: pl.DataFrame,
    line_coords: pl.DataFrame,
    ring_coords: pl.DataFrame,
    multipolygon_coords: pl.DataFrame,
) -> list[pl.DataFrame]:
    """A point, polygon, multipoint and multipolygon column, each with a null."""
    columns = [
        (coords.select(XY.point()), PointXY),
        (XY.polygons(ring_coords), PolygonXY),
        (XY.multipoints(line_coords), MultiPointXY),
        (XY.multipolygons(multipolygon_coords), MultiPolygonXY),
    ]
    out = []
    for df, dtype in columns:
        declared = _declaring(df, dtype, crs)
        out.append(pl.concat([declared, declared.clear(1)]))
    return out


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
@_ALL_METHODS
def test_other_geometries_are_refused_while_resolving_the_schema(
    method: Method,
    crs: str | None,
    coords: pl.DataFrame,
    line_coords: pl.DataFrame,
    ring_coords: pl.DataFrame,
    multipolygon_coords: pl.DataFrame,
) -> None:
    if method == "geodesic" and crs is None:
        pytest.skip("refused for having no CRS instead")

    for df in _non_lines(crs, coords, line_coords, ring_coords, multipolygon_coords):
        lf = df.lazy().select(geo.length(df.columns[0], distance_method=method))
        with pytest.raises(
            TypeError, match="a length is measured on a `geoarrow.linestring`"
        ):
            lf.collect_schema()


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
@_ALL_METHODS
def test_with_allow_non_lines_they_have_no_length(
    method: Method,
    crs: str | None,
    coords: pl.DataFrame,
    line_coords: pl.DataFrame,
    ring_coords: pl.DataFrame,
    multipolygon_coords: pl.DataFrame,
) -> None:
    if method == "geodesic" and crs is None:
        pytest.skip("refused for having no CRS instead")

    for df in _non_lines(crs, coords, line_coords, ring_coords, multipolygon_coords):
        (name,) = df.columns
        got = df.select(
            geo.length(name, distance_method=method, allow_non_lines=True)
        ).to_series()

        assert got.dtype == pl.Float64
        assert got.to_list() == [0.0] * (len(df) - 1) + [None]


def test_with_allow_non_lines_geodesic_still_needs_a_crs(
    coords: pl.DataFrame,
) -> None:
    lf = coords.select(XY.point()).lazy()

    with pytest.raises(TypeError, match="declares none"):
        lf.select(
            geo.length("point", distance_method="geodesic", allow_non_lines=True)
        ).collect_schema()


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_allow_non_lines_leaves_lines_alone(crs: str | None) -> None:
    df = _lines([[(0.0, 0.0), (3.0, 4.0)], None], crs=crs)

    assert df.select(geo.length("line", allow_non_lines=True)).equals(
        df.select(geo.length("line"))
    )


def test_the_namespace_passes_on_row_error_on() -> None:
    """The line runs far outside the region of UTM zone 31N."""
    df = _lines(
        [[(500_000.0, 5_000_000.0), (2_500_000.0, 5_000_000.0)]], crs="EPSG:32631"
    )

    out = df.select(gpl.col("line").geo.length(on_row_error="null"))

    assert out.to_series().to_list() == [None]


@_ALL_METHODS
def test_the_namespace_passes_method_and_allow_non_lines_on(
    method: Method, coords: pl.DataFrame
) -> None:
    df = _declaring(coords.select(XY.point()), PointXY, WGS84)

    assert df.select(
        pl.col("point").geo.length(distance_method=method, allow_non_lines=True)
    ).equals(
        df.select(geo.length("point", distance_method=method, allow_non_lines=True))
    )


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_length_forwards_by_the_crs(crs: str | None) -> None:
    df = _lines([[(0.0, 0.0), (3.0, 4.0)], [NEW_YORK, LONDON]], crs=crs)
    explicit = "geodesic" if crs else "planar"

    assert_series_equal(
        df.select(geo.length("line")).to_series(),
        df.select(geo.length("line", distance_method=explicit)).to_series(),
    )


@pytest.mark.parametrize(
    ("crs", "line"),
    [
        ("EPSG:32631", [(500_000.0, 5_000_000.0), (500_000.0, 5_400_000.0)]),
        ("EPSG:28992", [(120_000.0, 480_000.0), (140_000.0, 460_000.0)]),
        # RD New with NAP heights, of which only the horizontal part is judged.
        ("EPSG:7415", [(120_000.0, 480_000.0), (140_000.0, 460_000.0)]),
        # In US survey feet, while the distortion is still judged in metres.
        ("EPSG:2263", [(984_000.0, 200_000.0), (987_000.0, 204_000.0)]),
        # Fiji, whose area of use runs from 176.81°E across the antimeridian to 178.15°W.
        ("EPSG:3460", [(1_960_000.0, 3_870_000.0), (2_010_000.0, 3_920_000.0)]),
        # Lambert-93, about 0.33% off at the edges of its area of use, just within the tolerance.
        ("EPSG:2154", [(700_000.0, 6_600_000.0), (700_000.0, 6_700_000.0)]),
        # Krovak around Prague, from the Ferro meridian 17°40' west of Greenwich.
        ("EPSG:2065", [(1_042_721.0, 742_860.0), (1_032_338.0, 728_459.0)]),
        # Portuguese grid around Lisbon, from the Lisbon meridian 9°08' west of Greenwich.
        ("EPSG:20790", [(112_431.0, 195_206.0), (133_471.0, 214_986.0)]),
        # British National Grid with a `TOWGS84`, which wraps it in a bound CRS.
        (BNG_WKT1_TOWGS84, [(400_000.0, 300_000.0), (420_000.0, 320_000.0)]),
        (BNG_ODN_WKT1_TOWGS84, [(400_000.0, 300_000.0), (420_000.0, 320_000.0)]),
    ],
    ids=[
        "utm",
        "rd-new",
        "compound",
        "feet",
        "across-the-antimeridian",
        "lambert-93",
        "ferro",
        "lisbon",
        "bound",
        "compound-with-bound-horizontal",
    ],
)
def test_checked_measures_a_crs_made_for_measuring_on_the_plane(
    crs: str, line: list[tuple[float, float]]
) -> None:
    df = _lines([line], crs=crs)

    assert _lengths(df) == _lengths(df, "planar")
    assert _lengths(df) != _lengths(df, "geodesic")


_NULLING = geo.DistortionCheck(on_distorted="null")


@pytest.mark.parametrize(
    "crs",
    [
        # Mollweide keeps areas, but not distances.
        "ESRI:54009",
        # Conus Albers, about 1.4% off at the edges of its area of use, well outside the tolerance.
        "EPSG:5070",
        # PROJ only knows the area of use of these from the database (World Mercator EPSG:3395, and EPSG:3035).
        "+proj=merc +type=crs",
        LAEA_EUROPE_WKT1_GDAL,
        # Accurate only in a ring around 71°S.
        "EPSG:3031",
    ],
    ids=[
        "mollweide",
        "conus-albers",
        "mercator-proj-string",
        "laea-europe-wkt1-gdal",
        "polar",
    ],
)
def test_auto_measures_a_crs_that_keeps_little_of_its_area_of_use_accurate_like_planar(
    crs: str,
) -> None:
    df = _lines([[(500_000.0, -2_000_000.0), (500_000.0, -1_900_000.0)]], crs=crs)

    assert _lengths(df, "auto", _NULLING) == _lengths(df, "planar", _NULLING)


@pytest.mark.parametrize(
    "crs",
    [
        # Web Mercator stretches north-south by 0.67% even on the equator.
        "EPSG:3857",
        # Mercator with heights, whose area of use PROJ only knows from its horizontal part.
        "EPSG:3857+5773",
        # PROJ only knows the area of use of these from the database (EPSG:3857).
        WEB_MERCATOR_WKT1_GDAL,
        WEB_MERCATOR_WKT1_ESRI,
        # Monte Mario (Rome) / Italy zone 1 puts its central meridian 9° east of Rome (21.45°E),
        # so the west of its area of use is stretched by over 1.5%.
        "EPSG:26591",
    ],
    ids=[
        "mercator",
        "mercator-with-heights",
        "mercator-wkt1-gdal",
        "mercator-wkt1-esri",
        "monte-mario-italy-1",
    ],
)
@pytest.mark.parametrize("distortion", [geo.DistortionCheck(), _NULLING])
def test_a_crs_accurate_nowhere_is_refused_while_the_plan_is_built(
    crs: str, distortion: DistortionCheck
) -> None:
    df = _lines([[(500_000.0, -2_000_000.0), (500_000.0, -1_900_000.0)]], crs=crs)

    with pytest.raises(ComputeError, match="to within 0.5% nowhere in its area of use"):
        _lengths(df, "auto", distortion)


def test_checked_measures_a_line_along_its_edges_on_the_plane() -> None:
    """Drawn along the equator of World Mercator from about 171°W to 171°E,
    the line is 38,000 km long, although its ends lie only about 19° apart across the antimeridian.
    It is still measured along its edge on the plane, not along the geodesic the other way round."""
    df = _lines(
        [[(-19_000_000.0, 0.0), (19_000_000.0, 0.0)]], crs=EQUATORIAL_MERCATOR_WKT2
    )

    assert _lengths(df) == _lengths(df, "planar") == [38_000_000.0]


# From the central meridian of UTM zone 31N to 2000 km east of it, far outside its area of use.
_OUTSIDE_UTM_31N = [[(500_000.0, 5_000_000.0), (2_500_000.0, 5_000_000.0)]]


def test_checked_names_the_first_coordinate_outside_the_region() -> None:
    df = _lines(_OUTSIDE_UTM_31N, crs="EPSG:32631")

    with pytest.raises(
        ComputeError, match=r"\(2500000, 5000000\) lies outside the region"
    ):
        _lengths(df)


def test_checked_names_the_first_line_outside_the_region() -> None:
    df = _lines(
        [
            [(500_000.0, 5_000_000.0), (500_000.0, 5_100_000.0)],
            [(500_000.0, 5_000_000.0), (2_500_000.0, 5_000_000.0)],
            [(2_600_000.0, 5_000_000.0), (500_000.0, 5_000_000.0)],
        ],
        crs="EPSG:32631",
    )

    with pytest.raises(
        ComputeError, match=r"\(2500000, 5000000\) lies outside the region"
    ):
        _lengths(df)


def test_checked_does_not_check_a_null_line() -> None:
    """The null line still holds two vertices far east of UTM zone 31N."""
    x = pa.array([2_500_000.0, 2_600_000.0, 500_000.0, 500_000.0])
    y = pa.array([5_000_000.0, 5_000_000.0, 5_000_000.0, 5_100_000.0])
    vertices = pa.StructArray.from_arrays([x, y], names=["x", "y"])
    offsets = pa.array([0, 2, 4], pa.int32())
    storage = pa.ListArray.from_arrays(offsets, vertices, mask=pa.array([True, False]))
    df = pl.DataFrame(pl.Series("line", storage).ext.to(LineStringXY(crs="EPSG:32631")))

    # The null line must really hold the far vertices, so that skipping it is what keeps them from failing.
    assert df["line"].ext.storage().to_arrow().offsets.to_pylist() == [0, 2, 4]
    assert _lengths(df) == [None, 100_000.0]


def test_checked_nulls_only_the_line_with_a_coordinate_outside_the_region() -> None:
    df = _lines(
        [
            [(500_000.0, 5_000_000.0), (2_500_000.0, 5_000_000.0)],
            None,
            [(500_000.0, 5_000_000.0), (500_000.0, 5_100_000.0)],
        ],
        crs="EPSG:32631",
    )

    out = df.select(geo.length("line", on_row_error="null"))
    assert out.to_series().to_list() == [None, None, 100_000.0]


def test_distortion_null_nulls_only_the_line_with_a_coordinate_outside_the_region() -> (
    None
):
    df = _lines(
        [
            [(500_000.0, 5_000_000.0), (2_500_000.0, 5_000_000.0)],
            None,
            [(500_000.0, 5_000_000.0), (500_000.0, 5_100_000.0)],
        ],
        crs="EPSG:32631",
    )

    out = df.select(
        geo.length("line", distortion=geo.DistortionCheck(on_distorted="null"))
    )
    assert out.to_series().to_list() == [None, None, 100_000.0]


def test_checked_lets_an_infinite_coordinate_through() -> None:
    """As a NaN, an infinite coordinate is not outside the region, so it comes out in the length."""
    inside = [(500_000.0, 5_000_000.0), (500_000.0, 5_100_000.0)]
    df = _lines([[(math.inf, 5_000_000.0), inside[1]], inside], crs="EPSG:32631")

    assert _lengths(df) == [math.inf, 100_000.0]


def test_checked_lets_a_nan_coordinate_through() -> None:
    inside = [(500_000.0, 5_000_000.0), (500_000.0, 5_100_000.0)]
    df = _lines([[(math.nan, 5_000_000.0), inside[1]], inside], crs="EPSG:32631")

    (nan, length) = _lengths(df)
    assert math.isnan(nan)
    assert length == 100_000.0


def test_checked_still_fails_the_finite_axis_of_a_nan_coordinate() -> None:
    df = _lines(
        [[(math.nan, -10_000_000.0), (500_000.0, 5_000_000.0)]], crs="EPSG:32631"
    )

    with pytest.raises(
        ComputeError, match=r"\(NaN, -10000000\) lies outside the region"
    ):
        _lengths(df)


def test_checked_nulls_a_multilinestring_with_one_part_outside_the_region() -> None:
    inside = [(500_000.0, 5_000_000.0), (500_000.0, 5_100_000.0)]
    outside = [(500_000.0, 5_000_000.0), (2_500_000.0, 5_000_000.0)]
    df = _multilines([[inside, outside], [inside, inside]], crs="EPSG:32631")

    out = df.select(geo.length("multi", on_row_error="null"))
    assert out.to_series().to_list() == [None, 200_000.0]


def test_checked_names_the_crs_by_its_label() -> None:
    """A PROJJSON CRS by its id, rather than by all of its JSON."""
    utm = _lines(
        [[(500_000.0, 5_000_000.0), (2_500_000.0, 5_000_000.0)]], crs="EPSG:32631"
    )
    df = utm.select(geo.crs_to_projjson("line"))

    with pytest.raises(ComputeError, match="region EPSG:32631 is checked against"):
        _lengths(df)


def test_checked_measures_mercator_near_the_equator_on_the_plane() -> None:
    """World Mercator stretches lengths by less than 0.5% within about 5.7° of the equator."""
    df = _lines([[(0.0, 0.0), (300_000.0, 400_000.0)]], crs=EQUATORIAL_MERCATOR_WKT2)

    assert _lengths(df) == _lengths(df, "planar") == [500_000.0]


def test_checked_finds_a_region_narrower_than_its_samples() -> None:
    """World Mercator stretches lengths by less than 0.003% only within about 49 km of the equator,
    which lies between the samples, 857 km apart, that the region is looked for at."""
    on_the_equator = _lines([[(0.0, 0.0), (1_000.0, 0.0)]], crs="EPSG:3395")
    north_of_it = _lines([[(0.0, 100_000.0), (1_000.0, 100_000.0)]], crs="EPSG:3395")
    distortion = geo.DistortionCheck(max_distortion=3e-5)

    assert _lengths(on_the_equator, "auto", distortion) == [1_000.0]
    with pytest.raises(ComputeError, match=r"\(0, 100000\) lies outside the region"):
        _lengths(north_of_it, "auto", distortion)


@pytest.mark.parametrize(
    "crs",
    [
        "+proj=tmerc +lon_0=5 +k=0.9996 +x_0=500000 +type=crs",
        "+proj=merc +lon_0=10 +type=crs",
        "+proj=robin +type=crs",
    ],
    ids=["transverse-mercator", "mercator", "robinson"],
)
@pytest.mark.parametrize("distance_method", ["auto", "planar"])
def test_a_projected_crs_without_an_area_of_use_cannot_be_checked(
    crs: str, distance_method: Method
) -> None:
    """PROJ finds no database CRS equivalent to these, so there is nowhere to check how they stretch distances.
    That includes the transverse Mercator, although it would keep them near its central meridian.
    """
    df = _lines([[(500_000.0, 5_000_000.0), (500_000.0, 5_400_000.0)]], crs=crs)

    with pytest.raises(ComputeError, match="has no area of use"):
        _lengths(df, distance_method)
    assert _lengths(df, distance_method, None) == [400_000.0]


def test_planar_checks_like_auto() -> None:
    df = _lines(_OUTSIDE_UTM_31N, crs="EPSG:32631")

    with pytest.raises(ComputeError, match="lies outside the region"):
        _lengths(df, "planar")
    assert _lengths(df, "planar", _NULLING) == [None]
    assert _lengths(df, "planar", None) == [2_000_000.0]


@pytest.mark.parametrize("distance_method", ["auto", "planar"])
def test_ignoring_distortion_measures_outside_the_region_on_the_plane(
    distance_method: Method,
) -> None:
    df = _lines(_OUTSIDE_UTM_31N, crs="EPSG:32631")

    assert _lengths(df, distance_method, None) == [2_000_000.0]


@pytest.mark.parametrize("distance_method", ["auto", "planar"])
def test_ignoring_distortion_measures_web_mercator_on_the_plane(
    distance_method: Method,
) -> None:
    df = _lines([[(0.0, 0.0), (3.0, 4.0)]], crs="EPSG:3857")

    assert _lengths(df, distance_method, None) == [5.0]


def test_auto_ignoring_distortion_still_measures_a_geographic_crs_geodesically() -> (
    None
):
    df = _lines([[(0.0, 0.0), (3.0, 4.0)]], crs=WGS84)

    assert _lengths(df, "auto", None) == _lengths(df, "geodesic")


def test_geodesic_ignores_distortion() -> None:
    df = _lines(_OUTSIDE_UTM_31N, crs="EPSG:32631")

    assert _lengths(df, "geodesic", geo.DistortionCheck()) == _lengths(
        df, "geodesic", None
    )


def test_planar_without_a_crs_ignores_distortion() -> None:
    df = _lines([[(0.0, 0.0), (3.0, 4.0)]])

    assert _lengths(df, "planar", geo.DistortionCheck()) == [5.0]


def test_planar_without_a_check_does_not_read_an_opaque_srid() -> None:
    srid = LineStringXY.ext_from_params(
        LineStringXY._extension_name, pl.List(_XY), '{"crs":"1234","crs_type":"srid"}'
    )
    storage = pl.Series("line", [_rows([(0.0, 0.0), (3.0, 4.0)])], dtype=pl.List(_XY))
    df = pl.DataFrame(storage.ext.to(srid))

    assert _lengths(df, "planar", None) == [5.0]


def test_a_distortion_string_is_refused() -> None:
    with pytest.raises(
        TypeError, match="`distortion` must be a `DistortionCheck` or None"
    ):
        geo.length("line", distortion="error")  # type: ignore[arg-type]


def test_the_namespace_forwards_distortion() -> None:
    df = _lines(_OUTSIDE_UTM_31N, crs="EPSG:32631")

    out = df.select(gpl.col("line").geo.length(distortion=None))

    assert out.to_series().to_list() == [2_000_000.0]


@pytest.mark.parametrize(
    "distortion",
    [geo.DistortionCheck(), geo.DistortionCheck(on_distorted="null"), None],
)
def test_planar_ignores_the_crs(distortion: DistortionCheck | None) -> None:
    """The length is in degrees, measured in the space of the coordinates rather than along the ellipsoid."""
    df = _lines([[(0.0, 0.0), (3.0, 4.0)]], crs=WGS84)

    assert _lengths(df, "planar", distortion) == [5.0]


def test_geodesic_refuses_a_geometry_without_a_crs_at_plan_time() -> None:
    lf = _lines([[(0.0, 0.0), (3.0, 4.0)]]).lazy()
    lf = lf.select(geo.length("line", distance_method="geodesic"))

    with pytest.raises(TypeError, match="declares none"):
        lf.collect_schema()


def test_an_unknown_distance_method_is_refused() -> None:
    with pytest.raises(ValueError, match="`distance_method` must be one of"):
        geo.length("line", distance_method="Geodesic")  # type: ignore[arg-type]


def test_an_unknown_on_row_error_is_refused() -> None:
    with pytest.raises(ValueError, match="`on_row_error` must be one of"):
        geo.length("line", on_row_error="ignore")  # type: ignore[arg-type]


def test_planar_lines_up_across_chunks_and_slices() -> None:
    lines = pl.concat(
        [
            _lines([[(0.0, 0.0), (3.0, 4.0)]]),
            _lines([[(0.0, 0.0), (6.0, 8.0)], None]),
            _lines([[(1.0, 1.0), (1.0, 3.0)]]),
        ],
        rechunk=False,
    )
    multis = pl.concat(
        [
            _multilines([[[(0.0, 0.0), (3.0, 4.0)]], None]),
            _multilines([[[(1.0, 1.0), (1.0, 3.0)], [(0.0, 0.0), (6.0, 8.0)]]]),
        ],
        rechunk=False,
    )

    def planar(df: pl.DataFrame) -> list:
        (name,) = df.columns
        return (
            df.select(geo.length(name, distance_method="planar")).to_series().to_list()
        )

    assert planar(lines.slice(1)) == [10.0, None, 2.0]
    assert planar(multis.slice(1)) == [None, 12.0]


def test_rejects_a_non_geometry_while_resolving_the_schema() -> None:
    lf = pl.LazyFrame({"line": [1.0]}).select(geo.length("line"))

    with pytest.raises(TypeError, match="expected a `geoarrow.point`"):
        lf.collect_schema()


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_the_namespace_matches_the_function(crs: str | None) -> None:
    df = _lines([[(0.0, 0.0), (3.0, 4.0)], [(1.0, 1.0), (2.0, 2.0)]], crs=crs)

    assert_series_equal(
        df.select(gpl.col("line").geo.length()).to_series(),
        df.select(geo.length("line")).to_series(),
    )


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_every_form_of_column_gives_the_same_answer(crs: str | None) -> None:
    df = _lines([[(0.0, 0.0), (3.0, 4.0)], [(1.0, 1.0), (2.0, 2.0)]], crs=crs)
    expected = df.select(geo.length("line")).to_series()

    assert_series_equal(df.select(geo.length(pl.col("line"))).to_series(), expected)
    assert_series_equal(pl.select(geo.length(df["line"])).to_series(), expected)
    if crs is None:
        # Moving a line along does not change its length on the plane.
        moved = df.select(geo.length(geo.translate("line", (10.0, -3.0)))).to_series()
        assert_series_equal(moved, expected)
