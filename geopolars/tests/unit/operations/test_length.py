"""How long a linestring is: its segments, measured like `distance`, added up."""

from __future__ import annotations

import math
from typing import Literal

import polars as pl
import pytest
from polars.exceptions import ComputeError
from polars.testing import assert_series_equal

import geopolars as geo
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
from tests.unit.conftest import BNG_ODN_WKT1_TOWGS84, BNG_WKT1_TOWGS84, XY, Dimension

WGS84 = "EPSG:4326"
# With heights above the ellipsoid in metres, so z can be measured.
WGS84_HEIGHTS = "EPSG:4326+3855"
UNIT_SPHERE = "+proj=longlat +R=1 +type=crs"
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
    df: pl.DataFrame, distance_method: Method = "auto", *, include_z: bool = True
) -> list:
    (name,) = df.columns
    out = df.select(
        geo.length(name, distance_method=distance_method, include_z=include_z)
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


@pytest.mark.parametrize("include_z", [True, False])
def test_z_counts_and_m_does_not(
    line_coords: pl.DataFrame, dimension: Dimension, include_z: bool
) -> None:
    """Line `a` runs (1, 3, 10) -> (-2.5, 4.5, 20) -> (0, 0, 0);
    `b` (7, 9, 30) -> (8, 10, 40). Without a `z`, or with `include_z=False`, it is flat."""
    df = dimension.lines(line_coords)

    climb = 1.0 if dimension.has_z and include_z else 0.0
    expected = [
        math.hypot(3.5, 1.5, 10.0 * climb) + math.hypot(2.5, 4.5, 20.0 * climb),
        math.hypot(1.0, 1.0, 10.0 * climb),
    ]
    assert _lengths(df, include_z=include_z) == pytest.approx(expected)


def _line_with_heights(
    line: list[tuple[float, float, float]], crs: str | None
) -> pl.DataFrame:
    vertices = pl.DataFrame(line, schema=["x", "y", "z"], orient="row")
    point = geo.point("x", "y", "z", crs=crs).alias("point")
    return vertices.select(point.implode()).select(
        geo.line_string("point").alias("line")
    )


@pytest.mark.parametrize("crs", [None, WGS84_HEIGHTS], ids=["planar", "geodesic"])
def test_without_include_z_the_height_is_left_out(crs: str | None) -> None:
    df = _line_with_heights([(0.0, 0.0, 0.0), (0.0, 1.0, 100_000.0)], crs)
    flat = _line_with_heights([(0.0, 0.0, 0.0), (0.0, 1.0, 0.0)], crs)

    out = df.select(
        geo.length("line", include_z=False),
        pl.col("line").geo.length(include_z=False).alias("namespace"),
    )

    assert out.row(0) == pytest.approx((_lengths(flat)[0],) * 2)
    assert _lengths(df)[0] > _lengths(flat)[0]


def test_with_a_crs_straight_up_and_down_is_the_climb() -> None:
    df = _line_with_heights(
        [(*NEW_YORK, 0.0), (*NEW_YORK, 100.0), (*NEW_YORK, 50.0)], crs=WGS84_HEIGHTS
    )

    assert _lengths(df) == pytest.approx([150.0])


def test_the_vertical_unit_is_found_through_a_bound_crs() -> None:
    """The `TOWGS84` wraps the British National Grid in a bound CRS,
    inside a compound CRS with ODN heights in metres."""
    line = [(400_000.0, 300_000.0, 0.0), (400_000.0, 300_000.0, 100.0)]
    df = _line_with_heights(line, BNG_ODN_WKT1_TOWGS84)

    assert _lengths(df) == pytest.approx([100.0])


def test_with_a_crs_in_feet_the_length_is_in_feet() -> None:
    # New York Long Island, in US survey feet: 5000 feet on the grid, then straight up.
    line = [
        (984_000.0, 200_000.0, 0.0),
        (987_000.0, 204_000.0, 0.0),
        (987_000.0, 204_000.0, 1000.0),
    ]
    df = _line_with_heights(line, "EPSG:2263+6360")

    assert _lengths(df) == pytest.approx([6000.0], rel=1e-4)


# One US survey foot, in metres.
US_FOOT = 1200 / 3937


@pytest.mark.parametrize("distance_method", ["geodesic", "planar"])
def test_heights_in_metres_are_measured_in_the_feet_of_x_and_y(
    distance_method: Method,
) -> None:
    """NAVD88 heights in metres, on a plane in US survey feet."""
    line = [(984_000.0, 200_000.0, 0.0), (984_000.0, 200_000.0, 1000.0)]
    df = _line_with_heights(line, "EPSG:2263+5703")

    assert _lengths(df, distance_method) == pytest.approx([1000.0 / US_FOOT])


@pytest.mark.parametrize("crs", [WGS84, "EPSG:2263"])
@pytest.mark.parametrize("distance_method", ["auto", "geodesic", "planar"])
def test_z_in_a_crs_without_a_vertical_unit_is_refused_while_resolving_the_schema(
    crs: str, distance_method: Method
) -> None:
    lf = _line_with_heights([(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)], crs).lazy()

    with pytest.raises(ComputeError, match="declares no vertical unit"):
        lf.select(geo.length("line", distance_method=distance_method)).collect_schema()


def test_without_include_z_a_crs_without_a_vertical_unit_is_measured() -> None:
    df = _line_with_heights([(*NEW_YORK, 0.0), (*LONDON, 10_000.0)], WGS84)
    flat = _line_with_heights([(*NEW_YORK, 0.0), (*LONDON, 0.0)], WGS84_HEIGHTS)

    assert _lengths(df, include_z=False) == pytest.approx(_lengths(flat))


@pytest.mark.parametrize("crs", ["EPSG:4979", WGS84_HEIGHTS])
def test_z_on_the_plane_of_degrees_is_refused_while_resolving_the_schema(
    crs: str,
) -> None:
    lf = _line_with_heights([(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)], crs).lazy()

    with pytest.raises(ComputeError, match="to x/y in degrees"):
        lf.select(geo.length("line", distance_method="planar")).collect_schema()


@pytest.mark.parametrize("crs", [None, WGS84_HEIGHTS], ids=["planar", "geodesic"])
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
def test_a_long_line_is_the_distance_between_consecutive_vertices(
    crs: str | None,
) -> None:
    """The lines are long enough that the planar kernel adds their segments up in blocks of eight.
    The 8 segments of the short line fill one block exactly, and the 19 of the long one leave 3 over."""
    zigzag = [(4.0 + i * 0.1, 52.0 + (i * i % 7) * 0.05) for i in range(20)]
    df = _lines([zigzag[:9], zigzag], crs=crs)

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


def test_ignore_nan_keeps_an_infinite_vertex() -> None:
    # In Web Mercator, `y = -inf` is the south pole: a real point, not a missing one.
    df = _lines([[(0.0, 0.0), (0.0, -math.inf)]], crs="EPSG:3857")

    out = df.select(geo.length("line", ignore_nan=True, distance_method="geodesic"))

    assert out.item() == pytest.approx(_lengths(df, "geodesic")[0])
    assert out.item() > 10_000_000


def test_without_ignore_nan_a_nan_vertex_makes_the_length_nan() -> None:
    df = _lines([[(0.0, 0.0), (math.nan, 1.0), (3.0, 4.0)]])

    assert math.isnan(_lengths(df)[0])


def test_without_a_crs_infinity_is_inf_unless_a_segment_shares_it() -> None:
    inf = math.inf
    df = _lines([[(0.0, 0.0), (inf, 0.0)], [(0.0, 0.0), (inf, 0.0), (inf, 0.0)]])

    lengths = _lengths(df)

    assert lengths[0] == inf
    assert math.isnan(lengths[1])


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_a_null_line_has_no_length(crs: str | None) -> None:
    df = _lines([[(0.0, 0.0), (3.0, 4.0)], None], crs=crs)

    assert _lengths(df)[1] is None


UNREPROJECTABLE = (1e30, 1e30)
FINE = [(500_000.0, 0.0), (500_000.0, 1_000.0)]


def _failing_lines(multi: bool) -> pl.DataFrame:
    """In EPSG:32631: a line PROJ cannot reproject, a fine one, and a null."""
    failing = [(500_000.0, 0.0), UNREPROJECTABLE]
    crs = "EPSG:32631"
    if multi:
        return _multilines([[FINE, failing], [FINE], None], crs)
    return _lines([failing, FINE, None], crs)


@pytest.mark.parametrize("multi", [False, True], ids=["linestring", "multilinestring"])
def test_a_vertex_that_cannot_be_reprojected_raises(multi: bool) -> None:
    with pytest.raises(ComputeError, match="failed to reproject"):
        _lengths(_failing_lines(multi), "geodesic")


@pytest.mark.parametrize("multi", [False, True], ids=["linestring", "multilinestring"])
def test_with_on_row_error_null_a_line_that_cannot_be_reprojected_is_null(
    multi: bool,
) -> None:
    (name,) = (df := _failing_lines(multi)).columns
    out = df.select(
        geo.length(name, distance_method="geodesic", on_row_error="null")
    ).to_series()

    assert out[0] is None
    assert out[1] == pytest.approx(1_000.0, rel=1e-3)
    assert out[2] is None


@pytest.mark.parametrize("multi", [False, True], ids=["linestring", "multilinestring"])
def test_a_line_that_cannot_be_reprojected_does_not_reach_a_slice_without_it(
    multi: bool,
) -> None:
    out = _lengths(_failing_lines(multi).slice(1), "geodesic")

    assert out == [pytest.approx(1_000.0, rel=1e-3), None]


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
@pytest.mark.parametrize("ignore_nan", [False, True])
def test_a_sliced_linestring_is_measured_on_its_own_vertices(
    crs: str | None, ignore_nan: bool
) -> None:
    nan = math.nan
    middle = [(4.9041, 52.3676), (nan, 1.0), (4.3571, 52.0116), (5.1214, 52.0907)]
    df = _lines([[(0.0, 0.0), (1.0, 1.0)], middle, [(1.0, 2.0), (2.0, 3.0)]], crs)

    def lengths(df: pl.DataFrame) -> list:
        out = df.select(geo.length("line", ignore_nan=ignore_nan))
        return out.to_series().to_list()

    assert lengths(df.slice(1)) == pytest.approx(lengths(df)[1:], nan_ok=True)


def test_on_row_error_goes_through_the_namespace() -> None:
    df = _failing_lines(multi=False)
    out = df.select(
        pl.col("line").geo.length(distance_method="geodesic", on_row_error="null")
    ).to_series()

    assert out.null_count() == 2


NORTH_OF_THE_POLE = [(0.0, 0.0), (0.0, 91.0)]


def _outside_lines(multi: bool) -> pl.DataFrame:
    """In WGS84: a line north of the pole, a fine one, and a null."""
    fine = [(0.0, 0.0), (0.0, 1.0)]
    if multi:
        return _multilines([[fine, NORTH_OF_THE_POLE], [fine], None], WGS84)
    return _lines([NORTH_OF_THE_POLE, fine, None], WGS84)


@pytest.mark.parametrize("multi", [False, True], ids=["linestring", "multilinestring"])
def test_a_geodesic_vertex_outside_the_bounds_raises_by_default(multi: bool) -> None:
    with pytest.raises(ComputeError, match=r"\(0, 91\) lies outside the bounds"):
        _lengths(_outside_lines(multi))


@pytest.mark.parametrize("multi", [False, True], ids=["linestring", "multilinestring"])
@pytest.mark.parametrize("distance_method", ["geodesic", "planar"])
def test_on_out_of_bounds_null_nulls_the_row(
    multi: bool, distance_method: Method
) -> None:
    (name,) = (df := _outside_lines(multi)).columns
    out = df.select(
        geo.length(name, distance_method=distance_method, on_out_of_bounds="null")
    ).to_series()

    assert out[0] is None
    assert out[1] == pytest.approx(
        1.0 if distance_method == "planar" else 110_574.0, rel=1e-3
    )
    assert out[2] is None


def test_on_out_of_bounds_ignore_measures_the_row() -> None:
    df = _outside_lines(multi=False)
    out = df.select(geo.length("line", on_out_of_bounds="ignore")).to_series()

    assert out[0] is not None


def test_planar_checks_no_bounds_unless_asked() -> None:
    df = _outside_lines(multi=False)

    assert _lengths(df, "planar")[0] == 91.0
    with pytest.raises(ComputeError, match="lies outside the bounds"):
        df.select(
            geo.length("line", distance_method="planar", on_out_of_bounds="error")
        )


def test_by_default_longitudes_up_to_a_full_turn_are_within_the_bounds() -> None:
    df = _lines([[(170.0, 0.0), (200.0, 0.0)]], WGS84)

    assert _lengths(df)[0] is not None
    out = df.select(
        geo.length("line", crs_bounds="crs", on_out_of_bounds="null")
    ).to_series()
    assert out.to_list() == [None]


def test_on_out_of_bounds_goes_through_the_namespace() -> None:
    df = _outside_lines(multi=False)
    out = df.select(
        pl.col("line").geo.length(on_out_of_bounds="null", crs_bounds="crs")
    ).to_series()

    assert out.null_count() == 2


@pytest.mark.parametrize("argument", ["on_out_of_bounds", "crs_bounds"])
def test_an_unknown_bounds_option_is_refused(argument: str) -> None:
    with pytest.raises(ValueError, match=f"`{argument}` must be one of"):
        geo.length("line", **{argument: "bogus"})  # type: ignore[arg-type]


def test_an_unknown_on_row_error_is_refused() -> None:
    with pytest.raises(ValueError, match="`on_row_error` must be one of"):
        geo.length("line", on_row_error="bogus")  # type: ignore[arg-type]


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

    lengths = _lengths(df)
    assert lengths == [0.0, 0.0, None]
    # `-0.0 == 0.0`, so the sign needs its own check.
    assert [math.copysign(1.0, length) for length in lengths[:2]] == [1.0, 1.0]


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_a_sliced_multilinestring_keeps_its_own_parts(crs: str | None) -> None:
    df = _multilines(
        [[[(0.0, 0.0), (3.0, 4.0)]], [[(0.0, 0.0), (0.0, 1.0)], [(0.0, 0.0)]]],
        crs=crs,
    )

    (got,) = _lengths(df.slice(1))

    assert got == pytest.approx(_lengths(df)[1])


@pytest.mark.parametrize("include_z", [True, False])
def test_every_dimension_of_multilinestring_is_measured(
    ring_coords: pl.DataFrame, dimension: Dimension, include_z: bool
) -> None:
    """The rings a polygon of 15.5 is made of, read as curves: the 4x4 square
    and two right triangles with legs of 1 and 2.
    Only the last ring changes height: 1 -> 2 -> 3 -> 1."""
    df = dimension.multilinestrings(ring_coords)

    climb = 1.0 if dimension.has_z and include_z else 0.0
    last_ring = (
        math.hypot(2.0, climb)
        + math.hypot(2.0, 2.0, climb)
        + math.hypot(2.0, 2.0 * climb)
    )
    assert _lengths(df, include_z=include_z) == pytest.approx(
        [16.0 + 2.0 + math.sqrt(2.0), last_ring]
    )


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
    "crs",
    ["EPSG:3857", "ESRI:54009", BNG_WKT1_TOWGS84, BNG_ODN_WKT1_TOWGS84],
    # A `TOWGS84` makes PROJ wrap the British National Grid in a bound CRS.
    ids=["mercator", "mollweide", "bound", "compound-of-bound"],
)
def test_auto_measures_a_projected_crs_on_the_plane(crs: str) -> None:
    df = _lines([[(500_000.0, 0.0), (500_000.0, 4_000_000.0)]], crs=crs)

    assert _lengths(df) == _lengths(df, "planar")
    assert _lengths(df) != _lengths(df, "geodesic")


def test_planar_ignores_the_crs() -> None:
    """Degrees: the space the coordinates lie in, not the ellipsoid."""
    df = _lines([[(0.0, 0.0), (3.0, 4.0)]], crs=WGS84)

    out = df.select(geo.length("line", distance_method="planar")).to_series().to_list()

    assert out == [5.0]


def test_geodesic_refuses_a_geometry_without_a_crs_at_plan_time() -> None:
    lf = _lines([[(0.0, 0.0), (3.0, 4.0)]]).lazy()
    lf = lf.select(geo.length("line", distance_method="geodesic"))

    with pytest.raises(TypeError, match="declares none"):
        lf.collect_schema()


def test_an_unknown_distance_method_is_refused() -> None:
    with pytest.raises(ValueError, match="`distance_method` must be one of"):
        geo.length("line", distance_method="Geodesic")  # type: ignore[arg-type]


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
        df.select(geo.col("line").geo.length()).to_series(),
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
