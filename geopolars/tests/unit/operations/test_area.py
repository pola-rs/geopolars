"""The area a geometry encloses, measured on the plane without a CRS or in a projected one,
and along the ellipsoid in a geographic one."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial

import polars as pl
import pytest
from polars.exceptions import ComputeError
from polars.testing import assert_series_equal

from geopolars import geo
from geopolars._typing import DistanceMethod
from geopolars.datatypes import (
    GeoArrowType,
    LineStringXY,
    MultiLineStringXY,
    MultiPointXY,
    MultiPolygonXY,
    PointXY,
    PolygonXY,
)
from geopolars.geo import DistortionCheck
from tests.unit.conftest import XY, Dimension

_SQUARE = [
    {"x": 0.0, "y": 0.0},
    {"x": 4.0, "y": 0.0},
    {"x": 4.0, "y": 4.0},
    {"x": 0.0, "y": 4.0},
    {"x": 0.0, "y": 0.0},
]

_XY_VERTICES = pl.List(pl.Struct({"x": pl.Float64, "y": pl.Float64}))
_XY_RINGS = pl.List(_XY_VERTICES)


def _polygons(
    rows: list[list[list[dict[str, float]]]], crs: str | None = None
) -> pl.DataFrame:
    """A polygon column, built straight from the XY rings of each row."""
    return pl.DataFrame({"rings": rows}, schema={"rings": _XY_RINGS}).select(
        geo.polygons_from_rings_in_single_column("rings", crs=crs).alias("polygon")
    )


def _rings(rings: list[list[dict[str, float]]], crs: str | None = None) -> pl.DataFrame:
    """A one-row polygon column, built straight from XY rings."""
    return _polygons([rings], crs=crs)


def _relabelled(
    rings: list[list[dict[str, float]]], crs: str | None = None
) -> pl.DataFrame:
    """As `_rings`, but relabelled rather than built,
    for rings a constructor refuses but that can still arrive around it."""
    return pl.DataFrame({"rings": [rings]}, schema={"rings": _XY_RINGS}).select(
        pl.col("rings").ext.to(PolygonXY(crs=crs)).alias("polygon")
    )


Area = Callable[..., pl.Expr]


def _area_by(
    distance_method: DistanceMethod,
    distortion: DistortionCheck | None = geo.DistortionCheck(),
) -> Area:
    return partial(geo.area, distance_method=distance_method, distortion=distortion)


@pytest.fixture(params=["auto", "planar"])
def planar_area(request: pytest.FixtureRequest) -> Area:
    """`"auto"` on a geometry without a CRS is `"planar"`."""
    return _area_by(request.param)


@pytest.fixture(params=["auto", "geodesic"])
def geodesic_area(request: pytest.FixtureRequest) -> Area:
    """`"auto"` on a geometry in a geographic CRS is `"geodesic"`."""
    return _area_by(request.param)


@pytest.fixture(params=["auto", "explicit"])
def area(request: pytest.FixtureRequest) -> Area:
    """`"auto"`, or the method it picks for the test's `crs`."""
    if request.param == "auto":
        return geo.area
    return _area_by("geodesic" if request.node.callspec.params["crs"] else "planar")


def _areas(area: Area, df: pl.DataFrame, name: str = "polygon") -> list[float | None]:
    return df.select(area(name)).to_series().to_list()


def test_a_polygon_is_its_exterior_ring_less_its_holes(
    planar_area: Area, ring_coords: pl.DataFrame, dimension: Dimension
) -> None:
    """`a` is a 4x4 square with a triangular hole of 0.5 in it; `b` is a
    triangle with legs of 2."""
    df = dimension.polygons(ring_coords)

    assert _areas(planar_area, df) == [15.5, 2.0]


def test_z_and_m_are_left_out(
    planar_area: Area, ring_coords: pl.DataFrame, dimension: Dimension
) -> None:
    """The area of the footprint on the xy plane. A sloped roof does not cover
    more ground than a flat one, and `m` is a measure, not an axis."""
    flat = _areas(planar_area, XY.polygons(ring_coords))

    assert _areas(planar_area, dimension.polygons(ring_coords)) == flat


def test_winding_order_does_not_change_the_area(planar_area: Area) -> None:
    """The spec fixes no winding order, so a ring that runs the other way is
    the same ring. Position is what says which one is the hole."""
    assert _areas(planar_area, _rings([_SQUARE])) == _areas(
        planar_area, _rings([_SQUARE[::-1]])
    )


def test_a_hole_is_the_second_ring_whichever_way_it_winds(planar_area: Area) -> None:
    hole = [
        {"x": 1.0, "y": 1.0},
        {"x": 2.0, "y": 1.0},
        {"x": 2.0, "y": 2.0},
        {"x": 1.0, "y": 2.0},
        {"x": 1.0, "y": 1.0},
    ]

    assert _areas(planar_area, _rings([_SQUARE, hole])) == [15.0]
    assert _areas(planar_area, _rings([_SQUARE, hole[::-1]])) == [15.0]


def test_a_malformed_ring_encloses_nothing(planar_area: Area) -> None:
    """Fewer than three distinct vertices cannot bound anything."""
    there_and_back = [
        {"x": 1.0, "y": 1.0},
        {"x": 5.0, "y": 5.0},
        {"x": 1.0, "y": 1.0},
    ]

    assert _areas(planar_area, _relabelled([there_and_back])) == [0.0]


def test_an_empty_ring_takes_nothing_with_it(planar_area: Area) -> None:
    assert _areas(planar_area, _relabelled([_SQUARE, []])) == [16.0]


def test_an_empty_polygon_encloses_nothing(planar_area: Area) -> None:
    """No exterior ring at all, which is an area of zero rather than no area."""
    assert _areas(planar_area, _rings([])) == [0.0]


# A 1x1 square inside `_SQUARE`.
_SMALL_SQUARE = [{"x": 1.0 + v["x"] / 4, "y": 1.0 + v["y"] / 4} for v in _SQUARE]
# A 6x6 square around `_SQUARE`.
_BIG_HOLE = [{"x": v["x"] * 1.5 - 1.0, "y": v["y"] * 1.5 - 1.0} for v in _SQUARE]


@pytest.mark.parametrize(
    ("rings", "kept"),
    [([[], _SMALL_SQUARE], -1.0), ([_SQUARE, _BIG_HOLE], -20.0)],
    ids=["empty exterior", "hole larger than exterior"],
)
def test_a_polygon_below_zero_keeps_its_negative_area(
    planar_area: Area, rings: list[list[dict[str, float]]], kept: float
) -> None:
    assert _areas(planar_area, _relabelled(rings)) == [kept]


def test_a_null_polygon_has_no_area(planar_area: Area) -> None:
    df = pl.DataFrame({"polygon": [[_SQUARE], None]}, schema={"polygon": _XY_RINGS})

    df = df.select(pl.col("polygon").ext.to(PolygonXY()))

    assert _areas(planar_area, df) == [16.0, None]


@pytest.mark.parametrize(
    ("storage", "dtype"),
    [(_XY_RINGS, PolygonXY()), (pl.List(_XY_RINGS), MultiPolygonXY())],
    ids=["polygon", "multipolygon"],
)
def test_an_all_null_column_has_no_area(
    planar_area: Area, storage: pl.DataType, dtype: GeoArrowType
) -> None:
    df = pl.DataFrame({"polygon": [None, None]}, schema={"polygon": storage})

    df = df.select(pl.col("polygon").ext.to(dtype))

    assert _areas(planar_area, df) == [None, None]


def test_the_area_survives_coordinates_far_from_the_origin(planar_area: Area) -> None:
    """A metre-scale parcel in a projected CRS. Squaring the coordinates before
    subtracting them -- the shoelace sum written out about the origin -- throws
    away the digits the answer is made of."""
    ox, oy = 5_123_456.789, 4_987_654.321
    unit = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.0, 0.0)]
    ring = [{"x": ox + x, "y": oy + y} for x, y in unit]

    (got,) = _areas(planar_area, _rings([ring]))

    assert got == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("distance_method", ["auto", "planar"])
def test_the_namespace_matches_the_function(
    distance_method: DistanceMethod, ring_coords: pl.DataFrame
) -> None:
    df = XY.polygons(ring_coords)
    namespace = pl.col("polygon").geo.area(distance_method=distance_method)

    assert_series_equal(
        df.select(namespace).to_series(),
        df.select(geo.area("polygon", distance_method=distance_method)).to_series(),
    )


def test_every_form_of_column_gives_the_same_answer(
    planar_area: Area, ring_coords: pl.DataFrame
) -> None:
    """A name, a `pl.col(...)`, a `Series` and a chained expression all work."""
    df = XY.polygons(ring_coords)
    expected = df.select(planar_area("polygon")).to_series()

    assert_series_equal(df.select(planar_area(pl.col("polygon"))).to_series(), expected)
    assert_series_equal(pl.select(planar_area(df["polygon"])).to_series(), expected)
    translated = geo.translate("polygon", (10.0, -3.0))
    assert_series_equal(df.select(planar_area(translated)).to_series(), expected)


def test_rejects_a_non_geometry_while_resolving_the_schema(planar_area: Area) -> None:
    lf = pl.LazyFrame({"polygon": [1.0]}).select(planar_area("polygon"))

    with pytest.raises(TypeError, match="expected a `geoarrow.point`"):
        lf.collect_schema()


WGS84 = "EPSG:4326"

# A degree square on the equator, from GeographicLib's `PolygonArea` docs, in metres².
_DEGREE_SQUARE = [
    {"x": 0.0, "y": 0.0},
    {"x": 1.0, "y": 0.0},
    {"x": 1.0, "y": 1.0},
    {"x": 0.0, "y": 1.0},
    {"x": 0.0, "y": 0.0},
]
_DEGREE_SQUARE_AREA = 12_308_778_361.469_452


def test_with_a_crs_it_is_the_area_on_the_ellipsoid_in_square_meters(
    geodesic_area: Area,
) -> None:
    """Not the 1.0 square degree it is on the plane."""
    (got,) = _areas(geodesic_area, _rings([_DEGREE_SQUARE], crs=WGS84))

    assert got == pytest.approx(_DEGREE_SQUARE_AREA, rel=1e-9)


def test_with_a_crs_winding_order_does_not_change_the_area(geodesic_area: Area) -> None:
    """A clockwise ring is not taken to enclose the rest of the planet."""
    forward = _areas(geodesic_area, _rings([_DEGREE_SQUARE], crs=WGS84))

    assert _areas(geodesic_area, _rings([_DEGREE_SQUARE[::-1]], crs=WGS84)) == forward


def test_with_a_crs_a_hole_is_taken_out(geodesic_area: Area) -> None:
    """The square less the same square: whichever way the hole winds."""
    for hole in (_DEGREE_SQUARE, _DEGREE_SQUARE[::-1]):
        (got,) = _areas(geodesic_area, _rings([_DEGREE_SQUARE, hole], crs=WGS84))

        assert got == pytest.approx(0.0, abs=1e-3)


def test_with_a_crs_an_empty_exterior_with_a_hole_comes_out_below_zero(
    geodesic_area: Area,
) -> None:
    df = _relabelled([[], _DEGREE_SQUARE], crs=WGS84)

    (got,) = _areas(geodesic_area, df)
    assert got == pytest.approx(-_DEGREE_SQUARE_AREA, rel=1e-9)


def _band(lons: list[float], lat: float) -> list[dict[str, float]]:
    """A closed ring along `lons` at `-lat`, and back along them at `lat`."""
    ring = [{"x": x, "y": -lat} for x in lons] + [
        {"x": x, "y": lat} for x in lons[::-1]
    ]
    return [*ring, ring[0]]


# An exterior around most of the ellipsoid, and a hole that takes more than its smaller side.
_LARGE_EXTERIOR = _band([-170.0, -85.0, 0.0, 85.0, 170.0], 60.0)
_LARGE_HOLE = _band([-50.0, 0.0, 50.0], 50.0)


# A 3x3 degree square around `_DEGREE_SQUARE`.
_AROUND_DEGREE_SQUARE = [
    {"x": v["x"] * 3 - 1.0, "y": v["y"] * 3 - 1.0} for v in _DEGREE_SQUARE
]


def test_with_a_crs_a_hole_around_its_exterior_comes_out_below_zero(
    geodesic_area: Area,
) -> None:
    """Not valid by OGC. The hole takes more than the exterior,
    but does not fit in the exterior's larger side either."""
    df = _relabelled([_DEGREE_SQUARE, _AROUND_DEGREE_SQUARE], crs=WGS84)
    (hole,) = _areas(geodesic_area, _relabelled([_AROUND_DEGREE_SQUARE], crs=WGS84))

    (got,) = _areas(geodesic_area, df)
    assert got == pytest.approx(_DEGREE_SQUARE_AREA - hole, rel=1e-9)


def test_with_a_crs_a_hole_listed_twice_comes_out_below_zero(
    geodesic_area: Area,
) -> None:
    """Not valid by OGC. The holes take more than the exterior, but lie inside it."""
    exterior = [{"x": v["x"] * 2, "y": v["y"] * 2} for v in _DEGREE_SQUARE]
    hole = [
        {"x": 0.25 + v["x"] * 1.5, "y": 0.25 + v["y"] * 1.5} for v in _DEGREE_SQUARE
    ]
    df = _relabelled([exterior, hole, hole], crs=WGS84)

    (got,) = _areas(geodesic_area, df)
    assert got < 0.0


def test_with_a_crs_every_ring_takes_its_smaller_side(geodesic_area: Area) -> None:
    """An exterior around most of the ellipsoid gets the smaller side, so its hole exceeds it."""
    df = _polygons(
        [[_LARGE_EXTERIOR, _LARGE_HOLE], [_LARGE_EXTERIOR], [_LARGE_HOLE]], crs=WGS84
    )

    with_hole, smaller_side, hole = _areas(geodesic_area, df)
    assert with_hole == pytest.approx(smaller_side - hole, rel=1e-9)


def test_a_row_proj_cannot_reproject_goes_to_on_row_error() -> None:
    """A square far outside the UTM zone fails on its own row, not the whole column."""
    far = [{"x": x * 1e30, "y": y * 1e30} for x, y in ((0, 0), (1, 0), (1, 1), (0, 0))]
    near = [{"x": 500_000.0 + v["x"], "y": v["y"]} for v in _SQUARE]
    df = _polygons([[near], [far]], crs="EPSG:32631")

    geodesic_area = _area_by("geodesic")
    with pytest.raises(ComputeError, match="failed to reproject"):
        _areas(geodesic_area, df)

    got = _areas(partial(geodesic_area, on_row_error="null"), df)
    assert got[0] == pytest.approx(16.0, rel=1e-3)
    assert got[1] is None


@pytest.mark.parametrize("value", [math.nan, math.inf])
@pytest.mark.parametrize(
    ("distance_method", "crs"), [("planar", None), ("geodesic", WGS84)]
)
def test_a_non_finite_x_gives_a_non_finite_area(
    value: float, distance_method: DistanceMethod, crs: str | None
) -> None:
    """A checked geodesic row gets NaN without being measured.
    A planar row is always measured, and comes out non-finite."""
    area = _area_by(distance_method)
    broken = [_SQUARE[0], {"x": value, "y": 0.0}, *_SQUARE[2:]]
    df = _polygons([[_SQUARE], [broken]], crs=crs)
    (square,) = _areas(area, _rings([_SQUARE], crs=crs))

    for early_coord_check in ("finite", "finite_and_empty", "off"):
        # A non-finite x never lies outside the bounds, so checking them changes nothing.
        checked = partial(
            area, early_coord_check=early_coord_check, on_out_of_bounds="error"
        )
        got = _areas(checked, df)
        assert got[0] == square
        if distance_method == "geodesic" and early_coord_check != "off":
            assert math.isnan(got[1])
        else:
            assert not math.isfinite(got[1])


def test_the_early_check_keeps_an_infinite_y_from_proj() -> None:
    """Web Mercator cannot take y=inf back to latitude, but the check skips the row first."""
    area = _area_by("geodesic")
    broken = [_SQUARE[0], {"x": 0.0, "y": math.inf}, *_SQUARE[2:]]
    df = _rings([broken], crs="EPSG:3857")

    (got,) = _areas(area, df)
    assert math.isnan(got)

    with pytest.raises(ComputeError, match="failed to reproject"):
        _areas(partial(area, early_coord_check="off"), df)


def _shifted(
    ring: list[dict[str, float]], dx: float, dy: float = 0.0
) -> list[dict[str, float]]:
    return [{"x": v["x"] + dx, "y": v["y"] + dy} for v in ring]


_EAST_OF_THE_ANTIMERIDIAN = _shifted(_DEGREE_SQUARE, 200.0)
# Past the longitudes up to a full turn that `crs_bounds` lets through by default.
_PAST_A_FULL_TURN = _shifted(_DEGREE_SQUARE, 400.0)


@pytest.mark.parametrize("distance_method", ["planar", "geodesic"])
def test_a_row_outside_the_bounds_of_its_crs_goes_to_on_row_error(
    distance_method: DistanceMethod,
) -> None:
    area = partial(_area_by(distance_method), on_out_of_bounds="error")
    df = _polygons([[_DEGREE_SQUARE], [_PAST_A_FULL_TURN]], crs=WGS84)
    (inside,) = _areas(area, _rings([_DEGREE_SQUARE], crs=WGS84))

    with pytest.raises(ComputeError, match=r"\(400, 0\) lies outside the bounds"):
        _areas(area, df)

    assert _areas(partial(area, on_row_error="null"), df) == [inside, None]


@pytest.mark.parametrize("distance_method", ["planar", "geodesic"])
def test_on_out_of_bounds_null_nulls_the_row_whatever_on_row_error_says(
    distance_method: DistanceMethod,
) -> None:
    area = _area_by(distance_method)
    df = _polygons([[_DEGREE_SQUARE], [_PAST_A_FULL_TURN]], crs=WGS84)
    (inside,) = _areas(area, _rings([_DEGREE_SQUARE], crs=WGS84))

    got = _areas(partial(area, on_out_of_bounds="null", on_row_error="raise"), df)
    assert got == [inside, None]


def test_on_out_of_bounds_ignore_measures_the_row() -> None:
    df = _rings([_PAST_A_FULL_TURN], crs=WGS84)

    assert _areas(partial(_area_by("planar"), on_out_of_bounds="ignore"), df) == [1.0]


def test_by_default_longitudes_up_to_a_full_turn_are_within_the_bounds() -> None:
    df = _rings([_EAST_OF_THE_ANTIMERIDIAN], crs=WGS84)
    area = partial(_area_by("planar"), on_out_of_bounds="error")

    assert _areas(area, df) == [1.0]
    assert _areas(partial(area, crs_bounds="crs", on_out_of_bounds="null"), df) == [
        None
    ]


def test_planar_checks_no_bounds_unless_asked() -> None:
    """Without the bounds check or a `DistortionCheck`, it does not ask PROJ about the CRS either."""
    unknown = _relabelled([_SQUARE], crs="EPSG:999999")
    past = _rings([_PAST_A_FULL_TURN], crs=WGS84)
    area = _area_by("planar", distortion=None)

    assert _areas(area, unknown) == [16.0]
    assert _areas(area, past) == [1.0]
    with pytest.raises(ComputeError, match="lies outside the bounds"):
        _areas(partial(area, on_out_of_bounds="error"), past)


def test_planar_without_a_check_does_not_read_an_opaque_srid() -> None:
    srid = PolygonXY.ext_from_params(
        PolygonXY._extension_name, _XY_RINGS, '{"crs":"1234","crs_type":"srid"}'
    )
    df = pl.DataFrame({"rings": [[_SQUARE]]}, schema={"rings": _XY_RINGS}).select(
        pl.col("rings").ext.to(srid).alias("polygon")
    )

    assert _areas(_area_by("planar", distortion=None), df) == [16.0]


def test_a_projected_crs_only_has_bounds_from_its_area_of_use() -> None:
    """UTM zone 31N is meant for 0 to 6 degrees east, far west of x=1e8."""
    near = _shifted(_SQUARE, 500_000.0, 1_000_000.0)
    far = _shifted(_SQUARE, 1e8, 1_000_000.0)
    df = _polygons([[near], [far]], crs="EPSG:32631")
    area = _area_by("planar", distortion=None)

    assert _areas(area, df) == [16.0, 16.0]
    got = _areas(partial(area, crs_bounds="area_of_use", on_out_of_bounds="null"), df)
    assert got == [16.0, None]


@pytest.mark.parametrize("distance_method", ["planar", "geodesic"])
def test_a_nan_is_not_outside_the_bounds(distance_method: DistanceMethod) -> None:
    """NaN passes the bounds, and the measurement gives NaN by itself."""
    area = partial(_area_by(distance_method), early_coord_check="off")
    for vertex in ({"x": math.nan, "y": math.nan}, {"x": math.nan, "y": 0.5}):
        broken = [_DEGREE_SQUARE[0], vertex, *_DEGREE_SQUARE[1:]]
        (got,) = _areas(area, _relabelled([broken], crs=WGS84))

        assert math.isnan(got)


@pytest.mark.parametrize(
    "vertex",
    [
        {"x": math.nan, "y": 0.0},
        {"x": math.inf, "y": 0.0},
        {"x": math.nan, "y": math.nan},
    ],
)
@pytest.mark.parametrize(
    ("distance_method", "crs"), [("planar", None), ("geodesic", WGS84)]
)
def test_a_ring_too_short_to_enclose_anything_still_gives_nan(
    vertex: dict[str, float], distance_method: DistanceMethod, crs: str | None
) -> None:
    """Turning the checks off lets the row be measured."""
    area = partial(
        _area_by(distance_method), early_coord_check="off", on_out_of_bounds="ignore"
    )
    other = {"x": 1.0, "y": 1.0}
    for ring in ([vertex], [vertex, other], [other, vertex, other]):
        (got,) = _areas(area, _relabelled([_SQUARE, ring], crs=crs))
        assert math.isnan(got)


@pytest.mark.parametrize(
    ("distance_method", "crs"), [("planar", None), ("geodesic", WGS84)]
)
def test_an_empty_point_in_a_ring_gives_nan(
    distance_method: DistanceMethod, crs: str | None
) -> None:
    empty = {"x": math.nan, "y": math.nan}
    broken = [_DEGREE_SQUARE[0], empty, *_DEGREE_SQUARE[1:]]
    (got,) = _areas(_area_by(distance_method), _relabelled([broken], crs=crs))

    assert math.isnan(got)


@pytest.mark.parametrize("distance_method", ["planar", "geodesic"])
def test_a_multipolygon_with_a_polygon_outside_the_bounds_is_out_of_bounds(
    distance_method: DistanceMethod,
) -> None:
    df = _multipolygons(
        [[[_DEGREE_SQUARE]], [[_DEGREE_SQUARE], [_PAST_A_FULL_TURN]]], crs=WGS84
    )
    area = partial(_area_by(distance_method), on_out_of_bounds="error")
    (inside,) = _areas(area, _rings([_DEGREE_SQUARE], crs=WGS84))

    with pytest.raises(ComputeError, match="lies outside the bounds"):
        _areas(area, df, "multipolygon")

    got = _areas(partial(area, on_out_of_bounds="null"), df, "multipolygon")
    assert got == [inside, None]


def test_with_a_crs_the_ellipsoid_is_the_one_the_crs_declares(
    geodesic_area: Area,
) -> None:
    """On a unit sphere, the triangle from the equator to the pole over a
    quarter turn of longitude is an eighth of the sphere."""
    octant = [
        {"x": 0.0, "y": 0.0},
        {"x": 90.0, "y": 0.0},
        {"x": 0.0, "y": 90.0},
        {"x": 0.0, "y": 0.0},
    ]
    sphere = "+proj=longlat +R=1 +type=crs"

    (got,) = _areas(geodesic_area, _rings([octant], crs=sphere))

    assert got == pytest.approx(4 * math.pi / 8)


def test_a_projected_crs_is_measured_on_its_own_ellipsoid() -> None:
    """The Dutch national grid is in metres already, but measured along the
    ellipsoid the area is the same as in the lon/lat it projects from
    (Amersfoort, on Bessel 1841), not the planar area of the grid."""
    ring = [
        {"x": 4.9, "y": 52.0},
        {"x": 5.1, "y": 52.0},
        {"x": 5.1, "y": 52.2},
        {"x": 4.9, "y": 52.2},
        {"x": 4.9, "y": 52.0},
    ]
    lonlat = _rings([ring], crs="EPSG:4289")
    rd = lonlat.select(geo.to_crs("polygon", "EPSG:28992"))
    geodesic_area = _area_by("geodesic")

    (expected,) = _areas(geodesic_area, lonlat)
    (got,) = _areas(geodesic_area, rd)

    # Projecting bends the geodesic edges a little, which moves the area by
    # a few square metres out of hundreds of millions.
    assert got == pytest.approx(expected, rel=1e-6)


def test_a_projected_crs_in_feet_is_measured_in_square_feet() -> None:
    """New York Long Island is in US survey feet, projected from NAD83.
    The same ring is therefore the same area, in square feet rather than square metres."""
    ring = [
        {"x": -74.0, "y": 40.7},
        {"x": -73.9, "y": 40.7},
        {"x": -73.9, "y": 40.8},
        {"x": -74.0, "y": 40.8},
        {"x": -74.0, "y": 40.7},
    ]
    lonlat = _rings([ring], crs="EPSG:4269")
    feet = lonlat.select(geo.to_crs("polygon", "EPSG:2263"))
    meters_per_us_foot = 1200 / 3937
    geodesic_area = _area_by("geodesic")

    (square_meters,) = _areas(geodesic_area, lonlat)
    (got,) = _areas(geodesic_area, feet)

    assert got == pytest.approx(square_meters / meters_per_us_foot**2, rel=1e-6)


def test_with_a_crs_z_and_m_are_left_out(
    geodesic_area: Area, ring_coords: pl.DataFrame, dimension: Dimension
) -> None:
    def with_crs(df: pl.DataFrame, of: Dimension) -> pl.DataFrame:
        dtype = of.polygon_dtype(crs=WGS84)
        return df.select(pl.col("polygon").ext.storage().ext.to(dtype))

    flat = _areas(geodesic_area, with_crs(XY.polygons(ring_coords), XY))

    got = _areas(geodesic_area, with_crs(dimension.polygons(ring_coords), dimension))

    assert got == flat


def test_with_a_crs_a_null_polygon_has_no_area(geodesic_area: Area) -> None:
    df = pl.DataFrame(
        {"polygon": [[_DEGREE_SQUARE], None]}, schema={"polygon": _XY_RINGS}
    )

    df = df.select(pl.col("polygon").ext.to(PolygonXY(crs=WGS84)))

    assert _areas(geodesic_area, df) == [pytest.approx(_DEGREE_SQUARE_AREA), None]


def test_with_a_crs_an_empty_polygon_encloses_nothing(geodesic_area: Area) -> None:
    assert _areas(geodesic_area, _rings([], crs=WGS84)) == [0.0]


def test_a_crs_not_on_longitude_latitude_is_refused(geodesic_area: Area) -> None:
    """Earth-centred XYZ has no ellipsoid surface to measure an area on."""
    df = _rings([_DEGREE_SQUARE], crs="EPSG:4978")

    with pytest.raises(ComputeError, match="not defined on longitude/latitude"):
        _areas(geodesic_area, df)


def test_a_crs_not_on_longitude_latitude_is_refused_at_plan_time(
    geodesic_area: Area,
) -> None:
    lf = (
        _rings([_DEGREE_SQUARE], crs="EPSG:4978")
        .lazy()
        .select(geodesic_area("polygon"))
    )

    with pytest.raises(ComputeError, match="not defined on longitude/latitude"):
        lf.collect_schema()


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_the_result_is_named_after_the_geometry(area: Area, crs: str | None) -> None:
    df = _rings([_DEGREE_SQUARE], crs=crs)

    assert df.select(area("polygon")).schema == pl.Schema({"polygon": pl.Float64})


def _declaring(
    df: pl.DataFrame, dtype: type[GeoArrowType], crs: str | None
) -> pl.DataFrame:
    """`df`'s only column, declaring `crs`."""
    (name,) = df.columns
    return df.select(pl.col(name).ext.storage().ext.to(dtype(crs=crs)))


def _multipolygons(
    multis: list[list[list[list[dict[str, float]]]] | None], crs: str | None = None
) -> pl.DataFrame:
    """A multipolygon column, built straight from XY polygons."""
    storage = pl.Series("multipolygon", multis, dtype=pl.List(_XY_RINGS))
    return pl.DataFrame(storage.ext.to(MultiPolygonXY(crs=crs)))


def test_a_multipolygon_is_the_sum_of_its_polygons(
    planar_area: Area, multipolygon_coords: pl.DataFrame, dimension: Dimension
) -> None:
    """`p` is the 15.5 square with its hole and the triangle of 2.0;
    `q` is a 3x3 square."""
    df = dimension.multipolygons(multipolygon_coords)

    assert _areas(planar_area, df, "multipolygon") == [17.5, 9.0]


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_a_multipolygon_measures_each_polygon_as_a_polygon(
    area: Area, crs: str | None, multipolygon_coords: pl.DataFrame
) -> None:
    multis = _declaring(XY.multipolygons(multipolygon_coords), MultiPolygonXY, crs)
    separate = _areas(
        area, _declaring(XY.polygons(multipolygon_coords), PolygonXY, crs)
    )

    got = _areas(area, multis, "multipolygon")

    assert got == [pytest.approx(sum(separate[:2])), pytest.approx(sum(separate[2:]))]


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_a_multipolygon_without_polygons_encloses_nothing(
    area: Area, crs: str | None
) -> None:
    """An empty polygon inside one still encloses nothing, like on its own.
    That is `0.0`, not `-0.0`."""
    df = _multipolygons([[], [[]], None], crs=crs)

    got = _areas(area, df, "multipolygon")

    assert got == [0.0, 0.0, None]
    assert [math.copysign(1.0, a) for a in got[:2]] == [1.0, 1.0]


def test_a_multipolygon_sums_negative_areas(planar_area: Area) -> None:
    """The polygon below zero takes area away from the square next to it."""
    df = _multipolygons([[[_SQUARE], [[], _SMALL_SQUARE]]])

    assert _areas(planar_area, df, "multipolygon") == [15.0]


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_a_sliced_multipolygon_keeps_its_own_polygons(
    area: Area, crs: str | None
) -> None:
    df = _multipolygons(
        [[[_SQUARE]], [[_DEGREE_SQUARE], [_SQUARE, _DEGREE_SQUARE]]], crs=crs
    )

    (got,) = _areas(area, df.slice(1), "multipolygon")

    assert got == pytest.approx(_areas(area, df, "multipolygon")[1])


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_a_multipolygon_gives_an_f64_named_after_the_geometry(
    area: Area, crs: str | None
) -> None:
    df = _multipolygons([[[_DEGREE_SQUARE]]], crs=crs)

    assert df.select(area("multipolygon")).schema == pl.Schema(
        {"multipolygon": pl.Float64}
    )


def test_planar_ignores_the_crs() -> None:
    """Square degrees: the plane the coordinates lie in, not the ellipsoid."""
    df = _rings([_DEGREE_SQUARE], crs=WGS84)

    assert _areas(_area_by("planar"), df) == [1.0]


def test_geodesic_refuses_a_geometry_without_a_crs_at_plan_time() -> None:
    lf = (
        _rings([_SQUARE]).lazy().select(geo.area("polygon", distance_method="geodesic"))
    )

    with pytest.raises(TypeError, match="declares none"):
        lf.collect_schema()


@pytest.mark.parametrize(
    "crs",
    ["EPSG:3035", "EPSG:6933", "ESRI:54009", "ESRI:53008"],
    ids=["lambert-azimuthal", "cylindrical", "mollweide", "sinusoidal"],
)
def test_an_equal_area_crs_is_measured_on_its_plane(crs: str) -> None:
    """Its plane keeps areas, so there is no need to go to the ellipsoid."""
    df = _rings([_SQUARE], crs=crs)

    assert _areas(geo.area, df) == _areas(_area_by("planar"), df) == [16.0]


_UTM_31N = "EPSG:32631"


def _utm_square(x: float = 500_000.0, y: float = 5_000_000.0) -> list[dict[str, float]]:
    """A 4 m square in UTM zone 31N, with its first corner at `x` and `y`."""
    return [{"x": p["x"] + x, "y": p["y"] + y} for p in _SQUARE]


def test_checked_measures_a_crs_that_keeps_areas_where_the_polygon_is_on_its_plane() -> (
    None
):
    """UTM zone 31N is not equal-area, but keeps areas to within 0.5% in its area of use."""
    df = _rings([_utm_square()], crs=_UTM_31N)

    assert _areas(geo.area, df) == _areas(_area_by("planar"), df) == [16.0]


def test_checked_refuses_a_polygon_outside_the_region() -> None:
    """Over 2000 km east of the central meridian of UTM zone 31N, far outside its area of use."""
    df = _rings([_utm_square(x=2_500_000.0)], crs=_UTM_31N)

    with pytest.raises(
        ComputeError, match=r"\(2500000, 5000000\) lies outside the region"
    ):
        _areas(geo.area, df)


_NULLING = geo.DistortionCheck(on_distorted="null")


def test_planar_checks_like_auto() -> None:
    df = _rings([_utm_square(x=2_500_000.0)], crs=_UTM_31N)

    with pytest.raises(ComputeError, match="lies outside the region"):
        _areas(_area_by("planar"), df)
    assert _areas(_area_by("planar", distortion=_NULLING), df) == [None]
    assert _areas(_area_by("planar", distortion=None), df) == [16.0]


def test_checked_names_the_first_polygon_outside_the_region() -> None:
    df = _polygons(
        [
            [_utm_square()],
            [_utm_square(x=2_500_000.0)],
            [_utm_square(x=2_600_000.0)],
        ],
        crs=_UTM_31N,
    )

    with pytest.raises(
        ComputeError, match=r"\(2500000, 5000000\) lies outside the region"
    ):
        _areas(geo.area, df)


def _short_ring_outside() -> list[dict[str, float]]:
    """There and back again, so it encloses nothing, far east of UTM zone 31N."""
    there = _utm_square(x=2_500_000.0)[1]
    back = _utm_square(x=2_500_000.0)[0]
    return [back, there, back]


def test_checked_checks_a_ring_too_short_to_enclose_anything() -> None:
    df = _relabelled([_short_ring_outside()], crs=_UTM_31N)

    with pytest.raises(
        ComputeError, match=r"\(2500000, 5000000\) lies outside the region"
    ):
        _areas(geo.area, df)


def test_checked_nulls_a_short_ring_whatever_else_is_in_its_chunk() -> None:
    """A ring too short to enclose anything is checked like any other,
    whether or not another polygon in its chunk fails."""
    area = partial(geo.area, on_row_error="null")
    alone = _relabelled([_short_ring_outside()], crs=_UTM_31N)
    square = _rings([_utm_square(x=2_500_000.0)], crs=_UTM_31N)
    beside = pl.concat([alone, square], rechunk=True)

    assert beside.n_chunks() == 1
    assert _areas(area, alone) == [None]
    assert _areas(area, beside) == [None, None]


def test_checked_nulls_only_the_polygon_outside_the_region() -> None:
    df = _polygons([[_utm_square(x=2_500_000.0)], None, [_utm_square()]], crs=_UTM_31N)
    area = partial(geo.area, on_row_error="null")

    assert _areas(area, df) == [None, None, 16.0]


def test_checked_nulls_a_multipolygon_with_one_polygon_outside_the_region() -> None:
    df = _multipolygons(
        [
            [[_utm_square()], [_utm_square(x=2_500_000.0)]],
            [[_utm_square()], [_utm_square(y=5_000_100.0)]],
        ],
        crs=_UTM_31N,
    )
    area = partial(geo.area, on_row_error="null")

    assert _areas(area, df, "multipolygon") == [None, 32.0]


def test_checked_ignores_the_bounds_by_default() -> None:
    """`distance_method="auto"` measures UTM 31N on the plane, where `on_out_of_bounds="auto"` ignores the bounds.
    The region check therefore catches the square, not the area of use."""
    df = _rings([_utm_square(x=2_500_000.0)], crs=_UTM_31N)
    area = partial(geo.area, crs_bounds="area_of_use")

    with pytest.raises(ComputeError, match="lies outside the region"):
        _areas(area, df)


@pytest.mark.parametrize(
    "crs",
    [
        # Accurate only in a ring around 71°S.
        "EPSG:3031",
        # Accurate only near its two standard parallels.
        "EPSG:3034",
    ],
    ids=["polar", "lambert-conic-europe"],
)
def test_auto_measures_a_crs_that_keeps_little_of_its_area_of_use_accurate_like_planar(
    crs: str,
) -> None:
    df = _rings([_utm_square()], crs=crs)

    assert _areas(_area_by("auto", _NULLING), df) == _areas(
        _area_by("planar", _NULLING), df
    )


@pytest.mark.parametrize("distortion", [geo.DistortionCheck(), _NULLING])
def test_a_crs_accurate_nowhere_is_refused_while_the_plan_is_built(
    distortion: DistortionCheck,
) -> None:
    """Web Mercator stretches areas by about 0.67%, even on the equator."""
    df = _rings([_utm_square()], crs="EPSG:3857")

    with pytest.raises(ComputeError, match="to within 0.5% nowhere in its area of use"):
        _areas(_area_by("auto", distortion), df)


def test_distortion_null_nulls_only_the_polygon_outside_the_region() -> None:
    df = _polygons([[_utm_square(x=2_500_000.0)], None, [_utm_square()]], crs=_UTM_31N)

    assert _areas(
        partial(geo.area, distortion=geo.DistortionCheck(on_distorted="null")), df
    ) == [None, None, 16.0]


def test_distortion_null_leaves_other_row_errors_to_on_row_error() -> None:
    """The square lies outside the area of use as well as the region,
    and the bounds check, which comes first, still raises."""
    df = _rings([_utm_square(x=2_500_000.0)], crs=_UTM_31N)
    area = partial(
        geo.area,
        distortion=geo.DistortionCheck(on_distorted="null"),
        on_out_of_bounds="error",
        crs_bounds="area_of_use",
    )

    with pytest.raises(ComputeError, match="lies outside the bounds"):
        _areas(area, df)


def test_checked_suggests_distortion_null() -> None:
    df = _rings([_utm_square(x=2_500_000.0)], crs=_UTM_31N)

    with pytest.raises(
        ComputeError,
        match=r'pass `on_distorted="null"` to its `geo\.DistortionCheck` to make such a row null',
    ):
        _areas(geo.area, df)


def _lambert_93_square() -> list[dict[str, float]]:
    """A 4 m square in Lambert-93, 6050 km north,
    where it keeps areas to within 1%, but not to within 0.5%."""
    return [{"x": p["x"] + 700_000.0, "y": p["y"] + 6_050_000.0} for p in _SQUARE]


def test_a_larger_max_distortion_lets_through_a_polygon_that_the_default_fails() -> (
    None
):
    df = _rings([_lambert_93_square()], crs="EPSG:2154")

    with pytest.raises(ComputeError, match="lies outside the region"):
        _areas(geo.area, df)
    widened = partial(geo.area, distortion=geo.DistortionCheck(max_distortion=0.01))
    assert _areas(widened, df) == [16.0]


def test_checked_names_the_max_distortion_it_was_given() -> None:
    df = _rings([_lambert_93_square()], crs="EPSG:2154")
    narrowed = partial(geo.area, distortion=geo.DistortionCheck(max_distortion=0.004))

    with pytest.raises(ComputeError, match=r"distorts by at most 0\.4%"):
        _areas(narrowed, df)


@pytest.mark.parametrize("max_distortion", [math.nan, math.inf, 0.0, -0.01])
def test_a_max_distortion_that_is_not_finite_and_above_0_is_refused(
    max_distortion: float,
) -> None:
    with pytest.raises(ValueError, match="`max_distortion` must be finite and above 0"):
        geo.DistortionCheck(max_distortion=max_distortion)


def test_an_unknown_on_distorted_is_refused() -> None:
    with pytest.raises(ValueError, match="`on_distorted` must be one of"):
        geo.DistortionCheck(on_distorted="ignore")  # type: ignore[arg-type]


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("vertex", range(13))
def test_checked_checks_every_vertex_of_a_ring(axis: str, vertex: int) -> None:
    """A ring with one vertex outside the region, at every position in the ring."""
    circle = [
        {
            "x": 500_000.0 + 100.0 * math.cos(2 * math.pi * i / 12),
            "y": 5_000_000.0 + 100.0 * math.sin(2 * math.pi * i / 12),
        }
        for i in range(13)
    ]
    circle[vertex] = {**circle[vertex], axis: -10_000_000.0}
    if vertex in (0, 12):
        circle[0] = circle[12] = circle[vertex]
    df = _rings([circle], crs=_UTM_31N)

    with pytest.raises(ComputeError, match="lies outside the region"):
        _areas(geo.area, df)


@pytest.mark.parametrize("axis", ["x", "y"])
@pytest.mark.parametrize("vertex", [0, 11])
def test_checked_checks_both_ends_of_an_unclosed_ring(axis: str, vertex: int) -> None:
    """In a closed ring, the last vertex repeats the first, so only an unclosed one shows
    that the vertices at both ends are checked."""
    ring = [
        {
            "x": 500_000.0 + 100.0 * math.cos(2 * math.pi * i / 12),
            "y": 5_000_000.0 + 100.0 * math.sin(2 * math.pi * i / 12),
        }
        for i in range(12)
    ]
    ring[vertex] = {**ring[vertex], axis: -10_000_000.0}
    df = _relabelled([ring], crs=_UTM_31N)

    with pytest.raises(ComputeError, match="lies outside the region"):
        _areas(geo.area, df)


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
@pytest.mark.parametrize("axis", ["x", "y"])
def test_checked_lets_a_non_finite_coordinate_through(axis: str, value: float) -> None:
    """A NaN or infinite coordinate is not outside the region, so it comes out in the area."""
    broken = _utm_square()
    broken[1] = {**broken[1], axis: value}
    df = _polygons([[broken], [_utm_square()]], crs=_UTM_31N)

    got = _areas(geo.area, df)

    assert got[0] is not None
    assert not math.isfinite(got[0])
    assert got[1] == 16.0


def test_checked_still_fails_the_finite_axis_of_an_infinite_coordinate() -> None:
    broken = _utm_square()
    broken[1] = {"x": math.inf, "y": -10_000_000.0}
    df = _rings([broken], crs=_UTM_31N)

    with pytest.raises(
        ComputeError, match=r"\(inf, -10000000\) lies outside the region"
    ):
        _areas(geo.area, df)


def test_planar_lines_up_across_chunks_and_slices() -> None:
    hole = [
        {"x": 1.0, "y": 1.0},
        {"x": 2.0, "y": 1.0},
        {"x": 2.0, "y": 2.0},
        {"x": 1.0, "y": 1.0},
    ]
    polygons = pl.concat(
        [_rings([_SQUARE]), _rings([_SQUARE, hole]), _rings([_DEGREE_SQUARE])],
        rechunk=False,
    )
    multis = pl.concat(
        [
            _multipolygons([[[_SQUARE]], None]),
            _multipolygons([[[_DEGREE_SQUARE], [_SQUARE, hole]]]),
        ],
        rechunk=False,
    )

    planar = _area_by("planar")
    assert _areas(planar, polygons.slice(1)) == [15.5, 1.0]
    assert _areas(planar, multis.slice(1), "multipolygon") == [None, 16.5]


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
@pytest.mark.parametrize("distance_method", ["auto", "planar", "geodesic"])
def test_only_polygons_are_accepted_while_resolving_the_schema(
    distance_method: DistanceMethod,
    crs: str | None,
    coords: pl.DataFrame,
    line_coords: pl.DataFrame,
    ring_coords: pl.DataFrame,
) -> None:
    """Points and linestrings, and their multi forms, enclose nothing:
    not even a closed linestring, which is a curve rather than a ring."""
    if distance_method == "geodesic" and crs is None:
        pytest.skip("refused for having no CRS instead")
    fn = _area_by(distance_method)
    point = _declaring(coords.select(XY.point()), PointXY, crs)
    line = _declaring(XY.lines(line_coords), LineStringXY, crs)
    multipoint = _declaring(XY.multipoints(line_coords), MultiPointXY, crs)
    multiline = _declaring(XY.multilinestrings(ring_coords), MultiLineStringXY, crs)

    for df, name in (
        (point, "point"),
        (line, "linestring"),
        (multipoint, "multipoint"),
        (multiline, "multilinestring"),
    ):
        lf = df.lazy().select(fn(df.columns[0]))
        with pytest.raises(TypeError, match=f"does not accept a `geoarrow.{name}`"):
            lf.collect_schema()


def _non_polygons(
    crs: str | None,
    coords: pl.DataFrame,
    line_coords: pl.DataFrame,
    ring_coords: pl.DataFrame,
) -> list[pl.DataFrame]:
    """A point, linestring, multipoint and multilinestring column, each with a null."""
    columns = [
        (coords.select(XY.point()), PointXY),
        (XY.lines(line_coords), LineStringXY),
        (XY.multipoints(line_coords), MultiPointXY),
        (XY.multilinestrings(ring_coords), MultiLineStringXY),
    ]
    out = []
    for df, dtype in columns:
        declared = _declaring(df, dtype, crs)
        out.append(pl.concat([declared, declared.clear(1)]))
    return out


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
@pytest.mark.parametrize("distance_method", ["auto", "planar", "geodesic"])
def test_with_allow_non_polygons_they_enclose_nothing(
    distance_method: DistanceMethod,
    crs: str | None,
    coords: pl.DataFrame,
    line_coords: pl.DataFrame,
    ring_coords: pl.DataFrame,
) -> None:
    if distance_method == "geodesic" and crs is None:
        pytest.skip("refused for having no CRS instead")
    fn = _area_by(distance_method)

    for df in _non_polygons(crs, coords, line_coords, ring_coords):
        (name,) = df.columns
        got = df.select(fn(name, allow_non_polygons=True)).to_series()

        assert got.dtype == pl.Float64
        assert got.to_list() == [0.0] * (len(df) - 1) + [None]


def test_with_allow_non_polygons_geodesic_still_needs_a_crs(
    line_coords: pl.DataFrame,
) -> None:
    lf = XY.lines(line_coords).lazy()

    with pytest.raises(TypeError, match="declares none"):
        lf.select(
            geo.area("line", distance_method="geodesic", allow_non_polygons=True)
        ).collect_schema()


def test_allow_non_polygons_leaves_polygons_alone(planar_area: Area) -> None:
    df = _rings([_SQUARE])

    assert df.select(planar_area("polygon", allow_non_polygons=True)).equals(
        df.select(planar_area("polygon"))
    )


@pytest.mark.parametrize("distance_method", ["auto", "planar"])
def test_the_namespace_passes_allow_non_polygons_on(
    distance_method: DistanceMethod, line_coords: pl.DataFrame
) -> None:
    df = XY.lines(line_coords)
    kwargs = {"distance_method": distance_method, "allow_non_polygons": True}

    assert df.select(pl.col("line").geo.area(**kwargs)).equals(
        df.select(geo.area("line", **kwargs))
    )


def test_an_unknown_distance_method_is_refused() -> None:
    with pytest.raises(ValueError, match="`distance_method` must be one of"):
        geo.area("polygon", distance_method="Geodesic")  # type: ignore[arg-type]


def test_a_distortion_string_is_refused() -> None:
    with pytest.raises(
        TypeError, match="`distortion` must be a `DistortionCheck` or None"
    ):
        geo.area("polygon", distortion="error")  # type: ignore[arg-type]


def test_the_namespace_passes_distortion_on() -> None:
    df = _rings([_utm_square(x=2_500_000.0)], crs=_UTM_31N)

    out = df.select(pl.col("polygon").geo.area(distortion=None))

    assert out.to_series().to_list() == [16.0]


def test_the_namespace_passes_on_out_of_bounds_and_crs_bounds_on() -> None:
    df = _rings([_EAST_OF_THE_ANTIMERIDIAN], crs=WGS84)
    kwargs = {"on_out_of_bounds": "null", "crs_bounds": "crs"}

    assert df.select(pl.col("polygon").geo.area(**kwargs)).equals(
        df.select(geo.area("polygon", **kwargs))
    )
    assert df.select(geo.area("polygon", **kwargs)).item() is None


def test_an_unknown_on_out_of_bounds_is_refused() -> None:
    with pytest.raises(ValueError, match="`on_out_of_bounds` must be one of"):
        geo.area("polygon", on_out_of_bounds="raise")  # type: ignore[arg-type]


def test_an_unknown_crs_bounds_is_refused() -> None:
    with pytest.raises(ValueError, match="`crs_bounds` must be one of"):
        geo.area("polygon", crs_bounds="wrapped")  # type: ignore[arg-type]
