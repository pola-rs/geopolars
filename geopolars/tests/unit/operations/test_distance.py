"""How far apart two points are: on the plane without a CRS,
or where a projected CRS keeps distances, and along the ellipsoid elsewhere."""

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
from geopolars._typing import DistanceMethod, Distortion
from geopolars.datatypes import PointType, PointXY
from tests.unit.conftest import EQUATORIAL_MERCATOR_WKT2, XY, Dimension

WGS84 = "EPSG:4326"

# The example from the `geo` crate's `Geodesic` docs, in metres.
NEW_YORK = (-74.006, 40.7128)
LONDON = (-0.1278, 51.5074)
NEW_YORK_TO_LONDON = 5_585_234.0


def _pairs(
    a: list[tuple[float, float] | None],
    b: list[tuple[float, float] | None],
    crs: str | None = None,
) -> pl.DataFrame:
    """Two XY point columns, `a` and `b`, with a null point where it says `None`."""
    xy = pl.Struct({"x": pl.Float64, "y": pl.Float64})

    def column(points: list[tuple[float, float] | None]) -> pl.Series:
        rows = [None if p is None else {"x": p[0], "y": p[1]} for p in points]
        return pl.Series(rows, dtype=xy).ext.to(PointXY(crs=crs))

    return pl.DataFrame({"a": column(a), "b": column(b)})


def _distances(
    df: pl.DataFrame,
    distance_method: DistanceMethod = "auto",
    distortion: Distortion = "error",
) -> list[float | None]:
    return (
        df.select(
            geo.distance(
                "a", "b", distance_method=distance_method, distortion=distortion
            )
        )
        .to_series()
        .to_list()
    )


def test_without_a_crs_it_is_pythagoras() -> None:
    df = _pairs([(0.0, 0.0), (1.0, 1.0)], [(3.0, 4.0), (1.0, 1.0)])

    assert _distances(df) == [5.0, 0.0]


def test_negative_offsets_measure_the_same() -> None:
    df = _pairs([(0.0, 0.0), (-1.0, 2.0)], [(3.0, 4.0), (5.0, -6.0)])

    assert _distances(df) == [5.0, 10.0]


def test_without_a_crs_lon_lat_comes_out_in_degrees() -> None:
    """Naive on purpose: a degree of longitude is counted as long as one of
    latitude, wherever on the globe it is."""
    df = _pairs([NEW_YORK], [LONDON])

    (got,) = _distances(df)

    assert got == pytest.approx(math.hypot(73.8782, 10.7946))


def test_against_a_point_without_z_the_height_is_left_out(
    coords: pl.DataFrame, dimension: Dimension
) -> None:
    df = coords.select(dimension.point())
    origin = pl.select(geo.point(pl.lit(0.0), pl.lit(0.0)).alias("origin"))

    got = df.select(geo.distance("point", origin["origin"])).to_series().to_list()

    assert got == pytest.approx([math.hypot(1.0, 3.0), math.hypot(2.5, 4.5), 0.0])


def test_between_two_points_with_z_the_height_counts(
    coords: pl.DataFrame, dimension: Dimension
) -> None:
    """`m` is a measure, not a position, so it never counts."""
    df = coords.select(dimension.point())
    zeros = pl.DataFrame({axis: [0.0] for axis in ("x", "y", "z", "m")})
    origin = zeros.select(dimension.point())["point"]

    got = df.select(geo.distance("point", origin)).to_series().to_list()

    z = (10.0, 20.0, 0.0) if dimension.has_z else (0.0, 0.0, 0.0)
    expected = [
        math.hypot(1.0, 3.0, z[0]),
        math.hypot(2.5, 4.5, z[1]),
        0.0,
    ]
    assert got == pytest.approx(expected)


def _heights(
    a: tuple[float, float, float], b: tuple[float, float, float], crs: str | None
) -> pl.DataFrame:
    """One pair of XYZ points, `a` and `b`."""
    return pl.DataFrame({"i": [0]}).select(
        geo.point(*map(pl.lit, a), crs=crs).alias("a"),
        geo.point(*map(pl.lit, b), crs=crs).alias("b"),
    )


def test_without_a_crs_z_is_pythagoras_in_space() -> None:
    df = _heights((0.0, 0.0, 0.0), (3.0, 4.0, 12.0), crs=None)

    assert _distances(df) == [13.0]


@pytest.mark.parametrize(
    ("crs", "distance_method"),
    [(None, "planar"), ("EPSG:32631", "auto")],
    ids=["planar", "auto"],
)
def test_the_height_of_every_row_counts_when_measured_all_at_once(
    crs: str | None, distance_method: DistanceMethod
) -> None:
    """Each row its own height, so that a row taking another's would show."""
    first = _heights(
        (500_000.0, 5_000_000.0, 0.0), (503_000.0, 5_004_000.0, 12_000.0), crs
    )
    second = _heights((500_000.0, 5_000_000.0, 7.0), (500_000.0, 5_000_000.0, 7.0), crs)
    df = pl.concat([first, second], rechunk=True)

    assert _distances(df, distance_method) == [13_000.0, 0.0]


def test_with_a_crs_straight_up_is_the_difference_in_height() -> None:
    df = _heights((*NEW_YORK, 10.0), (*NEW_YORK, 110.0), crs=WGS84)

    assert _distances(df) == pytest.approx([100.0])


# New York Long Island, in US survey feet.
NY_FEET = "EPSG:2263"


def test_with_a_crs_in_feet_the_distance_is_in_feet() -> None:
    # 3000 by 4000 feet on the grid; the ellipsoid differs from the grid
    # by the projection's scale factor, well under a part in ten thousand here.
    df = _pairs([(984_000.0, 200_000.0)], [(987_000.0, 204_000.0)], crs=NY_FEET)

    assert _distances(df, "geodesic") == pytest.approx([5000.0], rel=1e-4)


def test_with_a_crs_in_feet_the_height_is_in_feet() -> None:
    df = _heights((984_000.0, 200_000.0, 0.0), (984_000.0, 200_000.0, 1000.0), NY_FEET)

    assert _distances(df, "geodesic") == pytest.approx([1000.0])


def test_with_a_crs_in_feet_the_height_is_added_to_the_geodesic() -> None:
    a, b = (984_000.0, 200_000.0), (987_000.0, 204_000.0)
    df = _heights((*a, 0.0), (*b, 12_000.0), NY_FEET)
    (flat,) = _distances(_pairs([a], [b], crs=NY_FEET), "geodesic")

    (got,) = _distances(df, "geodesic")

    assert got == pytest.approx(math.hypot(flat, 12_000.0))


def test_with_a_crs_the_height_is_added_to_the_geodesic() -> None:
    climb = 10_000.0
    df = _heights((*NEW_YORK, 0.0), (*LONDON, climb), crs=WGS84)
    (flat,) = _distances(_pairs([NEW_YORK], [LONDON], crs=WGS84))

    (got,) = _distances(df)

    assert got == pytest.approx(math.hypot(flat, climb))


def test_the_order_of_the_points_does_not_matter() -> None:
    df = _pairs([(1.0, 2.0), NEW_YORK], [(4.0, 6.0), LONDON])

    forward = df.select(geo.distance("a", "b")).to_series()
    backward = df.select(geo.distance("b", "a").alias("a")).to_series()

    assert_series_equal(forward, backward)


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_a_null_point_has_no_distance(crs: str | None) -> None:
    df = _pairs([(0.0, 0.0), None, None], [None, (3.0, 4.0), None], crs=crs)

    assert _distances(df) == [None, None, None]


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_a_single_point_is_measured_against_every_row(crs: str | None) -> None:
    df = _pairs([(0.0, 0.0), (3.0, 4.0)], [(0.0, 0.0), (0.0, 0.0)], crs=crs)
    one = df["b"].head(1)

    expected = df.select(geo.distance("a", "b")).to_series()

    assert_series_equal(df.select(geo.distance("a", one)).to_series(), expected)
    swapped = df.select(geo.distance(one, "a").alias("a")).to_series()
    assert_series_equal(swapped, expected)


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_against_a_single_null_point_everything_is_null(crs: str | None) -> None:
    df = _pairs([(0.0, 0.0), (3.0, 4.0)], [None, None], crs=crs)
    one = df["b"].head(1)

    assert df.select(geo.distance("a", one)).to_series().to_list() == [None, None]
    assert df.select(geo.distance(one, "a")).to_series().to_list() == [None, None]


def test_columns_chunked_differently_are_measured_row_by_row() -> None:
    df = _pairs(
        [(0.0, 0.0), (0.0, 0.0), (1.0, 1.0)], [(3.0, 4.0), (0.0, 1.0), (1.0, 1.0)]
    )
    a = pl.concat([df["a"].head(1), df["a"].tail(2)], rechunk=False)
    b = pl.concat([df["b"].head(2), df["b"].tail(1)], rechunk=False)

    assert _distances(pl.DataFrame({"a": a, "b": b})) == [5.0, 1.0, 0.0]


def test_with_a_crs_it_is_the_geodesic_in_meters() -> None:
    """On WGS 84, for EPSG:4326."""
    df = _pairs([NEW_YORK], [LONDON], crs=WGS84)

    (got,) = _distances(df)

    assert round(got) == NEW_YORK_TO_LONDON


def test_a_projected_crs_is_measured_on_its_own_ellipsoid() -> None:
    """The Dutch national grid is in metres already, but measured along the
    ellipsoid it gives the same distance as the same points in the lon/lat it
    projects from (Amersfoort, on Bessel 1841)."""
    amsterdam, utrecht = (4.9041, 52.3676), (5.1214, 52.0907)
    lonlat = _pairs([amsterdam], [utrecht], crs="EPSG:4289")
    rd = lonlat.select(geo.to_crs(pl.all(), "EPSG:28992"))

    (expected,) = _distances(lonlat)
    (got,) = _distances(rd, "geodesic")

    assert got == pytest.approx(expected, abs=1e-3)


def test_checked_measures_a_crs_made_for_measuring_on_the_plane() -> None:
    amsterdam, utrecht = (4.9041, 52.3676), (5.1214, 52.0907)
    rd = _pairs([amsterdam], [utrecht], crs="EPSG:4289").select(
        geo.to_crs(pl.all(), "EPSG:28992")
    )

    assert _distances(rd) == _distances(rd, "planar")
    assert _distances(rd) != _distances(rd, "geodesic")


@pytest.mark.parametrize(
    ("crs", "a", "b"),
    [
        # Planar, these would be 1.6 times too far apart at 52°N.
        ("EPSG:3857", (4.9041, 52.3676), (5.1214, 52.0907)),
        ("EPSG:3395", (4.9041, 52.3676), (5.1214, 52.0907)),
        # Accurate only in a ring around 71°S.
        ("EPSG:3031", (90.0, -71.0), (90.5, -71.0)),
        # Accurate only near its two standard parallels.
        ("EPSG:5070", (-100.0, 40.0), (-99.5, 40.0)),
        ("ESRI:54008", (0.0, 0.0), (0.01, 0.0)),
        # Equal-area, so `area` measures it on the plane, but distances only near its centre.
        ("EPSG:3035", (10.0, 52.0), (10.5, 52.0)),
    ],
    ids=[
        "web-mercator",
        "world-mercator",
        "polar",
        "conus-albers",
        "sinusoidal",
        "laea-europe",
    ],
)
def test_auto_measures_along_the_ellipsoid_where_the_crs_keeps_little_of_its_area_of_use_accurate(
    crs: str, a: tuple[float, float], b: tuple[float, float]
) -> None:
    df = _pairs([a], [b], crs=WGS84).select(geo.to_crs(pl.all(), crs))

    assert _distances(df) == _distances(df, "geodesic")
    assert _distances(df, "auto", "null") == _distances(df, "geodesic")


def test_auto_ignoring_distortion_measures_any_projected_crs_on_the_plane() -> None:
    mercator = _pairs([(4.9041, 52.3676)], [(5.1214, 52.0907)], crs=WGS84).select(
        geo.to_crs(pl.all(), "EPSG:3857")
    )

    assert _distances(mercator, "auto", "ignore") == _distances(mercator, "planar")
    assert _distances(mercator, "auto", "ignore") != _distances(mercator, "geodesic")


@pytest.mark.parametrize("distortion", ["error", "null", "ignore"])
def test_planar_checks_nothing_whatever_distortion_says(distortion: Distortion) -> None:
    """Over 2000 km east of the central meridian of UTM zone 31N, far outside its area of use."""
    df = _pairs(
        [(2_500_000.0, 5_000_000.0)], [(500_000.0, 5_000_000.0)], crs="EPSG:32631"
    )

    assert _distances(df, "planar", distortion) == [2_000_000.0]


@pytest.mark.parametrize("against_one", [False, True], ids=["pairwise", "against-one"])
@pytest.mark.parametrize("with_null", [False, True], ids=["all-valid", "with-a-null"])
def test_checked_refuses_a_point_outside_the_region(
    against_one: bool, with_null: bool
) -> None:
    """Over 2000 km east of the central meridian of UTM zone 31N, far outside its area of use.
    With a null, the points are measured one row at a time, and otherwise all at once.
    Against one point, the far one is among the many."""
    near, far = (500_000.0, 5_000_000.0), (2_500_000.0, 5_000_000.0)
    a = [far, None] if with_null else [far]
    df = _pairs(a, [near] * len(a), crs="EPSG:32631")
    other = df["b"].head(1) if against_one else "b"

    with pytest.raises(
        ComputeError, match=r"\(2500000, 5000000\) lies outside the region"
    ):
        df.select(geo.distance("a", other))


def test_checked_checks_the_single_point_too() -> None:
    df = _pairs(
        [(500_000.0, 5_000_000.0)] * 2,
        [(2_500_000.0, 5_000_000.0), (500_000.0, 5_100_000.0)],
        crs="EPSG:32631",
    )
    far = df["b"].head(1)

    with pytest.raises(ComputeError, match="lies outside the region"):
        df.select(geo.distance("a", far))


@pytest.mark.parametrize("against_one", [False, True], ids=["pairwise", "against-one"])
def test_checked_does_not_check_a_null_point(against_one: bool) -> None:
    """The null point keeps an x of 0 underneath, which lies far west of UTM zone 31N."""
    x = pa.array([0.0, 500_000.0])
    y = pa.array([5_000_000.0, 5_000_000.0])
    null_first = pa.array([True, False])
    storage = pa.StructArray.from_arrays([x, y], names=["x", "y"], mask=null_first)
    df = _pairs([None] * 2, [(500_000.0, 5_100_000.0)] * 2, crs="EPSG:32631")
    df = df.with_columns(pl.Series("a", storage).ext.to(PointXY(crs="EPSG:32631")))
    other = df["b"].head(1) if against_one else "b"

    # The check is done on the null slot too, so it must really hold the 0.
    x_field = df["a"].ext.storage().to_arrow().field("x")
    x_slots = pa.Array.from_buffers(
        pa.float64(), len(x_field), [None, x_field.buffers()[1]], offset=x_field.offset
    )
    assert x_slots.to_pylist() == [0.0, 500_000.0]
    assert df.select(geo.distance("a", other)).to_series().to_list() == [
        None,
        100_000.0,
    ]


@pytest.mark.parametrize(
    ("a", "b", "named"),
    [
        (
            [(500_000.0, 5_000_000.0), (500_000.0, 5_000_000.0), (2_600_000.0, 5e6)],
            [(500_000.0, 5_100_000.0), (2_500_000.0, 5e6), (500_000.0, 5_000_000.0)],
            r"\(2500000, 5000000\)",
        ),
        ([(2_600_000.0, 5e6)], [(2_500_000.0, 5e6)], r"\(2600000, 5000000\)"),
    ],
    ids=["first-row", "first-point"],
)
def test_checked_names_the_first_point_outside_the_region(
    a: list[tuple[float, float]], b: list[tuple[float, float]], named: str
) -> None:
    df = _pairs(a, b, crs="EPSG:32631")

    with pytest.raises(ComputeError, match=f"{named} lies outside the region"):
        _distances(df)


_EQUATORIAL_MERCATOR = EQUATORIAL_MERCATOR_WKT2


@pytest.mark.parametrize("against_one", [False, True], ids=["pairwise", "against-one"])
@pytest.mark.parametrize("with_null", [False, True], ids=["all-valid", "with-a-null"])
def test_checked_refuses_points_on_either_side_of_the_antimeridian(
    against_one: bool, with_null: bool
) -> None:
    """Both lie on the equator of World Mercator, inside its region,
    341° apart on the plane but only about 19° apart across the antimeridian."""
    west, east = (-19_000_000.0, 0.0), (19_000_000.0, 0.0)
    a = [west, None] if with_null else [west]
    df = _pairs(a, [east] * len(a), crs=_EQUATORIAL_MERCATOR)
    other = df["b"].head(1) if against_one else "b"

    def by(distance_method: DistanceMethod) -> list[float | None]:
        out = df.select(geo.distance("a", other, distance_method=distance_method))
        return out.to_series().to_list()

    with pytest.raises(
        ComputeError, match=r"\(-?19000000, 0\) and \(-?19000000, 0\) lie too far apart"
    ):
        by("auto")


def test_ignoring_distortion_measures_points_on_either_side_of_the_antimeridian() -> (
    None
):
    """As above, but straight across the plane."""
    df = _pairs([(-19_000_000.0, 0.0)], [(19_000_000.0, 0.0)], crs=_EQUATORIAL_MERCATOR)

    assert _distances(df, "auto", "ignore") == [38_000_000.0]


@pytest.mark.parametrize("distortion", ["error", "null"])
def test_planar_does_not_check_points_too_far_apart(distortion: Distortion) -> None:
    df = _pairs([(-19_000_000.0, 0.0)], [(19_000_000.0, 0.0)], crs=_EQUATORIAL_MERCATOR)

    assert _distances(df, "planar", distortion) == [38_000_000.0]


def test_checked_refuses_points_whose_geodesic_leaves_the_band() -> None:
    """At about 4.5°N in World Mercator, inside its region, but 170° apart:
    the geodesic between them bends far north of the band, so the plane is about 2% off."""
    df = _pairs(
        [(-9_500_000.0, 500_000.0)],
        [(9_500_000.0, 500_000.0)],
        crs=_EQUATORIAL_MERCATOR,
    )

    with pytest.raises(ComputeError, match="lie too far apart"):
        _distances(df)


@pytest.mark.parametrize("km", [40, 1_000])
def test_checked_measures_points_far_apart_along_the_equator_of_world_mercator(
    km: int,
) -> None:
    """On the equator, World Mercator keeps distances exactly, and the equator is itself a geodesic.
    Before the points were held to 0.4%, a pair on the edge of the band left no room to stray,
    which refused any two points further apart than about 37 km."""
    df = _pairs([(0.0, 0.0)], [(km * 1_000.0, 0.0)], crs=_EQUATORIAL_MERCATOR)

    assert _distances(df) == _distances(df, "planar") == [km * 1_000.0]
    assert _distances(df, "geodesic") == pytest.approx([km * 1_000.0], rel=1e-9)


def test_checked_holds_points_to_less_than_lines() -> None:
    """At about 5.4°N, World Mercator stretches lengths by 0.45%:
    within 0.5% for a line, but not within the 0.4% that leaves a distance room to stray."""
    df = _pairs([(0.0, 600_000.0)], [(1_000.0, 600_000.0)], crs=_EQUATORIAL_MERCATOR)

    with pytest.raises(
        ComputeError, match=r"\(0, 600000\) lies outside the region where .* distances"
    ):
        _distances(df)


def test_checked_measures_points_far_apart_in_a_utm_zone_on_the_plane() -> None:
    df = _pairs(
        [(500_000.0, 5_000_000.0)], [(500_000.0, 5_400_000.0)], crs="EPSG:32631"
    )

    assert _distances(df) == _distances(df, "planar") == [400_000.0]


def _distances_or_null(
    df: pl.DataFrame, other: str | pl.Series = "b"
) -> list[float | None]:
    out = df.select(geo.distance("a", other, on_row_error="null"))
    return out.to_series().to_list()


@pytest.mark.parametrize("against_one", [False, True], ids=["pairwise", "against-one"])
@pytest.mark.parametrize("with_null", [False, True], ids=["all-valid", "with-a-null"])
def test_checked_nulls_only_the_row_with_a_point_outside_the_region(
    against_one: bool, with_null: bool
) -> None:
    near, far = (500_000.0, 5_000_000.0), (2_500_000.0, 5_000_000.0)
    a = [far, (500_000.0, 5_100_000.0), *([None] if with_null else [])]
    df = _pairs(a, [near] * len(a), crs="EPSG:32631")
    other = df["b"].head(1) if against_one else "b"

    expected = [None, 100_000.0, *([None] if with_null else [])]
    assert _distances_or_null(df, other) == expected


def test_checked_nulls_only_the_row_with_points_too_far_apart() -> None:
    west, east = (-19_000_000.0, 0.0), (19_000_000.0, 0.0)
    df = _pairs([west, (0.0, 0.0)], [east, (1_000.0, 0.0)], crs=_EQUATORIAL_MERCATOR)

    assert _distances_or_null(df) == [None, 1_000.0]


def test_checked_nulls_every_row_when_the_single_point_lies_outside_the_region() -> (
    None
):
    df = _pairs(
        [(500_000.0, 5_000_000.0)] * 2,
        [(2_500_000.0, 5_000_000.0), (500_000.0, 5_100_000.0)],
        crs="EPSG:32631",
    )

    assert _distances_or_null(df, df["b"].head(1)) == [None, None]


def _distances_nulling_distortion(
    df: pl.DataFrame, other: str | pl.Series = "b"
) -> list[float | None]:
    out = df.select(geo.distance("a", other, distortion="null"))
    return out.to_series().to_list()


@pytest.mark.parametrize("against_one", [False, True], ids=["pairwise", "against-one"])
@pytest.mark.parametrize("with_null", [False, True], ids=["all-valid", "with-a-null"])
def test_distortion_null_nulls_only_the_row_with_a_point_outside_the_region(
    against_one: bool, with_null: bool
) -> None:
    near, far = (500_000.0, 5_000_000.0), (2_500_000.0, 5_000_000.0)
    a = [far, (500_000.0, 5_100_000.0), *([None] if with_null else [])]
    df = _pairs(a, [near] * len(a), crs="EPSG:32631")
    other = df["b"].head(1) if against_one else "b"

    expected = [None, 100_000.0, *([None] if with_null else [])]
    assert _distances_nulling_distortion(df, other) == expected


def test_distortion_null_nulls_only_the_row_with_points_too_far_apart() -> None:
    west, east = (-19_000_000.0, 0.0), (19_000_000.0, 0.0)
    df = _pairs([west, (0.0, 0.0)], [east, (1_000.0, 0.0)], crs=_EQUATORIAL_MERCATOR)

    assert _distances_nulling_distortion(df) == [None, 1_000.0]


def test_distortion_null_nulls_every_row_when_the_single_point_lies_outside_the_region() -> (
    None
):
    df = _pairs(
        [(500_000.0, 5_000_000.0)] * 2,
        [(2_500_000.0, 5_000_000.0), (500_000.0, 5_100_000.0)],
        crs="EPSG:32631",
    )

    assert _distances_nulling_distortion(df, df["b"].head(1)) == [None, None]


def test_checked_measures_a_chunk_without_a_point_outside_the_region_as_usual() -> None:
    near, far = (500_000.0, 5_000_000.0), (2_500_000.0, 5_000_000.0)
    clean = _pairs([(500_000.0, 5_100_000.0)], [near], crs="EPSG:32631")
    outside = _pairs([far, (500_000.0, 5_200_000.0)], [near] * 2, crs="EPSG:32631")
    df = pl.concat([clean, outside], rechunk=False)

    assert df.n_chunks() == 2
    assert _distances_or_null(df) == [100_000.0, None, 200_000.0]


@pytest.mark.parametrize("against_one", [False, True], ids=["pairwise", "against-one"])
def test_checked_lets_an_infinite_point_through(against_one: bool) -> None:
    """As a NaN, an infinite coordinate is not outside the region, so it comes out in the distance."""
    near = (500_000.0, 5_000_000.0)
    df = _pairs(
        [(math.inf, 5_000_000.0), (500_000.0, 5_100_000.0)],
        [near] * 2,
        crs="EPSG:32631",
    )
    other = df["b"].head(1) if against_one else "b"

    out = df.select(geo.distance("a", other))

    assert out.to_series().to_list() == [math.inf, 100_000.0]


def test_checked_lets_an_infinite_single_point_through() -> None:
    df = _pairs(
        [(500_000.0, 5_000_000.0), (500_000.0, 5_100_000.0)],
        [(math.inf, 5_000_000.0), (500_000.0, 5_000_000.0)],
        crs="EPSG:32631",
    )

    out = df.select(geo.distance("a", df["b"].head(1)))

    assert out.to_series().to_list() == [math.inf, math.inf]


@pytest.mark.parametrize("against_one", [False, True], ids=["pairwise", "against-one"])
def test_checked_does_not_hold_an_infinite_point_too_far_apart(
    against_one: bool,
) -> None:
    """World Mercator limits how far apart two points may lie, unlike a UTM zone."""
    df = _pairs(
        [(0.0, 0.0), (0.0, 0.0)],
        [(math.inf, 0.0), (1_000.0, 0.0)],
        crs=_EQUATORIAL_MERCATOR,
    )
    other = df["b"].head(1) if against_one else "b"

    out = df.select(geo.distance("a", other))

    expected = [math.inf, math.inf] if against_one else [math.inf, 1_000.0]
    assert out.to_series().to_list() == expected


def test_the_ellipsoid_is_the_one_the_crs_declares() -> None:
    """On a unit sphere, a quarter of the equator is a quarter turn long."""
    sphere = "+proj=longlat +R=1 +type=crs"
    df = _pairs([(0.0, 0.0), (0.0, 0.0)], [(90.0, 0.0), (0.0, 90.0)], crs=sphere)

    assert _distances(df) == pytest.approx([math.pi / 2, math.pi / 2])


def test_the_same_numbers_on_another_ellipsoid_are_another_distance() -> None:
    """Bessel 1841 is 740 m smaller than WGS 84 at the equator, which shortens
    the distance roughly in proportion. Only a sanity check on the size of the
    difference: the unit sphere above pins the ellipsoid down exactly."""
    wgs84 = _pairs([NEW_YORK], [LONDON], crs=WGS84)
    bessel = _pairs([NEW_YORK], [LONDON], crs="EPSG:4289")

    (on_wgs84,) = _distances(wgs84)
    (on_bessel,) = _distances(bessel)

    in_proportion = NEW_YORK_TO_LONDON * 739.845 / 6_378_137.0
    assert on_wgs84 - on_bessel == pytest.approx(in_proportion, rel=0.2)


def test_metadata_without_a_crs_is_still_planar() -> None:
    spherical = PointType.ext_from_params(
        "geoarrow.point", PointXY().ext_storage(), '{"edges":"spherical"}'
    )
    df = _pairs([(0.0, 0.0)], [(3.0, 4.0)]).select(
        pl.all().ext.storage().ext.to(spherical)
    )

    assert _distances(df) == [5.0]


@pytest.mark.parametrize("distortion", ["error", "null", "ignore"])
def test_planar_ignores_the_crs(distortion: Distortion) -> None:
    df = _pairs([(0.0, 0.0)], [(3.0, 4.0)], crs=WGS84)

    assert _distances(df, "planar", distortion) == [5.0]


def test_geodesic_without_a_crs_is_refused() -> None:
    lf = _pairs([NEW_YORK], [LONDON]).lazy()

    with pytest.raises(TypeError, match="neither point declares one"):
        lf.select(geo.distance("a", "b", distance_method="geodesic")).collect_schema()


def test_an_unknown_distance_method_is_refused() -> None:
    with pytest.raises(ValueError, match="`distance_method` must be one of"):
        geo.distance("a", "b", distance_method="Geodesic")  # type: ignore[arg-type]


def test_an_unknown_distortion_is_refused() -> None:
    with pytest.raises(ValueError, match="`distortion` must be one of"):
        geo.distance("a", "b", distortion="warn")  # type: ignore[arg-type]


def test_an_unknown_on_row_error_is_refused() -> None:
    with pytest.raises(ValueError, match="`on_row_error` must be one of"):
        geo.distance("a", "b", on_row_error="ignore")  # type: ignore[arg-type]


def test_points_in_different_crss_are_refused_while_resolving_the_schema() -> None:
    a = _pairs([NEW_YORK], [LONDON], crs=WGS84)
    lf = a.lazy().select(geo.distance("a", geo.to_crs("b", "EPSG:3857")))

    with pytest.raises(ValueError, match="the points declare different CRSs"):
        lf.collect_schema()


@pytest.mark.parametrize("crs", [WGS84, "EPSG:3857"], ids=["geographic", "distorted"])
@pytest.mark.parametrize("distance_method", ["auto", "geodesic"])
def test_points_in_different_crss_are_refused_before_their_crs_is_judged(
    crs: str, distance_method: DistanceMethod
) -> None:
    """Whichever CRS `a` has, the mismatch is what is reported."""
    lf = pl.LazyFrame(
        {
            "a": _pairs([(0.0, 0.0)], [(1.0, 1.0)], crs=crs)["a"],
            "b": _pairs([(0.0, 0.0)], [(1.0, 1.0)], crs="EPSG:32631")["b"],
        }
    ).select(geo.distance("a", "b", distance_method=distance_method))

    with pytest.raises(ValueError, match="the points declare different CRSs"):
        lf.collect_schema()


@pytest.mark.parametrize("distance_method", ["auto", "geodesic"])
def test_a_crs_on_only_the_second_point_is_refused(
    distance_method: DistanceMethod,
) -> None:
    lf = pl.LazyFrame(
        {
            "a": _pairs([(0.0, 0.0)], [(1.0, 1.0)])["a"],
            "b": _pairs([(0.0, 0.0)], [(1.0, 1.0)], crs="EPSG:3857")["b"],
        }
    ).select(geo.distance("a", "b", distance_method=distance_method))

    with pytest.raises(ValueError, match="only one of the points declares a CRS"):
        lf.collect_schema()


def test_a_crs_on_only_one_point_is_refused_while_resolving_the_schema() -> None:
    lf = pl.LazyFrame(
        {
            "a": _pairs([NEW_YORK], [LONDON], crs=WGS84)["a"],
            "b": _pairs([NEW_YORK], [LONDON])["b"],
        }
    ).select(geo.distance("a", "b"))

    with pytest.raises(ValueError, match="only one of the points declares a CRS"):
        lf.collect_schema()


@pytest.mark.parametrize("distance_method", ["auto", "geodesic"])
def test_a_crs_not_on_longitude_latitude_is_refused_while_resolving_the_schema(
    distance_method: DistanceMethod,
) -> None:
    """Earth-centred XYZ has no ellipsoid surface to measure a distance on."""
    lf = _pairs([NEW_YORK], [LONDON], crs="EPSG:4978").lazy()
    distance = geo.distance("a", "b", distance_method=distance_method)

    with pytest.raises(ComputeError, match="not defined on longitude/latitude"):
        lf.select(distance).collect_schema()


def test_a_crs_not_on_longitude_latitude_is_measured_on_the_plane_when_asked() -> None:
    df = _pairs([(0.0, 0.0)], [(3.0, 4.0)], crs="EPSG:4978")

    assert _distances(df, "planar", "ignore") == [5.0]


def test_only_points_are_measured(line_coords: pl.DataFrame) -> None:
    lf = XY.lines(line_coords).lazy().select(geo.distance("line", "line"))

    with pytest.raises(TypeError, match="between two `geoarrow.point` columns"):
        lf.collect_schema()


def test_rejects_a_non_geometry_while_resolving_the_schema() -> None:
    lf = pl.LazyFrame({"a": [1.0], "b": [2.0]}).select(geo.distance("a", "b"))

    with pytest.raises(TypeError, match="expected a `geoarrow.point`"):
        lf.collect_schema()


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
def test_the_result_is_named_after_the_first_point(crs: str | None) -> None:
    df = _pairs([(0.0, 0.0)], [(3.0, 4.0)], crs=crs)

    out = df.select(geo.distance("b", "a"))

    assert out.schema == pl.Schema({"b": pl.Float64})


@pytest.mark.parametrize("crs", [None, WGS84], ids=["planar", "geodesic"])
@pytest.mark.parametrize("method", ["auto", "planar"])
def test_the_namespace_matches_the_function(
    crs: str | None, method: Literal["auto", "planar"]
) -> None:
    df = _pairs([NEW_YORK, (0.0, 0.0)], [LONDON, (3.0, 4.0)], crs=crs)

    assert_series_equal(
        df.select(
            gpl.col("a").geo.distance("b", distance_method=method, distortion="ignore")
        ).to_series(),
        df.select(
            geo.distance("a", "b", distance_method=method, distortion="ignore")
        ).to_series(),
    )


def test_the_namespace_passes_on_row_error_on() -> None:
    """The first point lies far outside the region of UTM zone 31N."""
    df = _pairs(
        [(2_500_000.0, 5_000_000.0)], [(500_000.0, 5_000_000.0)], crs="EPSG:32631"
    )

    out = df.select(gpl.col("a").geo.distance("b", on_row_error="null"))

    assert out.to_series().to_list() == [None]
