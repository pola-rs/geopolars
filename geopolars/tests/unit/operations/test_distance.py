"""How far apart two points are: on the plane without a CRS or in a projected one,
along the ellipsoid in any other."""

from __future__ import annotations

import math
from typing import Literal

import polars as pl
import pytest
from polars.exceptions import ComputeError
from polars.testing import assert_series_equal

import geopolars as geo
from geopolars._typing import DistanceMethod
from geopolars.datatypes import PointType, PointXY
from tests.unit.conftest import XY, Dimension

WGS84 = "EPSG:4326"
# With heights above the ellipsoid in metres, so z can be measured.
WGS84_HEIGHTS = "EPSG:4326+3855"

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
    df: pl.DataFrame, distance_method: DistanceMethod = "auto"
) -> list[float | None]:
    return (
        df.select(geo.distance("a", "b", distance_method=distance_method))
        .to_series()
        .to_list()
    )


def test_without_a_crs_it_is_pythagoras() -> None:
    df = _pairs([(0.0, 0.0), (1.0, 1.0)], [(3.0, 4.0), (1.0, 1.0)])

    assert _distances(df) == [5.0, 0.0]


def test_without_a_crs_infinity_is_inf_unless_both_share_it() -> None:
    inf = math.inf
    df = _pairs(
        [(inf, 0.0), (inf, 0.0), (inf, 0.0)], [(0.0, 0.0), (-inf, 0.0), (inf, 0.0)]
    )

    distances = _distances(df)

    assert distances[:2] == [inf, inf]
    assert math.isnan(distances[2])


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


def test_with_a_crs_straight_up_is_the_difference_in_height() -> None:
    df = _heights((*NEW_YORK, 10.0), (*NEW_YORK, 110.0), crs=WGS84_HEIGHTS)

    assert _distances(df) == pytest.approx([100.0])


# New York Long Island, in US survey feet.
NY_FEET = "EPSG:2263"
# With NAVD88 heights in US survey feet too.
NY_FEET_HEIGHTS = "EPSG:2263+6360"


def test_with_a_crs_in_feet_the_distance_is_in_feet() -> None:
    # 3000 by 4000 feet on the grid; the ellipsoid differs from the grid
    # by the projection's scale factor, well under a part in ten thousand here.
    df = _pairs([(984_000.0, 200_000.0)], [(987_000.0, 204_000.0)], crs=NY_FEET)

    assert _distances(df, "geodesic") == pytest.approx([5000.0], rel=1e-4)


def test_with_a_crs_in_feet_the_height_is_in_feet() -> None:
    df = _heights(
        (984_000.0, 200_000.0, 0.0), (984_000.0, 200_000.0, 1000.0), NY_FEET_HEIGHTS
    )

    assert _distances(df, "geodesic") == pytest.approx([1000.0])


@pytest.mark.parametrize(
    ("crs", "flat"),
    [(None, 5.0), (WGS84_HEIGHTS, None)],
    ids=["planar", "geodesic"],
)
def test_without_include_z_the_height_is_left_out(
    crs: str | None, flat: float | None
) -> None:
    a, b = (0.0, 0.0), (3.0, 4.0)
    # High enough to show next to a geodesic of hundreds of kilometres.
    df = _heights((*a, 0.0), (*b, 100_000.0), crs=crs)
    if flat is None:
        (flat,) = _distances(_pairs([a], [b], crs=crs))
    one = df["b"]

    for got in [
        df.select(geo.distance("a", "b", include_z=False)),
        df.select(geo.distance("a", one, include_z=False)),
        df.select(geo.distance(one, "a", include_z=False)),
        df.select(geo.col("a").geo.distance("b", include_z=False)),
    ]:
        assert got.to_series().to_list() == pytest.approx([flat])
    assert _distances(df) != pytest.approx([flat])


def test_without_include_z_a_point_without_z_is_measured_the_same() -> None:
    df = pl.DataFrame({"i": [0]}).select(
        geo.point(pl.lit(0.0), pl.lit(0.0)).alias("a"),
        geo.point(pl.lit(3.0), pl.lit(4.0), pl.lit(12.0)).alias("b"),
    )

    got = df.select(geo.distance("a", "b", include_z=False)).to_series()

    assert got.to_list() == _distances(df) == [5.0]


def test_with_a_crs_in_feet_the_height_is_added_to_the_geodesic() -> None:
    a, b = (984_000.0, 200_000.0), (987_000.0, 204_000.0)
    df = _heights((*a, 0.0), (*b, 12_000.0), NY_FEET_HEIGHTS)
    (flat,) = _distances(_pairs([a], [b], crs=NY_FEET), "geodesic")

    (got,) = _distances(df, "geodesic")

    assert got == pytest.approx(math.hypot(flat, 12_000.0))


def test_with_a_crs_the_height_is_added_to_the_geodesic() -> None:
    climb = 10_000.0
    df = _heights((*NEW_YORK, 0.0), (*LONDON, climb), crs=WGS84_HEIGHTS)
    (flat,) = _distances(_pairs([NEW_YORK], [LONDON], crs=WGS84))

    (got,) = _distances(df)

    assert got == pytest.approx(math.hypot(flat, climb))


# One US survey foot, in metres.
US_FOOT = 1200 / 3937


@pytest.mark.parametrize("distance_method", ["geodesic", "planar"])
def test_heights_in_metres_are_measured_in_the_feet_of_x_and_y(
    distance_method: DistanceMethod,
) -> None:
    """NAVD88 heights in metres, on a plane in US survey feet."""
    df = _heights(
        (984_000.0, 200_000.0, 0.0), (984_000.0, 200_000.0, 1000.0), "EPSG:2263+5703"
    )

    assert _distances(df, distance_method) == pytest.approx([1000.0 / US_FOOT])


@pytest.mark.parametrize("crs", [WGS84, NY_FEET])
@pytest.mark.parametrize("distance_method", ["auto", "geodesic", "planar"])
def test_z_in_a_crs_without_a_vertical_unit_is_refused_while_resolving_the_schema(
    crs: str, distance_method: DistanceMethod
) -> None:
    lf = _heights((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), crs).lazy()

    with pytest.raises(ComputeError, match="declares no vertical unit"):
        lf.select(
            geo.distance("a", "b", distance_method=distance_method)
        ).collect_schema()


def test_without_include_z_a_crs_without_a_vertical_unit_is_measured() -> None:
    df = _heights((*NEW_YORK, 0.0), (*LONDON, 10_000.0), crs=WGS84)

    got = df.select(geo.distance("a", "b", include_z=False)).to_series().to_list()

    assert got == pytest.approx([NEW_YORK_TO_LONDON])


@pytest.mark.parametrize("crs", ["EPSG:4979", WGS84_HEIGHTS])
def test_z_on_the_plane_of_degrees_is_refused_while_resolving_the_schema(
    crs: str,
) -> None:
    lf = _heights((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), crs).lazy()
    distance = geo.distance("a", "b", distance_method="planar")

    with pytest.raises(ComputeError, match="to x/y in degrees"):
        lf.select(distance).collect_schema()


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


def test_auto_measures_a_projected_crs_on_the_plane() -> None:
    amsterdam, utrecht = (4.9041, 52.3676), (5.1214, 52.0907)
    rd = _pairs([amsterdam], [utrecht], crs="EPSG:4289").select(
        geo.to_crs(pl.all(), "EPSG:28992")
    )

    assert _distances(rd) == _distances(rd, "planar")
    assert _distances(rd) != _distances(rd, "geodesic")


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


def test_planar_ignores_the_crs() -> None:
    df = _pairs([(0.0, 0.0)], [(3.0, 4.0)], crs=WGS84)

    out = (
        df.select(geo.distance("a", "b", distance_method="planar"))
        .to_series()
        .to_list()
    )

    assert out == [5.0]


def test_geodesic_without_a_crs_is_refused() -> None:
    lf = _pairs([NEW_YORK], [LONDON]).lazy()

    with pytest.raises(TypeError, match="neither point declares one"):
        lf.select(geo.distance("a", "b", distance_method="geodesic")).collect_schema()


def test_an_unknown_distance_method_is_refused() -> None:
    with pytest.raises(ValueError, match="`distance_method` must be one of"):
        geo.distance("a", "b", distance_method="Geodesic")  # type: ignore[arg-type]


UNREPROJECTABLE = (1e30, 1e30)


def _failing_pairs() -> pl.DataFrame:
    return _pairs(
        [UNREPROJECTABLE, (500_000.0, 0.0), None],
        [(500_000.0, 0.0)] * 3,
        crs="EPSG:32631",
    )


def test_a_row_that_fails_raises_by_default() -> None:
    df = _failing_pairs()

    with pytest.raises(ComputeError, match="failed to reproject"):
        df.select(geo.distance("a", "b", distance_method="geodesic"))


def test_a_row_that_fails_is_null_with_on_row_error_null() -> None:
    df = _failing_pairs()
    one = df["b"].head(1)

    for b in ["b", one]:
        got = df.select(
            geo.distance("a", b, distance_method="geodesic", on_row_error="null")
        ).to_series()
        assert got.to_list() == [None, 0.0, None]
    namespace = df.select(
        geo.col("a").geo.distance("b", distance_method="geodesic", on_row_error="null")
    ).to_series()
    assert namespace.to_list() == [None, 0.0, None]


def test_a_single_point_that_fails_makes_every_row_null() -> None:
    df = _failing_pairs()
    one = df["a"].head(1)

    with pytest.raises(ComputeError, match="failed to reproject"):
        df.select(geo.distance(one, "b", distance_method="geodesic"))
    got = df.select(
        geo.distance(one, "b", distance_method="geodesic", on_row_error="null")
    ).to_series()
    assert got.to_list() == [None, None, None]


def test_planar_never_fails_a_row() -> None:
    df = _failing_pairs()

    assert_series_equal(
        df.select(geo.distance("a", "b", on_row_error="null")).to_series(),
        df.select(geo.distance("a", "b")).to_series(),
    )


def test_an_unknown_on_row_error_is_refused() -> None:
    with pytest.raises(ValueError, match="`on_row_error` must be one of"):
        geo.distance("a", "b", on_row_error="bogus")  # type: ignore[arg-type]


OUTSIDE = (0.0, 91.0)


def _outside_pairs() -> pl.DataFrame:
    """In WGS84: a point north of the pole, a fine one, and a null, each against (0, 0)."""
    return _pairs([OUTSIDE, (0.0, 1.0), None], [(0.0, 0.0)] * 3, crs=WGS84)


def test_a_geodesic_point_outside_the_bounds_raises_by_default() -> None:
    with pytest.raises(ComputeError, match=r"\(0, 91\) lies outside the bounds"):
        _distances(_outside_pairs())


@pytest.mark.parametrize("distance_method", ["geodesic", "planar"])
def test_on_out_of_bounds_null_nulls_the_row(distance_method: DistanceMethod) -> None:
    df = _outside_pairs()
    one = df["b"].head(1)

    for b in ["b", one]:
        got = df.select(
            geo.distance(
                "a", b, distance_method=distance_method, on_out_of_bounds="null"
            )
        ).to_series()
        assert got[0] is None
        assert got[1] == pytest.approx(
            1.0 if distance_method == "planar" else 110_574.0, rel=1e-3
        )
        assert got[2] is None


def test_on_out_of_bounds_ignore_measures_the_row() -> None:
    df = _outside_pairs()
    got = df.select(geo.distance("a", "b", on_out_of_bounds="ignore")).to_series()

    assert got.null_count() == 1
    assert got[0] is not None


def test_planar_checks_no_bounds_unless_asked() -> None:
    df = _outside_pairs()

    assert _distances(df, "planar")[0] == 91.0
    with pytest.raises(ComputeError, match="lies outside the bounds"):
        df.select(
            geo.distance("a", "b", distance_method="planar", on_out_of_bounds="error")
        )


def test_a_single_point_outside_the_bounds_fails_every_row() -> None:
    df = _outside_pairs()
    one = df["a"].head(1)

    with pytest.raises(ComputeError, match="lies outside the bounds"):
        df.select(geo.distance(one, "b"))
    got = df.select(geo.distance(one, "b", on_out_of_bounds="null")).to_series()
    assert got.to_list() == [None, None, None]


def test_by_default_longitudes_up_to_a_full_turn_are_within_the_bounds() -> None:
    df = _pairs([(200.0, 0.0)], [(0.0, 0.0)], crs=WGS84)

    assert _distances(df)[0] is not None
    got = df.select(
        geo.distance("a", "b", crs_bounds="crs", on_out_of_bounds="null")
    ).to_series()
    assert got.to_list() == [None]


def test_on_out_of_bounds_goes_through_the_namespace() -> None:
    df = _outside_pairs()
    got = df.select(
        geo.col("a").geo.distance("b", on_out_of_bounds="null", crs_bounds="crs")
    ).to_series()

    assert got.null_count() == 2


@pytest.mark.parametrize("argument", ["on_out_of_bounds", "crs_bounds"])
def test_an_unknown_bounds_option_is_refused(argument: str) -> None:
    with pytest.raises(ValueError, match=f"`{argument}` must be one of"):
        geo.distance("a", "b", **{argument: "bogus"})  # type: ignore[arg-type]


def test_points_in_different_crss_are_refused_while_resolving_the_schema() -> None:
    a = _pairs([NEW_YORK], [LONDON], crs=WGS84)
    lf = a.lazy().select(geo.distance("a", geo.to_crs("b", "EPSG:3857")))

    with pytest.raises(ValueError, match="the points declare different CRSs"):
        lf.collect_schema()


@pytest.mark.parametrize(
    "crs",
    [WGS84, "EPSG:3857", "EPSG:999999"],
    ids=["geographic", "projected", "unknown"],
)
@pytest.mark.parametrize("distance_method", ["auto", "geodesic"])
def test_points_in_different_crss_are_refused_before_their_crs_is_judged(
    crs: str, distance_method: DistanceMethod
) -> None:
    """Whichever CRS `a` has, the mismatch is what is reported.
    PROJ does not know the code of `"unknown"`, so judging it to pick the method would fail first.
    """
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

    assert _distances(df, "planar") == [5.0]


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
        df.select(geo.col("a").geo.distance("b", distance_method=method)).to_series(),
        df.select(geo.distance("a", "b", distance_method=method)).to_series(),
    )
