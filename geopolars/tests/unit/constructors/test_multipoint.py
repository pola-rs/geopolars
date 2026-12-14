"""Building `geoarrow.multipoint` columns with `geopolars.multi_point`."""

from __future__ import annotations

import polars as pl
import pytest
from polars.exceptions import ComputeError
from polars.testing import assert_frame_equal

import geopolars as geo
from geopolars.datatypes import MultiPointXY, PointXY
from tests.unit.conftest import Dimension, multipoint_coordinates

# A list of bare coordinate structs: what a multipoint stores, before it is one.
_XY_POINTS = pl.List(pl.Struct({"x": pl.Float64, "y": pl.Float64}))

# One coordinate column per axis, grouped into one list per multipoint.
_XY_COORDS = {"lon": pl.List(pl.Float64), "lat": pl.List(pl.Float64)}


def test_the_points_decide_the_dtype(
    line_coords: pl.DataFrame, dimension: Dimension
) -> None:
    """A multipoint has the dimension of the points it is built from."""
    df = dimension.multipoints(line_coords)

    assert df.schema["multipoint"] == dimension.multipoint_dtype()


def test_accepts_bare_coordinate_structs() -> None:
    df = pl.DataFrame(
        {"points": [[{"x": 1.0, "y": 2.0}, {"x": 3.0, "y": 4.0}]]},
        schema={"points": _XY_POINTS},
    ).select(geo.multi_point("points").alias("multipoint"))

    assert df.schema["multipoint"] == MultiPointXY()
    assert_frame_equal(
        multipoint_coordinates(df), pl.DataFrame({"x": [1.0, 3.0], "y": [2.0, 4.0]})
    )


def test_the_same_points_build_a_multipoint_and_a_linestring(
    line_coords: pl.DataFrame, dimension: Dimension
) -> None:
    multipoints = dimension.multipoints(line_coords)
    lines = dimension.lines(line_coords)

    assert_frame_equal(
        multipoint_coordinates(multipoints),
        multipoint_coordinates(lines, "line"),
    )
    assert multipoints.schema["multipoint"] != lines.schema["line"]


def test_an_empty_list_is_an_empty_multipoint() -> None:
    """See https://geoarrow.org/format.html#empty-geometries"""
    df = pl.DataFrame({"points": [[]]}, schema={"points": _XY_POINTS}).select(
        geo.multi_point("points").alias("multipoint")
    )

    assert df.schema["multipoint"] == MultiPointXY()
    assert df["multipoint"].is_null().to_list() == [False]
    assert df.select(pl.col("multipoint").ext.storage().list.len())[
        "multipoint"
    ].to_list() == [0]


def test_a_single_point_is_a_valid_multipoint() -> None:
    df = pl.DataFrame(
        {"points": [[{"x": 1.0, "y": 2.0}]]}, schema={"points": _XY_POINTS}
    ).select(geo.multi_point("points").alias("multipoint"))

    assert df.schema["multipoint"] == MultiPointXY()
    assert df.schema["multipoint"] != PointXY()


def test_a_null_point_nulls_the_whole_multipoint() -> None:
    """GeoArrow allows nulls only at the outermost level,
    so a multipoint with a null point is a null multipoint.
    See https://geoarrow.org/format.html#missing-values-nulls"""
    df = pl.DataFrame(
        {
            "points": [
                [{"x": 1.0, "y": 2.0}, None],
                [{"x": 1.0, "y": 2.0}],
                None,
            ]
        },
        schema={"points": _XY_POINTS},
    ).select(geo.multi_point("points").alias("multipoint"))

    assert df["multipoint"].is_null().to_list() == [True, False, True]


def test_a_null_coordinate_nulls_the_whole_multipoint() -> None:
    """A null 'y' in nesting should null the multipoint."""
    df = pl.DataFrame(
        {"points": [[{"x": 1.0, "y": None}], [{"x": 1.0, "y": 2.0}]]},
        schema={"points": _XY_POINTS},
    ).select(geo.multi_point("points").alias("multipoint"))

    assert df["multipoint"].is_null().to_list() == [True, False]


def test_rejects_points_that_are_not_coordinates() -> None:
    df = pl.DataFrame({"points": [[1.0, 2.0]]})

    with pytest.raises(ComputeError, match="expected a list of"):
        df.select(geo.multi_point("points"))


def test_rejects_a_column_that_is_not_a_list() -> None:
    """A point column is a coordinate per row, not a multipoint per row."""
    df = pl.DataFrame({"x": [1.0], "y": [2.0]}).select(
        geo.point("x", "y").alias("point")
    )

    with pytest.raises(ComputeError, match="expected a list of"):
        df.select(geo.multi_point("point"))


def test_rejects_a_multipoint_column() -> None:
    """A multipoint of multipoints is not a multipoint;
    that nesting is a multilinestring."""
    df = pl.DataFrame(
        {"points": [[{"x": 1.0, "y": 2.0}]]}, schema={"points": _XY_POINTS}
    ).select(geo.multi_point("points").alias("multipoint"))

    with pytest.raises(ComputeError, match="expected a list of"):
        df.select(geo.multi_point("multipoint"))


def test_rejects_a_list_of_linestrings() -> None:
    lines = pl.DataFrame(
        {"vertices": [[{"x": 1.0, "y": 2.0}]]},
        schema={"vertices": pl.List(pl.Struct({"x": pl.Float64, "y": pl.Float64}))},
    ).select(geo.line_string("vertices").alias("line"))

    with pytest.raises(ComputeError, match="expected a list of `geoarrow.point`s"):
        lines.select(pl.col("line").implode().alias("parts")).select(
            geo.multi_point("parts")
        )


def test_rejects_bad_points_while_resolving_the_schema() -> None:
    """The dimension is read off the input's dtype,
    so points that are not coordinates are a schema error."""
    lf = pl.LazyFrame({"survey": ["north"]}).select(geo.multi_point("survey"))

    with pytest.raises(ComputeError, match="expected a list of"):
        lf.collect_schema()


def test_empty_frame_keeps_its_dtype() -> None:
    """A zero-row build still produces a multipoint column, not a bare list."""
    df = pl.DataFrame(schema={"points": _XY_POINTS}).select(
        geo.multi_point("points").alias("multipoint")
    )

    assert df.height == 0
    assert df.schema["multipoint"] == MultiPointXY()


def test_coordinate_columns_build_the_same_multipoints(
    line_coords: pl.DataFrame, dimension: Dimension
) -> None:
    assert_frame_equal(
        dimension.multipoints_from_coords(line_coords),
        dimension.multipoints(line_coords),
    )


def test_coordinate_columns_pair_up_by_position() -> None:
    """One point per position across the columns. A multipoint is unordered as
    a geometry, but the columns still have to be read in lockstep, or the x of
    one point lands on the y of another."""
    df = pl.DataFrame({"lon": [[1.0, 3.0]], "lat": [[2.0, 4.0]]}).select(
        geo.multi_point("lon", "lat").alias("multipoint")
    )

    assert_frame_equal(
        multipoint_coordinates(df), pl.DataFrame({"x": [1.0, 3.0], "y": [2.0, 4.0]})
    )


def test_coordinate_columns_are_cast_to_f64() -> None:
    """Coordinates are doubles. integer columns are widened rather than refused."""
    df = pl.DataFrame({"lon": [[1, 3]], "lat": [[2, 4]]}).select(
        geo.multi_point("lon", "lat").alias("multipoint")
    )

    assert df.schema["multipoint"] == MultiPointXY()
    assert_frame_equal(
        multipoint_coordinates(df), pl.DataFrame({"x": [1.0, 3.0], "y": [2.0, 4.0]})
    )


def test_an_empty_coordinate_list_is_an_empty_multipoint() -> None:
    df = pl.DataFrame({"lon": [[]], "lat": [[]]}, schema=_XY_COORDS).select(
        geo.multi_point("lon", "lat").alias("multipoint")
    )

    assert df["multipoint"].is_null().to_list() == [False]
    assert df.select(pl.col("multipoint").ext.storage().list.len())[
        "multipoint"
    ].to_list() == [0]


def test_a_null_coordinate_list_is_a_null_multipoint() -> None:
    """See https://geoarrow.org/format.html#missing-values-nulls"""
    df = pl.DataFrame(
        {"lon": [[1.0], None], "lat": [[2.0], None]}, schema=_XY_COORDS
    ).select(geo.multi_point("lon", "lat").alias("multipoint"))

    assert df["multipoint"].is_null().to_list() == [False, True]


def test_a_null_coordinate_nulls_the_whole_multipoint_of_coords() -> None:
    """See https://geoarrow.org/format.html#missing-values-nulls"""
    df = pl.DataFrame(
        {"lon": [[1.0, 3.0], [1.0]], "lat": [[2.0, None], [2.0]]}, schema=_XY_COORDS
    ).select(geo.multi_point("lon", "lat").alias("multipoint"))

    assert df["multipoint"].is_null().to_list() == [True, False]


@pytest.mark.parametrize(
    ("lon", "lat"),
    [
        # Different point counts: there is no multipoint the coordinates agree on.
        ([[1.0, 3.0]], [[2.0]]),
        # One null where the other is empty is the same disagreement.
        ([None], [[]]),
    ],
)
def test_rejects_coordinate_columns_that_nest_differently(
    lon: list[list[float] | None], lat: list[list[float] | None]
) -> None:
    df = pl.DataFrame({"lon": lon, "lat": lat}, schema=_XY_COORDS)

    with pytest.raises(ComputeError, match="do not nest the same way"):
        df.select(geo.multi_point("lon", "lat"))


def test_rejects_flat_coordinate_columns() -> None:
    """One coordinate per row is a point column.
    a multipoint needs them grouped."""
    lf = pl.LazyFrame({"lon": [1.0], "lat": [2.0]}).select(
        geo.multi_point("lon", "lat")
    )

    with pytest.raises(ComputeError, match="lists of f64, one per multipoint"):
        lf.collect_schema()


def test_rejects_coordinate_columns_that_are_not_numbers() -> None:
    lf = pl.LazyFrame({"lon": [["1.0"]], "lat": [["2.0"]]}).select(
        geo.multi_point("lon", "lat")
    )

    with pytest.raises(ComputeError, match="lists of f64"):
        lf.collect_schema()


def test_empty_frame_of_coordinates_keeps_its_dtype() -> None:
    df = pl.DataFrame(schema=_XY_COORDS).select(
        geo.multi_point("lon", "lat").alias("multipoint")
    )

    assert df.height == 0
    assert df.schema["multipoint"] == MultiPointXY()


def test_one_argument_dispatches_to_the_point_form() -> None:
    df = pl.DataFrame(
        {"points": [[{"x": 1.0, "y": 2.0}, {"x": 3.0, "y": 4.0}]]},
        schema={"points": _XY_POINTS},
    )

    assert_frame_equal(
        df.select(geo.multi_point("points")),
        df.select(geo.multi_point_from_points("points")),
    )


def test_coordinate_columns_dispatch_to_the_column_form() -> None:
    df = pl.DataFrame({"lon": [[1.0, 3.0]], "lat": [[2.0, 4.0]], "ele": [[5.0, 6.0]]})

    assert_frame_equal(
        df.select(geo.multi_point("lon", "lat", z="ele")),
        df.select(geo.multi_point_from_columns("lon", "lat", z="ele")),
    )
