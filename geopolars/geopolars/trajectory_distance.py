"""Trajectory distances between linestrings, forwarded to traj-dist-rs (B-tier)."""

from __future__ import annotations

from typing import TYPE_CHECKING

from polars.plugins import register_plugin_function

from geopolars._dispatch import ensure_same_crs, on_geometry_pair
from geopolars._docs import doc
from geopolars._typing import (
    OnRowError,
    TrajectoryDistanceAlgorithm,
    TrajectoryDistanceType,
)
from geopolars._utils import LIB, validate_one_of
from geopolars.datatypes import LineStringType

if TYPE_CHECKING:
    import polars as pl

    from geopolars._typing import IntoExprColumn
    from geopolars.datatypes import GeoArrowType


@doc(paired_with="paired with")
def trajectory_distance(
    a: IntoExprColumn,
    b: IntoExprColumn,
    *,
    algorithm: TrajectoryDistanceAlgorithm,
    distance_type: TrajectoryDistanceType,
    on_row_error: OnRowError = "raise",
) -> pl.Expr:
    """The distance between two linestring trajectories, row by row, as an `f64`.

    {validity_table_start}
    {requires_valid_geoarrow}  {unexpected_results_or_errors}
    {validity_table_end}

    Both sides have to be `linestring` columns; other geometry types are refused at plan time.
    All linestring dimensions are accepted; only x and y are measured, and z and m are ignored.
    The two sides do not have to have the same dimension: an XY linestring can be paired with an
    XYZ or XYZM one.
    {broadcast_single_geometry}
    {same_crs_pair}
    CRS pairing compares the declared CRS as written (declaration equality), not PROJ
    equivalence: for example `"EPSG:4326"` and its PROJJSON spelling are equivalent to PROJ but
    differ here, so they cannot be paired without normalizing both declarations or converting one
    side first.
    The output is a `Float64` named after the first input.

    `algorithm` selects the trajectory distance algorithm.
    Only `"dtw"` (Dynamic Time Warping) is implemented in this first version.
    The result is the cumulative DTW alignment cost over the vertices in stored order: it sums
    vertex-to-vertex distances along the optimal alignment, is not normalized by path length,
    and is neither the shortest distance between line segments nor a Fréchet distance. Adding
    or removing vertices (resampling) can therefore change the result.

    `distance_type` says how two vertices are measured:

    ===============  ===========================  ================
    `distance_type`  vertex distance              unit
    `"euclidean"`    Euclidean on stored x and y  coordinate units
    `"spherical"`    Haversine on a sphere        metres
    ===============  ===========================  ================

    `"euclidean"` measures the stored x and y on the plane.
    It accepts any CRS or none, and measures in the stored coordinate units:
    metres for a projected CRS in metres, or degrees for longitude/latitude.
    It is not geodesic and does not account for projection distortion or the ellipsoid.

    `"spherical"` expects x to be longitude and y to be latitude in degrees, and returns metres.
    It uses the Haversine formula on a sphere of radius 6,378,137 m; it is not an ellipsoidal
    geodesic, and it ignores the datum.
    Both inputs must declare a geographic longitude/latitude CRS whose x and y axes are both in
    degrees, such as `"EPSG:4326"`. Other geographic longitude/latitude degree CRSs are accepted.
    A CRS in grads (such as `"EPSG:4807"`), a projected CRS (such as `"EPSG:3857"`), no CRS, an
    unreadable or opaque-SRID CRS, and a CRS with different units on its axes are refused at plan
    time. `set_crs("EPSG:4326")` labels a column with no CRS, and
    `set_crs("EPSG:4326", force=True)` overwrites an existing unreadable or opaque-SRID
    declaration; use either only if the coordinates are independently known to actually be
    `EPSG:4326` (longitude/latitude in degrees alone is not enough), as they do not convert
    them. `to_crs("EPSG:4326")` converts coordinates from a readable source CRS into that CRS
    first. These all happen outside this expression.

    A null trajectory on either side gives a null result, even if the other side is invalid.
    {on_row_error}
    A non-null row raises when it is empty, has a NaN or infinite x or y, has a latitude outside
    [-90, 90] in spherical mode, or when a finite input overflows to a non-finite result.
    A one-point trajectory is valid for DTW, with a finite result except on such overflow.
    With `on_row_error="null"`, only failing non-null rows become null; valid rows are kept.

    No other algorithms, hyperparameters or distance matrices are available in this version.

    .. code-block:: python

        df.with_columns(
            geo.trajectory_distance(
                "route", "planned_route", algorithm="dtw", distance_type="euclidean"
            ).alias("distance")
        )
    """
    validate_one_of("algorithm", algorithm, TrajectoryDistanceAlgorithm)
    validate_one_of("distance_type", distance_type, TrajectoryDistanceType)
    validate_one_of("on_row_error", on_row_error, OnRowError)

    def build(
        a: pl.Expr, a_dtype: GeoArrowType, b: pl.Expr, b_dtype: GeoArrowType
    ) -> pl.Expr:
        if not (
            isinstance(a_dtype, LineStringType) and isinstance(b_dtype, LineStringType)
        ):
            msg = (
                "a trajectory distance is between two `geoarrow.linestring` columns, "
                f"got: {a_dtype!r} and {b_dtype!r}"
            )
            raise TypeError(msg)
        ensure_same_crs(a_dtype, b_dtype)
        return register_plugin_function(
            plugin_path=LIB,
            args=[a, b],
            function_name="trajectory_distance",
            kwargs={
                "algorithm": algorithm,
                "distance_type": distance_type,
                "on_row_error": on_row_error,
            },
            is_elementwise=True,
        )

    return on_geometry_pair(a, b, build)
