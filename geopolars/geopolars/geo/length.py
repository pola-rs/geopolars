"""How long a linestring is, on the plane or along the ellipsoid of its CRS.

Which of the two is picked by default
is described under `distance_method` in `geopolars/docs/source/reference/common_arguments.rst`.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import polars as pl
from polars.plugins import register_plugin_function

from geopolars._docs import doc
from geopolars._typing import DistanceMethod, OnRowError
from geopolars._utils import LIB, validate_one_of
from geopolars.datatypes import LineStringType, MultiLineStringType
from geopolars.geo._dispatch import on_geometry
from geopolars.geo._distance_method import (
    DistortionCheck,
    _measure_on_kwarg,
    _resolve_distance_method,
    validate_distortion,
)

if TYPE_CHECKING:
    from geopolars._typing import IntoExprColumn
    from geopolars.datatypes import GeoArrowType


def _has_no_length(
    column: pl.Expr, geometry: GeoArrowType, *, allow_non_lines: bool
) -> pl.Expr | None:
    """Only linestrings and multilinestrings have a length: `None` for those.
    Other geometries are refused, or given `0.0` with `allow_non_lines`."""
    if isinstance(geometry, (LineStringType, MultiLineStringType)):
        return None
    if not allow_non_lines:
        msg = (
            "a length is measured on a `geoarrow.linestring` "
            f"or `geoarrow.multilinestring` column, got: {geometry!r};"
            " pass `allow_non_lines=True` to give it a length of 0.0"
        )
        raise TypeError(msg)
    return pl.when(column.is_not_null()).then(pl.lit(0.0, dtype=pl.Float64))


def _length(
    column: pl.Expr,
    geometry: GeoArrowType,
    *,
    distance_method: DistanceMethod,
    distortion: DistortionCheck | None,
    allow_non_lines: bool,
    ignore_nan: bool,
    on_row_error: OnRowError,
) -> pl.Expr:
    if distance_method == "geodesic" and not geometry._declares_crs():
        msg = "a geodesic length needs a CRS to measure on, but the geometry declares none"
        raise TypeError(msg)
    zero = _has_no_length(column, geometry, allow_non_lines=allow_non_lines)
    if zero is not None:
        return zero
    measure_on, region = _resolve_distance_method(
        geometry, distance_method, distortion, "lengths"
    )
    # Whether PROJ can use the CRS is for the kernel to check.
    return register_plugin_function(
        plugin_path=LIB,
        args=[column],
        function_name="length",
        kwargs={
            "measure_on": _measure_on_kwarg(measure_on, region, distortion),
            "ignore_nan": ignore_nan,
            "on_row_error": on_row_error,
        },
        is_elementwise=True,
    )


@doc(measured="lengths")
def length(
    geometry: IntoExprColumn,
    *,
    distance_method: DistanceMethod = "auto",
    distortion: DistortionCheck | None = DistortionCheck(),
    allow_non_lines: bool = False,
    ignore_nan: bool = False,
    on_row_error: OnRowError = "raise",
) -> pl.Expr:
    """How long a linestring is, as an `f64`.
    Every segment is measured with the formula `distance` uses for two points.

    {distance_method_default}

    {distortion}
    `distortion` does not limit how long a segment is.
    On the plane, the straight edge between two vertices that pass the check lies within the region too.
    (see :ref:`distortion <arg-distortion>` on the Common arguments page).

    A multilinestring gets the sum of the lengths of its parts.
    For a line with a `z`, every segment counts its difference in height too
    (with `"geodesic"`, taken to be in the unit of the result).
    `m` is ignored.

    A vertex with a NaN in `x` or `y` (or `z`, for a line with a `z`) makes the length NaN.
    With `ignore_nan=True`, it is skipped instead, and the line runs on to the next vertex.
    Measured on the plane, a vertex with an infinite `x` or `y` makes it infinite or NaN,
    as `distortion` never counts an infinite value as outside the region.
    It still checks the other value of the vertex.

    =======================  ============
    in                       out
    =======================  ============
    `PointXY[ZM]`            refused
    `LineStringXY[ZM]`       `0.0` and up
    `PolygonXY[ZM]`          refused
    `MultiPointXY[ZM]`       refused
    `MultiLineStringXY[ZM]`  `0.0` and up
    `MultiPolygonXY[ZM]`     refused
    =======================  ============

    A geometry this table refuses is refused while the plan is built.
    `allow_non_lines=True` gives it `0.0` instead.

    {on_row_error}
    A geodesic row fails when PROJ cannot take one of its vertices to longitude/latitude.

    .. code-block:: python

        df.select(geo.length("route"))
        df.select(geo.length("route", distance_method="planar"))
    """
    validate_one_of("distance_method", distance_method, DistanceMethod)
    validate_distortion(distortion)
    validate_one_of("on_row_error", on_row_error, OnRowError)
    return on_geometry(
        geometry,
        partial(
            _length,
            distance_method=distance_method,
            distortion=distortion,
            allow_non_lines=allow_non_lines,
            ignore_nan=ignore_nan,
            on_row_error=on_row_error,
        ),
    )
