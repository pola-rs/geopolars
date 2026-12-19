"""How long a linestring is, on the plane or along the ellipsoid of its CRS.

Which of the two is picked by default
is described under `Geographic and projected <https://docs.pola.rs/user-guide/geo/concepts/crs/#geographic-and-projected>`__ in the user guide.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import polars as pl
from polars.plugins import register_plugin_function

from geopolars._dispatch import on_geometry
from geopolars._docs import doc
from geopolars._on_out_of_bounds import _kwargs, _validate
from geopolars._typing import DistanceMethod, OnOutOfBounds, OnRowError
from geopolars._utils import LIB, validate_one_of
from geopolars.datatypes import LineStringType, MultiLineStringType
from geopolars.distance import _auto_distance_method

if TYPE_CHECKING:
    from geopolars._typing import IntoExprColumn
    from geopolars.datatypes import GeoArrowType
    from geopolars.fix_out_of_bounds import CrsBounds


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
    include_z: bool,
    allow_non_lines: bool,
    ignore_nan: bool,
    on_row_error: OnRowError,
    on_out_of_bounds: OnOutOfBounds,
    crs_bounds: CrsBounds,
) -> pl.Expr:
    if distance_method == "auto":
        distance_method = _auto_distance_method(geometry)
    elif distance_method == "geodesic" and not geometry._declares_crs():
        msg = "a geodesic length needs a CRS to measure on, but the geometry declares none"
        raise TypeError(msg)
    zero = _has_no_length(column, geometry, allow_non_lines=allow_non_lines)
    if zero is not None:
        return zero
    # Whether PROJ can use the CRS is for the kernel to check.
    return register_plugin_function(
        plugin_path=LIB,
        args=[column],
        function_name="length",
        kwargs={
            "distance_method": distance_method,
            "include_z": include_z,
            "ignore_nan": ignore_nan,
            "on_row_error": on_row_error,
            **_kwargs(
                geometry,
                distance_method=distance_method,
                on_out_of_bounds=on_out_of_bounds,
                crs_bounds=crs_bounds,
            ),
        },
        is_elementwise=True,
    )


@doc()
def length(
    geometry: IntoExprColumn,
    *,
    distance_method: DistanceMethod = "auto",
    include_z: bool = True,
    allow_non_lines: bool = False,
    ignore_nan: bool = False,
    on_row_error: OnRowError = "raise",
    on_out_of_bounds: OnOutOfBounds = "auto",
    crs_bounds: CrsBounds = "crs_wrapped_longitude",
) -> pl.Expr:
    """How long a linestring is, as an `f64`.
    For details on `distance_method`, see the description in `distance`.

    A multilinestring gets the sum of the lengths of its parts.
    For a line with a `z`, every segment counts its difference in height too.
    With `include_z=False`, the height is left out.
    {z_needs_a_vertical_unit}
    `m` is ignored.

    You'd typically only want to run this on geometries that are based on lines,
    so this function raises at plan time for any other geometry.
    Setting `allow_non_lines=True` gives such a geometry a length of `0.0` instead.

    If any of the coordinates contain a NaN the vertex (which includes ones where all are NaN,
    as you can't have empty points in a nested type), the resulting length will be NaN.
    To instead skip over that vertex, you can set `ignore_nan=True`.
    Note that this is only for NaNs, and not for ± inf, which can have a special meaning depending on the CRS,
    as described under `Non-finite <https://docs.pola.rs/user-guide/geo/concepts/nulls-nan-and-empty/#non-finite>`__ in the user guide.

    Each segment is measured the same way as in `distance`,
    so a line needs at least two coordinates to have a length.
    Anything with fewer (including an empty geometry) has length 0.
    This also holds for a line that is left with fewer once `ignore_nan` skips its NaN vertices.
    {infinite_distance}

    {on_row_error}
    In planar mode, a row can only fail on bounds issues.
    In geodesic mode, it can additionally fail when PROJ cannot take one of its points to longitude/latitude.

    {on_out_of_bounds}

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

    .. code-block:: python

        df.select(geo.length("route"))
        df.select(geo.length("route", distance_method="planar"))
    """
    validate_one_of("distance_method", distance_method, DistanceMethod)
    validate_one_of("on_row_error", on_row_error, OnRowError)
    _validate(on_out_of_bounds, crs_bounds)
    return on_geometry(
        geometry,
        partial(
            _length,
            distance_method=distance_method,
            include_z=include_z,
            allow_non_lines=allow_non_lines,
            ignore_nan=ignore_nan,
            on_row_error=on_row_error,
            on_out_of_bounds=on_out_of_bounds,
            crs_bounds=crs_bounds,
        ),
    )
