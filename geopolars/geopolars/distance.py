"""How far apart two points are, on the plane or along the ellipsoid of their CRS.

Which of the two is picked by default, and why,
is described under `Geographic and projected <https://docs.pola.rs/user-guide/geo/concepts/crs/#geographic-and-projected>`__ in the user guide.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Literal

import polars as pl
from polars.plugins import register_plugin_function

from geopolars._dispatch import ensure_same_crs, on_geometry_pair
from geopolars._docs import doc
from geopolars._on_out_of_bounds import _kwargs, _validate
from geopolars._typing import DistanceMethod, OnOutOfBounds, OnRowError
from geopolars._utils import LIB, validate_one_of
from geopolars.datatypes import PointType

if TYPE_CHECKING:
    from geopolars._typing import IntoExprColumn
    from geopolars.datatypes import GeoArrowType
    from geopolars.fix_out_of_bounds import CrsBounds


# TODO: add expr for things with multiple points, get the 'closest distance'.
# with flag to also interpolate between points / line?


def _auto_distance_method(dtype: GeoArrowType) -> Literal["planar", "geodesic"]:
    """Planar only without a CRS or in a projected one.
    Any other CRS, such as a geocentric one, goes geodesic, which refuses it if it has no ellipsoid.
    """
    if not dtype._declares_crs() or dtype._is_projected():
        return "planar"
    return "geodesic"


def _distance(
    a: pl.Expr,
    a_dtype: GeoArrowType,
    b: pl.Expr,
    b_dtype: GeoArrowType,
    *,
    distance_method: DistanceMethod,
    include_z: bool,
    on_row_error: OnRowError,
    on_out_of_bounds: OnOutOfBounds,
    crs_bounds: CrsBounds,
) -> pl.Expr:
    # TODO: for other shapes, calculate centroid, and take distance on that.
    if not (isinstance(a_dtype, PointType) and isinstance(b_dtype, PointType)):
        msg = (
            "a distance is measured between two `geoarrow.point` columns, "
            f"got: {a_dtype!r} and {b_dtype!r}"
        )
        raise TypeError(msg)

    # Before resolving the method, which would otherwise only look at the CRS of `a`.
    ensure_same_crs(a_dtype, b_dtype, described_as="points")
    if distance_method == "auto":
        distance_method = _auto_distance_method(a_dtype)
    elif distance_method == "geodesic" and not a_dtype._declares_crs():
        msg = "a geodesic distance needs a CRS to measure on, but neither point declares one"
        raise TypeError(msg)

    # Whether PROJ can use the CRS is for the kernel to check while resolving the schema.
    # The kernel counts the height itself, if `include_z=True` and both points carry one.
    return register_plugin_function(
        plugin_path=LIB,
        args=[a, b],
        function_name="distance",
        kwargs={
            "distance_method": distance_method,
            "include_z": include_z,
            "on_row_error": on_row_error,
            # `ensure_same_crs` made sure `b` has the same bounds.
            **_kwargs(
                a_dtype,
                distance_method=distance_method,
                on_out_of_bounds=on_out_of_bounds,
                crs_bounds=crs_bounds,
            ),
        },
        is_elementwise=True,
    )


@doc()
def distance(
    a: IntoExprColumn,
    b: IntoExprColumn,
    *,
    distance_method: DistanceMethod = "auto",
    include_z: bool = True,
    on_row_error: OnRowError = "raise",
    on_out_of_bounds: OnOutOfBounds = "auto",
    crs_bounds: CrsBounds = "crs_wrapped_longitude",
) -> pl.Expr:
    """How far apart two points are, row by row, as an `f64`.

    =================  =========================  =============================
    `distance_method`  measured                   in
    =================  =========================  =============================
    `"planar"`         Pythagorean                coordinate units
    `"geodesic"`       along the CRS's ellipsoid  CRS units, metres for degrees
    `"auto"`           depends on CRS             CRS units
    =================  =========================  =============================

    Which method `distance_method="auto"` picks, and why,
    is described under `Geographic and projected <https://docs.pola.rs/user-guide/geo/concepts/crs/#geographic-and-projected>`__ in the user guide.
    **Planar** ignores the CRS.
    Points without a CRS have no ellipsoid, so `"geodesic"` refuses them.
    {crs_without_ellipsoid}


    Both inputs have to be in the same CRS (or neither must have a CRS).

    When both points have a vertical component, the height difference is included in the distance.
    `include_z=False` deliberately leaves the height out, even when both points have one.
    If only one of the points has a `z`, there is no height difference to count,
    and they are measured as if neither had one.
    {z_needs_a_vertical_unit}
    `"geodesic"` still measures the geodesic at the surface of the ellipsoid.
    At aircraft heights of 10 km, this comes out about 0.16% short.
    `m` is always ignored.

    A distance to any point with a NaN (including an empty point) is NaN.
    {infinite_distance}
    Either side may be a single point, in which case its distance to all the other points is measured.

    {on_row_error}
    In planar mode, a row can only fail on bounds issues.
    In geodesic mode, it can additionally fail when PROJ cannot take one of its points to longitude/latitude.

    {on_out_of_bounds}

    .. code-block:: python

        df.select(geo.distance("home", "work"))
        df.select(geo.distance("home", "work", distance_method="planar"))
    """
    validate_one_of("distance_method", distance_method, DistanceMethod)
    validate_one_of("on_row_error", on_row_error, OnRowError)
    _validate(on_out_of_bounds, crs_bounds)
    return on_geometry_pair(
        a,
        b,
        partial(
            _distance,
            distance_method=distance_method,
            include_z=include_z,
            on_row_error=on_row_error,
            on_out_of_bounds=on_out_of_bounds,
            crs_bounds=crs_bounds,
        ),
    )
