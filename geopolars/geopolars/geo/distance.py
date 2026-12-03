"""How far apart two points are, on the plane or along the ellipsoid of their CRS.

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
from geopolars.datatypes import PointType
from geopolars.geo._dispatch import ensure_same_crs, on_geometry_pair
from geopolars.geo._distance_method import (
    DistortionCheck,
    _measure_on_kwarg,
    _resolve_distance_method,
    validate_distortion,
)

if TYPE_CHECKING:
    from geopolars._typing import IntoExprColumn
    from geopolars.datatypes import GeoArrowType


# TODO: add expr for things with multiple points, get the 'closest distance'.
# with flag to also interpolate between points / line?


def _distance(
    a: pl.Expr,
    a_dtype: GeoArrowType,
    b: pl.Expr,
    b_dtype: GeoArrowType,
    *,
    distance_method: DistanceMethod,
    distortion: DistortionCheck | None,
    on_row_error: OnRowError,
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
    if distance_method == "geodesic" and not a_dtype._declares_crs():
        msg = "a geodesic distance needs a CRS to measure on, but neither point declares one"
        raise TypeError(msg)
    measure_on, region = _resolve_distance_method(
        a_dtype, distance_method, distortion, "lengths"
    )

    # Whether PROJ can use the CRS is for the kernel to check while resolving the schema.
    # The kernel counts the height itself, when both points carry one.
    return register_plugin_function(
        plugin_path=LIB,
        args=[a, b],
        function_name="distance",
        kwargs={
            "measure_on": _measure_on_kwarg(measure_on, region, distortion),
            "on_row_error": on_row_error,
        },
        is_elementwise=True,
    )


@doc(measured="distances")
def distance(
    a: IntoExprColumn,
    b: IntoExprColumn,
    *,
    distance_method: DistanceMethod = "auto",
    distortion: DistortionCheck | None = DistortionCheck(),
    on_row_error: OnRowError = "raise",
) -> pl.Expr:
    """How far apart two points are, row by row, as an `f64`.
    Either side may be a single point, which is then measured to every point on the other side.

    =================  ========================================  ========================
    `distance_method`  measured                                  in
    =================  ========================================  ========================
    `"planar"`         Pythagorean                               coordinate units
    `"geodesic"`       along the CRS's ellipsoid                 CRS units, m for degrees
    `"auto"`           either of the above (see below)           as the one it picks
    =================  ========================================  ========================

    {distance_method_default}

    {distortion}

    {crs_without_ellipsoid}

    **Planar** gives degrees for longitude/latitude,
    which are not the same length east-west as north-south.
    **Geodesic** takes the points to the longitude/latitude the CRS is defined on
    (for a projected CRS, the one it projects from, without shifting the datum).
    It then measures along the geodesic between them on that CRS's own ellipsoid
    (for EPSG:2263, in US survey feet).
    Points without a CRS have no ellipsoid, so `"geodesic"` refuses them.

    {same_crs_pair}
    Bring one onto the CRS of the other with `to_crs`, or declare a missing one with `set_crs`.

    When both points have a `z`, the difference in height counts too.
    The distance is then `sqrt(d^2 + dz^2)`, with `d` the distance above and `dz` the difference in height.
    With `"geodesic"`, `z` is taken to be in the same unit as the result.
    The geodesic itself is measured at the surface of the ellipsoid
    (a few parts per million short at aircraft heights).
    A `z` on only one of the points is ignored, as there is no height difference to count.
    `m` is always ignored.

    An empty point gives a NaN distance.
    Measured on the plane, a point with an infinite `x` or `y` gives an infinite or NaN distance,
    which `distortion` does not catch.

    {on_row_error}
    A geodesic row fails when PROJ cannot take one of its points to longitude/latitude.
    When the single point fails, every row does.

    .. code-block:: python

        df.select(geo.distance("home", "work"))
        df.select(geo.distance("home", "work", distance_method="planar"))
    """
    validate_one_of("distance_method", distance_method, DistanceMethod)
    validate_distortion(distortion)
    validate_one_of("on_row_error", on_row_error, OnRowError)
    return on_geometry_pair(
        a,
        b,
        partial(
            _distance,
            distance_method=distance_method,
            distortion=distortion,
            on_row_error=on_row_error,
        ),
    )
