"""How far apart two points are, on the plane or along the ellipsoid of their CRS.

Which of the two is picked by default, and why,
is described under "Geographic and projected" in `docs/source/geo/concepts/crs.md`.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

import polars as pl
from polars.plugins import register_plugin_function

from geopolars._docs import doc
from geopolars._typing import DistanceMethod, Distortion, OnRowError
from geopolars._utils import LIB, validate_one_of
from geopolars.datatypes import PointType
from geopolars.geo._dispatch import ensure_same_crs, on_geometry_pair
from geopolars.geo._distance_method import _resolve_distance_method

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
    distortion: Distortion,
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
        a_dtype, distance_method, distortion, "distances"
    )

    # Whether PROJ can use the CRS is for the kernel to check while resolving the schema.
    # The kernel counts the height itself, when both points carry one.
    return register_plugin_function(
        plugin_path=LIB,
        args=[a, b],
        function_name="distance",
        kwargs={
            "distance_method": measure_on,
            "region": region,
            "distortion": distortion,
            "on_row_error": on_row_error,
        },
        is_elementwise=True,
    )


@doc(measured="distances", tolerance="0.4%")
def distance(
    a: IntoExprColumn,
    b: IntoExprColumn,
    *,
    distance_method: DistanceMethod = "auto",
    distortion: Distortion = "error",
    on_row_error: OnRowError = "raise",
) -> pl.Expr:
    """How far apart two points are, row by row, as an `f64`.

    =================  ========================================  ========================
    `distance_method`  measured                                  in
    =================  ========================================  ========================
    `"planar"`         Pythagorean                               coordinate units
    `"geodesic"`       along the CRS's ellipsoid                 CRS units, m for degrees
    `"auto"`           planar if projected, else geodesic        CRS units, m for degrees
    =================  ========================================  ========================

    {distance_method_default}

    {distortion}
    `distortion` also checks that the two points lie close enough together
    for the straight line between them on the plane to be within 0.5% of the geodesic.
    It holds the points to 0.4% rather than 0.5%,
    so that the geodesic has 0.1% left to stray from the straight line.
    {crs_without_ellipsoid}
    **Planar** measures straight from the coordinates.
    For longitude/latitude, it therefore comes out in degrees,
    which are not the same length east-west as north-south.
    The default `distortion="error"` refuses such a CRS while the plan is built, as does `"null"`,
    so pass `distortion="ignore"` to get degrees anyway.
    **Geodesic** takes the points to the longitude/latitude the CRS is defined on
    (for a projected CRS, the one it projects from, without shifting the datum),
    and measures along the geodesic between them on that CRS's own ellipsoid.
    The result is in the unit of the CRS's `x` and `y` (such as US survey feet for EPSG:2263),
    or in metres when those are degrees.
    Points without a CRS have no ellipsoid, so `"geodesic"` refuses them.

    {same_crs_pair}
    Bring one onto the CRS of the other with `to_crs`, or declare a missing one with `set_crs`.

    When both points have a `z`, the difference in height counts too:
    the distance is `sqrt(d² + Δz²)`, with `d` the distance above.
    With `"geodesic"`, `z` is taken to be in the same unit as the result,
    and the geodesic is measured at the surface of the ellipsoid
    (a few parts per million short at aircraft heights).
    If only one of the points has a `z`, there is no height difference to count,
    and they are measured as if neither had one.
    `m` is always ignored.
    An empty point gives a NaN distance.
    A point with an infinite `x` or `y` gives an infinite or NaN one,
    as `distortion` never counts it as outside the region.
    Either side may be a single point, in which case its distance to all the other points is measured.

    {on_row_error}
    A row fails when `distortion="error"` finds one of its points where the plane is not accurate enough,
    or the two points too far apart,
    and when `"geodesic"` cannot take one of its points to longitude/latitude.
    When the single point fails, every row does.

    .. code-block:: python

        df.select(geo.distance("home", "work"))
        df.select(geo.distance("home", "work", distance_method="planar"))
    """
    validate_one_of("distance_method", distance_method, DistanceMethod)
    validate_one_of("distortion", distortion, Distortion)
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
