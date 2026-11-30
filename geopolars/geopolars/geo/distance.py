"""How far apart two points are, on the plane or along the ellipsoid of their CRS.

Which of the two is picked by default, and why,
is described under "Geographic and projected" in `docs/source/geo/concepts/crs.md`.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Literal

import polars as pl
from polars.plugins import register_plugin_function

from geopolars._docs import doc
from geopolars._typing import DistanceMethod
from geopolars._utils import LIB, validate_one_of
from geopolars.datatypes import PointType
from geopolars.geo._dispatch import on_geometry_pair

if TYPE_CHECKING:
    from geopolars._typing import IntoExprColumn
    from geopolars.datatypes import GeoArrowType


# TODO: add expr for things with multiple points, get the 'closest distance'.
# with flag to also interpolate between points / line?


def _auto_distance_method(dtype: GeoArrowType) -> Literal["planar", "geodesic"]:
    """Planar only without a CRS, or in a projected one that keeps distances.
    Any other CRS, such as a geocentric one, goes geodesic, which refuses it if it has no ellipsoid.
    """
    if not dtype._declares_crs() or dtype._keeps_distances():
        return "planar"
    return "geodesic"


def _distance(
    a: pl.Expr,
    a_dtype: GeoArrowType,
    b: pl.Expr,
    b_dtype: GeoArrowType,
    *,
    distance_method: DistanceMethod,
) -> pl.Expr:
    # TODO: for other shapes, calculate centroid, and take distance on that.
    if not (isinstance(a_dtype, PointType) and isinstance(b_dtype, PointType)):
        msg = (
            "a distance is measured between two `geoarrow.point` columns, "
            f"got: {a_dtype!r} and {b_dtype!r}"
        )
        raise TypeError(msg)

    # Asking one side is enough, as the kernel refuses points that do not share a CRS.
    crs_side = a_dtype if a_dtype._declares_crs() else b_dtype
    if distance_method == "auto":
        distance_method = _auto_distance_method(crs_side)
    elif distance_method == "geodesic" and not crs_side._declares_crs():
        msg = "a geodesic distance needs a CRS to measure on, but neither point declares one"
        raise TypeError(msg)

    # Whether both declare the same CRS, and whether PROJ can use it,
    # is for the kernel to check while resolving the schema.
    # The kernel counts the height itself, when both points carry one.
    return register_plugin_function(
        plugin_path=LIB,
        args=[a, b],
        function_name="distance",
        kwargs={"distance_method": distance_method},
        is_elementwise=True,
    )


@doc()
def distance(
    a: IntoExprColumn,
    b: IntoExprColumn,
    *,
    distance_method: DistanceMethod = "auto",
) -> pl.Expr:
    """How far apart two points are, row by row, as an `f64`.

    =================  =========================  ================
    `distance_method`  measured                   in
    =================  =========================  ================
    `"planar"`         Pythagorean                coordinate units
    `"geodesic"`       along the CRS's ellipsoid  CRS units
    =================  =========================  ================

    The default, `distance_method="auto"`, measures points without a CRS `"planar"`.
    It also measures `"planar"` in a projected CRS made for measuring, such as a UTM zone or a national grid,
    whose planar distances stay within 0.5% of geodesic ones everywhere in its area of use.
    A projected CRS that PROJ knows no area of use for counts as one too.
    Points in any other CRS are measured `"geodesic"`.
    That includes Web Mercator (EPSG:3857), which stretches distances by 1/cos(latitude).
    {crs_without_ellipsoid}
    With any method, points in different CRSs, or a CRS on only one of them, are refused:
    reproject one onto the other with `to_crs` first.
    **Planar** ignores the CRS: for longitude/latitude it comes out in degrees,
    which are not the same length east-west as north-south.
    **Geodesic** takes the points to the longitude/latitude the CRS is defined on
    (for a projected CRS, the one it projects from; no datum is shifted)
    and measures along the geodesic between them, on that CRS's own ellipsoid.
    The result is in the unit of the CRS's `x` and `y` (such as US survey feet for EPSG:2263),
    or in metres when those are degrees.
    Points without a CRS have no ellipsoid, so `"geodesic"` refuses them.

    When both points have a `z`, the difference in height counts too:
    the distance is `sqrt(d² + Δz²)`, with `d` the distance above.
    With `"geodesic"`, `z` is taken to be in the same unit as the result,
    and the geodesic is measured at the surface of the ellipsoid
    (a few parts per million short at aircraft heights).
    If only one of the points has a `z`, there is no height difference to count,
    and they are measured as if neither had one.
    `m` is always ignored.
    An empty point gives a NaN distance.
    Either side may be a single point, in which case its distance to all the other points is measured.

    .. code-block:: python

        df.select(geo.distance("home", "work"))
        df.select(geo.distance("home", "work", distance_method="planar"))
    """
    validate_one_of("distance_method", distance_method, DistanceMethod)
    return on_geometry_pair(a, b, partial(_distance, distance_method=distance_method))
