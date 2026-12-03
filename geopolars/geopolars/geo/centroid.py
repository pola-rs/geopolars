"""The centroid of a geometry, the centre of its length or area."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from polars.plugins import register_plugin_function

from geopolars._docs import doc
from geopolars._typing import DistanceMethod, OnRowError
from geopolars._utils import LIB, validate_one_of
from geopolars.datatypes import (
    MultiPointType,
    MultiPolygonType,
    PointType,
    PolygonType,
)
from geopolars.geo._dispatch import on_geometry
from geopolars.geo._distance_method import DistortionCheck, validate_distortion
from geopolars.geo.mean_coordinate import _mean_coordinate

if TYPE_CHECKING:
    import polars as pl

    from geopolars._typing import IntoExprColumn
    from geopolars.datatypes import GeoArrowType

CentroidWeighing = Literal["auto", "footprint", "3d"]
CentroidAnchor = Literal["length_weighted_mean", "vertex_mean"]


def _centroid(
    column: pl.Expr,
    geometry: GeoArrowType,
    weighing_method: CentroidWeighing,
    anchor: CentroidAnchor,
    distance_method: DistanceMethod,
    distortion: DistortionCheck | None,
    on_row_error: OnRowError,
) -> pl.Expr:
    """The centroid of one geometry type, per row."""
    _centroid_refuse_unsupported_measuring(geometry, distance_method, distortion)
    if weighing_method == "auto":
        weighing_method = _centroid_auto_weighing_method(geometry)
    # Every point weighs the same, so the centroid is the mean of the points.
    if isinstance(geometry, PointType | MultiPointType):
        return _mean_coordinate(column, geometry, empty="empty_point")
    return register_plugin_function(
        plugin_path=LIB,
        args=[column],
        function_name="centroid",
        is_elementwise=True,
        kwargs={
            "weighing_method": weighing_method,
            "anchor": anchor,
            "on_row_error": on_row_error,
        },
    )


def _centroid_auto_weighing_method(geometry: GeoArrowType) -> CentroidWeighing:
    if isinstance(geometry, PolygonType | MultiPolygonType):
        return "footprint"
    return "3d"


def _centroid_refuse_unsupported_measuring(
    geometry: GeoArrowType,
    distance_method: DistanceMethod,
    distortion: DistortionCheck | None,
) -> None:
    # A point is its own centroid, however it is measured.
    if isinstance(geometry, PointType):
        return
    if distance_method == "geodesic":
        reason = '`distance_method="geodesic"` was asked for'
        cannot = "measure geodesically"
        instead = '`distance_method="planar"`'
    else:
        polygonal = isinstance(geometry, PolygonType | MultiPolygonType)
        measuring = "areas" if polygonal else "lengths"
        measure_on, region = geometry._resolve_distance_method(
            distance_method, distortion, measuring
        )
        if measure_on == "planar" and region is None:
            return
        if measure_on == "geodesic":
            like = "area" if polygonal else "length"
            reason = (
                f'`distance_method="{distance_method}"` measures {geometry!r} geodesically,'
                f" as `{like}` would"
            )
            cannot = "measure geodesically"
            instead = '`distance_method="planar"`'
        else:
            reason = (
                f"`distortion={distortion!r}` checks where the CRS of {geometry!r}"
                f" distorts {measuring}"
            )
            cannot = "check that"
            instead = "`distortion=None`"
    msg = (
        f"{reason}, but centroid cannot {cannot} yet;"
        f" pass {instead} to measure the coordinates as they are,"
        " or reproject the geometry first"
    )
    raise NotImplementedError(msg)


@doc()
def centroid(
    geometry: IntoExprColumn,
    *,
    weighing_method: CentroidWeighing = "auto",
    anchor: CentroidAnchor = "length_weighted_mean",
    distance_method: DistanceMethod = "planar",
    distortion: DistortionCheck | None = None,
    on_row_error: OnRowError = "raise",
) -> pl.Expr:
    """The centroid is the 'middle' of a geometry, represented as a weighted average of every axis.
    What exactly this is depends on the geometry.
    This weighing makes it different from `mean_coordinate`.
    The result is always a `PointXY[ZM]`.
    {keeps_dimension_and_crs}

    {validity_table_start}
    {requires_valid_geoarrow}  {unexpected_results_or_errors}
    {requires_ogc_validity}  {unexpected_results_or_errors}
    {validity_table_end}

    For a polygon, this gives the centre of area, weighted evenly over its area without its holes.
    For a linestring, it gives the centre of length, where every segment weighs as much as it is long.

    `distance_method` and `distortion` say how lengths and areas are measured, as this can affect the weighing
    (see :ref:`distance_method <arg-distance_method>` and :ref:`distortion <arg-distortion>`
    on the Common arguments page).
    Only unchecked planar measurement is supported for now,
    which is why `distance_method="planar"` and `distortion=None` are the defaults.
    Any other choice raises a `NotImplementedError` where it would measure geodesically or check the coordinates.
    Where the CRS cannot be checked at all, a `DistortionCheck` raises a `ComputeError` instead.
    :ref:`distortion <arg-distortion>` lists which CRSes those are.

    `weighing_method` determines which axes are considered in the weighing process.
    It only has an effect if the data has a `z` dimension.

    - `"auto"` is the default.
      It measures a linestring as `length` does, which is `"3d"`.
      It measures a polygon as `area` does, which is `"footprint"`.
    - `"footprint"` only measures `x` and `y`, as `area(distance_method="planar")` does.
      A geometry with a `z` is therefore measured by its footprint (its shadow on the x/y plane),
      with its `z` simply averaged over it.
      For a flat polygon that is not vertical,
      this puts the centroid on the polygon's plane, right above the centroid of its footprint.
      A vertical linestring or polygon therefore has no centroid with `"footprint"`,
      as its footprint has no length or area.
      This method is cheaper, and more useful if your data represents a surface that happens to have elevation data.
    - `"3d"` also considers `z` in the weighing process.
      For a linestring, segments then count their difference in height too.
      A polygon is measured on the plane facing along its vector area (Newell's method).
      For a flat polygon, that is its own plane.
      For a non-flat polygon, it is the plane the polygon casts the largest shadow on.
      With this method, a vertical linestring or polygon will have a centroid too.
      This is more expensive, but more representative if your data represents a sampled data set with height information.

    `anchor` is only used for polygons, not for linestrings.
    A polygon's area is split into triangles that fan out from one point per ring, which `anchor` picks.
    On a flat polygon, that point makes no difference to `x`, `y`, and `z`.
    On a polygon that does not lie on a plane, it moves the `z` with `"footprint"`,
    and every axis with `"3d"`.
    Whatever the polygon's shape, it also moves an `m` that does not change linearly over the polygon.
    Neither of the anchors below depends on which vertex a ring starts at.

    - `"length_weighted_mean"` is the default.
      It fans out from the centre of the ring's length (measured as `weighing_method` says).
      The centroid therefore does not change when a vertex is added on a straight edge.
    - `"vertex_mean"` fans out from the mean of the ring's vertices.
      It is quicker to find, but adding a vertex on a straight edge moves it.
      The centroid then moves too, wherever `anchor` has an effect (see above).

    {measure}
    As it is not a position, it never contributes to the weights.
    The resulting `m` of the centroid is the geometry's weighted mean value.

    A multilinestring or multipolygon gets a single centroid.
    It averages the centroids of its parts, each weighted by its length or area.

    An empty geometry (one without any vertices, in any of its parts)
    gives the empty point as its centroid.

    {on_row_error}
    A geometry without length or area has no centroid, such as

    - a linestring with all its vertices on one spot.
    - a polygon with all its vertices exactly on a line (collinear).
      This does not take a margin,
      so anything that's *almost* a line would get a tiny area.
    - a geometry whose vertices all lie within about 1e-162 of each other,
      because its length or area rounds to 0 as a float.
      A slightly larger geometry (within about 1e-154 for a linestring,
      or 1e-103 for a polygon) has a centroid, but it loses precision relative to the size of the geometry.

    Invalid polygons, such as one with a hole larger than its exterior,
    or a polygon with a hole and no exterior, can go to `on_row_error`.
    A multipolygon only does so when its parts' areas add up to less than nothing,
    but passes silently if the total area is still positive.

    A NaN or infinite value propagates arithmetically, so the centroid is not finite either.
    On an axis used for weighing (see `weighing_method`), it makes the summed weight non-finite,
    so the whole centroid is NaN.
    On an axis that is not (`m`, or `z` with `"footprint"`), it only changes that axis.

    A point is its own centroid, whatever the `distance_method`.
    A multipoint gets the mean of its points as its centroid (see `mean_coordinate`),
    whatever the `weighing_method` and `anchor`.
    `distance_method` and `distortion` still resolve it as they would a linestring.
    It therefore raises the same errors as a linestring where that is not supported.

    .. code-block:: python

        df.select(geo.centroid("parcel"), geo.centroid("road"))
        df.select(geo.centroid("flight_path", weighing_method="3d"))
    """
    validate_one_of("weighing_method", weighing_method, CentroidWeighing)
    validate_one_of("anchor", anchor, CentroidAnchor)
    validate_one_of("distance_method", distance_method, DistanceMethod)
    validate_distortion(distortion)
    validate_one_of("on_row_error", on_row_error, OnRowError)
    return on_geometry(
        geometry,
        lambda column, dtype: _centroid(
            column,
            dtype,
            weighing_method,
            anchor,
            distance_method,
            distortion,
            on_row_error,
        ),
    )
