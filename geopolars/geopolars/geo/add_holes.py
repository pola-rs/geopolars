"""Adding holes to polygons, from another column.

A native kernel (A-tier) copies the polygons and their new holes into new buffers.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

from polars.plugins import register_plugin_function

from geopolars._docs import doc
from geopolars._typing import (
    EmptyPolygonExterior,
    NewRingOrientation,
    NullParts,
    OnRowError,
)
from geopolars._utils import LIB, validate_one_of
from geopolars.datatypes import PolygonType
from geopolars.geo._dispatch import _to_expr, on_geometry

if TYPE_CHECKING:
    import polars as pl

    from geopolars._typing import IntoExprColumn
    from geopolars.datatypes import GeoArrowType
    from geopolars.geo.close_rings import CloseRings


def _add_holes(
    column: pl.Expr,
    geometry: GeoArrowType,
    holes: IntoExprColumn,
    close: CloseRings | None,
    null_parts: NullParts,
    empty_polygon_exterior: EmptyPolygonExterior,
    on_row_error: OnRowError,
    new_ring_orientation: NewRingOrientation,
) -> pl.Expr:
    if not isinstance(geometry, PolygonType):
        msg = f"add_holes expects a polygon column, got: {geometry!r}"
        raise TypeError(msg)
    return register_plugin_function(
        plugin_path=LIB,
        args=[column, _to_expr(holes)],
        function_name="add_holes",
        is_elementwise=True,
        kwargs={
            "close": None if close is None else asdict(close),
            "null_parts": null_parts,
            "empty_polygon_exterior": empty_polygon_exterior,
            "on_row_error": on_row_error,
            "new_ring_orientation": new_ring_orientation,
        },
    )


@doc(parts="holes", part="hole", geometry="polygon")
def add_holes(
    polygon: IntoExprColumn,
    holes: IntoExprColumn,
    *,
    close: CloseRings | None = None,
    null_parts: NullParts = "null",
    empty_polygon_exterior: EmptyPolygonExterior = "null",
    on_row_error: OnRowError = "raise",
    new_ring_orientation: NewRingOrientation = "keep",
) -> pl.Expr:
    """Add the rings of `holes` to each polygon as extra holes,
    after the holes it already has.

    {validity_table_start}
    {requires_no_nested_nulls}  {unexpected_results}
    {validity_table_end}

    `holes` holds one linestring per polygon, a list of them, or a multilinestring.

    ===============  ========================  ===============
    polygon          holes                     out
    ===============  ========================  ===============
    `PolygonXY[ZM]`  `LineStringXY[ZM]`        `PolygonXY[ZM]`
    `PolygonXY[ZM]`  `list[LineStringXY[ZM]]`  `PolygonXY[ZM]`
    `PolygonXY[ZM]`  `MultiLineStringXY[ZM]`   `PolygonXY[ZM]`
    anything else                              refused
    ===============  ========================  ===============

    A linestring can also be given as its vertices, as `list[PointXY]` or `MultiPointXY`.
    Bare coordinates (the storage of points) work in place of the points.
    A list of linestrings is then a list of those.

    {paired_rows}
    With a single linestring as `holes`, every polygon gets that same hole.
    With a single polygon, the result has one copy of it per row of `holes`,
    each with the holes of that row.

    The result keeps the polygon's dimension and CRS.
    Holes of another dimension are refused.

    {same_crs}

    A null polygon gives a null polygon.

    {null_parts}

    This operation only works on the new holes,
    and leaves the rest of the polygon untouched.
    New holes are in the requested orientation,
    but existing holes are not re-oriented.

    The exterior is always left untouched,
    unless you try to add a hole to an empty polygon.
    In such a case, it will raise an error.


    {empty_polygon_exterior}
    An empty polygon that only adds empty holes does not trigger this.
    `"empty"` adds none of the holes of such a polygon's row, so it stays as it is.
    `"keep"` first gives a polygon stored without rings an empty exterior,
    so that its new rings stay holes.

    The linestrings taken as an input by this kernel are expected to be valid rings or empty.
    (see :func:`~geopolars.geo.is_ring`).
    If they are not closed, holes are handled through CloseRings (see :ref:`close <arg-close>`).
    {closing_rings}

    By default (`new_ring_orientation="keep"`), the added holes run as they are given.
    With `"ccw"` or `"cw"`,
    the added rings are re-oriented to match the desired orientation.
    This does not affect the rings that were already on the polygon.
    These keep their current direction.
    This includes the exterior, so holes might mismatch the exterior if it was already in the wrong direction.
    See :ref:`new_ring_orientation <arg-new_ring_orientation>` on the Common arguments page.

    {on_row_error}

    .. code-block:: python

        df.select(geo.add_holes("parcel", "ponds"))
    """
    validate_one_of("null_parts", null_parts, NullParts)
    validate_one_of(
        "empty_polygon_exterior", empty_polygon_exterior, EmptyPolygonExterior
    )
    validate_one_of("on_row_error", on_row_error, OnRowError)
    validate_one_of("new_ring_orientation", new_ring_orientation, NewRingOrientation)
    return on_geometry(
        polygon,
        lambda column, geometry: _add_holes(
            column,
            geometry,
            holes,
            close,
            null_parts,
            empty_polygon_exterior,
            on_row_error,
            new_ring_orientation,
        ),
    )
