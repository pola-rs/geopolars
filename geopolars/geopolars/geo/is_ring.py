"""Whether a linestring is a ring: closed, and long enough to enclose something.

A native kernel (A-tier) compares the endpoints in place.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from polars.plugins import register_plugin_function

from geopolars._docs import doc
from geopolars._utils import LIB
from geopolars.datatypes import LineStringType, MultiLineStringType
from geopolars.geo._dispatch import on_geometry

if TYPE_CHECKING:
    import polars as pl

    from geopolars._typing import IntoExprColumn
    from geopolars.datatypes import GeoArrowType


def _is_ring(column: pl.Expr, geometry: GeoArrowType) -> pl.Expr:
    if not isinstance(geometry, (LineStringType, MultiLineStringType)):
        msg = (
            f"is_ring expects a linestring or multilinestring column, got: {geometry!r}"
        )
        raise TypeError(msg)
    return register_plugin_function(
        plugin_path=LIB,
        args=[column],
        function_name="is_ring",
        is_elementwise=True,
    )


@doc()
def is_ring(geometry: IntoExprColumn) -> pl.Expr:
    """Whether a linestring is a ring.
    A (valid) ring needs at least 4 vertices to enclose an area.
    Its last vertex must lie exactly the same place as its first, in x, y, and z.
    {ring_ends_nan}

    A multilinestring is a ring when its consecutive parts chain into one ring.
    Each part then ends where the next starts, and the last ends where the first starts.
    As each joint counts once, the joined line needs at least 4 vertices.
    An empty part breaks the chain.

    =======================  =======
    in                       out
    =======================  =======
    `PointXY[ZM]`            refused
    `LineStringXY[ZM]`       `bool`
    `PolygonXY[ZM]`          refused
    `MultiPointXY[ZM]`       refused
    `MultiLineStringXY[ZM]`  `bool`
    `MultiPolygonXY[ZM]`     refused
    =======================  =======

    m is a measure along the line rather than a position, so it is not compared.
    4 vertices is a triangle plus the one closing it, so a closed line with fewer is no ring.

    An empty linestring or multilinestring is no ring. A null linestring gives a null result.

    This is what the polygon constructors check every ring against.

    .. code-block:: python

        df.select(geo.is_ring("route"))
    """
    return on_geometry(geometry, _is_ring)
