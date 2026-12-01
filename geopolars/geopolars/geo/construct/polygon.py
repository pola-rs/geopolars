"""Building polygons and multipolygons."""

from __future__ import annotations

from typing import TYPE_CHECKING

from polars.plugins import register_plugin_function

from geopolars._docs import doc
from geopolars._typing import NullParts
from geopolars._utils import LIB, validate_one_of
from geopolars.geo.construct._common import (
    _from_columns,
    _gather,
    _polygon_kwargs,
)

if TYPE_CHECKING:
    import polars as pl

    from geopolars._typing import IntoExprColumn
    from geopolars.geo.close_rings import CloseRings


@doc()
def polygons_from_rings_in_single_column(
    rings: IntoExprColumn,
    *,
    crs: str | None = None,
    close: CloseRings | None = None,
) -> pl.Expr:
    """Build a `geoarrow.polygon` column out of lists of rings.

    {no_validity_required}

    `rings` is a list column holding one list per polygon, of either
    `geoarrow.linestring` values or the bare vertex lists a linestring wraps. The
    first ring of a polygon is its exterior ring; the rest are its holes.

    {null_inside_row}

    Every ring has to be a ring (see :func:`~geopolars.geo.is_ring`):
    at least 4 vertices, the last one repeating the first.
    A polygon with a ring that is not one is null in the result.
    An empty hole is accepted next to an exterior that is a ring,
    and a polygon whose rings are all empty is the empty polygon.
    With `close=CloseRings(...)`, an open ring is first closed as `close_rings` does.
    A ring that is still too short after that stays refused.

    {closing_rings}

    {flag_for_absent_axis}

    Rings normally arrive grouped, one linestring at a time:

    .. code-block:: python

        (
            df.group_by("plot", "ring", maintain_order=True)
            .agg(
                geo.line_string_from_vertices(
                    geo.point("lon", "lat").implode()
                ).alias("ring")
            )
            .group_by("plot", maintain_order=True)
            .agg(
                geo.polygons_from_rings_in_single_column(
                    pl.col("ring").implode()
                ).alias("plot")
            )
        )
    """
    return _gather("polygon", rings, _polygon_kwargs(crs, close))


@doc(parts="holes", part="hole", geometry="exterior")
def polygons_from_rings_in_separate_columns(
    exterior: IntoExprColumn,
    holes: IntoExprColumn | None = None,
    *,
    crs: str | None = None,
    close: CloseRings | None = None,
    null_parts: NullParts = "null",
) -> pl.Expr:
    """Build a `geoarrow.polygon` column out of an exterior ring and its holes.

    {no_validity_required}

    `exterior` holds one ring per polygon,
    as a `geoarrow.linestring`, a `geoarrow.multipoint`, or a list of its points.
    `holes` holds one ring per polygon, a list of them, or a multilinestring,
    each ring spelled like the exterior.
    Bare coordinates (the storage of points) work in place of the points.
    Without `holes`, no polygon has holes.

    {paired_rows}

    A null exterior, or one with a null anywhere inside it, gives a null polygon.

    {null_parts}

    The polygon takes the CRS of the exterior,
    or that of the holes if the exterior is bare coordinates.
    The exterior and the holes have to declare the same CRS, or neither may declare one.
    Bare coordinates go with any CRS.
    `crs` sets the CRS of an exterior or holes that declare none,
    and refuses one that already declares another.
    Rings are checked (and closed with `close`)
    as in :func:`~geopolars.geo.polygons_from_rings_in_single_column`.

    .. code-block:: python

        outer = ways.filter(role="outer").group_by("relation").agg(
            geo.line_string_from_vertices(
                geo.point("lon", "lat").implode()
            ).alias("outer")
        )
        inner = (
            ways.filter(role="inner")
            .group_by("relation", "way")
            .agg(
                geo.line_string_from_vertices(
                    geo.point("lon", "lat").implode()
                ).alias("inner")
            )
            .group_by("relation")
            .agg("inner")
        )
        # A relation without inner ways gets null holes, which `"drop"` leaves out.
        outer.join(inner, on="relation", how="left").select(
            geo.polygons_from_rings_in_separate_columns("outer", "inner", null_parts="drop")
        )
    """
    validate_one_of("null_parts", null_parts, NullParts)
    return register_plugin_function(
        plugin_path=LIB,
        args=[exterior] if holes is None else [exterior, holes],
        function_name="polygon_rings_in_separate_columns",
        is_elementwise=True,
        # Mirrors `SeparateRingsKwargs` in `src/expr/construct.rs`.
        kwargs={**_polygon_kwargs(crs, close), "null_parts": null_parts},
    )


@doc()
def polygons_from_coordinates(
    x: IntoExprColumn,
    y: IntoExprColumn,
    z: IntoExprColumn | None = None,
    m: IntoExprColumn | None = None,
    *,
    crs: str | None = None,
    close: CloseRings | None = None,
) -> pl.Expr:
    """Build a `geoarrow.polygon` column from one coordinate column per axis.

    {no_validity_required}

    Each is a `List[Float64]`, holding the exterior ring of one polygon per row.
    Polygons created by this expression can therefore not have any holes.
    For those, use :func:`~geopolars.geo.polygons_from_nested_coordinates`
    or :func:`~geopolars.geo.polygons_from_rings_in_separate_columns`.

    .. code-block:: python

        df.select(geo.polygons_from_coordinates("lon", "lat"))

    Nulls are handled, and rings checked (and closed with `close`),
    as in :func:`~geopolars.geo.polygons_from_rings_in_single_column`.
    """
    return _from_columns("polygon_coords", x, y, z, m, _polygon_kwargs(crs, close))


@doc()
def polygons_from_nested_coordinates(
    x: IntoExprColumn,
    y: IntoExprColumn,
    z: IntoExprColumn | None = None,
    m: IntoExprColumn | None = None,
    *,
    crs: str | None = None,
    close: CloseRings | None = None,
) -> pl.Expr:
    """Build a `geoarrow.polygon` column from one coordinate column per axis.

    {no_validity_required}

    Each is a `List[List[Float64]]`: one list per polygon, of one list per ring.
    The first ring of a polygon is its exterior ring, and the rest are its holes.
    See :func:`~geopolars.geo.polygons_from_coordinates`
    for polygons without holes, one ring per row.

    .. code-block:: python

        df.select(geo.polygons_from_nested_coordinates("lon", "lat"))

    Nulls are handled, and rings checked (and closed with `close`),
    as in :func:`~geopolars.geo.polygons_from_rings_in_single_column`.
    """
    return _from_columns(
        "polygon_nested_coords", x, y, z, m, _polygon_kwargs(crs, close)
    )


@doc()
def multi_polygons_from_polygons(
    polygons: IntoExprColumn,
    *,
    crs: str | None = None,
    close: CloseRings | None = None,
) -> pl.Expr:
    """Build a `geoarrow.multipolygon` column out of lists of polygons.

    {no_validity_required}

    Takes either a list of polygons, or bare lists of rings.

    .. code-block:: python

        (
            df.group_by("country", "island", "ring", maintain_order=True)
            .agg(
                geo.line_string_from_vertices(
                    geo.point("lon", "lat").implode()
                ).alias("ring")
            )
            .group_by("country", "island", maintain_order=True)
            .agg(
                geo.polygons_from_rings_in_single_column(
                    pl.col("ring").implode()
                ).alias("island")
            )
            .group_by("country", maintain_order=True)
            .agg(
                geo.multi_polygons_from_polygons(
                    pl.col("island").implode()
                ).alias("country")
            )
        )

    Nulls are handled, and rings checked (and closed with `close`),
    as in :func:`~geopolars.geo.polygons_from_rings_in_single_column`.
    A multipolygon with a polygon that fails this is null in the result.
    """
    return _gather("multipolygon", polygons, _polygon_kwargs(crs, close))


@doc()
def multi_polygons_from_coordinates(
    x: IntoExprColumn,
    y: IntoExprColumn,
    z: IntoExprColumn | None = None,
    m: IntoExprColumn | None = None,
    *,
    crs: str | None = None,
    close: CloseRings | None = None,
) -> pl.Expr:
    """Build a `geoarrow.multipolygon` column from one coordinate column per axis.

    {no_validity_required}

    Each is a `List[List[Float64]]`: one list per multipolygon,
    of the exterior ring of each of its polygons.
    Multipolygons created by this expression can therefore not have any holes.
    For those, use :func:`~geopolars.geo.multi_polygons_from_nested_coordinates`
    or :func:`~geopolars.geo.multi_polygons_from_polygons`.

    .. code-block:: python

        df.select(geo.multi_polygons_from_coordinates("lon", "lat"))

    Nulls are handled, and rings checked (and closed with `close`),
    as in :func:`~geopolars.geo.polygons_from_rings_in_single_column`.
    A multipolygon with a polygon that fails this is null in the result.
    """
    return _from_columns("multipolygon_coords", x, y, z, m, _polygon_kwargs(crs, close))


@doc()
def multi_polygons_from_nested_coordinates(
    x: IntoExprColumn,
    y: IntoExprColumn,
    z: IntoExprColumn | None = None,
    m: IntoExprColumn | None = None,
    *,
    crs: str | None = None,
    close: CloseRings | None = None,
) -> pl.Expr:
    """Build a `geoarrow.multipolygon` column from one coordinate column per axis.

    {no_validity_required}

    Each is a `List[List[List[Float64]]]`: polygons, then rings, then coordinates.
    The first ring of every polygon is its exterior ring, and the rest are its holes.
    See :func:`~geopolars.geo.multi_polygons_from_coordinates`
    for multipolygons without holes.

    .. code-block:: python

        df.select(geo.multi_polygons_from_nested_coordinates("lon", "lat"))

    Nulls are handled, and rings checked (and closed with `close`),
    as in :func:`~geopolars.geo.polygons_from_rings_in_single_column`.
    A multipolygon with a polygon that fails this is null in the result.
    """
    return _from_columns(
        "multipolygon_nested_coords", x, y, z, m, _polygon_kwargs(crs, close)
    )
