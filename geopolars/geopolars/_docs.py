"""Docstring sections that several functions share.

A docstring names a section as `{section}`, and `doc` fills it in.
Some sections have placeholders of their own, such as `{output}`.
The keyword arguments of `doc` fill those.
"""

from __future__ import annotations

import inspect
from string import Formatter
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable

T = TypeVar("T")


def _badge(colour: str, text: str) -> str:
    return f":bdg-{colour}:`{text}`"


# A docstring builds the table of what an expression requires
# from `{validity_table_start}`, one row per requirement, and `{validity_table_end}`.
# A row is a requirement, two spaces and an outcome: `{requires_ogc_validity}  {unexpected_results}`.
# Every requirement is padded to the widest,
# so that its outcome starts in the second column of the RST table.
_REQUIREMENTS = {
    "requires_no_nested_nulls": _badge("secondary", "requires no nested nulls"),
    "requires_valid_geoarrow": _badge("info", "requires valid GeoArrow"),
    "requires_ogc_validity": _badge("warning", "requires OGC validity"),
    "requires_simple": _badge("primary", "requires simple geometries"),
}
_OUTCOMES = {
    "unexpected_results": "may give unexpected results",
    "raises_errors": "can raise errors",
    "unexpected_results_or_errors": "may give unexpected results, or raise errors",
}
_REQUIREMENT_WIDTH = max(map(len, _REQUIREMENTS.values()))
_VALIDITY_TABLE_BORDER = (
    f"{'=' * _REQUIREMENT_WIDTH}  {'=' * max(map(len, _OUTCOMES.values()))}"
)

_RING_ENDS_NAN = (
    "The ends of a ring are compared as in Polars, so a NaN is the same as a NaN."
)

_shared_docs = {
    "no_validity_required": _badge("success", "no validity required"),
    "validity_table_start": f"""\
{_VALIDITY_TABLE_BORDER}
{"requirement".ljust(_REQUIREMENT_WIDTH)}  if not met, it
{_VALIDITY_TABLE_BORDER}""",
    **{name: badge.ljust(_REQUIREMENT_WIDTH) for name, badge in _REQUIREMENTS.items()},
    **_OUTCOMES,
    "validity_table_end": _VALIDITY_TABLE_BORDER,
    "computed_by_geos_dropping_z_and_m": """\
Computed by GEOS.
This operation drops z and m.""",
    "computed_by_geos_keeping_z": """\
Computed by GEOS.
This operation keeps z, but drops m.""",
    "coincidence_axes": """\
Coordinates are compared in x and y, and by default in z and m too,
if they have those dimensions.
With `include_z=False`, they do not have to match in z,
and with `include_m=False`, not in m.
Either flag is ignored for a geometry without that axis.""",
    "coincidence_tolerance": """\
By default, the coordinates have to be exactly equal.
Setting `abs_tol` or `rel_tol` only requires them to be close on every compared axis,
as in `pl.Expr.is_close`.
A tolerance that is not set then counts as `0.0`.""",
    "coincidence_nan": """\
A NaN coincides with a NaN, as with `==` in Polars.
With a tolerance it does too, as with `pl.Expr.is_close(..., nans_equal=True)`.""",
    "tolerance_range": """\
A tolerance cannot be negative or NaN.
An infinite one makes any two finite values close, but an infinity only close to itself.""",
    "ring_ends_nan": _RING_ENDS_NAN,
    "closing_rings": f"""\
See the common arguments page for CloseRings.
{_RING_ENDS_NAN}
For a ring with the first vertex as F and the last as L:

===============================  =============  ==================================================================
ends                             result         with snapping
===============================  =============  ==================================================================
x or y differ                    F is appended  F is appended
x and y the same, z differs      F is appended  `snap_z=True`: L gets the z of F (and its m too if `snap_m=True`)
x, y, and z the same, m differs  left as it is  `snap_m=True`: L gets the m of F
===============================  =============  ==================================================================

An appended F brings its own z and m, so the ring is closed in every axis.""",
    "flag_for_absent_axis": """\
A flag for an axis requires only does something if the geometry has that axis.
If the geometry does not have the specific axis, the flag is ignored. """,
    "empty_point": """\
The empty point has NaN on every axis it has,
as described under "Empty geometries" in `docs/source/geo/concepts/nulls-nan-and-empty.md`.""",
    "selected_coordinate_actions": """\
`action` says what happens to a coordinate {selected}:

=============  =======================
`action`       a coordinate {selected}
=============  =======================
`"drop"`       is removed
`"set_empty"`  gets NaN on every axis
`"set_null"`   makes its row null
=============  =======================

`"drop"` turns a point into the empty point, as a point cannot lose its coordinate.
A linestring or ring that loses every vertex becomes empty in the same way.
`"drop"` also counts a ring that is not closed (see `is_valid_geoarrow`) as too short (see below).
This holds even for a ring that was already open in the input and lost no vertex.
`"set_empty"` and `"set_null"` keep every vertex, so they ignore `short_lines`.
As the emptied vertices stay, a ring with only one of its ends emptied is no longer closed.""",
    "short_lines": """\
This operation removes coordinates, which can leave a linestring or ring too short.
A linestring is too short with a single vertex, and a ring with fewer than 4.
This also holds for input that was too short already.
What is done with these is determined by `short_lines`:

=============  ==============================
`short_lines`  a too-short linestring or ring
=============  ==============================
`"null"`       makes its row null
`"keep"`       stays as it is, e.g. `[A]`, or a ring `[A, B, A]`
`"empty"`      becomes empty
=============  ==============================

Note that an empty exterior ring makes a polygon invalid by OGC,
unless every hole of it is empty too (the empty polygon).""",
    "constructed_geoarrow_valid": """\
Every geometry this functions builds is valid by `is_valid_geoarrow`,
but it might not be valid by `is_valid_ogc`, nor simple (see `is_simple`).""",
    "null_inside_row": """\
A null anywhere inside a row (such as a null vertex, or a null coordinate value)
makes the whole row null,
as described under "Nulls" in `docs/source/geo/concepts/nulls-nan-and-empty.md`.""",
    "empty_and_null": """\
An empty geometry gives an empty {output}, and a null one a null {output}.""",
    "keeps_type_dimension_and_crs": """\
The type, dimension and CRS of the output geometry are kept from the input.""",
    "keeps_dimension_and_crs": """\
The result keeps the input's dimension and CRS.""",
    "paired_rows": """\
`{geometry}` and `{parts}` have the same number of rows.
Either can also have a single row, which then goes with every row of the other.""",
    "null_on_either_side": """\
A null geometry on either side gives a null {output}, whatever the other side is.
Such a row does not go to GEOS, so it never raises.""",
    "broadcast_single_geometry": """\
If you pass a single geometry on either side, it is {paired_with} every row of the other.""",
    "same_crs": """\
`{parts}` have to declare the same CRS as `{geometry}`, or neither may declare one.
Bare coordinates and an untyped null (`pl.lit(None)`) cannot declare a CRS,
so they go with any.

.. list-table::
    :header-rows: 1

    * - `{geometry}`
      - `{parts}`
      - result
    * - declares X
      - declares X
      - accepted
    * - declares none
      - declares none
      - accepted
    * - anything
      - bare coordinates, or `pl.lit(None)`
      - accepted
    * - declares X
      - declares none, or the other way round
      - refused
    * - declares X
      - declares Y
      - refused""",
    "same_crs_pair": """\
`a` and `b` have to declare the same CRS, or neither one.
If the CRSs differ (or only one has a CRS, and the other does not), an error is raised at plan time.""",
    "null_parts": """\
What a null {part} does is set by `null_parts`.
A null {part} is a null row of `{parts}`, a null in a list of them,
or one with a null anywhere inside it (such as a null vertex, or a null coordinate value).
An untyped null (`pl.lit(None)`) as `{parts}` is null on every row.

============  =============
`null_parts`  a null {part}
============  =============
`"drop"`      is left out; the other {parts} of the row are still added
`"null"`      makes the result null
============  =============""",
    "ignores_empty_and_invalid": """\
This operation ignores empty and invalid geometries.
Empty and invalid geometries stay empty or invalid.""",
    "on_row_error": """\
This expression can error on individual rows. How these are handled is determined by `on_row_error`.
See :ref:`on_row_error <arg-on_row_error>` on the Common arguments page.""",
    "on_out_of_bounds": """\
What this expression does with a row holding a coordinate outside the bounds of its CRS
is set by `on_out_of_bounds`. `crs_bounds` picks the bounds.
See :ref:`on_out_of_bounds <arg-on_out_of_bounds>` on the Common arguments page.""",
    "geos_errors": """\
If GEOS returns an error for a row, it is handled through `on_row_error`.""",
    "geos_non_finite": """\
GEOS cannot handle a vertex with a NaN or infinite x or y, nor an empty point nested in a geometry.
By default, `early_coord_check` sends a row with such a vertex to `on_row_error` instead of to GEOS.
With `early_coord_check="off"`, such a vertex goes to GEOS, which is allowed to deal with it how it wants.
GEOS handles these internal empties or invalid points differently per operation,
so you might not get the same results.""",
    "crs_without_ellipsoid": """\
A CRS that is not defined on longitude/latitude,
such as a geocentric one or a local engineering grid, has no ellipsoid to measure along,
so it is refused while the plan is built.
Pass `distance_method="planar"` to measure it on its `x` and `y` anyway.""",
    "distance_method_default": """\
The default, `distance_method="auto"`, measures `"planar"` without a CRS,
and `"geodesic"` in a CRS that is not projected, such as one in longitude/latitude.
It measures a projected CRS `"planar"` when the CRS keeps {measured} within {tolerance}
in at least half of its area of use, as a UTM zone or a national grid does.
It measures any other projected CRS `"geodesic"`.
That includes polar, conic, and Mercator CRSes, and a CRS for which PROJ knows no area of use.
With `distortion="ignore"`, it measures every projected CRS `"planar"`.
An explicit `"planar"` always measures on the plane, and never checks or refuses a CRS.
See :ref:`distance_method <arg-distance_method>` on the Common arguments page.""",
    "distortion": """\
When `distance_method="auto"` measures on the plane of a CRS,
`distortion` checks every coordinate against the part of the area of use where the CRS keeps {measured} within {tolerance}.
That part is a rectangle, so a coordinate just past the area of use fails too.
The default, `distortion="error"`, fails a row with a coordinate outside it (see `on_row_error`).
`distortion="null"` makes such a row null instead, whatever `on_row_error` says.
`distortion` has no effect with `"planar"` or `"geodesic"`, nor without a CRS.
See :ref:`distortion <arg-distortion>` on the Common arguments page for where the plane is accurate enough.""",
    "early_coord_check": """\
This expression can check for NaNs and nested empty points early.
See :ref:`early_coord_check <arg-early_coord_check>` on the Common arguments page.""",
    "empty_polygon_exterior": """\
A polygon with an empty exterior cannot have non-empty holes according to OGC.
What this expression does when it would result in one is set by `empty_polygon_exterior`.
See :ref:`empty_polygon_exterior <arg-empty_polygon_exterior>` on the Common arguments page.""",
    "new_ring_orientation": """\
By default (`new_ring_orientation="keep"`), the rings run as GEOS gives them.
This is usually the exterior clockwise, with the holes counter-clockwise, but not always!
With `"ccw"` or `"cw"`, the exterior runs that way instead, at a minimal performance cost.
The holes then run against it with `new_holes="opposite"` (the default), or along it with `"same"`.
See :ref:`new_ring_orientation <arg-new_ring_orientation>` on the Common arguments page.""",
    "overlay_splitting": """\
By default (`promote_to_multi="auto"`), the result is the multi kind wherever it can split,
which holds every part.
With `"never"`, a row whose result has several parts raises instead.
`"always"` gives the multi kind for every input, even one whose result cannot split.
See :ref:`promote_to_multi <arg-promote_to_multi>` on the Common arguments page.""",
    "overlay_z": """\
The output has z as soon as either input has it.
Where only one input has z, GEOS fills it in for the other.
Where a line crosses or runs along an edge with z, its z is interpolated along that edge.
Any other vertex, and any point, only gets a rough estimate:
the average z of the vertices with z in the same cell of a 3 by 3 grid over both inputs.
A point on a line with z can therefore be far off from the z interpolated there.""",
    "overlay_crs": """\
The result has the CRS of `a`.""",
    "origin_per_column_or_row": """\
- one point for the whole column, as `(x, y)` or `(x, y, z)`, or
- a `geoarrow.point` column (or a single point) with a point for every geometry,
  such as `geo.mean_coordinate("shape")` to {verb} each geometry about its own middle.
  A geometry whose origin is null comes out null.
  An origin column that declares a CRS has to declare the geometry's.""",
    "angle_unit": """\
{angles} in degrees, or in radians with `unit="rad"`.
See :ref:`unit <arg-unit>` on the Common arguments page.""",
    "about_centroid_accepts": """\
Only linestrings and polygons are accepted.
A point is refused, as it would return itself.
A multi-geometry is refused too, (TODO: now that `centroid` gives a single centroid for multis, we can start taking this). 
Any other geometry without a centroid, such as a line without length,
goes to `on_row_error` (see `centroid` for every such case).""",
    "about_centroid_method": """\
`weighing_method` measures the centroid as `centroid` does.""",
    # TODO: Describe in the constructors' docstrings how `crs` labels the result:
    # it sets a CRS where none is declared,
    # and refuses a different declared one rather than reprojecting (`MetadataKwargs::apply`).
    # Only `polygons_from_rings_in_separate_columns` describes it now.
    "decode_into_dtype": """\
{encoding} can mix geometries row by row, but a Polars column has one dtype,
so `dtype` names the concrete type to decode into, e.g. `PolygonXY`.
A polygon also fits into `MultiPolygonXY` (and likewise for the other kinds),
but any other geometry that does not fit is an error,
as described under "One kind per column" in `docs/source/geo/concepts/geometry-types.md`.

The metadata of a `{encoding_dtype}` column is carried over, and `crs` labels the result
the same way it does for the constructors.""",
    "box_of_coordinates": """\
The bounds are the minimum and maximum of the stored coordinates.
A NaN is skipped.
z and m are bounded like x and y.""",
    "box_around_the_globe": """\
With a geographic CRS, `x` is then brought back into `[-180, 180]`
(or the same in the CRS's unit).
`xmin` lands in `[-180, 180]`, and `xmax` moves by the same turns:
coordinates running from 170 to 190 get a box from 170 to -170,
which is how a box crosses the antimeridian (`xmin > xmax`),
and ones from 540 to 545 get a box from -180 to -175.
Ones spanning a full turn or more get `-180` to `180`.
Coordinates that cross the antimeridian without leaving that range,
such as a line from 170 straight to -170, cannot be told apart
from ones going the long way round, and get a box from -170 to 170.
Without a geographic CRS the bounds are left as they are.""",
    "empty_box": """\
Without any coordinates (or with only empty points), the box is empty:
`inf` to `-inf` in every range.""",
    "crs_forms": """\
`crs` is anything PROJ accepts:
e.g. PROJJSON, WKT or an `AUTH:CODE` format such as `"EPSG:4326"`.""",
    "projected_plane_xy": """\
This looks at a projected plane.
Only x and y are looked at. z and m are ignored.""",
    "null_ring_input": """\
A null {input} gives a null result,
and so does one with a null vertex, or one that is not finite in x or y.""",
    "measure": """\
`m` is a *measure*, a value carried per vertex, such as a timestamp,
as described under "Dimensions" in `docs/source/geo/concepts/geometry-types.md`.""",
}


def fill_docstring(docstring: str, kwargs: dict[str, str]) -> str:
    """Fill the `{section}`s of a docstring with the `@doc` decorator.

    The docstring is dedented first,
    so a section's lines line up with the lines around it.
    """
    template = inspect.cleandoc(docstring)
    names = {name for _, name, _, _ in Formatter().parse(template) if name}
    shared = {
        name: _shared_docs[name].format(**kwargs)
        for name in names & _shared_docs.keys()
    }
    return template.format(**{**shared, **kwargs})


def doc(**kwargs: str) -> Callable[[T], T]:
    """Fill the `{section}`s of a function's or class's docstring.

    As editors don't run decorators,
    `make wheel` also writes the filled docstrings into the wheel's source
    (see `scripts/expand_docstrings.py`).
    """

    def decorator(obj: T) -> T:
        if obj.__doc__ is None:  # Stripped with `python -OO`.
            return obj
        obj.__doc__ = fill_docstring(obj.__doc__, kwargs)
        return obj

    return decorator
