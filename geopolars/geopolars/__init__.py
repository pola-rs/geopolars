"""Polars plugin expressions, with a statically-typed namespace accessor.

In code organisation, the layering is one-directional:
`expr` (namespaces) -> the functional modules -> `datatypes`.
There should be no links the other direction.
"""

import importlib.util
from types import ModuleType

from geopolars import datatypes
from geopolars.add_holes import add_holes
from geopolars.add_parts import add_parts
from geopolars.affine import (
    affine_transform,
    rotate,
    rotate_about_centroid,
    scale,
    scale_about_centroid,
    skew,
    skew_about_centroid,
    translate,
)
from geopolars.area import area
from geopolars.boundary import boundary
from geopolars.bounds import bounds, total_bounds
from geopolars.buffer import buffer
from geopolars.centroid import centroid
from geopolars.close_rings import CloseRings, close_rings
from geopolars.construct.box import box
from geopolars.construct.linestring import (
    line_string,
    line_string_from_columns,
    line_string_from_vertices,
    multi_line_string,
    multi_line_string_from_columns,
    multi_line_string_from_line_strings,
)
from geopolars.construct.point import (
    multi_point,
    multi_point_from_columns,
    multi_point_from_points,
    point,
)
from geopolars.construct.polygon import (
    multi_polygons_from_coordinates,
    multi_polygons_from_nested_coordinates,
    multi_polygons_from_polygons,
    polygons_from_coordinates,
    polygons_from_nested_coordinates,
    polygons_from_rings_in_separate_columns,
    polygons_from_rings_in_single_column,
)
from geopolars.convex_hull import convex_hull
from geopolars.coordinates import m, x, y, z
from geopolars.count_coordinates import count_coordinates
from geopolars.crs import crs, crs_to_projjson, is_geographic, set_crs, to_crs
from geopolars.datatypes import (
    BoxType,
    BoxXY,
    BoxXYM,
    BoxXYZ,
    BoxXYZM,
    LineStringType,
    LineStringXY,
    LineStringXYM,
    LineStringXYZ,
    LineStringXYZM,
    MultiLineStringType,
    MultiLineStringXY,
    MultiLineStringXYM,
    MultiLineStringXYZ,
    MultiLineStringXYZM,
    MultiPointType,
    MultiPointXY,
    MultiPointXYM,
    MultiPointXYZ,
    MultiPointXYZM,
    MultiPolygonType,
    MultiPolygonXY,
    MultiPolygonXYM,
    MultiPolygonXYZ,
    MultiPolygonXYZM,
    PointType,
    PointXY,
    PointXYM,
    PointXYZ,
    PointXYZM,
    PolygonType,
    PolygonXY,
    PolygonXYM,
    PolygonXYZ,
    PolygonXYZM,
    Wkb,
    Wkt,
)
from geopolars.difference import difference
from geopolars.distance import distance

# Importing this registers the namespaces on pl.Expr as a side effect.
from geopolars.expr import PluginExpr, as_plugin, col
from geopolars.exterior import exterior
from geopolars.filter_coordinates import NonFinite, filter_coordinates
from geopolars.fix_out_of_bounds import OutOfBounds, fix_out_of_bounds
from geopolars.force_dimension import force_2d, force_3d, force_m, without_m
from geopolars.has_repeats_in_succession import has_repeats_in_succession
from geopolars.hausdorff_line_between import hausdorff_line_between
from geopolars.interior import interior
from geopolars.intersection import intersection
from geopolars.io import with_covering
from geopolars.is_ccw import is_ccw
from geopolars.is_empty import is_empty
from geopolars.is_equal import is_equal
from geopolars.is_ring import is_ring
from geopolars.is_simple import is_simple
from geopolars.is_topologically_equal import is_topologically_equal
from geopolars.is_valid import (
    is_valid_geoarrow,
    is_valid_ogc,
    null_out_invalid_geoarrow,
    null_out_invalid_ogc,
)
from geopolars.join_line_strings import join_line_strings
from geopolars.length import length
from geopolars.line_interpolate_point import line_interpolate_point
from geopolars.mean_coordinate import mean_coordinate
from geopolars.offset_curve import offset_curve
from geopolars.parts import parts
from geopolars.relate import relate
from geopolars.remove_repeats_in_succession import remove_repeats_in_succession
from geopolars.reverse import reverse
from geopolars.rings_overlap import rings_overlap
from geopolars.shortest_line_between import shortest_line_between
from geopolars.simplify import simplify
from geopolars.snap_to_grid import snap_to_grid
from geopolars.sort_parts import sort_parts
from geopolars.to_ccw import to_ccw, to_cw
from geopolars.to_polygon import to_polygon
from geopolars.trajectory_distance import trajectory_distance
from geopolars.wkb import from_wkb, to_wkb
from geopolars.wkt import from_wkt, to_wkt
from geopolars.wrap_longitude import wrap_longitude

__all__ = [
    "BoxType",
    "BoxXY",
    "BoxXYM",
    "BoxXYZ",
    "BoxXYZM",
    "CloseRings",
    "LineStringType",
    "LineStringXY",
    "LineStringXYM",
    "LineStringXYZ",
    "LineStringXYZM",
    "MultiLineStringType",
    "MultiLineStringXY",
    "MultiLineStringXYM",
    "MultiLineStringXYZ",
    "MultiLineStringXYZM",
    "MultiPointType",
    "MultiPointXY",
    "MultiPointXYM",
    "MultiPointXYZ",
    "MultiPointXYZM",
    "MultiPolygonType",
    "MultiPolygonXY",
    "MultiPolygonXYM",
    "MultiPolygonXYZ",
    "MultiPolygonXYZM",
    "NonFinite",
    "OutOfBounds",
    "PluginExpr",
    "PointType",
    "PointXY",
    "PointXYM",
    "PointXYZ",
    "PointXYZM",
    "PolygonType",
    "PolygonXY",
    "PolygonXYM",
    "PolygonXYZ",
    "PolygonXYZM",
    "Wkb",
    "Wkt",
    "add_holes",
    "add_parts",
    "affine_transform",
    "area",
    "as_plugin",
    "boundary",
    "bounds",
    "box",
    "buffer",
    "centroid",
    "close_rings",
    "col",
    "convex_hull",
    "count_coordinates",
    "crs",
    "crs_to_projjson",
    "datatypes",
    "difference",
    "distance",
    "exterior",
    "filter_coordinates",
    "fix_out_of_bounds",
    "force_2d",
    "force_3d",
    "force_m",
    "from_wkb",
    "from_wkt",
    "has_repeats_in_succession",
    "hausdorff_line_between",
    "interior",
    "intersection",
    "is_ccw",
    "is_empty",
    "is_equal",
    "is_geographic",
    "is_ring",
    "is_simple",
    "is_topologically_equal",
    "is_valid_geoarrow",
    "is_valid_ogc",
    "join_line_strings",
    "length",
    "line_interpolate_point",
    "line_string",
    "line_string_from_columns",
    "line_string_from_vertices",
    "m",
    "mean_coordinate",
    "multi_line_string",
    "multi_line_string_from_columns",
    "multi_line_string_from_line_strings",
    "multi_point",
    "multi_point_from_columns",
    "multi_point_from_points",
    "multi_polygons_from_coordinates",
    "multi_polygons_from_nested_coordinates",
    "multi_polygons_from_polygons",
    "null_out_invalid_geoarrow",
    "null_out_invalid_ogc",
    "offset_curve",
    "parts",
    "point",
    "polygons_from_coordinates",
    "polygons_from_nested_coordinates",
    "polygons_from_rings_in_separate_columns",
    "polygons_from_rings_in_single_column",
    "relate",
    "remove_repeats_in_succession",
    "reverse",
    "rings_overlap",
    "rotate",
    "rotate_about_centroid",
    "scale",
    "scale_about_centroid",
    "set_crs",
    "shortest_line_between",
    "simplify",
    "skew",
    "skew_about_centroid",
    "snap_to_grid",
    "sort_parts",
    "to_ccw",
    "to_crs",
    "to_cw",
    "to_polygon",
    "to_wkb",
    "to_wkt",
    "total_bounds",
    "trajectory_distance",
    "translate",
    "with_covering",
    "without_m",
    "wrap_longitude",
    "x",
    "y",
    "z",
]

# Polars re-exports this package as `polars.geo`.
# Labelling the API with that module makes reprs, docs and pickles point there.
# It waits until Polars has that module, as a pickle that points to a missing module cannot be loaded.
if importlib.util.find_spec("polars.geo") is not None:
    for _name in __all__:
        _obj = globals()[_name]
        if not isinstance(_obj, ModuleType):
            _obj.__module__ = "polars.geo"
