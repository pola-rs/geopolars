use geopolars_compute::native::{
    line_strings_with_added_parts, multi_line_strings_with_added_parts,
    multi_points_with_added_parts, multi_polygons_with_added_parts, points_with_added_parts,
    polygons_with_added_parts,
};
use geopolars_compute::{EmptyParts, NullParts};
use geopolars_views::{
    downcast, Coords, GeometryArray, Kind, LineStringArray, MultiLineStringArray, MultiPointArray,
    MultiPolygonArray, PointArray, PolygonArray,
};
use polars_arrow::array::Array;
use polars_core::prelude::PolarsResult;

use crate::parts::{lines_per_row, points_per_row, polygons_per_row};

/// Adds `parts` to every geometry in `base_geometry`, one chunk of a `kind` column's storage.
/// Implements the Python `add_parts`.
/// `parts` only holds a single part per row if `listed=false`.
pub fn add_parts(
    base_geometry: &dyn Array,
    kind: Kind,
    parts: &dyn Array,
    listed: bool,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> PolarsResult<GeometryArray> {
    let rows = |what| downcast(base_geometry, what);
    Ok(match kind {
        Kind::Point | Kind::MultiPoint => {
            let parts = points_per_row(parts, listed, null_parts)?;
            GeometryArray::MultiPoint(match kind {
                Kind::Point => {
                    let points = PointArray::new(Coords::new(base_geometry)?);
                    points_with_added_parts(points, parts, null_parts, empty_parts)
                }
                _ => {
                    let base = MultiPointArray::new(rows("a list of coordinates")?)?;
                    multi_points_with_added_parts(&base, parts, null_parts, empty_parts)
                }
            })
        }
        Kind::LineString | Kind::MultiLineString => {
            let parts = lines_per_row(parts, listed, null_parts)?;
            GeometryArray::MultiLineString(match kind {
                Kind::LineString => {
                    let lines = LineStringArray::new(rows("a list of coordinates")?)?;
                    line_strings_with_added_parts(lines, parts, null_parts, empty_parts)
                }
                _ => {
                    let base = MultiLineStringArray::new(rows("a list of linestrings")?)?;
                    multi_line_strings_with_added_parts(&base, parts, null_parts, empty_parts)
                }
            })
        }
        Kind::Polygon | Kind::MultiPolygon => {
            let parts = polygons_per_row(parts, listed, null_parts)?;
            GeometryArray::MultiPolygon(match kind {
                Kind::Polygon => {
                    let polygons = PolygonArray::new(rows("a list of rings")?)?;
                    polygons_with_added_parts(polygons, parts, null_parts, empty_parts)
                }
                _ => {
                    let base = MultiPolygonArray::new(rows("a list of polygons")?)?;
                    multi_polygons_with_added_parts(&base, parts, null_parts, empty_parts)
                }
            })
        }
    })
}
