use geopolars_compute::inner_nulls::{
    propagate_inner_nulls_of_line_strings, propagate_inner_nulls_of_multi_line_strings,
    propagate_inner_nulls_of_multi_points, propagate_inner_nulls_of_multi_polygons,
    propagate_inner_nulls_of_points, propagate_inner_nulls_of_polygons,
};
use geopolars_compute::native::{
    line_strings_with_added_parts, multi_line_strings_with_added_parts,
    multi_points_with_added_parts, multi_polygons_with_added_parts, points_with_added_parts,
    polygons_with_added_parts,
};
use geopolars_compute::{EmptyParts, NullParts};
use geopolars_views::{GeometryArray, Kind, UncheckedStorage};
use polars_arrow::array::Array;
use polars_core::prelude::PolarsResult;

use crate::parts::{lines_per_row, points_per_row, polygons_per_row};

/// Adds `parts` to every geometry in `base_geometry`, one chunk of a `kind` column's storage.
/// Implements the Python `add_parts`.
/// `parts` only holds a single part per row if `listed=false`.
/// A geometry holding a null value below its row becomes null.
pub fn add_parts(
    base_geometry: &dyn Array,
    kind: Kind,
    parts: &dyn Array,
    listed: bool,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> PolarsResult<GeometryArray> {
    let base = UncheckedStorage::new(base_geometry)?;
    Ok(match kind {
        Kind::Point | Kind::MultiPoint => {
            let parts = points_per_row(parts, listed, null_parts)?;
            GeometryArray::MultiPoint(match kind {
                Kind::Point => {
                    let points = propagate_inner_nulls_of_points(base);
                    points_with_added_parts(points, parts, null_parts, empty_parts)
                }
                _ => {
                    let base = propagate_inner_nulls_of_multi_points(base);
                    multi_points_with_added_parts(&base, parts, null_parts, empty_parts)
                }
            })
        }
        Kind::LineString | Kind::MultiLineString => {
            let parts = lines_per_row(parts, listed, null_parts)?;
            GeometryArray::MultiLineString(match kind {
                Kind::LineString => {
                    let lines = propagate_inner_nulls_of_line_strings(base);
                    line_strings_with_added_parts(lines, parts, null_parts, empty_parts)
                }
                _ => {
                    let base = propagate_inner_nulls_of_multi_line_strings(base);
                    multi_line_strings_with_added_parts(&base, parts, null_parts, empty_parts)
                }
            })
        }
        Kind::Polygon | Kind::MultiPolygon => {
            let parts = polygons_per_row(parts, listed, null_parts)?;
            GeometryArray::MultiPolygon(match kind {
                Kind::Polygon => {
                    let polygons = propagate_inner_nulls_of_polygons(base);
                    polygons_with_added_parts(polygons, parts, null_parts, empty_parts)
                }
                _ => {
                    let base = propagate_inner_nulls_of_multi_polygons(base);
                    multi_polygons_with_added_parts(&base, parts, null_parts, empty_parts)
                }
            })
        }
    })
}
