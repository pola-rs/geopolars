use geopolars_compute::inner_nulls::propagate_inner_nulls_of_polygons;
use geopolars_compute::native::{close_open_lines, holes_added_to_polygons, orient_lines};
use geopolars_compute::utils::rows_validity;
use geopolars_compute::{EmptyPolygonExterior, NewRingOrientation, NullParts, OnRowError};
use geopolars_views::{GeometryArray, UncheckedStorage};
use polars_arrow::array::Array;
use polars_core::prelude::PolarsResult;

use crate::parts::{lines_per_row, CloseRings};
use crate::IntoPolarsResult;

/// Implements the Python `add_holes`.
/// `holes` only holds a single ring per row if `listed=false`.
#[allow(clippy::too_many_arguments)]
pub fn add_holes(
    polygons: &dyn Array,
    holes: &dyn Array,
    listed: bool,
    null_parts: NullParts,
    empty_polygon_exterior: EmptyPolygonExterior,
    on_row_error: OnRowError,
    close: Option<CloseRings>,
    new_ring_orientation: NewRingOrientation,
) -> PolarsResult<GeometryArray> {
    // A polygon holding a null value below its row becomes null.
    let polygons = propagate_inner_nulls_of_polygons(UncheckedStorage::new(polygons)?);
    let mut holes = lines_per_row(holes, listed, null_parts)?;
    if let Some(CloseRings { snap_z, snap_m }) = close {
        holes = close_open_lines(holes, snap_z, snap_m);
    }
    // After closing, as the direction of a ring is only known once it is closed.
    if let Some(orientation) = new_ring_orientation.orientation() {
        holes = orient_lines(holes, orientation);
    }
    let validity = rows_validity(
        polygons.rows.validity(),
        holes.rows().validity(),
        null_parts,
    );
    let added = holes_added_to_polygons(
        &polygons,
        holes,
        validity,
        empty_polygon_exterior,
        on_row_error,
    )
    .into_polars()?;
    Ok(GeometryArray::Polygon(added))
}
