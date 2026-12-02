use geopolars_compute::native::{close_open_lines, holes_added_to_polygons, orient_lines};
use geopolars_compute::{
    with_const_flags, EmptyPolygonExterior, NewHoles, NewRingOrientation, NullParts, OnRowError,
};
use geopolars_views::{downcast, GeometryArray, PolygonArray};
use polars_arrow::array::Array;
use polars_core::prelude::PolarsResult;

use crate::parts::{lines_per_row, rows_validity, CloseRings};
use crate::IntoPolarsResult;

/// Adds `holes` to `polygons`, one chunk of each.
/// Implements the Python `add_holes`.
/// `holes` only holds a single ring per row if `listed=false`.
/// Only the added holes are closed, checked and oriented; the polygons' own rings are kept as they are.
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
    new_holes: NewHoles,
) -> PolarsResult<GeometryArray> {
    let polygons = PolygonArray::new(downcast(polygons, "a list of rings")?)?;
    // The holes have the dimension of the polygons, as the plugin checks.
    let z = polygons.coords.dim().has_z();
    let mut holes = lines_per_row(holes, listed, null_parts)?;
    if let Some(CloseRings { snap_z, snap_m }) = close {
        holes = with_const_flags!(Z = z; close_open_lines::<Z>(holes, snap_z, snap_m));
    }
    // After closing, as the direction of a ring is only known once it is closed.
    let holes_cw = match (new_ring_orientation, new_holes) {
        (NewRingOrientation::Keep, _) => None,
        (NewRingOrientation::Ccw, NewHoles::Opposite)
        | (NewRingOrientation::Cw, NewHoles::Same) => Some(true),
        _ => Some(false),
    };
    if let Some(cw) = holes_cw {
        holes = with_const_flags!(CW = cw; orient_lines::<CW>(holes));
    }
    let validity = rows_validity(&polygons.rows, holes.rows(), null_parts);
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
