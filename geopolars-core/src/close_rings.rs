use geopolars_compute::native::close_open_rings;
use geopolars_views::{
    downcast, GeometryArray, LineStringArray, List, MultiLineStringArray, MultiPolygonArray,
    PolygonArray,
};
use polars_arrow::array::Array;
use polars_core::prelude::PolarsResult;

use crate::parts::CloseRings;
use crate::SegmentKind;

/// Closes the open rings (and linestrings) in one chunk of a `kind` column's storage.
/// Implements the Python `close_rings`.
/// The result is of the same kind and dimension.
pub fn close_rings(
    chunk: &dyn Array,
    kind: SegmentKind,
    closing: CloseRings,
) -> PolarsResult<GeometryArray> {
    let CloseRings { snap_z, snap_m } = closing;
    Ok(match kind {
        SegmentKind::LineString => {
            let array = LineStringArray::new(downcast(chunk, "a list of coordinates")?)?;
            let rows = array.rows.ignoring_validity();
            GeometryArray::LineString(
                match close_open_rings(rows, &array.coords, snap_z, snap_m) {
                    Some((closed, coords)) => LineStringArray::from_parts(
                        List::from_offsets(
                            closed.offsets().clone(),
                            array.rows.validity().cloned(),
                        ),
                        coords,
                    ),
                    None => array,
                },
            )
        }
        SegmentKind::Polygon => {
            let array = PolygonArray::new(downcast(chunk, "a list of rings")?)?;
            GeometryArray::Polygon(
                match close_open_rings(&array.rings, &array.coords, snap_z, snap_m) {
                    Some((rings, coords)) => PolygonArray::from_parts(array.rows, rings, coords),
                    None => array,
                },
            )
        }
        SegmentKind::MultiLineString => {
            let array = MultiLineStringArray::new(downcast(chunk, "a list of linestrings")?)?;
            GeometryArray::MultiLineString(
                match close_open_rings(&array.lines, &array.coords, snap_z, snap_m) {
                    Some((lines, coords)) => {
                        MultiLineStringArray::from_parts(array.rows, lines, coords)
                    }
                    None => array,
                },
            )
        }
        SegmentKind::MultiPolygon => {
            let array = MultiPolygonArray::new(downcast(chunk, "a list of polygons")?)?;
            GeometryArray::MultiPolygon(
                match close_open_rings(&array.rings, &array.coords, snap_z, snap_m) {
                    Some((rings, coords)) => {
                        MultiPolygonArray::from_parts(array.rows, array.polygons, rings, coords)
                    }
                    None => array,
                },
            )
        }
    })
}
