use geopolars_compute::native::{
    line_string_lengths, multi_line_string_lengths, Bounds, LengthMetric,
};
use geopolars_compute::{with_const_flags, GeoComputeError, OnOutOfBounds, OnRowError};
use geopolars_views::{downcast, LineStringArray, MultiLineStringArray};
use polars_arrow::array::{Array, PrimitiveArray};
use polars_core::prelude::{polars_err, PolarsResult};

use crate::LineKind;

/// Measures the length of every linestring or multilinestring in one chunk of storage,
/// as `metric` measures it.
/// `kind` says which of the two the chunk holds.
/// With `include_z`, the difference in z counts too, if the lines have z.
/// Implements the Python `length`.
#[allow(clippy::too_many_arguments)]
pub fn lengths(
    chunk: &dyn Array,
    kind: LineKind,
    metric: &impl LengthMetric<Error: Into<GeoComputeError>>,
    include_z: bool,
    ignore_nan: bool,
    on_row_error: OnRowError,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> PolarsResult<PrimitiveArray<f64>> {
    match kind {
        LineKind::LineString => {
            let array = LineStringArray::new(downcast(chunk, "a list of coordinates")?)?;
            let z = include_z && array.coords.dim().has_z();
            with_const_flags!(
                Z = z, IGNORE_NAN = ignore_nan;
                line_string_lengths::<Z, IGNORE_NAN, _>(
                    metric, &array, on_row_error, bounds, on_out_of_bounds,
                )
            )
        }
        LineKind::MultiLineString => {
            let array = MultiLineStringArray::new(downcast(chunk, "a list of linestrings")?)?;
            let z = include_z && array.coords.dim().has_z();
            with_const_flags!(
                Z = z, IGNORE_NAN = ignore_nan;
                multi_line_string_lengths::<Z, IGNORE_NAN, _>(
                    metric, &array, on_row_error, bounds, on_out_of_bounds,
                )
            )
        }
    }
    .map_err(|e| polars_err!(ComputeError: "{e}"))
}
