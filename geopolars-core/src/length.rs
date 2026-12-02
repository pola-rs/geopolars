use std::fmt::Display;

use geopolars_compute::native::{
    fail_rows_outside, line_string_lengths, multi_line_string_lengths, Bounds, LengthMetric,
    Outside,
};
use geopolars_compute::{with_const_flags, OnRowError};
use geopolars_views::{downcast, LineStringArray, MultiLineStringArray};
use polars_arrow::array::{Array, PrimitiveArray};
use polars_core::prelude::{polars_err, PolarsResult};

use crate::LineKind;

/// Measures the length of every linestring or multilinestring as `metric` measures it,
/// for one chunk of a `kind` column's storage.
/// Implements the Python `length`.
pub fn lengths(
    chunk: &dyn Array,
    kind: LineKind,
    metric: &impl LengthMetric<Error: Display>,
    ignore_nan: bool,
    on_row_error: OnRowError,
) -> PolarsResult<PrimitiveArray<f64>> {
    match kind {
        LineKind::LineString => {
            let array = LineStringArray::new(downcast(chunk, "a list of coordinates")?)?;
            let z = array.coords.dim().has_z();
            with_const_flags!(
                Z = z, IGNORE_NAN = ignore_nan;
                line_string_lengths::<Z, IGNORE_NAN, _>(metric, &array, on_row_error)
            )
        }
        LineKind::MultiLineString => {
            let array = MultiLineStringArray::new(downcast(chunk, "a list of linestrings")?)?;
            let z = array.coords.dim().has_z();
            with_const_flags!(
                Z = z, IGNORE_NAN = ignore_nan;
                multi_line_string_lengths::<Z, IGNORE_NAN, _>(metric, &array, on_row_error)
            )
        }
    }
    .map_err(|e| polars_err!(ComputeError: "{e}"))
}

/// Fails every row of `measured`, the lengths of `chunk`, with a vertex outside `region`,
/// as [fail_rows_outside] does.
/// The inner error is the first vertex outside, with [OnRowError::Raise].
pub fn fail_lines_outside(
    chunk: &dyn Array,
    kind: LineKind,
    measured: PrimitiveArray<f64>,
    region: Bounds,
    on_row_error: OnRowError,
) -> PolarsResult<Result<PrimitiveArray<f64>, Outside>> {
    let failed = match kind {
        LineKind::LineString => {
            let array = LineStringArray::new(downcast(chunk, "a list of coordinates")?)?;
            fail_rows_outside(
                measured,
                &array.coords,
                array.rows_vertices(0..array.rows.len()),
                |i| array.row_vertices(i),
                region,
                on_row_error,
            )
        }
        LineKind::MultiLineString => {
            let array = MultiLineStringArray::new(downcast(chunk, "a list of linestrings")?)?;
            fail_rows_outside(
                measured,
                &array.coords,
                array.rows_vertices(0..array.rows.len()),
                |i| array.row_vertices(i),
                region,
                on_row_error,
            )
        }
    };
    Ok(failed)
}
