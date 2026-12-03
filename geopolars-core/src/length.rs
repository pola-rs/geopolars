use geopolars_compute::native::{
    line_string_lengths, multi_line_string_lengths, LengthMetric, OutsideRegion, RegionCheck,
};
use geopolars_compute::{with_const_flags, GeoComputeError, GeoComputeResult, OnRowError, Planar};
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
    metric: &impl LengthMetric<Error: Into<GeoComputeError>>,
    ignore_nan: bool,
    on_row_error: OnRowError,
) -> PolarsResult<PrimitiveArray<f64>> {
    lengths_checking(chunk, kind, metric, ignore_nan, on_row_error, None)?
        .map_err(|e| polars_err!(ComputeError: "{e}"))
}

/// [lengths] on the plane, failing every row with a vertex outside the region of `check`.
/// With [OnRowError::Raise], the inner error is the vertex the first row failed on.
pub fn checked_lengths(
    chunk: &dyn Array,
    kind: LineKind,
    ignore_nan: bool,
    on_row_error: OnRowError,
    check: RegionCheck,
) -> PolarsResult<Result<PrimitiveArray<f64>, OutsideRegion>> {
    let measured = lengths_checking(chunk, kind, &Planar, ignore_nan, on_row_error, Some(check))?;
    OutsideRegion::split_from(measured).map_err(|e| polars_err!(ComputeError: "{e}"))
}

fn lengths_checking(
    chunk: &dyn Array,
    kind: LineKind,
    metric: &impl LengthMetric<Error: Into<GeoComputeError>>,
    ignore_nan: bool,
    on_row_error: OnRowError,
    region_check: Option<RegionCheck>,
) -> PolarsResult<GeoComputeResult<PrimitiveArray<f64>>> {
    Ok(match kind {
        LineKind::LineString => {
            let array = LineStringArray::new(downcast(chunk, "a list of coordinates")?)?;
            let z = array.coords.dim().has_z();
            with_const_flags!(
                Z = z, IGNORE_NAN = ignore_nan;
                line_string_lengths::<Z, IGNORE_NAN, _>(metric, &array, on_row_error, region_check)
            )
        }
        LineKind::MultiLineString => {
            let array = MultiLineStringArray::new(downcast(chunk, "a list of linestrings")?)?;
            let z = array.coords.dim().has_z();
            with_const_flags!(
                Z = z, IGNORE_NAN = ignore_nan;
                multi_line_string_lengths::<Z, IGNORE_NAN, _>(
                    metric, &array, on_row_error, region_check,
                )
            )
        }
    })
}
