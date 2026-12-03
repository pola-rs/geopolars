//! How long a linestring is, as a [LengthMetric] measures it.
//! Implements the Python `length`.
//!
//! # Const generic flags
//!
//! ## `Z`
//!
//! Every function here is generic over `Z`.
//! If `Z=true`, the difference in z of a segment counts towards its length.
//!
//! ## `IGNORE_NAN`
//!
//! Every function here is generic over `IGNORE_NAN`.
//! If `IGNORE_NAN=true`, a vertex with a NaN is skipped, so the line runs on to the next one.

use geopolars_views::{LineStringArray, List, MultiLineStringArray, ScalarLineString};
use polars_arrow::array::PrimitiveArray;

use super::coordinate_selection::failed_bounds_check;
use super::{BoundsCheck, DistanceMetric};
use crate::per_row::{per_row, per_row_or_null};
use crate::{GeoComputeError, GeoComputeResult, GeodesicMetric, OnOutside, OnRowError, Planar};

/// A [`DistanceMetric`] that can also measure how long a linestring is, segment by segment.
pub trait LengthMetric: DistanceMetric {}

impl LengthMetric for Planar {}

impl LengthMetric for GeodesicMetric {}

// TODO: walk each line's coordinate slices with partial sums, as `twice_signed_area` does,
// so that planar lengths vectorise.
// That changes the order of the sum, so planar lengths would change in their last bits.
#[inline(always)]
fn line_length<const Z: bool, const IGNORE_NAN: bool, M: LengthMetric>(
    metric: &M,
    line: &ScalarLineString,
) -> Result<f64, M::Error> {
    let mut vertices = line
        .positions::<Z>()
        .filter(|&[x, y, z]| !IGNORE_NAN || !(x.is_nan() || y.is_nan() || (Z && z.is_nan())));
    let Some(first) = vertices.next() else {
        return Ok(0.0);
    };
    let mut previous = metric.vertex(first)?;
    let mut total = 0.0;
    for position in vertices {
        let here = metric.vertex(position)?;
        total += metric.segment::<Z>(previous, here);
        previous = here;
    }
    Ok(total)
}

/// The length of every linestring of a chunk.
pub fn line_string_lengths<const Z: bool, const IGNORE_NAN: bool, M>(
    metric: &M,
    array: &LineStringArray,
    on_row_error: OnRowError,
    region_check: Option<BoundsCheck>,
) -> GeoComputeResult<PrimitiveArray<f64>>
where
    M: LengthMetric<Error: Into<GeoComputeError>>,
{
    with_const_flags!(
        CHECK_REGION = region_check.is_some();
        lengths_per_row(&array.rows, on_row_error, region_check, |i| {
            // Sliced only with a check, so that a row without one costs nothing extra.
            if CHECK_REGION {
                let vertices = array.row_vertices(i);
                let (x, y) = (&array.coords.x()[vertices.clone()], &array.coords.y()[vertices]);
                if let Some(instead) =
                    failed_bounds_check::<CHECK_REGION>(region_check.as_ref(), x, y)
                {
                    return instead;
                }
            }
            let length = line_length::<Z, IGNORE_NAN, _>(metric, &array.get(i));
            Ok(Some(length.map_err(Into::into)?))
        })
    )
}

/// The length of every multilinestring of a chunk.
pub fn multi_line_string_lengths<const Z: bool, const IGNORE_NAN: bool, M>(
    metric: &M,
    array: &MultiLineStringArray,
    on_row_error: OnRowError,
    region_check: Option<BoundsCheck>,
) -> GeoComputeResult<PrimitiveArray<f64>>
where
    M: LengthMetric<Error: Into<GeoComputeError>>,
{
    with_const_flags!(
        CHECK_REGION = region_check.is_some();
        lengths_per_row(&array.rows, on_row_error, region_check, |i| {
            // Sliced only with a check, so that a row without one costs nothing extra.
            if CHECK_REGION {
                let vertices = array.row_vertices(i);
                let (x, y) = (&array.coords.x()[vertices.clone()], &array.coords.y()[vertices]);
                if let Some(instead) =
                    failed_bounds_check::<CHECK_REGION>(region_check.as_ref(), x, y)
                {
                    return instead;
                }
            }
            let length: Result<f64, M::Error> = array
                .get(i)
                .line_strings()
                .map(|line| line_length::<Z, IGNORE_NAN, _>(metric, &line))
                .sum();
            Ok(Some(length.map_err(Into::into)?))
        })
    )
}

#[inline(always)]
fn lengths_per_row(
    rows: &List,
    on_row_error: OnRowError,
    region_check: Option<BoundsCheck>,
    measure: impl Fn(usize) -> GeoComputeResult<Option<f64>>,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    let can_null = on_row_error == OnRowError::Null
        || region_check.is_some_and(|check| check.on_outside == OnOutside::Null);
    if can_null {
        per_row_or_null(rows, on_row_error, measure)
    } else {
        // Nothing nulls a row, so it keeps the loop of `per_row`, which stops at the first error.
        per_row(rows, |i| Ok(measure(i)?.expect("only `Null` nulls a row")))
    }
}
