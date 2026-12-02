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

use std::ops::Range;

use geopolars_views::{LineStringArray, List, MultiLineStringArray, ScalarLineString, ValidCoords};
use polars_arrow::array::PrimitiveArray;

use super::DistanceMetric;
use crate::per_row::{per_row, per_row_or_null};
use crate::{GeodesicMetric, OnRowError, Planar};

/// A [`DistanceMetric`] that can also measure how long a linestring is, segment by segment.
pub trait LengthMetric: DistanceMetric {
    /// Checks row `row`, whose vertices lie within `vertices` of `coords`, just before it is measured.
    /// It cannot fail the row itself, but may note it to fail once every row is measured.
    #[inline(always)]
    fn check_row(&self, _row: usize, _coords: &ValidCoords, _vertices: Range<usize>) {}
}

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
pub fn line_string_lengths<const Z: bool, const IGNORE_NAN: bool, M: LengthMetric>(
    metric: &M,
    array: &LineStringArray,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    lengths_per_row(&array.rows, on_row_error, |i| {
        metric.check_row(i, &array.coords, array.row_vertices(i));
        line_length::<Z, IGNORE_NAN, _>(metric, &array.get(i))
    })
}

/// The length of every multilinestring of a chunk.
pub fn multi_line_string_lengths<const Z: bool, const IGNORE_NAN: bool, M: LengthMetric>(
    metric: &M,
    array: &MultiLineStringArray,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    lengths_per_row(&array.rows, on_row_error, |i| {
        metric.check_row(i, &array.coords, array.row_vertices(i));
        array
            .get(i)
            .line_strings()
            .map(|line| line_length::<Z, IGNORE_NAN, _>(metric, &line))
            .sum()
    })
}

#[inline(always)]
fn lengths_per_row<E>(
    rows: &List,
    on_row_error: OnRowError,
    measure: impl Fn(usize) -> Result<f64, E>,
) -> Result<PrimitiveArray<f64>, E> {
    // `Raise` stops at the first error, so it keeps the loop of `per_row`, which never nulls a row.
    match on_row_error {
        OnRowError::Raise => per_row(rows, measure),
        OnRowError::Null => per_row_or_null(rows, on_row_error, |i| measure(i).map(Some)),
    }
}
