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

use geopolars_views::{LineStringArray, MultiLineStringArray, ScalarLineString};
use polars_arrow::array::PrimitiveArray;

use super::DistanceMetric;
use crate::per_row::per_row_or_null;
use crate::{GeodesicMetric, OnRowError, Planar};

/// A [`DistanceMetric`] that can also measure how long a linestring is, segment by segment.
pub trait LengthMetric: DistanceMetric {}

impl LengthMetric for Planar {}

impl LengthMetric for GeodesicMetric {}

#[inline(always)]
fn line_length<const Z: bool, const IGNORE_NAN: bool, M: LengthMetric>(
    metric: &M,
    chunk: &M::Chunk,
    line: &ScalarLineString,
) -> Result<f64, M::Error> {
    let mut vertices = line.vertices.clone().filter(|&i| {
        let [x, y, z] = line.coords.position::<Z>(i);
        !IGNORE_NAN || !(x.is_nan() || y.is_nan() || (Z && z.is_nan()))
    });
    let Some(first) = vertices.next() else {
        return Ok(0.0);
    };
    let mut previous = metric.vertex::<Z>(chunk, line.coords, first)?;
    let mut total = 0.0;
    for i in vertices {
        let here = metric.vertex::<Z>(chunk, line.coords, i)?;
        total += metric.segment::<Z>(previous, here);
        previous = here;
    }
    Ok(total)
}

/// The length of every linestring of a chunk.
/// A row that fails is handled as `on_row_error` says.
pub fn line_string_lengths<const Z: bool, const IGNORE_NAN: bool, M: LengthMetric>(
    metric: &M,
    array: &LineStringArray,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    let chunk = metric.prepare_chunk(&array.coords);
    per_row_or_null(&array.rows, on_row_error, |i| {
        line_length::<Z, IGNORE_NAN, _>(metric, &chunk, &array.get(i)).map(Some)
    })
}

/// The length of every multilinestring of a chunk.
/// A row that fails on any of its parts is handled as `on_row_error` says.
pub fn multi_line_string_lengths<const Z: bool, const IGNORE_NAN: bool, M: LengthMetric>(
    metric: &M,
    array: &MultiLineStringArray,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    let chunk = metric.prepare_chunk(&array.coords);
    per_row_or_null(&array.rows, on_row_error, |i| {
        array
            .get(i)
            .line_strings()
            .map(|line| line_length::<Z, IGNORE_NAN, _>(metric, &chunk, &line))
            .sum::<Result<f64, _>>()
            .map(Some)
    })
}
