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
//!
//! ## `CHECK_BOUNDS`
//!
//! The public functions set `CHECK_BOUNDS` themselves, from `bounds` and `on_out_of_bounds`.
//! If `CHECK_BOUNDS=true`, a row is checked against the bounds of its CRS before it is measured.

use geopolars_views::{LineStringArray, MultiLineStringArray, ScalarLineString};
use polars_arrow::array::PrimitiveArray;

use super::distance::positions;
use super::{Bounds, DistanceMetric};
use crate::on_out_of_bounds::{out_of_bounds_outcome, split_bounds};
use crate::per_row::per_row_or_null;
use crate::utils::has_nan;
use crate::{GeoComputeError, GeoComputeResult, GeodesicMetric, OnOutOfBounds, OnRowError, Planar};

/// A [`DistanceMetric`] that can also measure how long a linestring is, segment by segment.
pub trait LengthMetric: DistanceMetric {}

impl LengthMetric for Planar {}

impl LengthMetric for GeodesicMetric {}

#[inline(always)]
fn line_length<const Z: bool, const IGNORE_NAN: bool, M: LengthMetric>(
    metric: &M,
    chunk: &M::Chunk,
    position: &impl Fn(usize) -> [f64; 3],
    line: &ScalarLineString,
) -> Result<f64, M::Error> {
    let mut vertices = line
        .vertices
        .clone()
        .filter(|&i| !IGNORE_NAN || !has_nan::<Z>(line.coords.position::<Z>(i)));
    let Some(first) = vertices.next() else {
        return Ok(0.0);
    };
    metric.check(chunk, line.coords, first)?;
    let mut previous = position(first);
    let mut total = 0.0;
    for i in vertices {
        metric.check(chunk, line.coords, i)?;
        let here = position(i);
        total += metric.segment::<Z>(previous, here);
        previous = here;
    }
    Ok(total)
}

pub fn line_string_lengths<
    const Z: bool,
    const IGNORE_NAN: bool,
    M: LengthMetric<Error: Into<GeoComputeError>>,
>(
    metric: &M,
    array: &LineStringArray,
    on_row_error: OnRowError,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    let chunk = metric.prepare_chunk(&array.coords);
    let position = positions::<Z>(metric.measured(&chunk, &array.coords));
    let (check_bounds, bounds) = split_bounds(bounds, on_out_of_bounds);
    with_const_flags!(CHECK_BOUNDS = check_bounds;
        per_row_or_null(&array.rows, on_row_error, |i| {
            let vertices = array.row_vertices(i);
            let outcome = out_of_bounds_outcome::<CHECK_BOUNDS, _>(&array.coords, vertices, &bounds, on_out_of_bounds);
            if let Some(instead) = outcome {
                return instead;
            }
            let length = line_length::<Z, IGNORE_NAN, _>(metric, &chunk, &position, &array.get(i));
            Ok(Some(length.map_err(Into::into)?))
        })
    )
}

pub fn multi_line_string_lengths<
    const Z: bool,
    const IGNORE_NAN: bool,
    M: LengthMetric<Error: Into<GeoComputeError>>,
>(
    metric: &M,
    array: &MultiLineStringArray,
    on_row_error: OnRowError,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    let chunk = metric.prepare_chunk(&array.coords);
    let position = positions::<Z>(metric.measured(&chunk, &array.coords));
    let (check_bounds, bounds) = split_bounds(bounds, on_out_of_bounds);
    with_const_flags!(CHECK_BOUNDS = check_bounds;
        per_row_or_null(&array.rows, on_row_error, |i| {
            let vertices = array.row_vertices(i);
            let outcome = out_of_bounds_outcome::<CHECK_BOUNDS, _>(&array.coords, vertices, &bounds, on_out_of_bounds);
            if let Some(instead) = outcome {
                return instead;
            }
            let length = array
                .get(i)
                .line_strings()
                .map(|line| line_length::<Z, IGNORE_NAN, _>(metric, &chunk, &position, &line))
                .sum::<Result<f64, _>>();
            Ok(Some(length.map_err(Into::into)?))
        })
    )
}
