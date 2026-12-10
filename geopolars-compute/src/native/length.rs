//! How long a linestring is, as a [LengthMetric] measures it.
//! Implements the Python `length`.
//!
//! # Const generic flags
//!
//! ## `Z`
//!
//! Every private function here is generic over `Z`.
//! The difference in z of a segment only counts towards its length if `Z=true`.
//!
//! ## `IGNORE_NAN`
//!
//! Every private function here but [run_length] is generic over `IGNORE_NAN`.
//! A vertex with a NaN is only skipped if `IGNORE_NAN=true`.
//! The line then runs on from the vertex before it to the next one.
//!
//! ## `CHECK_BOUNDS`
//!
//! A row is only checked against the bounds of its CRS if `CHECK_BOUNDS=true`.
//! This check runs before the row is measured.
//! The public functions set `CHECK_BOUNDS` themselves, from `bounds` and `on_out_of_bounds`.

use geopolars_views::{LineStringArray, MultiLineStringArray, ScalarLineString, ValidCoords};
use polars_arrow::array::PrimitiveArray;

use super::{Bounds, DistanceMetric};
use crate::on_out_of_bounds::{out_of_bounds_outcome, split_bounds};
use crate::per_row::per_row_or_null;
use crate::utils::has_nan;
use crate::{GeoComputeError, GeoComputeResult, GeodesicMetric, OnOutOfBounds, OnRowError, Planar};

/// A [`DistanceMetric`] that can also measure how long a linestring is, segment by segment.
pub trait LengthMetric: DistanceMetric {}

impl LengthMetric for Planar {}

impl LengthMetric for GeodesicMetric {}

// `native/area.rs` uses the same number of partial sums, so keep the two in step.
const PARTIAL_SUMS: usize = 8;

/// How long `line` is, on its contiguous coordinates in `measured`.
#[inline(always)]
fn line_length<const Z: bool, const IGNORE_NAN: bool, M: LengthMetric>(
    metric: &M,
    chunk: &M::Chunk,
    measured: &ValidCoords,
    line: &ScalarLineString,
) -> Result<f64, M::Error> {
    let skipped =
        |i: usize| IGNORE_NAN && has_nan::<Z>(line.coords.position::<Z>(line.vertices.start + i));
    let x = &measured.x()[line.vertices.clone()];
    let y = &measured.y()[line.vertices.clone()];
    // `segment::<false>` never reads z, so x stands in for it.
    let z = if Z {
        &measured.z().expect("Z needs a z")[line.vertices.clone()]
    } else {
        x
    };
    let n = x.len();
    let mut total = 0.0;
    let mut last_of_previous_run = None;
    let mut start = 0;
    while start < n {
        if skipped(start) {
            start += 1;
            continue;
        }
        let end = (start..n).find(|&i| skipped(i)).unwrap_or(n);
        let first = line.vertices.start;
        metric.check(chunk, line.coords, first + start..first + end)?;
        if let Some(last) = last_of_previous_run {
            total +=
                metric.segment::<Z>([x[last], y[last], z[last]], [x[start], y[start], z[start]]);
        }
        total += run_length::<Z, _>(metric, &x[start..end], &y[start..end], &z[start..end]);
        last_of_previous_run = Some(end - 1);
        start = end;
    }
    Ok(total)
}

#[inline(always)]
fn run_length<const Z: bool, M: LengthMetric>(metric: &M, x: &[f64], y: &[f64], z: &[f64]) -> f64 {
    let n = x.len();
    if n < 2 {
        return 0.0;
    }
    let segment = |x: &[f64], y: &[f64], z: &[f64], i: usize| {
        metric.segment::<Z>([x[i], y[i], z[i]], [x[i + 1], y[i + 1], z[i + 1]])
    };
    let segments = n - 1;
    let in_chunks = segments - segments % PARTIAL_SUMS;
    let mut sums = [0.0; PARTIAL_SUMS];
    for start in (0..in_chunks).step_by(PARTIAL_SUMS) {
        let window = start..start + PARTIAL_SUMS + 1;
        let (x, y, z) = (&x[window.clone()], &y[window.clone()], &z[window]);
        for (lane, sum) in sums.iter_mut().enumerate() {
            *sum += segment(x, y, z, lane);
        }
    }
    let mut total: f64 = sums.iter().sum();
    for i in in_chunks..segments {
        total += segment(x, y, z, i);
    }
    total
}

/// With `include_z`, the difference in z counts too, if the lines have z.
/// With `ignore_nan`, a vertex with a NaN is skipped.
pub fn line_string_lengths<M: LengthMetric<Error: Into<GeoComputeError>>>(
    metric: &M,
    array: &LineStringArray,
    include_z: bool,
    ignore_nan: bool,
    on_row_error: OnRowError,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    let (check_bounds, bounds) = split_bounds(bounds, on_out_of_bounds);
    with_const_flags!(
        Z = include_z && array.coords.dim().has_z(),
        IGNORE_NAN = ignore_nan,
        CHECK_BOUNDS = check_bounds;
        line_string_lengths_with::<Z, IGNORE_NAN, CHECK_BOUNDS, _>(metric, array, on_row_error, &bounds, on_out_of_bounds)
    )
}

#[inline(always)]
fn line_string_lengths_with<
    const Z: bool,
    const IGNORE_NAN: bool,
    const CHECK_BOUNDS: bool,
    M: LengthMetric<Error: Into<GeoComputeError>>,
>(
    metric: &M,
    array: &LineStringArray,
    on_row_error: OnRowError,
    bounds: &Bounds,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    let chunk = metric.prepare_chunk(&array.coords);
    let measured = metric.measured(&chunk, &array.coords);
    per_row_or_null(&array.rows, on_row_error, |i| {
        let vertices = array.row_vertices(i);
        let outcome = out_of_bounds_outcome::<CHECK_BOUNDS, _>(
            &array.coords,
            vertices,
            bounds,
            on_out_of_bounds,
        );
        if let Some(instead) = outcome {
            return instead;
        }
        let length = line_length::<Z, IGNORE_NAN, _>(metric, &chunk, measured, &array.get(i));
        Ok(Some(length.map_err(Into::into)?))
    })
}

/// With `include_z`, the difference in z counts too, if the lines have z.
/// With `ignore_nan`, a vertex with a NaN is skipped.
pub fn multi_line_string_lengths<M: LengthMetric<Error: Into<GeoComputeError>>>(
    metric: &M,
    array: &MultiLineStringArray,
    include_z: bool,
    ignore_nan: bool,
    on_row_error: OnRowError,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    let (check_bounds, bounds) = split_bounds(bounds, on_out_of_bounds);
    with_const_flags!(
        Z = include_z && array.coords.dim().has_z(),
        IGNORE_NAN = ignore_nan,
        CHECK_BOUNDS = check_bounds;
        multi_line_string_lengths_with::<Z, IGNORE_NAN, CHECK_BOUNDS, _>(metric, array, on_row_error, &bounds, on_out_of_bounds)
    )
}

#[inline(always)]
fn multi_line_string_lengths_with<
    const Z: bool,
    const IGNORE_NAN: bool,
    const CHECK_BOUNDS: bool,
    M: LengthMetric<Error: Into<GeoComputeError>>,
>(
    metric: &M,
    array: &MultiLineStringArray,
    on_row_error: OnRowError,
    bounds: &Bounds,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    let chunk = metric.prepare_chunk(&array.coords);
    let measured = metric.measured(&chunk, &array.coords);
    per_row_or_null(&array.rows, on_row_error, |i| {
        let vertices = array.row_vertices(i);
        let outcome = out_of_bounds_outcome::<CHECK_BOUNDS, _>(
            &array.coords,
            vertices,
            bounds,
            on_out_of_bounds,
        );
        if let Some(instead) = outcome {
            return instead;
        }
        let length = array
            .get(i)
            .line_strings()
            .map(|line| line_length::<Z, IGNORE_NAN, _>(metric, &chunk, measured, &line))
            .sum::<Result<f64, _>>();
        Ok(Some(length.map_err(Into::into)?))
    })
}
