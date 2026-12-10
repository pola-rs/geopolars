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
//! Every function here but [run_length] is generic over `IGNORE_NAN`.
//! If `IGNORE_NAN=true`, a vertex with a NaN or an infinity is skipped, so the line runs on to the next one.
//!
//! ## `CHECK_BOUNDS`
//!
//! The public functions set `CHECK_BOUNDS` themselves, from `bounds` and `on_out_of_bounds`.
//! If `CHECK_BOUNDS=true`, a row is checked against the bounds of its CRS before it is measured.

use geopolars_views::{LineStringArray, MultiLineStringArray, ScalarLineString, ValidCoords};
use polars_arrow::array::PrimitiveArray;

use super::{Bounds, DistanceMetric};
use crate::on_out_of_bounds::{out_of_bounds_outcome, split_bounds};
use crate::per_row::per_row_or_null;
use crate::utils::is_finite;
use crate::{GeoComputeError, GeoComputeResult, GeodesicMetric, OnOutOfBounds, OnRowError, Planar};

/// A [`DistanceMetric`] that can also measure how long a linestring is, segment by segment.
pub trait LengthMetric: DistanceMetric {}

impl LengthMetric for Planar {}

impl LengthMetric for GeodesicMetric {}

// `native/area.rs` sums in the same way: keep the two in step.
const PARTIAL_SUMS: usize = 8;

/// How long `line` is, on its contiguous coordinates in `measured`.
/// The vertices that are not skipped come in runs: each run is measured by [run_length],
/// and joined to the run before it by one segment.
#[inline(always)]
fn line_length<const Z: bool, const IGNORE_NAN: bool, M: LengthMetric>(
    metric: &M,
    chunk: &M::Chunk,
    measured: &ValidCoords,
    line: &ScalarLineString,
) -> Result<f64, M::Error> {
    let skipped = |i: usize| {
        IGNORE_NAN && !is_finite::<Z>(line.coords.position::<Z>(line.vertices.start + i))
    };
    for i in line.vertices.clone() {
        if !skipped(i - line.vertices.start) {
            metric.check(chunk, line.coords, i)?;
        }
    }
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

/// How long the line through the vertices `x`, `y` and `z` is, in partial sums so the segments vectorise.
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
    // Several partial sums, so that the adds do not wait on each other.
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
    let measured = metric.measured(&chunk, &array.coords);
    let (check_bounds, bounds) = split_bounds(bounds, on_out_of_bounds);
    with_const_flags!(CHECK_BOUNDS = check_bounds;
        per_row_or_null(&array.rows, on_row_error, |i| {
            let vertices = array.row_vertices(i);
            let outcome = out_of_bounds_outcome::<CHECK_BOUNDS, _>(&array.coords, vertices, &bounds, on_out_of_bounds);
            if let Some(instead) = outcome {
                return instead;
            }
            let length = line_length::<Z, IGNORE_NAN, _>(metric, &chunk, measured, &array.get(i));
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
    let measured = metric.measured(&chunk, &array.coords);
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
                .map(|line| line_length::<Z, IGNORE_NAN, _>(metric, &chunk, measured, &line))
                .sum::<Result<f64, _>>();
            Ok(Some(length.map_err(Into::into)?))
        })
    )
}
