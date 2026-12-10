//! How long a linestring is, as a [LengthMetric] measures it.
//! Implements the Python `length`.
//!
//! # Const generic flags
//!
//! ## `Z`
//!
//! [line_length] and [run_length] are generic over `Z`.
//! The difference in z of a segment only counts towards its length if `Z=true`.
//!
//! ## `IGNORE_NAN`
//!
//! Only [line_length] is generic over `IGNORE_NAN`.
//! A vertex with a NaN is only skipped if `IGNORE_NAN=true`.
//! The line then runs on from the vertex before it to the next one.
//!
//! ## `CHECK_BOUNDS`
//!
//! A row is only checked against the bounds of its CRS if `CHECK_BOUNDS=true`.
//! This check runs before the row is measured.
//! [lengths_with] sets `CHECK_BOUNDS` itself, from `bounds` and `on_out_of_bounds` (see [split_bounds]).

use std::iter;
use std::ops::Range;

use geopolars_views::{
    LineStringArray, List, MultiLineStringArray, ScalarLineString, Untrimmed, ValidCoords,
};
use polars_arrow::array::PrimitiveArray;

use super::{Bounds, DistanceMetric};
use crate::on_out_of_bounds::{out_of_bounds_outcome, split_bounds};
use crate::per_row::per_row_or_null;
use crate::utils::has_nan;
use crate::{GeoComputeError, GeoComputeResult, GeodesicMetric, OnOutOfBounds, OnRowError, Planar};

/// A [`DistanceMetric`] that can also measure how long a linestring is, segment by segment.
pub trait LengthMetric: DistanceMetric {
    /// Whether a linestring's segments are added up in several partial sums at once, rather than one by one.
    /// That only pays off when a segment is cheap enough for several to overlap.
    const USE_PARTIAL_SUMS: bool;
}

impl LengthMetric for Planar {
    const USE_PARTIAL_SUMS: bool = true;
}

impl LengthMetric for GeodesicMetric {
    // A segment is an opaque call into geographiclib, so the sums would only be spilled around it.
    const USE_PARTIAL_SUMS: bool = false;
}

// `native/area.rs` uses the same number of partial sums, so keep the two in step.
const PARTIAL_SUMS: usize = 8;

/// Measures how long `line` is with `metric`,
/// on the contiguous coordinates that `metric` measures on (see [`measured`](DistanceMetric::measured)).
///
/// `chunk` must come from [`prepare_chunk`](DistanceMetric::prepare_chunk)`(line.coords)`.
#[inline(always)]
fn line_length<const Z: bool, const IGNORE_NAN: bool, M: LengthMetric>(
    metric: &M,
    chunk: &M::Chunk,
    line: &ScalarLineString,
) -> Result<f64, M::Error> {
    // PERF: `position` checks z for every vertex; the axis slices, taken once, would skip that
    // (as in `distance`). Check the assembly first: the compiler may already hoist it here.
    let skipped =
        |i: usize| IGNORE_NAN && has_nan::<Z>(line.coords.position::<Z>(line.vertices.start + i));
    let measured = metric.measured(chunk, line.coords);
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
    if !M::USE_PARTIAL_SUMS {
        let mut previous = [x[0], y[0], z[0]];
        let mut total = 0.0;
        for i in 1..n {
            let here = [x[i], y[i], z[i]];
            total += metric.segment::<Z>(previous, here);
            previous = here;
        }
        return total;
    }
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

/// Measures the length of each linestring in a chunk.
/// `include_z`, `ignore_nan`: see the Python `length`.
pub fn line_string_lengths<M: LengthMetric<Error: Into<GeoComputeError>>>(
    metric: &M,
    array: &Untrimmed<LineStringArray>,
    include_z: bool,
    ignore_nan: bool,
    on_row_error: OnRowError,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    let rows = array.rows();
    lengths_with(
        metric,
        rows,
        array.coords(),
        array.rows_vertices(0..rows.len()),
        |i| array.row_vertices(i),
        |i| iter::once(array.get(i)),
        include_z,
        ignore_nan,
        on_row_error,
        bounds,
        on_out_of_bounds,
    )
}

/// Measures the length of each multilinestring in a chunk.
/// `include_z`, `ignore_nan`: see the Python `length`.
pub fn multi_line_string_lengths<M: LengthMetric<Error: Into<GeoComputeError>>>(
    metric: &M,
    array: &Untrimmed<MultiLineStringArray>,
    include_z: bool,
    ignore_nan: bool,
    on_row_error: OnRowError,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    let rows = array.rows();
    lengths_with(
        metric,
        rows,
        array.coords(),
        array.rows_vertices(0..rows.len()),
        |i| array.row_vertices(i),
        |i| array.get(i).line_strings(),
        include_z,
        ignore_nan,
        on_row_error,
        bounds,
        on_out_of_bounds,
    )
}

/// Measures each row in a chunk as the total length of the lines `row_lines` returns for it.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn lengths_with<'a, M: LengthMetric<Error: Into<GeoComputeError>>, L>(
    metric: &M,
    rows: &List,
    coords: &'a ValidCoords,
    chunk_vertices: Range<usize>,
    row_vertices: impl Fn(usize) -> Range<usize>,
    row_lines: impl Fn(usize) -> L,
    include_z: bool,
    ignore_nan: bool,
    on_row_error: OnRowError,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>>
where
    L: Iterator<Item = ScalarLineString<'a>>,
{
    // Only the vertices of this chunk's rows, as `coords` may hold those of a larger array.
    let chunk_coords = coords.sliced(chunk_vertices.clone());
    let chunk = metric.prepare_chunk(&chunk_coords);
    let (check_bounds, bounds) = split_bounds(bounds, on_out_of_bounds);
    with_const_flags!(
        Z = include_z && coords.dim().has_z(),
        IGNORE_NAN = ignore_nan,
        CHECK_BOUNDS = check_bounds;
        per_row_or_null(rows, on_row_error, |i| {
            let outcome = out_of_bounds_outcome::<CHECK_BOUNDS, _>(
                coords, row_vertices(i), &bounds, on_out_of_bounds,
            );
            if let Some(instead) = outcome {
                return instead;
            }
            let mut total = 0.0;
            for line in row_lines(i) {
                let first = chunk_vertices.start;
                let line = ScalarLineString {
                    coords: &chunk_coords,
                    vertices: line.vertices.start - first..line.vertices.end - first,
                };
                total += line_length::<Z, IGNORE_NAN, _>(metric, &chunk, &line)
                    .map_err(Into::into)?;
            }
            Ok(Some(total))
        })
    )
}
