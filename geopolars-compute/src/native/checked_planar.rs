//! Measuring on the plane while checking that the coordinates lie where the plane is close enough,
//! for `distortion="check"`.
//!
//! A distance is checked as it is measured, in a mask with a `bool` per row ([checked_pairwise]).
//! A length or an area is measured with [Planar] first,
//! and only then are its coordinates checked ([fail_rows_outside]).

use std::ops::Range;

use geopolars_views::output::{f64_array_masked, succeeded};
use geopolars_views::{PointArray, ValidCoords};
use polars_arrow::array::{Array, PrimitiveArray};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::compute::utils::combine_validities_and;
use polars_arrow::datatypes::ArrowDataType;

use super::coordinate_selection::{first_outside, is_outside};
use super::distance::{
    distances_from_nan, is_too_far_apart, planar_against_one_values, planar_pairwise_values,
};
use super::Bounds;
use crate::OnRowError;

/// [pairwise](super::pairwise) with [Planar],
/// failing every row with a point outside `region`, or with points more than `max_separation` apart.
/// A row that fails goes to `on_row_error`, and [OnRowError::Raise] returns what the first one failed on.
///
/// `a` and `b` must have the same length.
pub fn checked_pairwise<const Z: bool>(
    a: &PointArray,
    b: &PointArray,
    region: Bounds,
    max_separation: f64,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, Outside> {
    let (a_coords, b_coords) = (a.coords.ignoring_validity(), b.coords.ignoring_validity());
    // Null points are measured and checked too, so that the loop has no branch.
    // Only the rows where both are valid can fail.
    let (values, outside) =
        planar_pairwise_values::<Z, true>(a_coords, b_coords, &region, max_separation);
    null_rows_outside(
        values,
        outside,
        [a.coords.validity(), b.coords.validity()],
        on_row_error,
        |i| {
            pair_check_failure(
                &region,
                max_separation,
                xy_at(a_coords, i),
                xy_at(b_coords, i),
            )
            .expect("the mask only marks a row that fails the check")
        },
    )
}

/// [checked_pairwise], from the single point `one` to every point of `many`,
/// as [against_one](super::against_one) measures.
/// Every row fails if `one` lies outside `region`.
pub fn checked_against_one<const Z: bool>(
    one: [f64; 3],
    many: &PointArray,
    region: Bounds,
    max_separation: f64,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, Outside> {
    if let Some(every_row_nan) = distances_from_nan::<Z>(one, many) {
        return Ok(every_row_nan);
    }
    if is_outside(&region, one[0], one[1]) {
        return match on_row_error {
            OnRowError::Raise => Err(Outside::Coordinate(one[0], one[1])),
            OnRowError::Null => Ok(PrimitiveArray::new_null(
                ArrowDataType::Float64,
                many.coords.len(),
            )),
        };
    }
    let coords = many.coords.ignoring_validity();
    // Null points are measured and checked too, as in `checked_pairwise`.
    let (values, outside) =
        planar_against_one_values::<Z, true>(one, coords, &region, max_separation);
    null_rows_outside(
        values,
        outside,
        [many.coords.validity(), None],
        on_row_error,
        |i| {
            pair_check_failure(&region, max_separation, one, xy_at(coords, i))
                .expect("the mask only marks a row that fails the check")
        },
    )
}

/// `values` as distances, nulled on the valid rows that `outside` marks.
/// With [OnRowError::Raise], the first such row fails instead, with what `failure_at` gives for it.
fn null_rows_outside(
    values: Vec<f64>,
    outside: Option<Vec<bool>>,
    [a_validity, b_validity]: [Option<&Bitmap>; 2],
    on_row_error: OnRowError,
    failure_at: impl Fn(usize) -> Outside,
) -> Result<PrimitiveArray<f64>, Outside> {
    let is_valid = |validity: Option<&Bitmap>, i| validity.is_none_or(|valid| valid.get_bit(i));
    let failed: Vec<usize> = outside
        .unwrap_or_default()
        .iter()
        .enumerate()
        .filter(|&(i, &outside)| outside && is_valid(a_validity, i) && is_valid(b_validity, i))
        .map(|(i, _)| i)
        .collect();
    if let (OnRowError::Raise, Some(&first)) = (on_row_error, failed.first()) {
        return Err(failure_at(first));
    }
    Ok(f64_array_masked(values, a_validity, b_validity, &failed))
}

fn xy_at(coords: &ValidCoords, i: usize) -> [f64; 3] {
    [coords.x()[i], coords.y()[i], 0.0]
}

fn pair_check_failure(
    region: &Bounds,
    max_separation: f64,
    a: [f64; 3],
    b: [f64; 3],
) -> Option<Outside> {
    let [[ax, ay, _], [bx, by, _]] = [a, b];
    if is_outside(region, ax, ay) {
        Some(Outside::Coordinate(ax, ay))
    } else if is_outside(region, bx, by) {
        Some(Outside::Coordinate(bx, by))
    } else if is_too_far_apart(a, b, max_separation) {
        Some(Outside::Pair((ax, ay), (bx, by)))
    } else {
        None
    }
}

/// Fails every row of `measured` with a vertex outside `region`,
/// checking the coordinates directly, whatever measured them.
/// A row that fails goes to `on_row_error`, and [OnRowError::Raise] returns the first vertex outside.
/// A row that is already null is not checked.
///
/// `row_vertices` gives the vertices of each row in `coords`, which must all lie within `chunk_vertices`.
pub fn fail_rows_outside(
    measured: PrimitiveArray<f64>,
    coords: &ValidCoords,
    chunk_vertices: Range<usize>,
    row_vertices: impl Fn(usize) -> Range<usize>,
    region: Bounds,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, Outside> {
    let first_outside_of = |vertices: Range<usize>| {
        first_outside(
            &region,
            &coords.x()[vertices.clone()],
            &coords.y()[vertices],
        )
    };
    // One pass over the whole chunk first, so that a chunk that passes is never gone through row by row.
    // It also takes in the vertices under null rows, which are only skipped below.
    if first_outside_of(chunk_vertices).is_none() {
        return Ok(measured);
    }
    let mut failed = Vec::new();
    for i in (0..measured.len()).filter(|&i| measured.is_valid(i)) {
        if let Some((x, y)) = first_outside_of(row_vertices(i)) {
            if on_row_error == OnRowError::Raise {
                return Err(Outside::Coordinate(x, y));
            }
            failed.push(i);
        }
    }
    let validity = combine_validities_and(
        measured.validity(),
        succeeded(measured.len(), &failed).as_ref(),
    );
    Ok(measured.with_validity(validity))
}

/// What a row failed the check on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outside {
    Coordinate(f64, f64),
    /// Two points further apart than the maximum separation, although both lie within the region.
    Pair((f64, f64), (f64, f64)),
}
