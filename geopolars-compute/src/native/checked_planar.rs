//! Measuring on the plane while checking that the coordinates lie where the plane is close enough,
//! for a `DistortionCheck`.
//!
//! A distance is checked in the same loop that measures it, by [checked_pairwise] and [checked_against_one].
//! A length or an area is checked row by row before it is measured, by [failed_region_check].
//! A NaN or infinite `x` or `y` never fails the check on its own, see [is_outside].

use std::ops::Range;

use geopolars_views::output::f64_array_masked;
use geopolars_views::{PointArray, ValidCoords};
use polars_arrow::array::PrimitiveArray;
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::ArrowDataType;

use super::coordinate_selection::{first_outside, is_outside};
use super::distance::{planar_against_one_values, planar_pairwise_values};
use super::Bounds;
use crate::{GeoComputeError, GeoComputeResult, OnOutside, OnRowError};

// TODO: run the check through the metrics, as `AreaMetric::check_row` runs its own,
// rather than through `checked_pairwise`, `checked_against_one`, and a `RegionCheck` argument.
// A metric's error cannot express `on_distorted="null"` yet.
// That nulls a row outside the region, while any other error of the row still goes to `on_row_error`.
// The distance check also has to stay in the loop that `pairwise_all_rows` vectorises.

/// The region a measurement on the plane is checked against,
/// and what becomes of a row with a coordinate outside it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegionCheck {
    pub region: Bounds,
    pub on_outside: OnOutside,
}

impl RegionCheck {
    /// Where a row that fails the check goes, when the user passed `on_row_error`.
    pub fn on_failed_row(&self, on_row_error: OnRowError) -> OnRowError {
        match self.on_outside {
            OnOutside::Null => OnRowError::Null,
            OnOutside::Error => on_row_error,
        }
    }
}

/// What a row gets instead of its measurement when one of its vertices (`coords[vertices]`)
/// lies outside the region of `check`.
/// Never fails a row if `CHECK_REGION=false`, so that the check compiles away.
#[inline(always)]
pub(super) fn failed_region_check<const CHECK_REGION: bool>(
    check: Option<&RegionCheck>,
    coords: &ValidCoords,
    vertices: Range<usize>,
) -> Option<GeoComputeResult<Option<f64>>> {
    let check = check.filter(|_| CHECK_REGION)?;
    let (x, y) = (&coords.x()[vertices.clone()], &coords.y()[vertices]);
    let position = first_outside(&check.region, x, y)?;
    Some(match check.on_outside {
        OnOutside::Null => Ok(None),
        OnOutside::Error => Err(GeoComputeError::OutsideRegion { position }),
    })
}

/// [pairwise](super::pairwise) with [Planar](crate::Planar), failing every row with a point outside the region of `check`.
/// A row that fails goes where [RegionCheck::on_failed_row] says, and [OnRowError::Raise] returns the first point outside.
pub fn checked_pairwise<const Z: bool>(
    a: &PointArray,
    b: &PointArray,
    check: RegionCheck,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, OutsideRegion> {
    let region = check.region;
    let (a_coords, b_coords) = (a.coords.ignoring_validity(), b.coords.ignoring_validity());
    // Null points are measured and checked too, so that the loop has no branch.
    // Only the rows where both are valid can fail.
    let (values, outside) = planar_pairwise_values::<Z, true>(a_coords, b_coords, &region);
    null_rows_outside(
        values,
        outside,
        [a.coords.validity(), b.coords.validity()],
        check.on_failed_row(on_row_error),
        |i| {
            // The mask marks this row, so if `a` lies inside the region, `b` does not.
            let a = OutsideRegion::at(a_coords, i);
            if is_outside(&region, a.x, a.y) {
                a
            } else {
                OutsideRegion::at(b_coords, i)
            }
        },
    )
}

/// [checked_pairwise], from the single point `one` to every point of `many`,
/// as [against_one](super::against_one) measures.
/// Every row fails if `one` lies outside the region.
pub fn checked_against_one<const Z: bool>(
    one: [f64; 3],
    many: &PointArray,
    check: RegionCheck,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, OutsideRegion> {
    let (region, on_row_error) = (check.region, check.on_failed_row(on_row_error));
    // Unlike `against_one`, this has no early exit for a NaN in `one`,
    // as the other value of `one` and every point of `many` still have to be checked.
    // The NaN makes every distance NaN all the same.
    if is_outside(&region, one[0], one[1]) {
        return match on_row_error {
            OnRowError::Raise => Err(OutsideRegion {
                x: one[0],
                y: one[1],
            }),
            OnRowError::Null => Ok(PrimitiveArray::new_null(
                ArrowDataType::Float64,
                many.coords.len(),
            )),
        };
    }
    let coords = many.coords.ignoring_validity();
    // Null points are measured and checked too, as in `checked_pairwise`.
    let (values, outside) = planar_against_one_values::<Z, true>(one, coords, &region);
    null_rows_outside(
        values,
        outside,
        [many.coords.validity(), None],
        on_row_error,
        |i| OutsideRegion::at(coords, i),
    )
}

/// Builds the distances from `values`, nulling the valid rows that `outside` marks.
/// With [OnRowError::Raise], the first such row fails instead, with what `failure_at` gives for it.
fn null_rows_outside(
    values: Vec<f64>,
    outside: Option<Vec<bool>>,
    [a_validity, b_validity]: [Option<&Bitmap>; 2],
    on_row_error: OnRowError,
    failure_at: impl Fn(usize) -> OutsideRegion,
) -> Result<PrimitiveArray<f64>, OutsideRegion> {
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

/// A coordinate outside the region, which a row failed the check on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OutsideRegion {
    pub x: f64,
    pub y: f64,
}

impl OutsideRegion {
    /// Separates the [GeoComputeError::OutsideRegion] a row failed on from the other errors of `measured`,
    /// so that the caller can say which region it lies outside.
    pub fn split_from<T>(
        measured: GeoComputeResult<T>,
    ) -> Result<Result<T, OutsideRegion>, GeoComputeError> {
        match measured {
            Ok(measured) => Ok(Ok(measured)),
            Err(GeoComputeError::OutsideRegion { position: (x, y) }) => Ok(Err(Self { x, y })),
            Err(other) => Err(other),
        }
    }

    fn at(coords: &ValidCoords, i: usize) -> Self {
        Self {
            x: coords.x()[i],
            y: coords.y()[i],
        }
    }
}
