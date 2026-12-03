//! Measuring on the plane while checking that the coordinates lie where the plane is close enough,
//! for `distortion="error"` and `"null"`.
//!
//! A distance is checked as it is measured, by [checked_pairwise].
//! A length or an area is checked row by row as it is measured, by [CheckedPlanar].
//! A NaN or infinite coordinate never fails the check, see [is_outside].

use std::cell::{Cell, RefCell};
use std::convert::Infallible;
use std::ops::Range;

use geopolars_views::output::{f64_array_masked, succeeded};
use geopolars_views::{PointArray, ScalarLineString, ValidCoords};
use polars_arrow::array::PrimitiveArray;
use polars_arrow::bitmap::Bitmap;
use polars_arrow::compute::utils::combine_validities_and;
use polars_arrow::datatypes::ArrowDataType;

use super::coordinate_selection::{first_outside, is_outside};
use super::distance::{planar_against_one_values, planar_pairwise_values};
use super::{AreaMetric, Bounds, DistanceMetric, LengthMetric};
use crate::{BaseMetric, OnRowError, Planar};

/// [pairwise](super::pairwise) with [Planar], failing every row with a point outside `region`.
/// A row that fails goes to `on_row_error`, and [OnRowError::Raise] returns the first point outside.
///
/// `a` and `b` must have the same length.
pub fn checked_pairwise<const Z: bool>(
    a: &PointArray,
    b: &PointArray,
    region: Bounds,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, OutsideRegion> {
    let (a_coords, b_coords) = (a.coords.ignoring_validity(), b.coords.ignoring_validity());
    // Null points are measured and checked too, so that the loop has no branch.
    // Only the rows where both are valid can fail.
    let (values, outside) = planar_pairwise_values::<Z, true>(a_coords, b_coords, &region);
    null_rows_outside(
        values,
        outside,
        [a.coords.validity(), b.coords.validity()],
        on_row_error,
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
/// Every row fails if `one` lies outside `region`.
pub fn checked_against_one<const Z: bool>(
    one: [f64; 3],
    many: &PointArray,
    region: Bounds,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, OutsideRegion> {
    // Unlike `against_one`, this has no early exit for a NaN in `one`:
    // the other value of `one`, and every point of `many`, still has to be checked.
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
    fn at(coords: &ValidCoords, i: usize) -> Self {
        Self {
            x: coords.x()[i],
            y: coords.y()[i],
        }
    }
}

/// [Planar], which also checks the coordinates of every row it measures against a region,
/// noting the rows with a vertex outside it.
/// The coordinates are checked directly, however the row is measured,
/// so a ring too short to enclose anything is checked too.
///
/// Only [measure](Self::measure) makes one, so that it starts without a row noted.
pub struct CheckedPlanar {
    region: Bounds,
    rows_outside: RefCell<Vec<usize>>,
    first_outside: Cell<Option<(f64, f64)>>,
}

impl CheckedPlanar {
    /// Measures with a new [CheckedPlanar] through `measure_with`,
    /// failing every row in which it found a vertex outside `region`.
    /// A row that fails goes to `on_row_error`, and [OnRowError::Raise] returns the first vertex outside.
    pub fn measure<E>(
        region: Bounds,
        on_row_error: OnRowError,
        measure_with: impl FnOnce(&Self) -> Result<PrimitiveArray<f64>, E>,
    ) -> Result<Result<PrimitiveArray<f64>, OutsideRegion>, E> {
        let metric = Self {
            region,
            rows_outside: RefCell::default(),
            first_outside: Cell::new(None),
        };
        let measured = measure_with(&metric)?;
        if let (OnRowError::Raise, Some((x, y))) = (on_row_error, metric.first_outside.get()) {
            return Ok(Err(OutsideRegion { x, y }));
        }
        let failed = metric.rows_outside.into_inner();
        let validity = combine_validities_and(
            measured.validity(),
            succeeded(measured.len(), &failed).as_ref(),
        );
        Ok(Ok(measured.with_validity(validity)))
    }

    #[inline(always)]
    fn note_row_if_outside(&self, row: usize, coords: &ValidCoords, vertices: Range<usize>) {
        let (x, y) = (&coords.x()[vertices.clone()], &coords.y()[vertices]);
        if let Some(position) = first_outside(&self.region, x, y) {
            self.note_row_outside(row, position);
        }
    }

    #[cold]
    #[inline(never)]
    fn note_row_outside(&self, row: usize, position: (f64, f64)) {
        self.rows_outside.borrow_mut().push(row);
        if self.first_outside.get().is_none() {
            self.first_outside.set(Some(position));
        }
    }
}

impl BaseMetric for CheckedPlanar {}

/// HACK: this impl only exists because [LengthMetric] requires it.
/// It measures like [Planar] without checking any point,
/// so distances are checked by [checked_pairwise] and [checked_against_one] instead.
impl DistanceMetric for CheckedPlanar {
    type Vertex = [f64; 3];
    type Error = Infallible;
    const MEASURES_NULL_SLOTS: bool = true;

    #[inline(always)]
    fn vertex(&self, position: [f64; 3]) -> Result<[f64; 3], Infallible> {
        Planar.vertex(position)
    }

    #[inline(always)]
    fn segment<const Z: bool>(&self, a: [f64; 3], b: [f64; 3]) -> f64 {
        Planar.segment::<Z>(a, b)
    }
}

impl LengthMetric for CheckedPlanar {
    #[inline(always)]
    fn check_row(&self, row: usize, coords: &ValidCoords, vertices: Range<usize>) {
        self.note_row_if_outside(row, coords, vertices);
    }
}

impl AreaMetric for CheckedPlanar {
    type Error = Infallible;
    type Chunk = ();
    const CHECKS_COORDS_EARLY: bool = false;

    fn prepare_chunk(&self, _coords: &ValidCoords, _vertices: Range<usize>) {}

    #[inline(always)]
    fn check_row(
        &self,
        _chunk: &(),
        row: usize,
        coords: &ValidCoords,
        vertices: Range<usize>,
    ) -> Result<(), Infallible> {
        self.note_row_if_outside(row, coords, vertices);
        Ok(())
    }

    #[inline(always)]
    fn ring_area(&self, chunk: &(), ring: &ScalarLineString) -> f64 {
        Planar.ring_area(chunk, ring)
    }
}
