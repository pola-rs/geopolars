//! Measuring on the plane while checking that the coordinates lie where the plane is close enough,
//! for `distortion="check"`.
//!
//! A distance is checked as it is measured, in a mask with a `bool` per row ([checked_pairwise]).
//! A length or an area is first measured with [CheckedPlanar], which only notes whether anything failed the check,
//! so that measuring stays as fast as [Planar].
//! Only a chunk where something did is measured again with [RowCheckedPlanar],
//! which fails the rows that do.

use std::cell::Cell;
use std::convert::Infallible;
use std::ops::Range;

use geopolars_views::output::f64_array_masked;
use geopolars_views::{PointArray, ScalarLineString, ValidCoords};
use polars_arrow::array::PrimitiveArray;
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::ArrowDataType;

use super::area::{twice_signed_area, twice_signed_area_checking};
use super::coordinate_selection::{first_outside, is_outside};
use super::distance::{
    distances_from_nan, is_too_far_apart, planar_against_one_values, planar_pairwise_values,
};
use super::{AreaMetric, Bounds, DistanceMetric, LengthMetric};
use crate::{BaseMetric, GeoComputeError, OnRowError, Planar};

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

/// [Planar], which also notes whether it measures a vertex outside a region.
/// A null row is never measured, so it is never checked either.
///
/// Only [measure](Self::measure) makes one,
/// so that each measurement starts unflagged, and its flag is read once the measuring is done.
pub struct CheckedPlanar {
    region: Bounds,
    any_outside: Cell<bool>,
}

/// What a row failed the check on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outside {
    Coordinate(f64, f64),
    /// Two points further apart than the maximum separation, although both lie within the region.
    Pair((f64, f64), (f64, f64)),
}

impl From<Outside> for GeoComputeError {
    fn from(outside: Outside) -> Self {
        match outside {
            Outside::Coordinate(x, y) => Self::OutsidePlanarRegion { position: (x, y) },
            Outside::Pair(a, b) => Self::TooFarApartForPlane { a, b },
        }
    }
}

impl BaseMetric for CheckedPlanar {}

impl CheckedPlanar {
    /// What `measure` measures with a new [CheckedPlanar],
    /// and whether any `x` and `y` it measured lie outside `region`.
    /// A NaN never lies outside it.
    #[inline(always)]
    pub fn measure<A>(region: Bounds, measure: impl FnOnce(&Self) -> A) -> (A, bool) {
        let metric = Self {
            region,
            any_outside: Cell::new(false),
        };
        let measured = measure(&metric);
        (measured, metric.any_outside.get())
    }

    #[inline(always)]
    fn note_if_outside(&self, outside: bool) {
        // A plain OR, so that the measuring loop has no branch.
        self.any_outside.set(self.any_outside.get() | outside);
    }
}

impl DistanceMetric for CheckedPlanar {
    type Vertex = [f64; 3];
    type Error = Infallible;
    // A null slot can hold anything, including a coordinate outside the region.
    const MEASURES_NULL_SLOTS: bool = false;

    #[inline(always)]
    fn vertex(&self, position: [f64; 3]) -> Result<[f64; 3], Infallible> {
        let [x, y, _] = position;
        self.note_if_outside(is_outside(&self.region, x, y));
        Ok(position)
    }

    #[inline(always)]
    fn segment<const Z: bool>(&self, a: [f64; 3], b: [f64; 3]) -> f64 {
        Planar.segment::<Z>(a, b)
    }
}

impl LengthMetric for CheckedPlanar {}

impl AreaMetric for CheckedPlanar {
    type Error = Infallible;
    type Chunk = ();
    const CHECKS_COORDS_EARLY: bool = false;

    fn prepare_chunk(&self, _coords: &ValidCoords, _vertices: Range<usize>) {}

    #[inline(always)]
    fn check_row(
        &self,
        _chunk: &(),
        _coords: &ValidCoords,
        _vertices: Range<usize>,
    ) -> Result<(), Infallible> {
        Ok(())
    }

    #[inline(always)]
    fn ring_area(&self, _chunk: &(), ring: &ScalarLineString) -> f64 {
        let (twice_signed, outside) = twice_signed_area_checking::<true>(ring, &self.region);
        self.note_if_outside(outside);
        twice_signed.abs() / 2.0
    }
}

/// [CheckedPlanar], which fails the row instead of noting it,
/// so that the row goes to `on_row_error`.
/// It goes row by row, and branches on every vertex, so it is slower.
///
/// Only [measure](Self::measure) makes one,
/// so that each measurement starts without a failure, and its first failure is read once the measuring is done.
pub struct RowCheckedPlanar {
    region: Bounds,
    first_outside: Cell<Option<Outside>>,
}

impl BaseMetric for RowCheckedPlanar {}

impl RowCheckedPlanar {
    /// What `measure` measures with a new [RowCheckedPlanar], and the first [Outside] it failed a row on,
    /// as [CheckedPlanar::measure] checks.
    #[inline(always)]
    pub fn measure<A>(region: Bounds, measure: impl FnOnce(&Self) -> A) -> (A, Option<Outside>) {
        let metric = Self {
            region,
            first_outside: Cell::new(None),
        };
        let measured = measure(&metric);
        (measured, metric.first_outside.get())
    }

    #[inline(always)]
    fn fail(&self, outside: Outside) -> GeoComputeError {
        if self.first_outside.get().is_none() {
            self.first_outside.set(Some(outside));
        }
        outside.into()
    }
}

impl DistanceMetric for RowCheckedPlanar {
    type Vertex = [f64; 3];
    type Error = GeoComputeError;
    const MEASURES_NULL_SLOTS: bool = false;

    #[inline(always)]
    fn vertex(&self, position: [f64; 3]) -> Result<[f64; 3], GeoComputeError> {
        let [x, y, _] = position;
        if is_outside(&self.region, x, y) {
            return Err(self.fail(Outside::Coordinate(x, y)));
        }
        Ok(position)
    }

    #[inline(always)]
    fn segment<const Z: bool>(&self, a: [f64; 3], b: [f64; 3]) -> f64 {
        Planar.segment::<Z>(a, b)
    }
}

impl LengthMetric for RowCheckedPlanar {}

impl AreaMetric for RowCheckedPlanar {
    type Error = GeoComputeError;
    type Chunk = ();
    const CHECKS_COORDS_EARLY: bool = false;

    fn prepare_chunk(&self, _coords: &ValidCoords, _vertices: Range<usize>) {}

    #[inline(always)]
    fn check_row(
        &self,
        _chunk: &(),
        coords: &ValidCoords,
        vertices: Range<usize>,
    ) -> Result<(), GeoComputeError> {
        let (x, y) = (&coords.x()[vertices.clone()], &coords.y()[vertices]);
        match first_outside(&self.region, x, y) {
            Some((x, y)) => Err(self.fail(Outside::Coordinate(x, y))),
            None => Ok(()),
        }
    }

    #[inline(always)]
    fn ring_area(&self, _chunk: &(), ring: &ScalarLineString) -> f64 {
        twice_signed_area(ring).abs() / 2.0
    }
}
