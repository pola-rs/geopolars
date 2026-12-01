//! Measuring on the plane while checking that the coordinates lie where the plane is close enough,
//! for `distance_method="strict"`.
//!
//! A chunk is first measured with [CheckedPlanar], which only notes whether anything failed the check,
//! so that measuring stays as fast as [Planar].
//! Only a chunk where something did is measured again with [RowCheckedPlanar],
//! which fails the rows that do.

use std::cell::Cell;
use std::convert::Infallible;
use std::ops::Range;

use geopolars_views::{ScalarLineString, ValidCoords};

use super::area::{twice_signed_area, twice_signed_area_checking};
use super::coordinate_selection::{first_outside, is_outside};
use super::distance::{is_too_far_apart, planar_against_one_values, planar_pairwise_values};
use super::{AreaMetric, Bounds, DistanceMetric, LengthMetric};
use crate::{BaseMetric, GeoComputeError, Planar};

/// [Planar], which also notes whether it measures a vertex outside a region,
/// or the distance between two points further apart than its maximum separation.
/// A null row is never measured, so it is never checked either.
///
/// Only [measure](Self::measure) makes one,
/// so that each measurement starts unflagged, and its flag is read once the measuring is done.
pub struct CheckedPlanar {
    region: Bounds,
    max_separation: f64,
    any_outside: Cell<bool>,
}

/// What [RowCheckedPlanar] failed a row on.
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
    /// and whether any `x` and `y` it measured lie outside `region`,
    /// or the two points of any distance more than `max_separation` apart in `x` and `y`.
    /// A NaN never lies outside either.
    /// `max_separation` is infinite for lengths and areas.
    #[inline(always)]
    pub fn measure<A>(
        region: Bounds,
        max_separation: f64,
        measure: impl FnOnce(&Self) -> A,
    ) -> (A, bool) {
        let metric = Self {
            region,
            max_separation,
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
    fn pair<const Z: bool>(&self, a: [f64; 3], b: [f64; 3]) -> Result<f64, Infallible> {
        self.note_if_outside(is_too_far_apart(a, b, self.max_separation));
        Ok(Planar.segment::<Z>(a, b))
    }

    #[inline(always)]
    fn segment<const Z: bool>(&self, a: [f64; 3], b: [f64; 3]) -> f64 {
        Planar.segment::<Z>(a, b)
    }

    #[inline(always)]
    fn pairwise_all_rows<const Z: bool>(
        &self,
        a: &ValidCoords,
        b: &ValidCoords,
    ) -> Option<Vec<f64>> {
        let (values, outside) =
            planar_pairwise_values::<Z, true>(a, b, &self.region, self.max_separation);
        self.note_if_outside(outside);
        Some(values)
    }

    #[inline(always)]
    fn against_one_all_rows<const Z: bool>(
        &self,
        one: [f64; 3],
        many: &ValidCoords,
    ) -> Option<Vec<f64>> {
        let (values, outside) =
            planar_against_one_values::<Z, true>(one, many, &self.region, self.max_separation);
        self.note_if_outside(outside);
        Some(values)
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
    max_separation: f64,
    first_outside: Cell<Option<Outside>>,
}

impl BaseMetric for RowCheckedPlanar {}

impl RowCheckedPlanar {
    /// What `measure` measures with a new [RowCheckedPlanar], and the first [Outside] it failed a row on,
    /// as [CheckedPlanar::measure] checks.
    #[inline(always)]
    pub fn measure<A>(
        region: Bounds,
        max_separation: f64,
        measure: impl FnOnce(&Self) -> A,
    ) -> (A, Option<Outside>) {
        let metric = Self {
            region,
            max_separation,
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
    fn pair<const Z: bool>(&self, a: [f64; 3], b: [f64; 3]) -> Result<f64, GeoComputeError> {
        if is_too_far_apart(a, b, self.max_separation) {
            return Err(self.fail(Outside::Pair((a[0], a[1]), (b[0], b[1]))));
        }
        Ok(Planar.segment::<Z>(a, b))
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
