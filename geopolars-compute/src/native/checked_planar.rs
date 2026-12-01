//! Measuring on the plane while checking that the coordinates lie where the plane is close enough,
//! for `distance_method="strict"` and `"adaptive"`.

use std::cell::Cell;
use std::convert::Infallible;
use std::ops::Range;

use geopolars_views::{ScalarLineString, ValidCoords};

use super::area::twice_signed_area_checking;
use super::coordinate_selection::{first_outside, is_outside};
use super::distance::{planar_against_one_values, planar_pairwise_values};
use super::{AreaMetric, Bounds, DistanceMetric, LengthMetric};
use crate::{BaseMetric, Planar};

/// [Planar], which also notes whether it measures a vertex outside a region.
/// A null row is never measured, so it is never checked either.
/// Only `LOCATE=true` also notes the first such vertex, which costs a branch per vertex.
///
/// Make a new one for every chunk, so that it only covers that chunk.
pub struct CheckedPlanar<const LOCATE: bool> {
    region: Bounds,
    any_outside: Cell<bool>,
    first_outside: Cell<Option<(f64, f64)>>,
}

impl<const LOCATE: bool> BaseMetric for CheckedPlanar<LOCATE> {}

impl<const LOCATE: bool> CheckedPlanar<LOCATE> {
    pub fn new(region: Bounds) -> Self {
        Self {
            region,
            any_outside: Cell::new(false),
            first_outside: Cell::new(None),
        }
    }

    /// Whether any `x` and `y` measured lie outside the region. A NaN never lies outside it.
    pub fn is_any_outside(&self) -> bool {
        self.any_outside.get()
    }

    /// The first `x` and `y` measured outside the region. Always `None` if `LOCATE=false`.
    pub fn first_outside(&self) -> Option<(f64, f64)> {
        self.first_outside.get()
    }

    #[inline(always)]
    fn note_if_outside(&self, outside: bool, locate: impl FnOnce() -> Option<(f64, f64)>) {
        // A plain OR, so that the measuring loop has no branch unless `LOCATE=true`.
        self.any_outside.set(self.any_outside.get() | outside);
        if LOCATE && outside && self.first_outside.get().is_none() {
            self.first_outside.set(locate());
        }
    }
}

impl<const LOCATE: bool> DistanceMetric for CheckedPlanar<LOCATE> {
    type Vertex = [f64; 3];
    type Error = Infallible;
    // A null slot can hold anything, including a coordinate outside the region.
    const MEASURES_NULL_SLOTS: bool = false;

    #[inline(always)]
    fn vertex(&self, position: [f64; 3]) -> Result<[f64; 3], Infallible> {
        let [x, y, _] = position;
        self.note_if_outside(is_outside(&self.region, x, y), || Some((x, y)));
        Ok(position)
    }

    #[inline(always)]
    fn segment<const Z: bool>(&self, a: [f64; 3], b: [f64; 3]) -> f64 {
        Planar.segment::<Z>(a, b)
    }

    // Only `LOCATE=false`: noting the first point outside needs the row-by-row loop.
    #[inline(always)]
    fn pairwise_all_rows<const Z: bool>(
        &self,
        a: &ValidCoords,
        b: &ValidCoords,
    ) -> Option<Vec<f64>> {
        (!LOCATE).then(|| {
            let (values, outside) = planar_pairwise_values::<Z, true>(a, b, &self.region);
            self.note_if_outside(outside, || None);
            values
        })
    }

    #[inline(always)]
    fn against_one_all_rows<const Z: bool>(
        &self,
        one: [f64; 3],
        many: &ValidCoords,
    ) -> Option<Vec<f64>> {
        (!LOCATE).then(|| {
            let (values, outside) = planar_against_one_values::<Z, true>(one, many, &self.region);
            self.note_if_outside(outside, || None);
            values
        })
    }
}

impl<const LOCATE: bool> LengthMetric for CheckedPlanar<LOCATE> {}

impl<const LOCATE: bool> AreaMetric for CheckedPlanar<LOCATE> {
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
        self.note_if_outside(outside, || {
            let x = &ring.coords.x()[ring.vertices.clone()];
            let y = &ring.coords.y()[ring.vertices.clone()];
            first_outside(&self.region, x, y)
        });
        twice_signed.abs() / 2.0
    }
}
