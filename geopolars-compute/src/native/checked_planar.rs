//! Measuring on the plane while checking that the coordinates lie where the plane is close enough,
//! for `distance_method="strict"` and `"adaptive"`.

use std::cell::Cell;
use std::convert::Infallible;
use std::ops::Range;

use geopolars_views::{ScalarLineString, ValidCoords};

use super::area::twice_signed_area_checking;
use super::coordinate_selection::{first_outside, is_outside};
use super::{AreaMetric, Bounds, DistanceMetric, LengthMetric};
use crate::{BaseMetric, Planar};

/// [Planar], which also notes the first vertex it measures outside a region.
/// A null row is never measured, so it is never checked either.
///
/// Make a new one for every chunk, so that [first_outside](Self::first_outside) only covers that chunk.
pub struct CheckedPlanar {
    region: Bounds,
    first_outside: Cell<Option<(f64, f64)>>,
}

impl BaseMetric for CheckedPlanar {}

impl CheckedPlanar {
    pub fn new(region: Bounds) -> Self {
        Self {
            region,
            first_outside: Cell::new(None),
        }
    }

    /// The first `x` and `y` measured outside the region, if any. A NaN never lies outside it.
    pub fn first_outside(&self) -> Option<(f64, f64)> {
        self.first_outside.get()
    }

    #[cold]
    #[inline(never)]
    fn note_outside(&self, x: f64, y: f64) {
        if self.first_outside.get().is_none() {
            self.first_outside.set(Some((x, y)));
        }
    }

    #[cold]
    #[inline(never)]
    fn note_ring_outside(&self, ring: &ScalarLineString) {
        let x = &ring.coords.x()[ring.vertices.clone()];
        let y = &ring.coords.y()[ring.vertices.clone()];
        if let Some((x, y)) = first_outside(&self.region, x, y) {
            self.note_outside(x, y);
        }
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
        if is_outside(&self.region, x, y) {
            self.note_outside(x, y);
        }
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
        if outside {
            self.note_ring_outside(ring);
        }
        twice_signed.abs() / 2.0
    }
}
