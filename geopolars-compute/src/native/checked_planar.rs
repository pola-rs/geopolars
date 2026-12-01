//! Measuring on the plane while checking that the coordinates lie where the plane is close enough,
//! for `distance_method="strict"` and `"adaptive"`.

use std::cell::Cell;
use std::convert::Infallible;
use std::ops::Range;

use geopolars_views::{ScalarLineString, ValidCoords};

use super::area::twice_signed_area_checking;
use super::coordinate_selection::{first_outside, is_outside};
use super::distance::{is_too_far_apart, planar_against_one_values, planar_pairwise_values};
use super::{AreaMetric, Bounds, DistanceMetric, LengthMetric};
use crate::{BaseMetric, Planar};

/// [Planar], which also notes whether it measures a vertex outside a region,
/// or the distance between two points further apart than its maximum separation.
/// A null row is never measured, so it is never checked either.
/// Only `LOCATE=true` also notes the first such vertex or pair, which costs a branch per vertex.
///
/// Make a new one for every chunk, so that it only covers that chunk.
pub struct CheckedPlanar<const LOCATE: bool> {
    region: Bounds,
    max_separation: f64,
    any_outside: Cell<bool>,
    first_outside: Cell<Option<Outside>>,
}

/// What [CheckedPlanar] measured outside the region or the maximum separation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Outside {
    Coordinate(f64, f64),
    /// Two points further apart than the maximum separation, although both lie within the region.
    Pair((f64, f64), (f64, f64)),
}

impl<const LOCATE: bool> BaseMetric for CheckedPlanar<LOCATE> {}

impl<const LOCATE: bool> CheckedPlanar<LOCATE> {
    /// Without a maximum separation, so for lengths and areas.
    pub fn new(region: Bounds) -> Self {
        Self::with_max_separation(region, f64::INFINITY)
    }

    /// Also notes the distance between two points that lie more than `max_separation` apart in `x` and `y`.
    pub fn with_max_separation(region: Bounds, max_separation: f64) -> Self {
        Self {
            region,
            max_separation,
            any_outside: Cell::new(false),
            first_outside: Cell::new(None),
        }
    }

    /// Whether any `x` and `y` measured lie outside the region, or any pair beyond the maximum separation.
    /// A NaN never lies outside either.
    pub fn is_any_outside(&self) -> bool {
        self.any_outside.get()
    }

    /// The first `x` and `y` or pair measured outside. Always `None` if `LOCATE=false`.
    pub fn first_outside(&self) -> Option<Outside> {
        self.first_outside.get()
    }

    #[inline(always)]
    fn note_if_outside(&self, outside: bool, locate: impl FnOnce() -> Option<Outside>) {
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
        self.note_if_outside(is_outside(&self.region, x, y), || {
            Some(Outside::Coordinate(x, y))
        });
        Ok(position)
    }

    #[inline(always)]
    fn pair<const Z: bool>(&self, a: [f64; 3], b: [f64; 3]) -> f64 {
        let too_far = is_too_far_apart(a, b, self.max_separation);
        self.note_if_outside(too_far, || {
            Some(Outside::Pair((a[0], a[1]), (b[0], b[1])))
        });
        Planar.segment::<Z>(a, b)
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
            let (values, outside) = planar_pairwise_values::<Z, true>(a, b, &self.region, self.max_separation);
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
            let (values, outside) = planar_against_one_values::<Z, true>(one, many, &self.region, self.max_separation);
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
            first_outside(&self.region, x, y).map(|(x, y)| Outside::Coordinate(x, y))
        });
        twice_signed.abs() / 2.0
    }
}
