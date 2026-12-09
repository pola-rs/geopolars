//! How far apart points are, as a [DistanceMetric] measures them,
//! either row by row ([pairwise]) or from one fixed point ([against_one]).
//! Implements the Python `distance`.
//!
//! # Const generic flags
//!
//! ## `Z`
//!
//! The difference in z only counts towards the distance if `Z=true`.
//! [pairwise] and [against_one] set `Z` from `include_z`,
//! but only to `true` if both sides have z too.
//! `pairwise_with` and `against_one_with` are generic over it.

use std::convert::Infallible;

use geopolars_views::output::f64_array;
use geopolars_views::{PointArray, ScalarPoint, ValidCoords};
use polars_arrow::array::PrimitiveArray;
use polars_arrow::datatypes::ArrowDataType;

use crate::per_row::per_slot_or_null;
use crate::utils::has_nan;
use crate::{row_or_null, BaseMetric, OnRowError, Planar};

/// How a segment is measured: on the plane, or along an ellipsoid.
/// Generic, so every metric and dimension gets a loop of its own.
pub trait DistanceMetric: BaseMetric {
    /// A vertex, ready to measure from (reprojected once, for the ellipsoid).
    type Vertex: Copy;
    /// Why a vertex could not be prepared (e.g. a failed reprojection).
    type Error;
    /// What is worked out once for a run of coordinates before vertices are taken from it
    /// (for the ellipsoid: all of them reprojected in one PROJ call).
    type Chunk;
    /// Sometimes it is faster to just *do* a calculation and then
    /// mask out the result *afterwards* (`TRUE`),
    /// rather than first checking for validity,
    /// and if the value is null,
    /// skipping the calculation all together (`FALSE`).
    /// This flag switches between the two behaviours.
    ///
    /// A null point's slot can hold any values in its fields,
    /// so only a metric that can measure any value without failing should set this to `TRUE`.
    /// A metric whose [`vertex`](Self::vertex) can fail on such values (e.g. in PROJ) sets it to `FALSE`.
    const MEASURES_NULL_SLOTS: bool;
    /// Prepares every coordinate of `coords` for [`vertex`](Self::vertex),
    /// including whatever a null point's slot holds,
    /// so it must not fail on any coordinate.
    fn prepare_chunk(&self, coords: &ValidCoords) -> Self::Chunk;
    /// Takes vertex `i` from `coords`, ready to measure with [`segment`](Self::segment).
    /// Its height is `0.0` unless `Z=true`.
    /// [`segment`](Self::segment) also only counts the height if `Z=true`.
    ///
    /// `chunk` must come from [`prepare_chunk`](Self::prepare_chunk)`(coords)`.
    fn vertex<const Z: bool>(
        &self,
        chunk: &Self::Chunk,
        coords: &ValidCoords,
        i: usize,
    ) -> Result<Self::Vertex, Self::Error>;
    /// How long the segment `ab` is.
    fn segment<const Z: bool>(&self, a: Self::Vertex, b: Self::Vertex) -> f64;
}

impl DistanceMetric for Planar {
    type Vertex = [f64; 3];
    type Error = Infallible;
    type Chunk = ();
    const MEASURES_NULL_SLOTS: bool = true;

    #[inline(always)]
    fn prepare_chunk(&self, _coords: &ValidCoords) {}

    #[inline(always)]
    fn vertex<const Z: bool>(
        &self,
        _chunk: &(),
        coords: &ValidCoords,
        i: usize,
    ) -> Result<[f64; 3], Infallible> {
        Ok(coords.position::<Z>(i))
    }

    #[inline(always)]
    fn segment<const Z: bool>(&self, [ax, ay, az]: [f64; 3], [bx, by, bz]: [f64; 3]) -> f64 {
        let (dx, dy) = (bx - ax, by - ay);
        if Z {
            let dz = bz - az;
            (dx * dx + dy * dy + dz * dz).sqrt()
        } else {
            (dx * dx + dy * dy).sqrt()
        }
    }
}

fn both_have_z(a: &PointArray, b: &PointArray) -> bool {
    a.coords.dim().has_z() && b.coords.dim().has_z()
}

/// The distance between the points on the same row of `a` and `b`.
///
/// `a` and `b` must have the same length.
pub fn pairwise<M: DistanceMetric>(
    metric: &M,
    a: &PointArray,
    b: &PointArray,
    include_z: bool,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    debug_assert!(
        a.coords.len() == b.coords.len(),
        "Chunks must be the same size"
    );
    with_const_flags!(Z = include_z && both_have_z(a, b);
        pairwise_with::<Z, _>(metric, a, b, on_row_error)
    )
}

/// Does the work of [pairwise] once `Z` is chosen.
#[inline(always)]
fn pairwise_with<const Z: bool, M: DistanceMetric>(
    metric: &M,
    a: &PointArray,
    b: &PointArray,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    let (coords_a, coords_b) = (a.coords.ignoring_validity(), b.coords.ignoring_validity());
    let (chunk_a, chunk_b) = (
        metric.prepare_chunk(coords_a),
        metric.prepare_chunk(coords_b),
    );
    let all_valid = M::MEASURES_NULL_SLOTS || (a.coords.is_all_valid() && b.coords.is_all_valid());
    let validities = [a.coords.validity(), b.coords.validity()];
    // An empty point (NaN coordinates) does go through, and comes out as a NaN distance:
    // empty points are assumed rare enough not to warrant an extra check on every valid point.
    per_slot_or_null(a.coords.len(), validities, all_valid, on_row_error, |i| {
        let here = metric.vertex::<Z>(&chunk_a, coords_a, i)?;
        let there = metric.vertex::<Z>(&chunk_b, coords_b, i)?;
        Ok(Some(metric.segment::<Z>(here, there)))
    })
}

/// The distance between the single point at `one` and every point of `many`.
///
/// `one` must not be null.
pub fn against_one<M: DistanceMetric>(
    metric: &M,
    one: ScalarPoint<'_>,
    many: &PointArray,
    include_z: bool,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    // Only `one`'s own coordinate, so that only it is prepared, not the array it sits in.
    let one_coords = one
        .coords
        .ignoring_validity()
        .sliced(one.index..one.index + 1);
    with_const_flags!(Z = include_z && one.coords.dim().has_z() && many.coords.dim().has_z();
        against_one_with::<Z, _>(metric, &one_coords, many, on_row_error)
    )
}

/// Does the work of [against_one] once `Z` is chosen.
/// `one` holds just the coordinate of the single point.
fn against_one_with<const Z: bool, M: DistanceMetric>(
    metric: &M,
    one: &ValidCoords,
    many: &PointArray,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    // If any coordinate of `one` is NaN, every distance is NaN anyway,
    // so this returns early.
    if has_nan::<Z>(one.position::<Z>(0)) {
        return Ok(f64_array(
            vec![f64::NAN; many.coords.len()],
            many.coords.validity(),
        ));
    }
    let one = metric.vertex::<Z>(&metric.prepare_chunk(one), one, 0);
    let one = match row_or_null(one.map(Some), on_row_error)? {
        Some(one) => one,
        None => {
            return Ok(PrimitiveArray::new_null(
                ArrowDataType::Float64,
                many.coords.len(),
            ))
        }
    };
    let coords = many.coords.ignoring_validity();
    let chunk = metric.prepare_chunk(coords);
    let all_valid = M::MEASURES_NULL_SLOTS || many.coords.is_all_valid();
    let validities = [many.coords.validity(), None];
    // An empty point goes through, as in [pairwise_with].
    per_slot_or_null(
        many.coords.len(),
        validities,
        all_valid,
        on_row_error,
        |i| {
            let there = metric.vertex::<Z>(&chunk, coords, i)?;
            Ok(Some(metric.segment::<Z>(one, there)))
        },
    )
}

#[cfg(test)]
mod tests {
    //! Tests that measuring a null point never raises, whatever its slot holds.
    //! The Python suite cannot reach what such a slot holds, so these tests live here.

    use geopolars_views::Coords;
    use polars_arrow::array::Array;
    use polars_arrow::bitmap::Bitmap;

    use super::*;
    use crate::proj::Transformation;
    use crate::GeodesicMetric;

    #[test]
    fn a_null_slot_that_cannot_be_reprojected_does_not_raise() {
        let axes = (vec![500_000.0, 1e30], vec![0.0, 1e30], None, None);
        let validity = Bitmap::from([true, false]);
        let points = PointArray::new(Coords::from_valid(
            ValidCoords::from_axes(axes),
            Some(validity),
        ));
        let to_lonlat = Transformation::new("EPSG:32631", "EPSG:4326").unwrap();
        let metric = GeodesicMetric::new(to_lonlat, 6_378_137.0, 1.0 / 298.257_223_563);

        let distances = pairwise(&metric, &points, &points, false, OnRowError::Raise).unwrap();
        assert_eq!(distances.value(0), 0.0);
        assert!(distances.is_null(1));

        let one = ScalarPoint {
            coords: &points.coords,
            index: 0,
        };
        let distances = against_one(&metric, one, &points, false, OnRowError::Raise).unwrap();
        assert_eq!(distances.value(0), 0.0);
        assert!(distances.is_null(1));

        let valid = PointArray::new(Coords::from_valid(
            points.coords.ignoring_validity().clone(),
            None,
        ));
        assert!(pairwise(&metric, &valid, &valid, false, OnRowError::Raise).is_err());
    }
}
