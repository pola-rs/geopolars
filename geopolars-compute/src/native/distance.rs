//! How far apart points are, as a [DistanceMetric] measures them,
//! either row by row ([pairwise]) or from one fixed point ([against_one]).
//! Implements the Python `distance`.
//!
//! # Const generic flags
//!
//! ## `Z`
//!
//! `pairwise_with` and `against_one_with` are generic over `Z`,
//! and only count the difference in z towards the distance if `Z=true`.
//! [pairwise] and [against_one] set `Z` from `include_z`,
//! but only to `true` if both sides have z too.
//!
//! ## `CHECK_BOUNDS`
//!
//! Whether to check each point against the bounds of its CRS first (see `on_out_of_bounds`).
//! A null point's slot is never checked, as it can hold anything.

use std::convert::Infallible;
use std::ops::Range;

use geopolars_views::output::f64_array;
use geopolars_views::{PointArray, ScalarPoint, ValidCoords};
use polars_arrow::array::PrimitiveArray;
use polars_arrow::datatypes::ArrowDataType;

use super::Bounds;
use crate::on_out_of_bounds::{out_of_bounds_outcome, split_bounds};
use crate::per_row::per_slot_or_null;
use crate::utils::has_nan;
use crate::{
    row_or_null, BaseMetric, GeoComputeError, GeoComputeResult, OnOutOfBounds, OnRowError, Planar,
};

/// How a segment is measured: on the plane, or along an ellipsoid.
pub trait DistanceMetric: BaseMetric {
    /// Why a vertex cannot be measured (e.g. a failed reprojection).
    type Error;
    /// What is worked out once for a run of coordinates before they are measured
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
    /// so only a metric whose [`check`](Self::check) cannot fail should set this to `TRUE`.
    const MEASURES_NULL_SLOTS: bool;
    /// Prepares every coordinate of `coords` for measuring,
    /// including whatever a null point's slot holds,
    /// so it must not fail on any coordinate.
    fn prepare_chunk(&self, coords: &ValidCoords) -> Self::Chunk;
    /// Fails on the first of `vertices` that cannot be measured.
    /// A position in [`measured`](Self::measured) means nothing unless its vertex passes.
    ///
    /// `chunk` must come from [`prepare_chunk`](Self::prepare_chunk)`(coords)`.
    fn check(
        &self,
        chunk: &Self::Chunk,
        coords: &ValidCoords,
        vertices: Range<usize>,
    ) -> Result<(), Self::Error>;
    /// The coordinates [`segment`](Self::segment) measures on.
    /// They are either `coords` itself or what `chunk` made of it,
    /// with as many coordinates and the same heights as `coords`.
    ///
    /// `chunk` must come from [`prepare_chunk`](Self::prepare_chunk)`(coords)`.
    fn measured<'a>(&self, chunk: &'a Self::Chunk, coords: &'a ValidCoords) -> &'a ValidCoords;
    /// How long the segment `ab` is, between two `[x, y, z]` taken from [`measured`](Self::measured).
    fn segment<const Z: bool>(&self, a: [f64; 3], b: [f64; 3]) -> f64;
}

impl DistanceMetric for Planar {
    type Error = Infallible;
    type Chunk = ();
    const MEASURES_NULL_SLOTS: bool = true;

    #[inline(always)]
    fn prepare_chunk(&self, _coords: &ValidCoords) {}

    #[inline(always)]
    fn check(
        &self,
        _chunk: &(),
        _coords: &ValidCoords,
        _vertices: Range<usize>,
    ) -> Result<(), Infallible> {
        Ok(())
    }

    #[inline(always)]
    fn measured<'a>(&self, _chunk: &'a (), coords: &'a ValidCoords) -> &'a ValidCoords {
        coords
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
pub fn pairwise<M: DistanceMetric<Error: Into<GeoComputeError>>>(
    metric: &M,
    a: &PointArray,
    b: &PointArray,
    include_z: bool,
    on_row_error: OnRowError,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    debug_assert!(
        a.coords.len() == b.coords.len(),
        "Chunks must be the same size"
    );
    let (check_bounds, bounds) = split_bounds(bounds, on_out_of_bounds);
    with_const_flags!(Z = include_z && both_have_z(a, b), CHECK_BOUNDS = check_bounds;
        pairwise_with::<Z, CHECK_BOUNDS, _>(metric, a, b, on_row_error, &bounds, on_out_of_bounds)
    )
}

#[inline(always)]
fn pairwise_with<
    const Z: bool,
    const CHECK_BOUNDS: bool,
    M: DistanceMetric<Error: Into<GeoComputeError>>,
>(
    metric: &M,
    a: &PointArray,
    b: &PointArray,
    on_row_error: OnRowError,
    bounds: &Bounds,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    let (coords_a, coords_b) = (a.coords.ignoring_validity(), b.coords.ignoring_validity());
    let (chunk_a, chunk_b) = (
        metric.prepare_chunk(coords_a),
        metric.prepare_chunk(coords_b),
    );
    // z is unwrapped here, once, rather than for every point.
    let [axes_a, axes_b] = [
        metric.measured(&chunk_a, coords_a),
        metric.measured(&chunk_b, coords_b),
    ]
    .map(|measured| {
        let z = if Z {
            measured.z().expect("Z needs a z")
        } else {
            &[]
        };
        [measured.x(), measured.y(), z]
    });
    let all_valid = (M::MEASURES_NULL_SLOTS && !CHECK_BOUNDS)
        || (a.coords.is_all_valid() && b.coords.is_all_valid());
    let validities = [a.coords.validity(), b.coords.validity()];
    // An empty point (NaN coordinates) is measured too, and comes out as a NaN distance.
    // Empty points are assumed to be rare, so they do not warrant an extra check on every valid point.
    per_slot_or_null(a.coords.len(), validities, all_valid, on_row_error, |i| {
        for coords in [coords_a, coords_b] {
            let outcome = out_of_bounds_outcome::<CHECK_BOUNDS, _>(
                coords,
                i..i + 1,
                bounds,
                on_out_of_bounds,
            );
            if let Some(instead) = outcome {
                return instead;
            }
        }
        metric
            .check(&chunk_a, coords_a, i..i + 1)
            .map_err(Into::into)?;
        metric
            .check(&chunk_b, coords_b, i..i + 1)
            .map_err(Into::into)?;
        let at = |[x, y, z]: [&[f64]; 3]| [x[i], y[i], if Z { z[i] } else { 0.0 }];
        Ok(Some(metric.segment::<Z>(at(axes_a), at(axes_b))))
    })
}

/// The distance between the single point at `one` and every point of `many`.
///
/// `one` must not be null.
/// When `one` is outside `bounds`, or fails the metric's check, every row fails with it.
pub fn against_one<M: DistanceMetric<Error: Into<GeoComputeError>>>(
    metric: &M,
    one: ScalarPoint<'_>,
    many: &PointArray,
    include_z: bool,
    on_row_error: OnRowError,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    // Only `one`'s own coordinate, so that only it is prepared, not the array it sits in.
    let one_coords = one
        .coords
        .ignoring_validity()
        .sliced(one.index..one.index + 1);
    let (check_bounds, bounds) = split_bounds(bounds, on_out_of_bounds);
    with_const_flags!(
        Z = include_z && one.coords.dim().has_z() && many.coords.dim().has_z(),
        CHECK_BOUNDS = check_bounds;
        against_one_with::<Z, CHECK_BOUNDS, _>(
            metric, &one_coords, many, on_row_error, &bounds, on_out_of_bounds,
        )
    )
}

/// Does the work of [against_one] once `Z` is chosen.
/// `one` holds just the coordinate of the single point.
fn against_one_with<
    const Z: bool,
    const CHECK_BOUNDS: bool,
    M: DistanceMetric<Error: Into<GeoComputeError>>,
>(
    metric: &M,
    one: &ValidCoords,
    many: &PointArray,
    on_row_error: OnRowError,
    bounds: &Bounds,
    on_out_of_bounds: OnOutOfBounds,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    // If any coordinate of `one` is NaN, every distance is NaN anyway,
    // so this returns early. A NaN is never outside the bounds.
    if has_nan::<Z>(one.position::<Z>(0)) {
        return Ok(f64_array(
            vec![f64::NAN; many.coords.len()],
            many.coords.validity(),
        ));
    }
    let one_chunk = metric.prepare_chunk(one);
    let one_position = metric.measured(&one_chunk, one).position::<Z>(0);
    let one = out_of_bounds_outcome::<CHECK_BOUNDS, _>(one, 0..1, bounds, on_out_of_bounds)
        .unwrap_or_else(|| {
            metric
                .check(&one_chunk, one, 0..1)
                .map(|()| Some(one_position))
                .map_err(Into::into)
        });
    let one = match row_or_null(one, on_row_error)? {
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
    let measured = metric.measured(&chunk, coords);
    // z is unwrapped once, as in [pairwise_with].
    let z = if Z {
        measured.z().expect("Z needs a z")
    } else {
        &[]
    };
    let (x, y) = (measured.x(), measured.y());
    let all_valid = (M::MEASURES_NULL_SLOTS && !CHECK_BOUNDS) || many.coords.is_all_valid();
    let validities = [many.coords.validity(), None];
    // An empty point is measured too, as in [pairwise_with].
    per_slot_or_null(
        many.coords.len(),
        validities,
        all_valid,
        on_row_error,
        |i| {
            let outcome = out_of_bounds_outcome::<CHECK_BOUNDS, _>(
                coords,
                i..i + 1,
                bounds,
                on_out_of_bounds,
            );
            if let Some(instead) = outcome {
                return instead;
            }
            metric.check(&chunk, coords, i..i + 1).map_err(Into::into)?;
            Ok(Some(metric.segment::<Z>(
                one,
                [x[i], y[i], if Z { z[i] } else { 0.0 }],
            )))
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
    use crate::proj::{Accuracy, Transformation};
    use crate::GeodesicMetric;

    #[test]
    fn a_null_slot_that_cannot_be_reprojected_does_not_raise() {
        let axes = (vec![500_000.0, 1e30], vec![0.0, 1e30], None, None);
        let validity = Bitmap::from([true, false]);
        let points = PointArray::new(Coords::from_valid(
            ValidCoords::from_axes(axes),
            Some(validity),
        ));
        let to_lonlat = Transformation::new("EPSG:32631", "EPSG:4326", Accuracy::Best).unwrap();
        let metric = GeodesicMetric::new(to_lonlat, 6_378_137.0, 1.0 / 298.257_223_563);

        let distances = pairwise(
            &metric,
            &points,
            &points,
            false,
            OnRowError::Raise,
            None,
            OnOutOfBounds::Ignore,
        )
        .unwrap();
        assert_eq!(distances.value(0), 0.0);
        assert!(distances.is_null(1));

        let one = ScalarPoint {
            coords: &points.coords,
            index: 0,
        };
        let distances = against_one(
            &metric,
            one,
            &points,
            false,
            OnRowError::Raise,
            None,
            OnOutOfBounds::Ignore,
        )
        .unwrap();
        assert_eq!(distances.value(0), 0.0);
        assert!(distances.is_null(1));

        let valid = PointArray::new(Coords::from_valid(
            points.coords.ignoring_validity().clone(),
            None,
        ));
        assert!(pairwise(
            &metric,
            &valid,
            &valid,
            false,
            OnRowError::Raise,
            None,
            OnOutOfBounds::Ignore
        )
        .is_err());
    }

    #[test]
    fn a_null_slot_outside_the_bounds_does_not_raise() {
        let axes = (vec![1.0, 1e30], vec![2.0, 1e30], None, None);
        let points = PointArray::new(Coords::from_valid(
            ValidCoords::from_axes(axes),
            Some(Bitmap::from([true, false])),
        ));
        let bounds = Some([-180.0, -90.0, 180.0, 90.0]);
        let error = OnOutOfBounds::Error;

        let distances = pairwise(
            &Planar,
            &points,
            &points,
            false,
            OnRowError::Raise,
            bounds,
            error,
        )
        .unwrap();
        assert_eq!(distances.value(0), 0.0);
        assert!(distances.is_null(1));

        let one = ScalarPoint {
            coords: &points.coords,
            index: 0,
        };
        let distances = against_one(
            &Planar,
            one,
            &points,
            false,
            OnRowError::Raise,
            bounds,
            error,
        )
        .unwrap();
        assert_eq!(distances.value(0), 0.0);
        assert!(distances.is_null(1));
    }
}
