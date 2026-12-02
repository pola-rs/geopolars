//! How far apart points are, as a [DistanceMetric] measures them,
//! either row by row ([pairwise]) or from one fixed point ([against_one]).
//! Implements the Python `distance`.
//!
//! # Const generic flags
//!
//! ## `Z`
//!
//! Every function here is generic over `Z`.
//! If `Z=true`, the difference in z counts towards the distance.
//!
//! ## `NULLS`
//!
//! `pairwise_values` and `against_one_values` are generic over `NULLS`.
//! If `NULLS=true`, a null point is not measured.
//! If `NULLS=false`, every point is measured, null or not.

use std::convert::Infallible;

use geopolars_views::output::{f64_array, f64_array_masked};
use geopolars_views::{PointArray, ValidCoords};
use polars_arrow::array::PrimitiveArray;

use super::coordinate_selection::is_outside;
use super::Bounds;
use crate::{
    row_or_null, BaseMetric, GeoComputeError, GeodesicMetric, OnRowError, Planar, WithHeight,
};

/// How a segment is measured: on the plane, or along an ellipsoid.
/// Generic, so every metric and dimension gets a loop of its own.
pub trait DistanceMetric: BaseMetric {
    /// A vertex, ready to measure from (reprojected once, for the ellipsoid).
    type Vertex: Copy;
    /// Why a vertex could not be prepared (e.g. a failed reprojection).
    type Error;
    /// Sometimes it is faster to just *do* a calculation and then
    /// mask out the result *afterwards* (`TRUE`),
    /// rather than first checking for validity,
    /// and if the value is null,
    /// skipping the calculation all together (`FALSE`).
    /// This flag switches between the two behaviours.
    ///
    /// If `FALSE`,
    /// That slot can hold anything in its fields,
    /// so only a metric that measures anything harmlessly should!
    /// One that must never hand it on (e.g. to PROJ) skips null points.
    const MEASURES_NULL_SLOTS: bool;
    /// The vertex at `position`. Its height only counts in [`segment`](Self::segment) with `Z`.
    fn vertex(&self, position: [f64; 3]) -> Result<Self::Vertex, Self::Error>;
    /// How long the segment `ab` is.
    fn segment<const Z: bool>(&self, a: Self::Vertex, b: Self::Vertex) -> f64;
    /// The distance between the points on every row of `a` and `b` at once,
    /// straight from their coordinates, so that it vectorises.
    /// It cannot fail a row, so a metric whose [vertex](Self::vertex) can fail
    /// returns `None`, which makes [pairwise] go row by row instead.
    ///
    /// Only called where no point has to be skipped,
    /// as with [MEASURES_NULL_SLOTS](Self::MEASURES_NULL_SLOTS) or when every point is valid.
    #[inline(always)]
    fn pairwise_all_rows<const Z: bool>(
        &self,
        _a: &ValidCoords,
        _b: &ValidCoords,
    ) -> Option<Vec<f64>> {
        None
    }
    /// [pairwise_all_rows](Self::pairwise_all_rows), for [against_one].
    #[inline(always)]
    fn against_one_all_rows<const Z: bool>(
        &self,
        _one: Self::Vertex,
        _many: &ValidCoords,
    ) -> Option<Vec<f64>> {
        None
    }
}

impl DistanceMetric for Planar {
    type Vertex = [f64; 3];
    type Error = Infallible;
    const MEASURES_NULL_SLOTS: bool = true;

    #[inline(always)]
    fn vertex(&self, position: [f64; 3]) -> Result<[f64; 3], Infallible> {
        Ok(position)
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
    #[inline(always)]
    fn pairwise_all_rows<const Z: bool>(
        &self,
        a: &ValidCoords,
        b: &ValidCoords,
    ) -> Option<Vec<f64>> {
        Some(planar_pairwise_values::<Z, false>(a, b, &Bounds::default(), f64::INFINITY).0)
    }

    #[inline(always)]
    fn against_one_all_rows<const Z: bool>(
        &self,
        one: [f64; 3],
        many: &ValidCoords,
    ) -> Option<Vec<f64>> {
        Some(planar_against_one_values::<Z, false>(one, many, &Bounds::default(), f64::INFINITY).0)
    }
}

/// [Planar] distances between the points on the same row of `a` and `b`, straight from their coordinates.
/// They come with a mask of the rows that have a point outside `region`, or points more than `max_separation` apart.
/// The mask is `None` if `CHECK=false`, or if it would mark no row.
#[inline(always)]
pub(super) fn planar_pairwise_values<const Z: bool, const CHECK: bool>(
    a: &ValidCoords,
    b: &ValidCoords,
    region: &Bounds,
    max_separation: f64,
) -> (Vec<f64>, Option<Vec<bool>>) {
    let n = a.len();
    let [az, bz] = [a.z(), b.z()].map(|axis| z_up_to::<Z>(axis, n));
    let mut values = vec![0.0; n];
    let mut outside = vec![false; if CHECK { n } else { 0 }];
    // Zipped rather than indexed, so that the loop has no bounds checks to stop it from vectorising.
    // Only z, if `Z=true`, and `outside`, if `CHECK=true`, are indexed, and they are as long as `values`.
    let rows = values
        .iter_mut()
        .zip(a.x())
        .zip(a.y())
        .zip(b.x().iter().zip(b.y()));
    // Noted for every row rather than stopping at the first one outside, for the same reason.
    let mut any_outside = false;
    for (i, (((value, &ax), &ay), (&bx, &by))) in rows.enumerate() {
        if CHECK {
            let row_outside = is_outside(region, ax, ay)
                | is_outside(region, bx, by)
                | is_too_far_apart([ax, ay, 0.0], [bx, by, 0.0], max_separation);
            outside[i] = row_outside;
            any_outside |= row_outside;
        }
        let here = [ax, ay, if Z { az[i] } else { 0.0 }];
        let there = [bx, by, if Z { bz[i] } else { 0.0 }];
        *value = Planar.segment::<Z>(here, there);
    }
    (values, any_outside.then_some(outside))
}

/// [planar_pairwise_values], against the single point `one`, which is not checked against `region`.
#[inline(always)]
pub(super) fn planar_against_one_values<const Z: bool, const CHECK: bool>(
    one: [f64; 3],
    many: &ValidCoords,
    region: &Bounds,
    max_separation: f64,
) -> (Vec<f64>, Option<Vec<bool>>) {
    let n = many.len();
    let z = z_up_to::<Z>(many.z(), n);
    let mut values = vec![0.0; n];
    let mut outside = vec![false; if CHECK { n } else { 0 }];
    // Zipped and noted for every row, as in `planar_pairwise_values`.
    let rows = values.iter_mut().zip(many.x()).zip(many.y());
    let mut any_outside = false;
    for (i, ((value, &x), &y)) in rows.enumerate() {
        if CHECK {
            let row_outside =
                is_outside(region, x, y) | is_too_far_apart(one, [x, y, 0.0], max_separation);
            outside[i] = row_outside;
            any_outside |= row_outside;
        }
        *value = Planar.segment::<Z>(one, [x, y, if Z { z[i] } else { 0.0 }]);
    }
    (values, any_outside.then_some(outside))
}

/// Whether `a` and `b` lie more than `max_separation` apart in `x` and `y`.
/// A NaN or infinite coordinate never does.
#[inline(always)]
pub(super) fn is_too_far_apart(a: [f64; 3], b: [f64; 3], max_separation: f64) -> bool {
    let [dx, dy] = [b[0] - a[0], b[1] - a[1]];
    let squared = dx * dx + dy * dy;
    // Finite points only come out infinite when they lie far outside the region, which fails them anyway.
    (max_separation * max_separation < squared) & (squared < f64::INFINITY)
}

/// The first `n` z values if `Z=true`, which needs a z axis, and nothing otherwise.
#[inline(always)]
fn z_up_to<const Z: bool>(z: Option<&[f64]>, n: usize) -> &[f64] {
    if Z {
        &z.expect("`Z=true` needs a z axis")[..n]
    } else {
        &[]
    }
}

/// Along the ellipsoid, climbing and descending with `z`:
/// each segment is its geodesic and its difference in height, by Pythagoras.
impl DistanceMetric for GeodesicMetric {
    type Vertex = WithHeight;
    type Error = GeoComputeError;
    const MEASURES_NULL_SLOTS: bool = false;

    #[inline(always)]
    fn vertex(&self, [x, y, z]: [f64; 3]) -> Result<WithHeight, GeoComputeError> {
        Ok((self.lonlat((x, y))?, z))
    }

    #[inline(always)]
    fn segment<const Z: bool>(&self, (a, z_a): WithHeight, (b, z_b): WithHeight) -> f64 {
        let along = self.between(a, b);
        if Z {
            let dz = z_b - z_a;
            (along * along + dz * dz).sqrt()
        } else {
            along
        }
    }
}

/// The distance between the points of `a` and `b`, which are the same length.
pub fn pairwise<const Z: bool, M: DistanceMetric>(
    metric: &M,
    a: &PointArray,
    b: &PointArray,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    debug_assert!(
        a.coords.len() == b.coords.len(),
        "Chunks must be the same size"
    );
    // Can't just pass the M::MEASURES_NULL_SLOTS into the function on rust stable,
    // so dispatch on it at runtime. I know we use nightly at polars,
    // but this is nicer if other people would want to use this crate :)
    // Without null points there is nothing to skip either.
    let measure_null_points_anyway =
        M::MEASURES_NULL_SLOTS || (a.coords.is_all_valid() && b.coords.is_all_valid());
    let all_rows = measure_null_points_anyway
        .then(|| {
            metric
                .pairwise_all_rows::<Z>(a.coords.ignoring_validity(), b.coords.ignoring_validity())
        })
        .flatten();
    if let Some(values) = all_rows {
        return Ok(f64_array_masked(
            values,
            a.coords.validity(),
            b.coords.validity(),
            &[],
        ));
    }
    let (values, failed) = with_const_flags!(
        NULLS = !measure_null_points_anyway;
        pairwise_values::<NULLS, Z, _>(metric, a, b, on_row_error)
    )?;
    Ok(f64_array_masked(
        values,
        a.coords.validity(),
        b.coords.validity(),
        &failed,
    ))
}

/// [pairwise]'s distances, and the rows that failed.
/// A null point's distance is masked by the validity afterwards.
#[inline(always)]
fn pairwise_values<const NULLS: bool, const Z: bool, M>(
    metric: &M,
    a: &PointArray,
    b: &PointArray,
    on_row_error: OnRowError,
) -> Result<(Vec<f64>, Vec<usize>), M::Error>
where
    M: DistanceMetric,
{
    // Filled by index, not collected,
    // because collecting through `Result` loses the length,
    // so the Vec would grow as it goes, checking its capacity on every row.
    let mut values = vec![0.0; a.coords.len()];
    let mut failed = Vec::with_capacity(a.coords.len());
    for (i, value) in values.iter_mut().enumerate() {
        // An empty point (NaN coordinates) does go through, and comes out as a NaN distance:
        // empty points are assumed rare enough not to warrant an extra check on every valid point.
        if let (Some(here), Some(there)) = (
            a.get(i).position::<NULLS, Z>(),
            b.get(i).position::<NULLS, Z>(),
        ) {
            let distance = metric
                .vertex(here)
                .and_then(|here| Ok(metric.segment::<Z>(here, metric.vertex(there)?)));
            match row_or_null(distance.map(Some), on_row_error)? {
                Some(distance) => *value = distance,
                None => failed.push(i),
            }
        }
        // A null point keeps its 0.0, which the validity masks out.
    }
    Ok((values, failed))
}

/// The distance between the single point at `one` and every point of `many`.
/// `one` is prepared (reprojected) once, rather than on every row.
/// With `on_row_error=`[OnRowError::Null], an error on `one` makes every row null.
pub fn against_one<const Z: bool, M: DistanceMetric>(
    metric: &M,
    one: [f64; 3],
    many: &PointArray,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    if let Some(every_row_nan) = distances_from_nan::<Z>(one, many) {
        return Ok(every_row_nan);
    }
    let one = match row_or_null(metric.vertex(one).map(Some), on_row_error)? {
        Some(one) => one,
        None => {
            let every_row = (0..many.coords.len()).collect::<Vec<_>>();
            return Ok(f64_array_masked(
                vec![0.0; many.coords.len()],
                None,
                None,
                &every_row,
            ));
        }
    };
    let measure_null_points_anyway = M::MEASURES_NULL_SLOTS || many.coords.is_all_valid();
    let all_rows = measure_null_points_anyway
        .then(|| metric.against_one_all_rows::<Z>(one, many.coords.ignoring_validity()))
        .flatten();
    if let Some(values) = all_rows {
        return Ok(f64_array(values, many.coords.validity()));
    }
    let (values, failed) = with_const_flags!(
        NULLS = !measure_null_points_anyway;
        against_one_values::<NULLS, Z, _>(metric, one, many, on_row_error)
    )?;
    Ok(f64_array_masked(
        values,
        many.coords.validity(),
        None,
        &failed,
    ))
}

/// A NaN distance to every point of `many`, if `one` has a NaN coordinate.
#[inline(always)]
pub(super) fn distances_from_nan<const Z: bool>(
    one: [f64; 3],
    many: &PointArray,
) -> Option<PrimitiveArray<f64>> {
    // Exits early, as the NaN would make every distance NaN anyway.
    let has_nan = one[..if Z { 3 } else { 2 }]
        .iter()
        .any(|axis| axis.is_nan());
    has_nan.then(|| f64_array(vec![f64::NAN; many.coords.len()], many.coords.validity()))
}

/// [against_one]'s distances, and the rows that failed.
/// A null point's distance is masked by the validity afterwards.
#[inline(always)]
fn against_one_values<const NULLS: bool, const Z: bool, M>(
    metric: &M,
    one: M::Vertex,
    many: &PointArray,
    on_row_error: OnRowError,
) -> Result<(Vec<f64>, Vec<usize>), M::Error>
where
    M: DistanceMetric,
{
    // Filled by index, as in `pairwise_values`.
    let mut values = vec![0.0; many.coords.len()];
    let mut failed = Vec::new();
    for (i, value) in values.iter_mut().enumerate() {
        // An empty point (NaN coordinates) does go through, and comes out as a NaN distance:
        // empty points are assumed rare enough not to warrant an extra check on every valid point.
        if let Some(there) = many.get(i).position::<NULLS, Z>() {
            match row_or_null(metric.vertex(there).map(Some), on_row_error)? {
                Some(there) => *value = metric.segment::<Z>(one, there),
                None => failed.push(i),
            }
        }
        // A null point keeps its 0.0, which the validity masks out.
    }
    Ok((values, failed))
}
