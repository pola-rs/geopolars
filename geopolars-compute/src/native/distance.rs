//! How far apart points are, as a [DistanceMetric] measures them,
//! either row by row ([pairwise]) or from one fixed point ([against_one]).
//! Implements the Python `distance`.
//!
//! # Const generic flags
//!
//! ## `Z`
//!
//! [pairwise] and [against_one] turn `include_z` into `Z`,
//! which is only `true` if both sides have z too.
//! `pairwise_values`, `against_one_with` and `against_one_values` are generic over it.
//! If `Z=true`, the difference in z counts towards the distance.
//!
//! ## `NULLS`
//!
//! `pairwise_values` and `against_one_values` are generic over `NULLS`.
//! If `NULLS=true`, a null point is not measured.
//! If `NULLS=false`, every point is measured, null or not.

use std::convert::Infallible;

use geopolars_views::output::{f64_array, f64_array_masked};
use geopolars_views::{PointArray, ScalarPoint};
use polars_arrow::array::PrimitiveArray;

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

fn both_have_z(a: &PointArray, b: &PointArray) -> bool {
    a.coords.dim().has_z() && b.coords.dim().has_z()
}

/// The distance between the points of `a` and `b`, which are the same length.
/// With `include_z`, the difference in z counts too, if both have z.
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
    // Can't just pass the M::MEASURES_NULL_SLOTS into the function on rust stable,
    // so dispatch on it at runtime. I know we use nightly at polars,
    // but this is nicer if other people would want to use this crate :)
    // Without null points there is nothing to skip either.
    let measure_null_points_anyway =
        M::MEASURES_NULL_SLOTS || (a.coords.is_all_valid() && b.coords.is_all_valid());
    let (values, failed) = with_const_flags!(
        Z = include_z && both_have_z(a, b),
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
/// With `include_z`, the difference in z counts too, if both have z.
///
/// `one` must not be null.
pub fn against_one<M: DistanceMetric>(
    metric: &M,
    one: ScalarPoint<'_>,
    many: &PointArray,
    include_z: bool,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    with_const_flags!(Z = include_z && one.coords.dim().has_z() && many.coords.dim().has_z(); {
        // `NULLS=false` never gives `None`; the caller guarantees `one` is not null.
        let one = one.position::<false, Z>().expect("`NULLS=false` always gives one");
        against_one_with::<Z, _>(metric, one, many, on_row_error)
    })
}

/// [against_one], with `one`'s position read and `Z` dispatched.
fn against_one_with<const Z: bool, M: DistanceMetric>(
    metric: &M,
    one: [f64; 3],
    many: &PointArray,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    // If any of the 'one' is NaN, then everything will become NaN anyway,
    // so we might as well exit early.
    // Null points stay null.
    if one[..if Z { 3 } else { 2 }]
        .iter()
        .any(|axis| axis.is_nan())
    {
        return Ok(f64_array(
            vec![f64::NAN; many.coords.len()],
            many.coords.validity(),
        ));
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
