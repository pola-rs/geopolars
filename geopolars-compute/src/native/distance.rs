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
//!
//! ## `CHECK`
//!
//! [pairwise] and [against_one] are generic over `CHECK`, down to the path that measures every row at once.
//! If `CHECK=true`, a row with a point outside the bounds of its [BoundsCheck] fails as the check says.
//! The path that goes row by row runs no check.

use std::convert::Infallible;

use geopolars_views::output::{f64_array, f64_array_masked};
use geopolars_views::{PointArray, ValidCoords};
use polars_arrow::array::PrimitiveArray;

use polars_arrow::bitmap::Bitmap;

use super::coordinate_selection::is_outside;
use super::{Bounds, BoundsCheck};
use crate::{
    row_or_null, BaseMetric, GeoComputeError, GeoComputeResult, GeodesicMetric, OnRowError, Planar,
    WithHeight,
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
    /// The distance between the points on every row of `a` and `b` at once, straight from their coordinates,
    /// which cannot fail a row.
    /// They come with a mask of the rows that have a point outside `bounds`,
    /// which is `None` if `CHECK=false`, or if it would mark no row.
    /// A metric whose [vertex](Self::vertex) can fail therefore returns `None`,
    /// so that [pairwise] goes row by row instead, which cannot be checked.
    ///
    /// Only called where no point has to be skipped,
    /// as with [MEASURES_NULL_SLOTS](Self::MEASURES_NULL_SLOTS) or when every point is valid.
    #[inline(always)]
    fn pairwise_all_rows<const Z: bool, const CHECK: bool>(
        &self,
        _a: &ValidCoords,
        _b: &ValidCoords,
        _bounds: &Bounds,
    ) -> Option<(Vec<f64>, Option<Vec<bool>>)> {
        None
    }
    /// [pairwise_all_rows](Self::pairwise_all_rows), for [against_one].
    /// Only `many` is checked against `bounds`, as [against_one] checks `one` itself.
    #[inline(always)]
    fn against_one_all_rows<const Z: bool, const CHECK: bool>(
        &self,
        _one: Self::Vertex,
        _many: &ValidCoords,
        _bounds: &Bounds,
    ) -> Option<(Vec<f64>, Option<Vec<bool>>)> {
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
    fn pairwise_all_rows<const Z: bool, const CHECK: bool>(
        &self,
        a: &ValidCoords,
        b: &ValidCoords,
        bounds: &Bounds,
    ) -> Option<(Vec<f64>, Option<Vec<bool>>)> {
        Some(planar_pairwise_values::<Z, CHECK>(a, b, bounds))
    }

    #[inline(always)]
    fn against_one_all_rows<const Z: bool, const CHECK: bool>(
        &self,
        one: [f64; 3],
        many: &ValidCoords,
        bounds: &Bounds,
    ) -> Option<(Vec<f64>, Option<Vec<bool>>)> {
        Some(planar_against_one_values::<Z, CHECK>(one, many, bounds))
    }
}

/// [Planar] distances between the points on the same row of `a` and `b`, straight from their coordinates,
/// as [DistanceMetric::pairwise_all_rows] gives them.
#[inline(always)]
fn planar_pairwise_values<const Z: bool, const CHECK: bool>(
    a: &ValidCoords,
    b: &ValidCoords,
    bounds: &Bounds,
) -> (Vec<f64>, Option<Vec<bool>>) {
    let n = a.len();
    let [az, bz] = [a.z(), b.z()].map(|axis| z_up_to::<Z>(axis, n));
    let mut values = vec![0.0; n];
    let mut outside = vec![false; if CHECK { n } else { 0 }];
    // Zipped rather than indexed, so that the loop has no bounds checks to stop it from vectorising.
    // Only z and `outside` are indexed, and both are as long as `values` when they are used.
    let rows = values
        .iter_mut()
        .zip(a.x())
        .zip(a.y())
        .zip(b.x().iter().zip(b.y()));
    // Noted for every row rather than stopping at the first one outside, for the same reason.
    let mut any_outside = false;
    for (i, (((value, &ax), &ay), (&bx, &by))) in rows.enumerate() {
        if CHECK {
            let row_outside = is_outside(bounds, ax, ay) | is_outside(bounds, bx, by);
            outside[i] = row_outside;
            any_outside |= row_outside;
        }
        let here = [ax, ay, if Z { az[i] } else { 0.0 }];
        let there = [bx, by, if Z { bz[i] } else { 0.0 }];
        *value = Planar.segment::<Z>(here, there);
    }
    (values, any_outside.then_some(outside))
}

/// [planar_pairwise_values], against the single point `one`,
/// as [DistanceMetric::against_one_all_rows] gives them.
#[inline(always)]
fn planar_against_one_values<const Z: bool, const CHECK: bool>(
    one: [f64; 3],
    many: &ValidCoords,
    bounds: &Bounds,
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
            let row_outside = is_outside(bounds, x, y);
            outside[i] = row_outside;
            any_outside |= row_outside;
        }
        *value = Planar.segment::<Z>(one, [x, y, if Z { z[i] } else { 0.0 }]);
    }
    (values, any_outside.then_some(outside))
}

/// The first `n` values of `z`, or nothing if `Z=false`.
///
/// `z` must hold them if `Z=true`.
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
/// With a `check`, a row with a point outside its bounds fails as the check says.
///
/// A `check` needs a metric that measures every row at once, as [Planar] does
/// (see [DistanceMetric::pairwise_all_rows]).
pub fn pairwise<const Z: bool, M>(
    metric: &M,
    a: &PointArray,
    b: &PointArray,
    on_row_error: OnRowError,
    check: Option<BoundsCheck>,
) -> GeoComputeResult<PrimitiveArray<f64>>
where
    M: DistanceMetric<Error: Into<GeoComputeError>>,
{
    debug_assert!(
        a.coords.len() == b.coords.len(),
        "Chunks must be the same size"
    );
    with_const_flags!(
        CHECK = check.is_some();
        pairwise_with::<Z, CHECK, M>(metric, a, b, on_row_error, check.as_ref())
    )
}

/// [pairwise], with whether there is a check as a const flag.
#[inline(always)]
fn pairwise_with<const Z: bool, const CHECK: bool, M>(
    metric: &M,
    a: &PointArray,
    b: &PointArray,
    on_row_error: OnRowError,
    check: Option<&BoundsCheck>,
) -> GeoComputeResult<PrimitiveArray<f64>>
where
    M: DistanceMetric<Error: Into<GeoComputeError>>,
{
    let validity = [a.coords.validity(), b.coords.validity()];
    // Can't just pass the M::MEASURES_NULL_SLOTS into the function on rust stable,
    // so dispatch on it at runtime. I know we use nightly at polars,
    // but this is nicer if other people would want to use this crate :)
    // Without null points there is nothing to skip either.
    let measure_null_points_anyway =
        M::MEASURES_NULL_SLOTS || (a.coords.is_all_valid() && b.coords.is_all_valid());
    let (a_coords, b_coords) = (a.coords.ignoring_validity(), b.coords.ignoring_validity());
    let bounds = check.map(|check| check.bounds).unwrap_or_default();
    let all_rows = measure_null_points_anyway
        .then(|| metric.pairwise_all_rows::<Z, CHECK>(a_coords, b_coords, &bounds))
        .flatten();
    if let Some((values, outside)) = all_rows {
        let failed = failed_rows_outside(outside, validity, check, on_row_error, |i| {
            // The mask marks this row, so if `a` lies inside the bounds, `b` does not.
            let a = (a_coords.x()[i], a_coords.y()[i]);
            if is_outside(&bounds, a.0, a.1) {
                a
            } else {
                (b_coords.x()[i], b_coords.y()[i])
            }
        })?;
        return Ok(f64_array_masked(values, validity[0], validity[1], &failed));
    }
    debug_assert!(
        !CHECK,
        "only a metric that measures every row at once can be checked"
    );
    let (values, failed) = with_const_flags!(
        NULLS = !measure_null_points_anyway;
        pairwise_values::<NULLS, Z, _>(metric, a, b, on_row_error)
    )?;
    Ok(f64_array_masked(values, validity[0], validity[1], &failed))
}

/// [pairwise]'s distances, and the rows that failed.
/// A null point's distance is masked by the validity afterwards.
#[inline(always)]
fn pairwise_values<const NULLS: bool, const Z: bool, M>(
    metric: &M,
    a: &PointArray,
    b: &PointArray,
    on_row_error: OnRowError,
) -> GeoComputeResult<(Vec<f64>, Vec<usize>)>
where
    M: DistanceMetric<Error: Into<GeoComputeError>>,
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
                .and_then(|here| Ok(Some(metric.segment::<Z>(here, metric.vertex(there)?))))
                .map_err(Into::into);
            match row_or_null(distance, on_row_error)? {
                Some(distance) => *value = distance,
                None => failed.push(i),
            }
        }
        // A null point keeps its 0.0, which the validity masks out.
    }
    Ok((values, failed))
}

/// The distance between the single point at `one` and every point of `many`.
/// An error on `one` fails every row, as `on_row_error` says.
/// So does `one` lying outside the bounds of `check`, as the check says.
///
/// A `check` needs a metric that measures every row at once, as in [pairwise].
pub fn against_one<const Z: bool, M>(
    metric: &M,
    one: [f64; 3],
    many: &PointArray,
    on_row_error: OnRowError,
    check: Option<BoundsCheck>,
) -> GeoComputeResult<PrimitiveArray<f64>>
where
    M: DistanceMetric<Error: Into<GeoComputeError>>,
{
    with_const_flags!(
        CHECK = check.is_some();
        against_one_with::<Z, CHECK, M>(metric, one, many, on_row_error, check.as_ref())
    )
}

/// [against_one], with whether there is a check as a const flag.
#[inline(always)]
fn against_one_with<const Z: bool, const CHECK: bool, M>(
    metric: &M,
    one: [f64; 3],
    many: &PointArray,
    on_row_error: OnRowError,
    check: Option<&BoundsCheck>,
) -> GeoComputeResult<PrimitiveArray<f64>>
where
    M: DistanceMetric<Error: Into<GeoComputeError>>,
{
    // If any of the 'one' is NaN, then everything will become NaN anyway,
    // so we might as well exit early.
    // Null points stay null.
    // Not with a check, as the other value of `one` and every point of `many` still have to be checked.
    if !CHECK
        && one[..if Z { 3 } else { 2 }]
            .iter()
            .any(|axis| axis.is_nan())
    {
        return Ok(f64_array(
            vec![f64::NAN; many.coords.len()],
            many.coords.validity(),
        ));
    }
    let one_outside = check.filter(|check| CHECK && is_outside(&check.bounds, one[0], one[1]));
    let one = match one_outside {
        Some(check) => check.row_outside_at((one[0], one[1])),
        None => metric.vertex(one).map(Some).map_err(Into::into),
    };
    let one = match row_or_null(one, on_row_error)? {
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
    let validity = many.coords.validity();
    let measure_null_points_anyway = M::MEASURES_NULL_SLOTS || many.coords.is_all_valid();
    let coords = many.coords.ignoring_validity();
    let bounds = check.map(|check| check.bounds).unwrap_or_default();
    let all_rows = measure_null_points_anyway
        .then(|| metric.against_one_all_rows::<Z, CHECK>(one, coords, &bounds))
        .flatten();
    if let Some((values, outside)) = all_rows {
        let failed = failed_rows_outside(outside, [validity, None], check, on_row_error, |i| {
            (coords.x()[i], coords.y()[i])
        })?;
        return Ok(f64_array_masked(values, validity, None, &failed));
    }
    debug_assert!(
        !CHECK,
        "only a metric that measures every row at once can be checked"
    );
    let (values, failed) = with_const_flags!(
        NULLS = !measure_null_points_anyway;
        against_one_values::<NULLS, Z, _>(metric, one, many, on_row_error)
    )?;
    Ok(f64_array_masked(values, validity, None, &failed))
}

/// [against_one]'s distances, and the rows that failed.
/// A null point's distance is masked by the validity afterwards.
#[inline(always)]
fn against_one_values<const NULLS: bool, const Z: bool, M>(
    metric: &M,
    one: M::Vertex,
    many: &PointArray,
    on_row_error: OnRowError,
) -> GeoComputeResult<(Vec<f64>, Vec<usize>)>
where
    M: DistanceMetric<Error: Into<GeoComputeError>>,
{
    // Filled by index, as in `pairwise_values`.
    let mut values = vec![0.0; many.coords.len()];
    let mut failed = Vec::new();
    for (i, value) in values.iter_mut().enumerate() {
        // An empty point (NaN coordinates) does go through, and comes out as a NaN distance:
        // empty points are assumed rare enough not to warrant an extra check on every valid point.
        if let Some(there) = many.get(i).position::<NULLS, Z>() {
            let distance = metric
                .vertex(there)
                .map(|there| Some(metric.segment::<Z>(one, there)))
                .map_err(Into::into);
            match row_or_null(distance, on_row_error)? {
                Some(distance) => *value = distance,
                None => failed.push(i),
            }
        }
        // A null point keeps its 0.0, which the validity masks out.
    }
    Ok((values, failed))
}

/// The rows that `outside` marks, but for those with a null point,
/// each failed as `check` says.
/// With [OnRowError::Raise], the first such row fails the chunk instead,
/// at the position `position_at` gives for it.
fn failed_rows_outside(
    outside: Option<Vec<bool>>,
    [a_validity, b_validity]: [Option<&Bitmap>; 2],
    check: Option<&BoundsCheck>,
    on_row_error: OnRowError,
    position_at: impl Fn(usize) -> (f64, f64),
) -> GeoComputeResult<Vec<usize>> {
    let (Some(outside), Some(check)) = (outside, check) else {
        return Ok(Vec::new());
    };
    let is_valid = |validity: Option<&Bitmap>, i| validity.is_none_or(|valid| valid.get_bit(i));
    let mut failed = Vec::new();
    for (i, _) in outside
        .iter()
        .enumerate()
        .filter(|&(i, &outside)| outside && is_valid(a_validity, i) && is_valid(b_validity, i))
    {
        // A row outside is either nulled or fails, which `on_row_error` nulls too if it does not raise.
        row_or_null(check.row_outside_at::<f64>(position_at(i)), on_row_error)?;
        failed.push(i);
    }
    Ok(failed)
}
