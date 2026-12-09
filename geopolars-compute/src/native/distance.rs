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
use geopolars_views::{PointArray, ScalarPoint, ValidCoords};
use polars_arrow::array::PrimitiveArray;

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
    /// If `FALSE`,
    /// That slot can hold anything in its fields,
    /// so only a metric that measures anything harmlessly should!
    /// One whose [`vertex`](Self::vertex) can fail on it (e.g. in PROJ) skips null points.
    const MEASURES_NULL_SLOTS: bool;
    /// Prepares taking vertices from every coordinate of `coords`,
    /// including what a null point's slot holds, which must therefore never fail here.
    fn prepare_chunk(&self, coords: &ValidCoords) -> Self::Chunk;
    /// Vertex `i` of `coords`; `chunk` must come from [`prepare_chunk`](Self::prepare_chunk)`(coords)`.
    /// Its height is read with `Z` (else `0.0`), and only counts in [`segment`](Self::segment) with `Z`.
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
    let chunks = (
        metric.prepare_chunk(a.coords.ignoring_validity()),
        metric.prepare_chunk(b.coords.ignoring_validity()),
    );
    let (values, failed) = with_const_flags!(
        Z = include_z && both_have_z(a, b),
        NULLS = !measure_null_points_anyway;
        pairwise_values::<NULLS, Z, _>(metric, a, b, &chunks, on_row_error)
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
    (chunk_a, chunk_b): &(M::Chunk, M::Chunk),
    on_row_error: OnRowError,
) -> Result<(Vec<f64>, Vec<usize>), M::Error>
where
    M: DistanceMetric,
{
    let (coords_a, coords_b) = (a.coords.ignoring_validity(), b.coords.ignoring_validity());
    // Filled by index, not collected,
    // because collecting through `Result` loses the length,
    // so the Vec would grow as it goes, checking its capacity on every row.
    let mut values = vec![0.0; a.coords.len()];
    let mut failed = Vec::with_capacity(a.coords.len());
    for (i, value) in values.iter_mut().enumerate() {
        // An empty point (NaN coordinates) does go through, and comes out as a NaN distance:
        // empty points are assumed rare enough not to warrant an extra check on every valid point.
        if !NULLS || (a.coords.is_valid(i) && b.coords.is_valid(i)) {
            let distance = metric.vertex::<Z>(chunk_a, coords_a, i).and_then(|here| {
                let there = metric.vertex::<Z>(chunk_b, coords_b, i)?;
                Ok(metric.segment::<Z>(here, there))
            });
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
/// `one` is prepared (reprojected) on its own, once.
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
    // Only `one`'s own coordinate, so that only it is prepared, not the array it sits in.
    let one_coords = one
        .coords
        .ignoring_validity()
        .sliced(one.index..one.index + 1);
    with_const_flags!(Z = include_z && one.coords.dim().has_z() && many.coords.dim().has_z();
        against_one_with::<Z, _>(metric, &one_coords, many, on_row_error)
    )
}

/// [against_one], with `one` as the single coordinate of `one`, and `Z` dispatched.
fn against_one_with<const Z: bool, M: DistanceMetric>(
    metric: &M,
    one: &ValidCoords,
    many: &PointArray,
    on_row_error: OnRowError,
) -> Result<PrimitiveArray<f64>, M::Error> {
    // If any of the 'one' is NaN, then everything will become NaN anyway,
    // so we might as well exit early.
    // Null points stay null.
    if one.position::<Z>(0)[..if Z { 3 } else { 2 }]
        .iter()
        .any(|axis| axis.is_nan())
    {
        return Ok(f64_array(
            vec![f64::NAN; many.coords.len()],
            many.coords.validity(),
        ));
    }
    let one = metric.vertex::<Z>(&metric.prepare_chunk(one), one, 0);
    let one = match row_or_null(one.map(Some), on_row_error)? {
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
    let chunk = metric.prepare_chunk(many.coords.ignoring_validity());
    let (values, failed) = with_const_flags!(
        NULLS = !measure_null_points_anyway;
        against_one_values::<NULLS, Z, _>(metric, one, many, &chunk, on_row_error)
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
    chunk: &M::Chunk,
    on_row_error: OnRowError,
) -> Result<(Vec<f64>, Vec<usize>), M::Error>
where
    M: DistanceMetric,
{
    let coords = many.coords.ignoring_validity();
    // Filled by index, as in `pairwise_values`.
    let mut values = vec![0.0; many.coords.len()];
    let mut failed = Vec::new();
    for (i, value) in values.iter_mut().enumerate() {
        // An empty point (NaN coordinates) does go through, and comes out as a NaN distance:
        // empty points are assumed rare enough not to warrant an extra check on every valid point.
        if !NULLS || many.coords.is_valid(i) {
            match row_or_null(metric.vertex::<Z>(chunk, coords, i).map(Some), on_row_error)? {
                Some(there) => *value = metric.segment::<Z>(one, there),
                None => failed.push(i),
            }
        }
        // A null point keeps its 0.0, which the validity masks out.
    }
    Ok((values, failed))
}

#[cfg(test)]
mod tests {
    //! What the Python suite cannot reach: what a null point's slot holds.

    use geopolars_views::Coords;
    use polars_arrow::array::Array;
    use polars_arrow::bitmap::Bitmap;

    use super::*;
    use crate::proj::Transformation;
    use crate::GeodesicMetric;

    /// A null slot goes through the PROJ batch, but must not raise even if PROJ cannot reproject it.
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

        // Valid, the same slot does raise.
        let valid = PointArray::new(Coords::from_valid(
            points.coords.ignoring_validity().clone(),
            None,
        ));
        assert!(pairwise(&metric, &valid, &valid, false, OnRowError::Raise).is_err());
    }
}
