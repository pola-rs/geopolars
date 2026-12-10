use geopolars_compute::native::{against_one, pairwise, Bounds, DistanceMetric};
use geopolars_compute::{GeoComputeError, OnOutOfBounds, OnRowError};
use geopolars_views::{Coords, PointArray};
use polars_arrow::array::{Array, PrimitiveArray};
use polars_core::prelude::{polars_err, PolarsResult};

fn points(chunk: &dyn Array) -> PolarsResult<PointArray> {
    Ok(PointArray::new(Coords::new(chunk)?))
}

/// Measures the distance between the points on the same row of two chunks of point storage,
/// as `metric` measures it.
/// Implements the Python `distance`.
///
/// `a` and `b` must have the same length.
pub fn pairwise_distances(
    a: &dyn Array,
    b: &dyn Array,
    metric: &impl DistanceMetric<Error: Into<GeoComputeError>>,
    include_z: bool,
    on_row_error: OnRowError,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> PolarsResult<PrimitiveArray<f64>> {
    let (a, b) = (points(a)?, points(b)?);
    pairwise(
        metric,
        &a,
        &b,
        include_z,
        on_row_error,
        bounds,
        on_out_of_bounds,
    )
    .map_err(|e| polars_err!(ComputeError: "{e}"))
}

/// Measures the distance from the point in `one`
/// to every point in a chunk of point storage, as `metric` measures it.
/// Implements the Python `distance`.
///
/// `one` must be a single row that is not null.
pub fn distances_to_one(
    one: &dyn Array,
    many: &dyn Array,
    metric: &impl DistanceMetric<Error: Into<GeoComputeError>>,
    include_z: bool,
    on_row_error: OnRowError,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> PolarsResult<PrimitiveArray<f64>> {
    let (one, many) = (points(one)?, points(many)?);
    against_one(
        metric,
        one.get(0),
        &many,
        include_z,
        on_row_error,
        bounds,
        on_out_of_bounds,
    )
    .map_err(|e| polars_err!(ComputeError: "{e}"))
}
