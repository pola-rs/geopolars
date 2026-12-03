use geopolars_compute::native::{
    multi_polygon_areas, polygon_areas, AreaMetric, Bounds, OutsideRegion, RegionCheck,
};
use geopolars_compute::{
    EarlyCoordCheck, GeoComputeError, GeoComputeResult, OnOutOfBounds, OnRowError, Planar,
};
use geopolars_views::{downcast, MultiPolygonArray, PolygonArray};
use polars_arrow::array::{Array, PrimitiveArray};
use polars_core::prelude::{polars_err, PolarsResult};

use crate::PolygonKind;

/// Measures the area of every polygon or multipolygon in `chunk`, the storage of a `kind` column.
/// How it is measured (geodesic, planar, etc) is determined by `metric`.
/// Implements the Python `area`.
pub fn areas(
    chunk: &dyn Array,
    kind: PolygonKind,
    metric: &impl AreaMetric<Error: Into<GeoComputeError>>,
    on_row_error: OnRowError,
    early_coord_check: EarlyCoordCheck,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> PolarsResult<PrimitiveArray<f64>> {
    areas_checking(
        chunk,
        kind,
        metric,
        on_row_error,
        early_coord_check,
        bounds,
        on_out_of_bounds,
        None,
    )?
    .map_err(|e| polars_err!(ComputeError: "{e}"))
}

/// [areas] on the plane, failing every row with a vertex outside the region of `check`.
/// With [OnRowError::Raise], the inner error is the vertex the first row failed on.
pub fn checked_areas(
    chunk: &dyn Array,
    kind: PolygonKind,
    on_row_error: OnRowError,
    early_coord_check: EarlyCoordCheck,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
    check: RegionCheck,
) -> PolarsResult<Result<PrimitiveArray<f64>, OutsideRegion>> {
    let measured = areas_checking(
        chunk,
        kind,
        &Planar,
        on_row_error,
        early_coord_check,
        bounds,
        on_out_of_bounds,
        Some(check),
    )?;
    OutsideRegion::split_from(measured).map_err(|e| polars_err!(ComputeError: "{e}"))
}

#[allow(clippy::too_many_arguments)]
fn areas_checking(
    chunk: &dyn Array,
    kind: PolygonKind,
    metric: &impl AreaMetric<Error: Into<GeoComputeError>>,
    on_row_error: OnRowError,
    early_coord_check: EarlyCoordCheck,
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
    region_check: Option<RegionCheck>,
) -> PolarsResult<GeoComputeResult<PrimitiveArray<f64>>> {
    Ok(match kind {
        PolygonKind::Polygon => {
            let array = PolygonArray::new_untrimmed(downcast(chunk, "a list of rings")?)?;
            polygon_areas(
                metric,
                &array,
                on_row_error,
                early_coord_check,
                bounds,
                on_out_of_bounds,
                region_check,
            )
        }
        PolygonKind::MultiPolygon => {
            let array = MultiPolygonArray::new_untrimmed(downcast(chunk, "a list of polygons")?)?;
            multi_polygon_areas(
                metric,
                &array,
                on_row_error,
                early_coord_check,
                bounds,
                on_out_of_bounds,
                region_check,
            )
        }
    })
}
