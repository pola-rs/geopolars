use geopolars_compute::native::{
    fail_rows_outside, multi_polygon_areas, polygon_areas, AreaMetric, Bounds, Outside,
};
use geopolars_compute::{EarlyCoordCheck, GeoComputeError, OnOutOfBounds, OnRowError};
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
    match kind {
        PolygonKind::Polygon => {
            let array = PolygonArray::new_untrimmed(downcast(chunk, "a list of rings")?)?;
            polygon_areas(
                metric,
                &array,
                on_row_error,
                early_coord_check,
                bounds,
                on_out_of_bounds,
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
            )
        }
    }
    .map_err(|e| polars_err!(ComputeError: "{e}"))
}

/// Fails every row of `measured`, the areas of `chunk`, with a vertex outside `region`,
/// as [fail_rows_outside] does.
/// The inner error is the first vertex outside, with [OnRowError::Raise].
pub fn fail_polygons_outside(
    chunk: &dyn Array,
    kind: PolygonKind,
    measured: PrimitiveArray<f64>,
    region: Bounds,
    on_row_error: OnRowError,
) -> PolarsResult<Result<PrimitiveArray<f64>, Outside>> {
    let failed = match kind {
        PolygonKind::Polygon => {
            let array = PolygonArray::new_untrimmed(downcast(chunk, "a list of rings")?)?;
            fail_rows_outside(
                measured,
                array.coords(),
                array.rows_vertices(0..array.rows().len()),
                |i| array.row_vertices(i),
                region,
                on_row_error,
            )
        }
        PolygonKind::MultiPolygon => {
            let array = MultiPolygonArray::new_untrimmed(downcast(chunk, "a list of polygons")?)?;
            fail_rows_outside(
                measured,
                array.coords(),
                array.rows_vertices(0..array.rows().len()),
                |i| array.row_vertices(i),
                region,
                on_row_error,
            )
        }
    };
    Ok(failed)
}
