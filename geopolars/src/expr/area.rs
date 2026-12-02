//! The area a geometry encloses.
//! Implements the Python `area`.

use geopolars_compute::native::{AreaMetric, Bounds, CheckedPlanar};
use geopolars_compute::{EarlyCoordCheck, GeoComputeError, OnOutOfBounds, OnRowError, Planar};
use geopolars_core::{areas, PolygonKind};
use polars::prelude::*;
use polars_arrow::array::{Array, PrimitiveArray};
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use super::distance::{geodesic_metric_of, CheckedMethod, Distortion, MeasureOn};
use crate::common_arguments::{EarlyCoordCheckDef, OnOutOfBoundsDef, OnRowErrorDef};
use crate::geoarrow::{describe, per_chunk};
use crate::proj::Measuring;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AreaKwargs {
    distance_method: MeasureOn,
    /// To check against, see [CheckedMethod::new].
    region: Option<Bounds>,
    /// Only read with a `region`.
    distortion: Distortion,
    #[serde(with = "OnRowErrorDef")]
    on_row_error: OnRowError,
    #[serde(with = "EarlyCoordCheckDef")]
    early_coord_check: EarlyCoordCheck,
    /// The bounds `crs_bounds` names, looked up at plan time.
    bounds: Option<Bounds>,
    #[serde(with = "OnOutOfBoundsDef")]
    on_out_of_bounds: OnOutOfBounds,
}

/// Refuses every kind but polygons and multipolygons,
/// as the Python side gives the others their `0.0` itself.
fn area_dtype(field: &Field) -> PolarsResult<Field> {
    PolygonKind::new("area", describe(field.dtype())?.kind)?;
    Ok(Field::new(field.name().clone(), DataType::Float64))
}

fn kernel_output_type_area(input_fields: &[Field], kwargs: AreaKwargs) -> PolarsResult<Field> {
    match kwargs.distance_method {
        MeasureOn::Geodesic => {
            // Builds the metric, so that a CRS PROJ cannot measure in fails while the plan is built.
            geodesic_metric_of(&input_fields[0])?;
        }
        MeasureOn::Planar => {}
    }
    area_dtype(&input_fields[0])
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_area)]
fn area(inputs: &[Series], kwargs: AreaKwargs) -> PolarsResult<Series> {
    match (kwargs.distance_method, kwargs.region) {
        (MeasureOn::Planar, None) => measure(&inputs[0], |chunk, kind| {
            areas_with(&Planar, chunk, kind, &kwargs)
        }),
        (MeasureOn::Geodesic, _) => {
            let metric = geodesic_metric_of(&inputs[0].field())?;
            measure(&inputs[0], |chunk, kind| {
                areas_with(&*metric, chunk, kind, &kwargs)
            })
        }
        (MeasureOn::Planar, Some(region)) => {
            let checked = CheckedMethod::new(
                region,
                Measuring::Areas,
                &inputs[0].field(),
                kwargs.distortion,
                kwargs.on_row_error,
            )?;
            measure(&inputs[0], |chunk, kind| {
                checked.check_chunk(|region, on_failed_check| {
                    CheckedPlanar::measure(region, on_failed_check, |planar| {
                        areas_with(planar, chunk, kind, &kwargs)
                    })
                })
            })
        }
    }
}

/// The area of every geometry in `geometries`, a chunk at a time.
fn measure(
    geometries: &Series,
    areas_of: impl Fn(&dyn Array, PolygonKind) -> PolarsResult<PrimitiveArray<f64>>,
) -> PolarsResult<Series> {
    let kind = PolygonKind::new("area", describe(geometries.dtype())?.kind)?;
    per_chunk(geometries, &DataType::Float64, |chunk| {
        Ok(areas_of(chunk, kind)?.boxed())
    })
}

fn areas_with(
    metric: &impl AreaMetric<Error: Into<GeoComputeError>>,
    chunk: &dyn Array,
    kind: PolygonKind,
    kwargs: &AreaKwargs,
) -> PolarsResult<PrimitiveArray<f64>> {
    areas(
        chunk,
        kind,
        metric,
        kwargs.on_row_error,
        kwargs.early_coord_check,
        kwargs.bounds,
        kwargs.on_out_of_bounds,
    )
}
