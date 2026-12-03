//! The area a geometry encloses.
//! Implements the Python `area`.

use geopolars_compute::native::{AreaMetric, Bounds};
use geopolars_compute::{EarlyCoordCheck, GeoComputeError, OnOutOfBounds, OnRowError, Planar};
use geopolars_core::{areas, PolygonKind};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use super::distance::{distortion_check, geodesic_metric_of, DistortionCheck, MeasureOn};
use crate::common_arguments::{EarlyCoordCheckDef, OnOutOfBoundsDef, OnRowErrorDef};
use crate::geoarrow::{describe, per_chunk};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AreaKwargs {
    measure_on: MeasureOn,
    /// The `DistortionCheck` the Python side passed as `distortion`.
    distortion: Option<DistortionCheck>,
    /// The region `distortion` checks against, looked up at plan time.
    distortion_region: Option<Bounds>,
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
    match kwargs.measure_on {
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
    match kwargs.measure_on {
        MeasureOn::Planar => measure(&Planar, &inputs[0], &kwargs),
        MeasureOn::Geodesic => {
            let metric = geodesic_metric_of(&inputs[0].field())?;
            measure(&*metric, &inputs[0], &kwargs)
        }
    }
}

/// The area of every geometry in `geometries`, a chunk at a time.
fn measure(
    metric: &impl AreaMetric<Error: Into<GeoComputeError>>,
    geometries: &Series,
    kwargs: &AreaKwargs,
) -> PolarsResult<Series> {
    let kind = PolygonKind::new("area", describe(geometries.dtype())?.kind)?;
    let region_check = distortion_check(kwargs.distortion, kwargs.distortion_region);
    per_chunk(geometries, &DataType::Float64, |chunk| {
        Ok(areas(
            chunk,
            kind,
            metric,
            kwargs.on_row_error,
            kwargs.early_coord_check,
            kwargs.bounds,
            kwargs.on_out_of_bounds,
            region_check,
        )?
        .boxed())
    })
}
