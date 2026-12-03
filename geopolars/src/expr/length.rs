//! How long a linestring is.
//! Implements the Python `length`.

use geopolars_compute::native::{Bounds, LengthMetric};
use geopolars_compute::{GeoComputeError, OnRowError, Planar};
use geopolars_core::{lengths, LineKind};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use super::distance::{distortion_check, geodesic_metric_of, DistortionCheck, MeasureOn};
use crate::common_arguments::OnRowErrorDef;
use crate::geoarrow::{describe, per_chunk};

/// The keyword arguments of the Python `length`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LengthKwargs {
    measure_on: MeasureOn,
    /// The `DistortionCheck` the Python side passed as `distortion`.
    distortion: Option<DistortionCheck>,
    /// The region `distortion` checks against, looked up at plan time.
    distortion_region: Option<Bounds>,
    ignore_nan: bool,
    #[serde(with = "OnRowErrorDef")]
    on_row_error: OnRowError,
}

/// Refuses every kind but linestrings and multilinestrings,
/// as the Python side gives the others their `0.0` itself.
fn length_dtype(field: &Field) -> PolarsResult<Field> {
    LineKind::new("length", describe(field.dtype())?.kind)?;
    Ok(Field::new(field.name().clone(), DataType::Float64))
}

fn kernel_output_type_length(input_fields: &[Field], kwargs: LengthKwargs) -> PolarsResult<Field> {
    match kwargs.measure_on {
        MeasureOn::Geodesic => {
            // So a CRS PROJ cannot measure in fails while the plan is built.
            geodesic_metric_of(&input_fields[0])?;
        }
        MeasureOn::Planar => {}
    }
    length_dtype(&input_fields[0])
}

/// The length of every geometry in `geometries`, a chunk at a time.
fn measure(
    metric: &impl LengthMetric<Error: Into<GeoComputeError>>,
    geometries: &Series,
    kwargs: &LengthKwargs,
) -> PolarsResult<Series> {
    let kind = LineKind::new("length", describe(geometries.dtype())?.kind)?;
    let region_check = distortion_check(kwargs.distortion, kwargs.distortion_region);
    per_chunk(geometries, &DataType::Float64, |chunk| {
        let measured = lengths(
            chunk,
            kind,
            metric,
            kwargs.ignore_nan,
            kwargs.on_row_error,
            region_check,
        )?;
        Ok(measured.boxed())
    })
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_length)]
fn length(inputs: &[Series], kwargs: LengthKwargs) -> PolarsResult<Series> {
    match kwargs.measure_on {
        MeasureOn::Planar => measure(&Planar, &inputs[0], &kwargs),
        MeasureOn::Geodesic => {
            let metric = geodesic_metric_of(&inputs[0].field())?;
            measure(&*metric, &inputs[0], &kwargs)
        }
    }
}
