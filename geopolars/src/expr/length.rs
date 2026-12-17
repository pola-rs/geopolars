//! How long a linestring is.
//! Implements the Python `length`.

use geopolars_compute::native::{Bounds, LengthMetric};
use geopolars_compute::{GeoComputeError, OnOutOfBounds, OnRowError, Planar};
use geopolars_core::{lengths, LineKind};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use super::distance::{geodesic_metric_of, included_z_scale, with_z_scaled, DistanceMethod};
use crate::common_arguments::{OnOutOfBoundsDef, OnRowErrorDef};
use crate::geoarrow::{describe, per_chunk};

/// The keyword arguments of the Python `length`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LengthKwargs {
    distance_method: DistanceMethod,
    include_z: bool,
    ignore_nan: bool,
    #[serde(with = "OnRowErrorDef")]
    on_row_error: OnRowError,
    /// The bounds `crs_bounds` names, looked up at plan time.
    bounds: Option<Bounds>,
    #[serde(with = "OnOutOfBoundsDef")]
    on_out_of_bounds: OnOutOfBounds,
}

/// Refuses every kind but linestrings and multilinestrings,
/// as the Python side gives the others their `0.0` itself.
fn length_dtype(field: &Field) -> PolarsResult<Field> {
    LineKind::new("length", describe(field.dtype())?.kind)?;
    Ok(Field::new(field.name().clone(), DataType::Float64))
}

fn kernel_output_type_length(input_fields: &[Field], kwargs: LengthKwargs) -> PolarsResult<Field> {
    if let DistanceMethod::Geodesic = kwargs.distance_method {
        // So a CRS PROJ cannot measure in fails while the plan is built.
        geodesic_metric_of(&input_fields[0])?;
    }
    included_z_scale(&input_fields[..1], kwargs.distance_method, kwargs.include_z)?;
    length_dtype(&input_fields[0])
}

fn measure(
    metric: &impl LengthMetric<Error: Into<GeoComputeError>>,
    geometries: &Series,
    kwargs: &LengthKwargs,
) -> PolarsResult<Series> {
    let kind = LineKind::new("length", describe(geometries.dtype())?.kind)?;
    per_chunk(geometries, &DataType::Float64, |chunk| {
        let lengths = lengths(
            chunk,
            kind,
            metric,
            kwargs.include_z,
            kwargs.ignore_nan,
            kwargs.on_row_error,
            kwargs.bounds,
            kwargs.on_out_of_bounds,
        )?;
        Ok(lengths.boxed())
    })
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_length)]
fn length(inputs: &[Series], kwargs: LengthKwargs) -> PolarsResult<Series> {
    let field = inputs[0].field().into_owned();
    let z_scale = included_z_scale(&[field], kwargs.distance_method, kwargs.include_z)?;
    let geometries = with_z_scaled(&inputs[0], z_scale)?;
    match kwargs.distance_method {
        DistanceMethod::Planar => measure(&Planar, &geometries, &kwargs),
        DistanceMethod::Geodesic => {
            let metric = geodesic_metric_of(&inputs[0].field())?;
            measure(&*metric, &geometries, &kwargs)
        }
    }
}
