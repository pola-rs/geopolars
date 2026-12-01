//! How long a linestring is.
//! Implements the Python `length`.

use geopolars_compute::native::Bounds;
use geopolars_compute::{OnRowError, Planar};
use geopolars_core::{lengths, LineKind};
use polars::prelude::*;
use polars_arrow::array::{Array, PrimitiveArray};
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use super::distance::{geodesic_metric_of, strict_region, CheckedMethod, DistanceMethod};
use crate::common_arguments::OnRowErrorDef;
use crate::geoarrow::{describe, per_chunk};
use crate::proj::Measuring;

/// The keyword arguments of the Python `length`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct LengthKwargs {
    distance_method: DistanceMethod,
    /// Only for `"strict"`, see [CheckedMethod::new].
    region: Option<Bounds>,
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
    match kwargs.distance_method {
        DistanceMethod::Geodesic => {
            // So a CRS PROJ cannot measure in fails while the plan is built.
            geodesic_metric_of(&input_fields[0])?;
        }
        DistanceMethod::Strict => {
            strict_region(kwargs.region)?;
        }
        DistanceMethod::Planar => {}
    }
    length_dtype(&input_fields[0])
}

/// The length of every geometry in `geometries`, a chunk at a time.
fn measure(
    geometries: &Series,
    lengths_of: impl Fn(&dyn Array, LineKind) -> PolarsResult<PrimitiveArray<f64>>,
) -> PolarsResult<Series> {
    let kind = LineKind::new("length", describe(geometries.dtype())?.kind)?;
    per_chunk(geometries, &DataType::Float64, |chunk| {
        Ok(lengths_of(chunk, kind)?.boxed())
    })
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_length)]
fn length(inputs: &[Series], kwargs: LengthKwargs) -> PolarsResult<Series> {
    let (ignore_nan, on_row_error) = (kwargs.ignore_nan, kwargs.on_row_error);
    match kwargs.distance_method {
        DistanceMethod::Planar => measure(&inputs[0], |chunk, kind| {
            lengths(chunk, kind, &Planar, ignore_nan, on_row_error)
        }),
        DistanceMethod::Geodesic => {
            let metric = geodesic_metric_of(&inputs[0].field())?;
            measure(&inputs[0], |chunk, kind| {
                lengths(chunk, kind, &*metric, ignore_nan, on_row_error)
            })
        }
        DistanceMethod::Strict => {
            let checked =
                CheckedMethod::new(kwargs.region, Measuring::Lengths, &inputs[0].field())?;
            measure(&inputs[0], |chunk, kind| {
                checked.measure_chunk(
                    |planar| lengths(chunk, kind, planar, ignore_nan, on_row_error),
                    |row_checked| lengths(chunk, kind, row_checked, ignore_nan, on_row_error),
                )
            })
        }
    }
}
