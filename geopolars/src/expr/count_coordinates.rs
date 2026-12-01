//! How many coordinates a geometry is made of.
//! Implements the Python `count_coordinates`.

use geopolars_core::coordinate_counts;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::geoarrow::{describe, per_chunk};

/// The keyword arguments of the Python `count_coordinates`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CountCoordinatesKwargs {
    include_empty: bool,
}

fn kernel_output_type_count_coordinates(
    input_fields: &[Field],
    _kwargs: CountCoordinatesKwargs,
) -> PolarsResult<Field> {
    let field = &input_fields[0];
    describe(field.dtype())?;
    Ok(Field::new(field.name().clone(), DataType::UInt32))
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_count_coordinates)]
fn count_coordinates(inputs: &[Series], kwargs: CountCoordinatesKwargs) -> PolarsResult<Series> {
    let kind = describe(inputs[0].dtype())?.kind;
    per_chunk(&inputs[0], &DataType::UInt32, |chunk| {
        Ok(coordinate_counts(chunk, kind, kwargs.include_empty)?.boxed())
    })
}
