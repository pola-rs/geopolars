//! Whether a geometry is simple.
//! Implements the Python `is_simple`.

use geopolars_core::are_simple;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;

use crate::geoarrow::{describe, per_chunk};

fn kernel_output_type_is_simple(input_fields: &[Field]) -> PolarsResult<Field> {
    let field = &input_fields[0];
    describe(field.dtype())?;
    Ok(Field::new(field.name().clone(), DataType::Boolean))
}

#[polars_expr(output_type_func=kernel_output_type_is_simple)]
fn is_simple(inputs: &[Series]) -> PolarsResult<Series> {
    let geometries = &inputs[0];
    let kind = describe(geometries.dtype())?.kind;
    per_chunk(geometries, &DataType::Boolean, |chunk| {
        Ok(are_simple(chunk, kind)?.boxed())
    })
}
