//! Whether a linestring is a ring, or the parts of a multilinestring chain into one.
//! Implements the Python `is_ring`.

use geopolars_core::{are_rings, LineKind};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;

use crate::geoarrow::{describe, per_chunk};

fn line_kind(field: &Field) -> PolarsResult<LineKind> {
    LineKind::new("is_ring", describe(field.dtype())?.kind)
}

fn kernel_output_type_is_ring(input_fields: &[Field]) -> PolarsResult<Field> {
    let field = &input_fields[0];
    line_kind(field)?;
    Ok(Field::new(field.name().clone(), DataType::Boolean))
}

#[polars_expr(output_type_func=kernel_output_type_is_ring)]
fn is_ring(inputs: &[Series]) -> PolarsResult<Series> {
    let kind = line_kind(&inputs[0].field())?;
    per_chunk(&inputs[0], &DataType::Boolean, |chunk| {
        Ok(are_rings(chunk, kind)?.boxed())
    })
}
