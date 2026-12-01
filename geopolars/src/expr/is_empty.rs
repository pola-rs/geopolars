//! Whether a geometry is empty.
//! Implements the Python `is_empty`.

use geopolars_core::are_empty;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::geoarrow::{describe, per_chunk};

/// The keyword arguments of the Python `is_empty`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IsEmptyKwargs {
    check_nested: bool,
}

fn kernel_output_type_is_empty(
    input_fields: &[Field],
    _kwargs: IsEmptyKwargs,
) -> PolarsResult<Field> {
    let field = &input_fields[0];
    describe(field.dtype())?;
    Ok(Field::new(field.name().clone(), DataType::Boolean))
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_is_empty)]
fn is_empty(inputs: &[Series], kwargs: IsEmptyKwargs) -> PolarsResult<Series> {
    let kind = describe(inputs[0].dtype())?.kind;
    per_chunk(&inputs[0], &DataType::Boolean, |chunk| {
        Ok(are_empty(chunk, kind, kwargs.check_nested)?.boxed())
    })
}
