//! The DE-9IM matrix of two geometries
//! Implements the Python `relate`.

use crate::common_arguments::{EarlyCoordCheckDef, OnRowErrorDef};
use geopolars_compute::{EarlyCoordCheck, OnRowError};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::geoarrow::{describe, ensure_same_crs, kind_of, pairs_per_chunk, single_chunk_pairs};

/// The keyword arguments of the Python `relate`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelateKwargs {
    #[serde(with = "OnRowErrorDef")]
    on_row_error: OnRowError,
    #[serde(with = "EarlyCoordCheckDef")]
    early_coord_check: EarlyCoordCheck,
}

fn kernel_output_type_relate(input_fields: &[Field], _kwargs: RelateKwargs) -> PolarsResult<Field> {
    let [a, b] = input_fields else {
        polars_bail!(ComputeError: "relate takes two geometries, got {} inputs", input_fields.len());
    };
    ensure_same_crs(&describe(a.dtype())?, &describe(b.dtype())?)?;
    Ok(Field::new(a.name().clone(), DataType::String))
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_relate)]
fn relate(inputs: &[Series], kwargs: RelateKwargs) -> PolarsResult<Series> {
    let (a, b) = (&inputs[0], &inputs[1]);
    let (on_row_error, early) = (kwargs.on_row_error, kwargs.early_coord_check);
    let (a_kind, b_kind) = (kind_of(a)?, kind_of(b)?);
    let pairs = single_chunk_pairs(a, b)?;
    // `RelatePairs` broadcasts a single geometry itself, so the pairing does not matter.
    pairs_per_chunk(a.name().clone(), pairs, &DataType::String, |a, b, _| {
        Ok(geopolars_core::relate(a, a_kind, b, b_kind, on_row_error, early)?.boxed())
    })
}
