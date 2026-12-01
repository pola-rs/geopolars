//! Whether two geometries are equal, coordinate by coordinate.
//! Implements the Python `is_equal`.

use geopolars_compute::native::Coincidence;
use polars::prelude::*;
use polars_arrow::array::Array;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::geoarrow::{aligned_pairs, describe, ensure_same_crs, pairs_per_chunk, Pairing};

/// The keyword arguments of the Python `is_equal`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IsEqualKwargs {
    abs_tol: Option<f64>,
    rel_tol: Option<f64>,
    nans_equal: bool,
    include_z: bool,
    include_m: bool,
}

fn kernel_output_type_is_equal(
    input_fields: &[Field],
    _kwargs: IsEqualKwargs,
) -> PolarsResult<Field> {
    let [a, b] = input_fields else {
        polars_bail!(ComputeError: "is_equal takes two geometries, got {} inputs", input_fields.len());
    };
    let (geo_a, geo_b) = (describe(a.dtype())?, describe(b.dtype())?);
    polars_ensure!(
        geo_a.kind == geo_b.kind && geo_a.dim == geo_b.dim,
        SchemaMismatch: "is_equal expects two geometries of the same type, got: {} and {}",
        a.dtype(), b.dtype()
    );
    ensure_same_crs(&geo_a, &geo_b)?;
    Ok(Field::new(a.name().clone(), DataType::Boolean))
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_is_equal)]
fn is_equal(inputs: &[Series], kwargs: IsEqualKwargs) -> PolarsResult<Series> {
    let (a, b) = (&inputs[0], &inputs[1]);
    let kind = describe(a.dtype())?.kind;
    let coincidence = Coincidence::new(kwargs.abs_tol, kwargs.rel_tol);
    let are_equal = |a: &dyn Array, b: &dyn Array| {
        geopolars_core::are_equal(
            a,
            b,
            kind,
            coincidence,
            kwargs.include_z,
            kwargs.include_m,
            kwargs.nans_equal,
        )
    };
    let pairs = aligned_pairs(a, b)?;
    pairs_per_chunk(
        a.name().clone(),
        pairs,
        &DataType::Boolean,
        |a, b, pairing| {
            let equal = match pairing {
                // `are_equal` only takes a single geometry as `b`,
                // which is fine as equality goes both ways.
                Pairing::OneAgainstMany => are_equal(b, a),
                Pairing::Pairwise | Pairing::ManyAgainstOne => are_equal(a, b),
            };
            Ok(equal?.boxed())
        },
    )
}
