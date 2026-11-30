//! Whether two rings overlap.
//! Implements the Python `rings_overlap`.

use crate::common_arguments::OnRowErrorDef;
use geopolars_compute::OnRowError;
use geopolars_core::{pairwise_rings_overlap, rings_overlap_one};
use geopolars_views::Kind;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::geoarrow::{aligned_pairs, describe, ensure_same_crs, pairs_per_chunk, Pairing};

/// The keyword arguments of the Python `rings_overlap`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RingsOverlapKwargs {
    include_touching: bool,
    #[serde(with = "OnRowErrorDef")]
    on_row_error: OnRowError,
}

fn kernel_output_type_rings_overlap(
    input_fields: &[Field],
    _kwargs: RingsOverlapKwargs,
) -> PolarsResult<Field> {
    let [a, b] = input_fields else {
        polars_bail!(ComputeError: "rings_overlap takes two rings, got {} inputs", input_fields.len());
    };
    let (geo_a, geo_b) = (describe(a.dtype())?, describe(b.dtype())?);
    for (field, geo) in [(a, &geo_a), (b, &geo_b)] {
        polars_ensure!(
            geo.kind == Kind::LineString,
            SchemaMismatch: "rings_overlap expects two `{}` columns, got: {}",
            Kind::LineString.name(), field.dtype()
        );
    }
    ensure_same_crs(&geo_a, &geo_b)?;
    Ok(Field::new(a.name().clone(), DataType::Boolean))
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_rings_overlap)]
fn rings_overlap(inputs: &[Series], kwargs: RingsOverlapKwargs) -> PolarsResult<Series> {
    let (a, b) = (&inputs[0], &inputs[1]);
    let (touching, on_row_error) = (kwargs.include_touching, kwargs.on_row_error);
    let pairs = aligned_pairs(a, b)?;
    pairs_per_chunk(
        a.name().clone(),
        pairs,
        &DataType::Boolean,
        |a, b, pairing| {
            let overlap = match pairing {
                Pairing::Pairwise => pairwise_rings_overlap(a, b, touching, on_row_error),
                // Overlapping goes both ways,
                // so it does not matter which side `one` came from.
                Pairing::OneAgainstMany => rings_overlap_one(a, b, touching, on_row_error),
                Pairing::ManyAgainstOne => rings_overlap_one(b, a, touching, on_row_error),
            };
            Ok(overlap?.boxed())
        },
    )
}
