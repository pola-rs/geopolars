//! Fixing the coordinates outside the CRS's bounds.
//! Implements the Python `fix_out_of_bounds`.

use geopolars_compute::native::{Bounds, CoordinateSelection, OutOfBoundsAction};
use geopolars_compute::ShortLines;
use geopolars_core::{with_clamped_coords, with_selected_coords};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use super::coords::kernel_output_type_wrapper_same_geometry;
use crate::common_arguments::ShortLinesDef;
use crate::geoarrow::{describe, geometry_per_chunk};

#[derive(Deserialize)]
#[serde(remote = "OutOfBoundsAction", rename_all = "snake_case")]
enum OutOfBoundsActionDef {
    SetEmpty,
    Drop,
    SetNull,
    Clamp,
}

/// The keyword arguments of the Python `fix_out_of_bounds`.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FixOutOfBoundsKwargs {
    /// The bounds that `crs_bounds` names, looked up at plan time.
    bounds: Bounds,
    #[serde(with = "OutOfBoundsActionDef")]
    action: OutOfBoundsAction,
    #[serde(with = "ShortLinesDef")]
    short_lines: ShortLines,
}

fn kernel_output_type_fix_out_of_bounds(
    input_fields: &[Field],
    _kwargs: FixOutOfBoundsKwargs,
) -> PolarsResult<Field> {
    kernel_output_type_wrapper_same_geometry(input_fields)
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_fix_out_of_bounds)]
fn fix_out_of_bounds(inputs: &[Series], kwargs: FixOutOfBoundsKwargs) -> PolarsResult<Series> {
    let kind = describe(inputs[0].dtype())?.kind;
    let FixOutOfBoundsKwargs {
        bounds,
        action,
        short_lines,
    } = kwargs;
    let selection = CoordinateSelection {
        non_finite: None,
        bounds: Some(bounds),
    };
    let geo = describe(inputs[0].dtype())?.geo();
    geometry_per_chunk(&inputs[0], geo, |chunk| match action.selected_action() {
        Some(action) => with_selected_coords(chunk, kind, &selection, action, short_lines),
        None => with_clamped_coords(chunk, kind, &bounds),
    })
}
