//! The exterior and interior rings of a polygon.
//! Implements the Python `exterior` and `interior`.

use geopolars_core::{exteriors, interiors, PolygonKind};
use geopolars_views::Kind;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;

use crate::geoarrow::{describe, per_chunk, Geo};

/// A `kind` per polygon, or a list of them per multipolygon,
/// with the input's dimension and metadata.
/// Also the kind of the input.
fn rings_type(dtype: &DataType, name: &str, kind: Kind) -> PolarsResult<(DataType, PolygonKind)> {
    let geo = describe(dtype)?;
    let polygon_kind = PolygonKind::new(name, geo.kind)?;
    let part = Geo::new(kind, geo.dim, geo.metadata.clone()).dtype();
    let dtype = match polygon_kind {
        PolygonKind::Polygon => part,
        PolygonKind::MultiPolygon => DataType::List(Box::new(part)),
    };
    Ok((dtype, polygon_kind))
}

fn kernel_output_type_exterior(input_fields: &[Field]) -> PolarsResult<Field> {
    let (dtype, _) = rings_type(input_fields[0].dtype(), "exterior", Kind::LineString)?;
    Ok(Field::new(input_fields[0].name().clone(), dtype))
}

fn kernel_output_type_interior(input_fields: &[Field]) -> PolarsResult<Field> {
    let (dtype, _) = rings_type(input_fields[0].dtype(), "interior", Kind::MultiLineString)?;
    Ok(Field::new(input_fields[0].name().clone(), dtype))
}

/// Implements the Python `exterior`.
#[polars_expr(output_type_func=kernel_output_type_exterior)]
fn exterior(inputs: &[Series]) -> PolarsResult<Series> {
    let (dtype, kind) = rings_type(inputs[0].dtype(), "exterior", Kind::LineString)?;
    per_chunk(&inputs[0], &dtype, |chunk| exteriors(chunk, kind))
}

/// Implements the Python `interior`.
#[polars_expr(output_type_func=kernel_output_type_interior)]
fn interior(inputs: &[Series]) -> PolarsResult<Series> {
    let (dtype, kind) = rings_type(inputs[0].dtype(), "interior", Kind::MultiLineString)?;
    per_chunk(&inputs[0], &dtype, |chunk| interiors(chunk, kind))
}
