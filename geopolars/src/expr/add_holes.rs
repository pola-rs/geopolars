//! Adding holes to polygons, from another column.
//! Implements the Python `add_holes`.

use geopolars_compute::{
    EmptyPolygonExterior, NewHoles, NewRingOrientation, NullParts, OnRowError,
};
use geopolars_views::Kind;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use super::close_rings::CloseRingsKwargs;
use super::construct::{fields_of, listed_parts, paired_rows, parts_storage};
use crate::common_arguments::{
    EmptyPolygonExteriorDef, NewHolesDef, NewRingOrientationDef, NullPartsDef, OnRowErrorDef,
};
use crate::geoarrow::{describe, ensure_same_crs_unless_bare, geometry_series, Geo};

/// The keyword arguments of the Python `add_holes`.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct AddHolesKwargs {
    pub close: Option<CloseRingsKwargs>,
    #[serde(with = "NullPartsDef")]
    null_parts: NullParts,
    #[serde(with = "EmptyPolygonExteriorDef")]
    empty_polygon_exterior: EmptyPolygonExterior,
    #[serde(with = "OnRowErrorDef")]
    on_row_error: OnRowError,
    #[serde(with = "NewRingOrientationDef")]
    new_ring_orientation: NewRingOrientation,
    #[serde(with = "NewHolesDef")]
    new_holes: NewHoles,
}

/// Checks the input fields of `add_holes`.
/// Returns the type of the result, and whether `holes` holds a list of rings per row.
fn holes_added(input_fields: &[Field]) -> PolarsResult<(Geo, bool)> {
    let dtype = input_fields[0].dtype();
    let geo = describe(dtype)?;
    polars_ensure!(
        geo.kind == Kind::Polygon,
        SchemaMismatch: "add_holes expects a polygon column, got: {}", dtype
    );
    let names = ("polygon", "holes");
    let (listed, holes_metadata) =
        listed_parts(&input_fields[1], Kind::LineString, geo.dim, names)?;
    ensure_same_crs_unless_bare(Some(geo.metadata), holes_metadata.as_deref(), names)?;
    Ok((
        Geo::new(Kind::Polygon, geo.dim, geo.metadata.clone()),
        listed,
    ))
}

fn kernel_output_type_add_holes(
    input_fields: &[Field],
    _kwargs: AddHolesKwargs,
) -> PolarsResult<Field> {
    let (geo, _) = holes_added(input_fields)?;
    Ok(Field::new(input_fields[0].name().clone(), geo.dtype()))
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_add_holes)]
fn add_holes(inputs: &[Series], kwargs: AddHolesKwargs) -> PolarsResult<Series> {
    let (geo, listed) = holes_added(&fields_of(inputs))?;
    let polygons = inputs[0].ext()?.storage();
    let holes = parts_storage(&inputs[1], Kind::MultiLineString, geo.dim())?;
    let (polygons, holes) = paired_rows(polygons, &holes, ("polygons", "holes"))?;

    let chunk = geopolars_core::add_holes(
        polygons.chunks()[0].as_ref(),
        holes.chunks()[0].as_ref(),
        listed,
        kwargs.null_parts,
        kwargs.empty_polygon_exterior,
        kwargs.on_row_error,
        kwargs.close.map(Into::into),
        kwargs.new_ring_orientation,
        kwargs.new_holes,
    )?;
    geometry_series(inputs[0].name().clone(), geo, vec![chunk])
}
