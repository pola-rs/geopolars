//! The convex hull of a linestring or polygon, or their multi-variants, forwarded to GEOS.
//! Implements the Python `convex_hull`.

use crate::common_arguments::{
    EarlyCoordCheckDef, NewHolesDef, NewRingOrientationDef, OnRowErrorDef,
};
use geopolars_compute::geos::DegenerateHulls;
use geopolars_compute::{EarlyCoordCheck, NewHoles, NewRingOrientation, OnRowError};
use geopolars_core::{convex_hulls, NestedKind};
use geopolars_views::{GeoDimension, Kind};
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::geoarrow::{describe, geometry_per_chunk, Geo};

/// The type of the convex hulls of a `dtype` column, as the Python `convex_hull` gives it.
/// Also gives the input's kind.
fn hull_type(dtype: &DataType) -> PolarsResult<(Geo, NestedKind)> {
    let geo = describe(dtype)?;
    let kind = NestedKind::new("convex_hull", geo.kind)?;
    let dim = if geo.dim.has_z() {
        GeoDimension::XYZ
    } else {
        GeoDimension::XY
    };
    let hull = Geo::new(Kind::Polygon, dim, geo.metadata.clone());
    Ok((hull, kind))
}

fn kernel_output_type_convex_hull(
    input_fields: &[Field],
    _kwargs: ConvexHullKwargs,
) -> PolarsResult<Field> {
    let (hull, _) = hull_type(input_fields[0].dtype())?;
    Ok(Field::new(input_fields[0].name().clone(), hull.dtype()))
}

#[derive(Deserialize)]
#[serde(remote = "DegenerateHulls", rename_all = "snake_case")]
enum DegenerateHullsDef {
    Null,
    Empty,
    Error,
}

/// The keyword arguments of the Python `convex_hull`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConvexHullKwargs {
    #[serde(with = "OnRowErrorDef")]
    on_row_error: OnRowError,
    #[serde(with = "NewRingOrientationDef")]
    new_ring_orientation: NewRingOrientation,
    #[serde(with = "NewHolesDef")]
    new_holes: NewHoles,
    #[serde(with = "EarlyCoordCheckDef")]
    early_coord_check: EarlyCoordCheck,
    #[serde(with = "DegenerateHullsDef")]
    degenerate_hulls: DegenerateHulls,
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_convex_hull)]
fn convex_hull(inputs: &[Series], kwargs: ConvexHullKwargs) -> PolarsResult<Series> {
    let (hull, kind) = hull_type(inputs[0].dtype())?;
    geometry_per_chunk(&inputs[0], hull, |chunk| {
        convex_hulls(
            chunk,
            kind,
            kwargs.on_row_error,
            kwargs.new_ring_orientation,
            kwargs.new_holes,
            kwargs.early_coord_check,
            kwargs.degenerate_hulls,
        )
    })
}
