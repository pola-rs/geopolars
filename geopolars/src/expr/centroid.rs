//! The centroid of a geometry.
//! Implements the Python `centroid` for (multi)linestrings and (multi)polygons,
//! as the Python side takes the mean coordinate of a (multi)point itself.

use geopolars_compute::native::{CentroidAnchor, CentroidWeighing};
use geopolars_compute::OnRowError;
use geopolars_core::{centroids, SegmentKind};
use geopolars_views::Kind;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use super::distance::{with_z_scaled, z_scale_of, DistanceMethod};
use crate::common_arguments::OnRowErrorDef;
use crate::geoarrow::{describe, geometry_per_chunk, Geo};

#[derive(Deserialize)]
#[serde(remote = "CentroidWeighing", rename_all = "snake_case")]
enum CentroidWeighingDef {
    Footprint,
    #[serde(rename = "3d")]
    ThreeD,
}

#[derive(Deserialize)]
#[serde(remote = "CentroidAnchor", rename_all = "snake_case")]
enum CentroidAnchorDef {
    LengthWeightedMean,
    VertexMean,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CentroidKwargs {
    #[serde(with = "CentroidWeighingDef")]
    weighing_method: CentroidWeighing,
    #[serde(with = "CentroidAnchorDef")]
    anchor: CentroidAnchor,
    #[serde(with = "OnRowErrorDef")]
    on_row_error: OnRowError,
}

/// The point a `dtype` column's centroids are, and the kind of geometry they are of.
fn centroid_of(dtype: &DataType) -> PolarsResult<(Geo, SegmentKind)> {
    let geo = describe(dtype)?;
    let kind = SegmentKind::new("centroid", geo.kind)?;
    Ok((Geo::new(Kind::Point, geo.dim, geo.metadata.clone()), kind))
}

fn kernel_output_type_centroid(
    input_fields: &[Field],
    kwargs: CentroidKwargs,
) -> PolarsResult<Field> {
    let (point, _) = centroid_of(input_fields[0].dtype())?;
    z_scale(&input_fields[0], &kwargs)?;
    Ok(Field::new(input_fields[0].name().clone(), point.dtype()))
}

/// The [`z_scale_of`] the geometries on the plane, `1.0` if `z` is not measured.
fn z_scale(field: &Field, kwargs: &CentroidKwargs) -> PolarsResult<f64> {
    let measures_z = matches!(kwargs.weighing_method, CentroidWeighing::ThreeD)
        && describe(field.dtype())?.dim.has_z();
    if !measures_z {
        return Ok(1.0);
    }
    let footprint = "`weighing_method=\"footprint\"`";
    z_scale_of(field, DistanceMethod::Planar, footprint, footprint)
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_centroid)]
fn centroid(inputs: &[Series], kwargs: CentroidKwargs) -> PolarsResult<Series> {
    let (point, kind) = centroid_of(inputs[0].dtype())?;
    let z_scale = z_scale(&inputs[0].field(), &kwargs)?;
    let geometries = with_z_scaled(&inputs[0], z_scale)?;
    let centroids = geometry_per_chunk(&geometries, point, |chunk| {
        centroids(
            chunk,
            kind,
            kwargs.weighing_method,
            kwargs.anchor,
            kwargs.on_row_error,
        )
    })?;
    // Back into the vertical unit, as a centroid's z is a height like any other.
    with_z_scaled(&centroids, 1.0 / z_scale)
}
