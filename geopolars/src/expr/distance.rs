//! How far apart two points are.
//! Implements the Python `distance`.
//!
//! Also holds the [`geodesic_metric`] and [`z_scale_of`] caches.
//! TODO: Move these into their own module

use std::rc::Rc;
use std::sync::Arc;

use geopolars_compute::native::{self, Bounds, DistanceMetric};
use geopolars_compute::proj::{Accuracy, Transformation};
use geopolars_compute::{GeoComputeError, GeodesicMetric, OnOutOfBounds, OnRowError, Planar};
use geopolars_core::{affine_transform, distances_to_one, pairwise_distances};
use geopolars_views::Kind;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::cache::ThreadCache;
use crate::common_arguments::{OnOutOfBoundsDef, OnRowErrorDef};
use crate::geoarrow::crs::ExtensionMetadata;
use crate::geoarrow::{
    aligned_pairs, describe, ensure_same_crs_unless_bare, geometry_per_chunk, pairs_per_chunk,
    Pairing,
};
use crate::proj::{self, GeodeticCrs, ZScale};

thread_local! {
    /// Per thread, because a [`Transformation`] can't be shared between threads.
    static METRICS: ThreadCache<String, GeodesicMetric> = ThreadCache::default();
    /// Apart from [`METRICS`], so measuring on the plane does not build a [`Transformation`]
    /// it never uses.
    static Z_SCALES: ThreadCache<String, ZScale> = ThreadCache::default();
}

/// How many units of `x` and `y` one unit of `z` is in the CRS `field` declares,
/// to measure `z` together with them by `method`. `1.0` if `field` declares no CRS.
///
/// Refused if the CRS declares no vertical unit, or if `x` and `y` are angles on the plane,
/// as `z` would then be added to something it cannot be compared to.
/// `without_z` says how to leave `z` out, and `on_the_ellipsoid` how to avoid the plane.
pub(crate) fn z_scale_of(
    field: &Field,
    method: DistanceMethod,
    without_z: &str,
    on_the_ellipsoid: &str,
) -> PolarsResult<f64> {
    let geo = describe(field.dtype())?;
    if !geo.metadata.declares_crs() {
        return Ok(1.0);
    }
    let crs = geo.metadata.proj_crs()?;
    let label = geo.metadata.crs_label().unwrap_or_else(|| crs.to_string());
    let scale = Z_SCALES.with(|scales| scales.get_or_build(&*crs, || proj::z_scale(&crs)))?;
    let Some(geodesic) = scale.geodesic else {
        polars_bail!(
            SchemaMismatch: "`{label}` declares no vertical unit, so z cannot be measured against x/y; \
            pass {without_z}, or declare a height-aware CRS such as `EPSG:4326+3855` or `EPSG:4979`"
        );
    };
    match method {
        DistanceMethod::Geodesic => Ok(geodesic),
        DistanceMethod::Planar => scale.planar.ok_or_else(|| {
            polars_err!(
                SchemaMismatch: "planar measurement in `{label}` would add z, a length, to x/y in degrees; \
                pass {on_the_ellipsoid}"
            )
        }),
    }
}

/// The [`z_scale_of`] geometry columns in one CRS that take `include_z`,
/// `1.0` if `z` is not measured: left out, or missing from any of them.
pub(crate) fn included_z_scale(
    fields: &[Field],
    method: DistanceMethod,
    include_z: bool,
) -> PolarsResult<f64> {
    for field in fields {
        if !(include_z && describe(field.dtype())?.dim.has_z()) {
            return Ok(1.0);
        }
    }
    z_scale_of(
        &fields[0],
        method,
        "`include_z=False`",
        "`distance_method=\"geodesic\"` or `include_z=False`",
    )
}

/// `geometries` with `z` multiplied by `z_scale`, the [`z_scale_of`] their CRS,
/// so a metric can measure `z` together with `x` and `y`.
pub(crate) fn with_z_scaled(geometries: &Series, z_scale: f64) -> PolarsResult<Series> {
    if z_scale == 1.0 {
        return Ok(geometries.clone());
    }
    let geo = describe(geometries.dtype())?;
    #[rustfmt::skip]
    let matrix = native::AffineMatrix {
        coefficients: [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, z_scale, 0.0,
        ],
    };
    geometry_per_chunk(geometries, geo.geo(), |chunk| {
        affine_transform(chunk, geo.kind, &matrix)
    })
}

/// Gets the metric for `crs` from the cache, building it first if it is missing.
///
/// `crs` is anything PROJ accepts, as [`ExtensionMetadata::proj_crs`](crate::geoarrow::crs::ExtensionMetadata::proj_crs) gives it.
pub fn geodesic_metric(crs: &str) -> PolarsResult<Rc<GeodesicMetric>> {
    METRICS.with(|metrics| metrics.get_or_build(crs, || build(crs)))
}

/// The [`geodesic_metric`] for the CRS a geometry `field` declares.
/// A field that declares no CRS is refused, as there is no ellipsoid to measure on.
pub(crate) fn geodesic_metric_of(field: &Field) -> PolarsResult<Rc<GeodesicMetric>> {
    let geo = describe(field.dtype())?;
    polars_ensure!(
        geo.metadata.declares_crs(),
        SchemaMismatch: "the geometry declares no CRS, so there is no ellipsoid to measure on"
    );
    geodesic_metric(&geo.metadata.proj_crs()?)
}

fn build(crs: &str) -> PolarsResult<GeodesicMetric> {
    let geodetic = GeodeticCrs::of(crs)?;
    // Never shifts datum (see `GeodeticCrs`), so `Accuracy::Best` would be no more accurate.
    let to_lonlat = Transformation::new(crs, &geodetic.definition, Accuracy::Any).map_err(
        |e| polars_err!(ComputeError: "cannot measure along the ellipsoid in {crs}: {e}"),
    )?;
    Ok(GeodesicMetric::new(
        to_lonlat,
        geodetic.semi_major,
        geodetic.flattening,
    ))
}

/// The `distance_method` of the Python `distance`, `length`, and `area`,
/// with `"auto"` resolved on the Python side.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum DistanceMethod {
    /// See [`Planar`].
    Planar,
    /// See [`GeodesicMetric`].
    Geodesic,
}

/// The keyword arguments of the Python `distance`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DistanceKwargs {
    pub(crate) distance_method: DistanceMethod,
    pub(crate) include_z: bool,
    #[serde(with = "OnRowErrorDef")]
    pub(crate) on_row_error: OnRowError,
    /// The bounds `crs_bounds` names, looked up at plan time.
    pub(crate) bounds: Option<Bounds>,
    #[serde(with = "OnOutOfBoundsDef")]
    pub(crate) on_out_of_bounds: OnOutOfBounds,
    // TODO: add a flag to reproject the points automatically when they are in different CRSs.
    // It should be `false` by default, so that different CRSs raise an error at plan time.
}

/// Checks that two point columns declare the same CRS (or that neither does),
/// and returns the metadata of the first. Type operation only.
///
/// Distances between points in different CRSs would have to pick one of them,
/// so they are refused rather than silently reprojected.
fn shared_crs(fields: &[Field]) -> PolarsResult<Arc<ExtensionMetadata>> {
    let [a, b] = fields else {
        polars_bail!(ComputeError: "a distance is between two points, got {} inputs", fields.len());
    };
    let mut metadata = Vec::with_capacity(2);
    for field in [a, b] {
        let geo = describe(field.dtype())?;
        polars_ensure!(
            geo.kind == Kind::Point,
            SchemaMismatch: "a distance is measured between two `{}` columns, got: {}",
            Kind::Point.name(), field.dtype()
        );
        metadata.push(geo.metadata);
    }

    let [a, b] = [&metadata[0], &metadata[1]];
    ensure_same_crs_unless_bare(Some(a), Some(b), ("first point", "second point"))?;
    Ok(Arc::clone(a))
}

/// Returns the CRS both point columns declare, to measure the distance along its ellipsoid.
/// The CRS comes in a form PROJ accepts. Type operation only.
fn geodesic_crs(fields: &[Field]) -> PolarsResult<String> {
    let metadata = shared_crs(fields)?;
    polars_ensure!(
        metadata.declares_crs(),
        SchemaMismatch: "neither point declares a CRS, so there is no ellipsoid to measure on"
    );
    Ok(metadata.proj_crs()?.into_owned())
}

fn kernel_output_type_distance(
    input_fields: &[Field],
    kwargs: DistanceKwargs,
) -> PolarsResult<Field> {
    match kwargs.distance_method {
        DistanceMethod::Planar => {
            shared_crs(input_fields)?;
        }
        DistanceMethod::Geodesic => {
            // So a CRS PROJ cannot measure in fails while the plan is built.
            geodesic_metric(&geodesic_crs(input_fields)?)?;
        }
    }
    included_z_scale(input_fields, kwargs.distance_method, kwargs.include_z)?;
    Ok(Field::new(
        input_fields[0].name().clone(),
        DataType::Float64,
    ))
}

fn measure(
    metric: &impl DistanceMetric<Error: Into<GeoComputeError>>,
    inputs: &[Series],
    kwargs: &DistanceKwargs,
) -> PolarsResult<Series> {
    let DistanceKwargs {
        include_z,
        on_row_error,
        bounds,
        on_out_of_bounds,
        ..
    } = *kwargs;
    let pairs = aligned_pairs(&inputs[0], &inputs[1])?;
    let name = inputs[0].name().clone();
    pairs_per_chunk(name, pairs, &DataType::Float64, |a, b, pairing| {
        let distances = match pairing {
            Pairing::Pairwise => pairwise_distances(
                a,
                b,
                metric,
                include_z,
                on_row_error,
                bounds,
                on_out_of_bounds,
            ),
            // Distance goes both ways, so it does not matter which side `one` came from.
            Pairing::OneAgainstMany => distances_to_one(
                a,
                b,
                metric,
                include_z,
                on_row_error,
                bounds,
                on_out_of_bounds,
            ),
            Pairing::ManyAgainstOne => distances_to_one(
                b,
                a,
                metric,
                include_z,
                on_row_error,
                bounds,
                on_out_of_bounds,
            ),
        };
        Ok(distances?.boxed())
    })
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_distance)]
fn distance(inputs: &[Series], kwargs: DistanceKwargs) -> PolarsResult<Series> {
    let fields = [
        inputs[0].field().into_owned(),
        inputs[1].field().into_owned(),
    ];
    let metric = match kwargs.distance_method {
        DistanceMethod::Planar => {
            shared_crs(&fields)?;
            None
        }
        DistanceMethod::Geodesic => Some(geodesic_metric(&geodesic_crs(&fields)?)?),
    };
    let z_scale = included_z_scale(&fields, kwargs.distance_method, kwargs.include_z)?;
    let inputs = [
        with_z_scaled(&inputs[0], z_scale)?,
        with_z_scaled(&inputs[1], z_scale)?,
    ];
    match metric {
        None => measure(&Planar, &inputs, &kwargs),
        Some(metric) => measure(&*metric, &inputs, &kwargs),
    }
}

#[cfg(test)]
mod tests {
    //! What the Python suite cannot see: whether a metric was built again.

    use super::*;
    use crate::cache::CACHE_CAPACITY;

    #[test]
    fn a_thread_builds_the_metric_for_a_crs_once() {
        let first = geodesic_metric("EPSG:4326").unwrap();

        assert!(Rc::ptr_eq(&first, &geodesic_metric("EPSG:4326").unwrap()));
        assert!(!Rc::ptr_eq(&first, &geodesic_metric("EPSG:4289").unwrap()));
    }

    #[test]
    fn a_crs_that_fails_is_not_cached() {
        assert!(geodesic_metric("EPSG:4978").is_err());
        assert!(geodesic_metric("EPSG:4978").is_err());
    }

    #[test]
    fn the_cache_starts_over_rather_than_growing() {
        for zone in 1..=CACHE_CAPACITY + 1 {
            geodesic_metric(&format!("EPSG:{}", 32600 + zone)).unwrap();
        }

        assert!(METRICS.with(ThreadCache::len) <= CACHE_CAPACITY);
    }
}
