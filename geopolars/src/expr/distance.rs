//! How far apart two points are.
//! Implements the Python `distance`.
//! Also holds the [`geodesic_metric`] cache, [MeasureOn] and [distortion_check], which `area` and `length` measure with too.

use std::rc::Rc;

use geopolars_compute::native::{Bounds, BoundsCheck, DistanceMetric};
use geopolars_compute::utils::percentage;
use geopolars_compute::{GeoComputeError, GeodesicMetric, OnOutside, OnRowError, Planar};
use geopolars_core::{distances_to_one, pairwise_distances};
use geopolars_views::Kind;
use polars::prelude::*;
use polars_arrow::array::{Array, PrimitiveArray};
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::cache::ThreadCache;
use crate::common_arguments::{OnOutsideDef, OnRowErrorDef};
use crate::geoarrow::crs::ExtensionMetadata;
use crate::geoarrow::{
    aligned_pairs, describe, ensure_same_crs_unless_bare, pairs_per_chunk, Pairing,
};
use crate::proj::{build_geodesic_metric, is_projected, low_distortion_region, Measuring, Region};

thread_local! {
    /// Per thread, because a [`Transformation`](geopolars_compute::proj::Transformation) can't be shared between threads.
    static METRICS: ThreadCache<String, GeodesicMetric> = ThreadCache::default();
}

/// Populates or gets the metric for `crs` from the cache.
///
/// `crs` is anything PROJ accepts, as [`ExtensionMetadata::crs`](crate::geoarrow::crs::ExtensionMetadata::crs) gives it.
pub fn geodesic_metric(crs: &str) -> PolarsResult<Rc<GeodesicMetric>> {
    METRICS.with(|metrics| metrics.get_or_build(crs, || build_geodesic_metric(crs)))
}

/// The [`geodesic_metric`] for the CRS a geometry `field` declares.
/// A field that declares no CRS is refused, as there is no ellipsoid to measure on.
pub(crate) fn geodesic_metric_of(field: &Field) -> PolarsResult<Rc<GeodesicMetric>> {
    let geo = describe(field.dtype())?;
    polars_ensure!(
        geo.metadata.declares_crs(),
        SchemaMismatch: "the geometry declares no CRS, so there is no ellipsoid to measure on"
    );
    geodesic_metric(geo.metadata.crs()?)
}

/// The `distance_method` of the Python `distance`, `length`, `area`, and `centroid`,
/// which [resolve_distance_method] turns into a [MeasureOn] while the plan is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum DistanceMethod {
    /// See [resolve_distance_method].
    Auto,
    /// On the plane, whatever the CRS.
    Planar,
    Geodesic,
}

/// The `distortion` of the Python `distance`, `length`, `area`, and `centroid`.
/// Mirrors the Python `DistortionCheck`.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DistortionCheck {
    pub(crate) max_distortion: f64,
    #[serde(with = "OnOutsideDef")]
    pub(crate) on_distorted: OnOutside,
}

/// Where a kernel measures, as [resolve_distance_method] resolved `distance_method` for it.
/// The kernels take it as their `measure_on` kwarg.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum MeasureOn {
    /// See [`Planar`].
    Planar,
    /// See [`GeodesicMetric`].
    Geodesic,
}

/// Resolves where `method` measures a geometry with `metadata`,
/// and the region a [DistortionCheck] with `max_distortion` checks the coordinates against there.
/// The region is `None` where nothing is checked.
/// It implements `distance_method` and `distortion` as the Common arguments page describes them.
pub(crate) fn resolve_distance_method(
    method: DistanceMethod,
    max_distortion: Option<f64>,
    metadata: &ExtensionMetadata,
    measuring: Measuring,
) -> PolarsResult<(MeasureOn, Option<Bounds>)> {
    if !metadata.declares_crs() {
        return Ok(match method {
            DistanceMethod::Geodesic => (MeasureOn::Geodesic, None),
            DistanceMethod::Auto | DistanceMethod::Planar => (MeasureOn::Planar, None),
        });
    }
    let on_plane = match method {
        DistanceMethod::Geodesic => false,
        DistanceMethod::Planar => true,
        // A CRS that is not on longitude/latitude, such as a geocentric one,
        // goes geodesic too, which refuses it while the plan is built.
        DistanceMethod::Auto => is_projected(metadata.crs()?)?,
    };
    if !on_plane {
        return Ok((MeasureOn::Geodesic, None));
    }
    let Some(max_distortion) = max_distortion else {
        return Ok((MeasureOn::Planar, None));
    };
    let crs = metadata.crs()?;
    // PROJ cannot take longitude/latitude into some CRSes, such as EPSG:3145,
    // which only the plane can measure then.
    let region = low_distortion_region(crs, measuring, max_distortion).map_err(|e| {
        polars_err!(
            ComputeError: "{e}, so `distortion` cannot find where {crs} measures {measuring} \
            on its plane to check against; pass `distortion=None` to measure on the plane unchecked"
        )
    })?;
    let tolerance = percentage(max_distortion);
    match region {
        // A geographic CRS measured on its plane is in degrees, so there is no distortion to check.
        Region::NotProjected | Region::Unbounded => Ok((MeasureOn::Planar, None)),
        Region::Within { region } => Ok((MeasureOn::Planar, Some(region))),
        Region::NoAreaOfUse => polars_bail!(
            ComputeError: "{crs} has no area of use, so `distortion` has nothing to check {measuring} \
            on its plane against; pass `distortion=None` to measure on the plane unchecked, \
            or `distance_method=\"geodesic\"` to measure along the ellipsoid"
        ),
        Region::Distorted => polars_bail!(
            ComputeError: "{crs} measures {measuring} on its plane to within {tolerance}% \
            nowhere in its area of use; pass a larger `max_distortion` to \
            `geo.DistortionCheck`, `distortion=None` to measure on the plane unchecked, \
            or `distance_method=\"geodesic\"` to measure along the ellipsoid"
        ),
    }
}

/// The check a kernel measuring on the plane runs for `distortion`,
/// against the `region` [resolve_distance_method] found for it.
/// `None` if it runs none.
pub(crate) fn distortion_check(
    distortion: Option<DistortionCheck>,
    region: Option<Bounds>,
) -> Option<BoundsCheck> {
    let (check, region) = distortion.zip(region)?;
    Some(BoundsCheck::low_distortion(
        region,
        check.on_distorted,
        check.max_distortion,
    ))
}

/// The keyword arguments of the Python `distance`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DistanceKwargs {
    pub(crate) measure_on: MeasureOn,
    /// The `DistortionCheck` the Python side passed as `distortion`.
    pub(crate) distortion: Option<DistortionCheck>,
    /// The region `distortion` checks against, looked up at plan time.
    pub(crate) distortion_region: Option<Bounds>,
    #[serde(with = "OnRowErrorDef")]
    pub(crate) on_row_error: OnRowError,
    // TODO: flag which allows automatically re-projecting points if they are in a different CRS.
    // Should be false by default (which raises plan-time error)
}

/// The CRS two point columns share, or `None` if neither declares one. Type operation only.
///
/// Distances between points in different CRSs would have to pick one of them,
/// so they are refused rather than silently reprojected.
fn shared_crs(fields: &[Field]) -> PolarsResult<Option<String>> {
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
    Ok(a.declares_crs()
        .then(|| a.crs())
        .transpose()?
        .map(str::to_owned))
}

/// The CRS to measure along the ellipsoid of. Type operation only.
fn geodesic_crs(fields: &[Field]) -> PolarsResult<String> {
    shared_crs(fields)?.ok_or_else(|| {
        polars_err!(
            SchemaMismatch: "neither point declares a CRS, so there is no ellipsoid to measure on"
        )
    })
}

fn kernel_output_type_distance(
    input_fields: &[Field],
    kwargs: DistanceKwargs,
) -> PolarsResult<Field> {
    match kwargs.measure_on {
        MeasureOn::Planar => {
            shared_crs(input_fields)?;
        }
        MeasureOn::Geodesic => {
            // So a CRS PROJ cannot measure in fails while the plan is built.
            geodesic_metric(&geodesic_crs(input_fields)?)?;
        }
    }
    Ok(Field::new(
        input_fields[0].name().clone(),
        DataType::Float64,
    ))
}

/// Two chunks of points to measure the distances between, see [Pairing].
enum ChunkPair<'a> {
    Pairwise(&'a dyn Array, &'a dyn Array),
    ToOne {
        one: &'a dyn Array,
        many: &'a dyn Array,
    },
}

impl ChunkPair<'_> {
    fn distances(
        &self,
        metric: &impl DistanceMetric<Error: Into<GeoComputeError>>,
        on_row_error: OnRowError,
        check: Option<BoundsCheck>,
    ) -> PolarsResult<PrimitiveArray<f64>> {
        match *self {
            ChunkPair::Pairwise(a, b) => pairwise_distances(a, b, metric, on_row_error, check),
            ChunkPair::ToOne { one, many } => {
                distances_to_one(one, many, metric, on_row_error, check)
            }
        }
    }
}

/// Measures the distance between the points of `inputs[0]` and `inputs[1]`,
/// a pair of chunks at a time.
fn measure(
    inputs: &[Series],
    distances: impl Fn(ChunkPair<'_>) -> PolarsResult<PrimitiveArray<f64>>,
) -> PolarsResult<Series> {
    let pairs = aligned_pairs(&inputs[0], &inputs[1])?;
    let name = inputs[0].name().clone();
    pairs_per_chunk(name, pairs, &DataType::Float64, |a, b, pairing| {
        let pair = match pairing {
            Pairing::Pairwise => ChunkPair::Pairwise(a, b),
            // Distance goes both ways, so it does not matter which side `one` came from.
            Pairing::OneAgainstMany => ChunkPair::ToOne { one: a, many: b },
            Pairing::ManyAgainstOne => ChunkPair::ToOne { one: b, many: a },
        };
        Ok(distances(pair)?.boxed())
    })
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_distance)]
fn distance(inputs: &[Series], kwargs: DistanceKwargs) -> PolarsResult<Series> {
    let fields = [
        inputs[0].field().into_owned(),
        inputs[1].field().into_owned(),
    ];
    let on_row_error = kwargs.on_row_error;
    match kwargs.measure_on {
        MeasureOn::Planar => {
            shared_crs(&fields)?;
            let check = distortion_check(kwargs.distortion, kwargs.distortion_region);
            measure(inputs, |pair| pair.distances(&Planar, on_row_error, check))
        }
        MeasureOn::Geodesic => {
            let metric = geodesic_metric(&geodesic_crs(&fields)?)?;
            measure(inputs, |pair| pair.distances(&*metric, on_row_error, None))
        }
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
