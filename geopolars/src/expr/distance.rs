//! How far apart two points are.
//! Implements the Python `distance`.
//! Also holds the [`geodesic_metric`] cache and [CheckedMethod], which `area` and `length` measure with too.

use std::fmt::Display;
use std::rc::Rc;

use geopolars_compute::native::{Bounds, DistanceMetric, OutsideRegion, RegionCheck};
use geopolars_compute::{GeodesicMetric, OnOutside, OnRowError, Planar};
use geopolars_core::{
    checked_distances_to_one, checked_pairwise_distances, distances_to_one, pairwise_distances,
};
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DistanceMethod {
    /// See [resolve_distance_method].
    Auto,
    /// On the plane, whatever the CRS.
    Planar,
    Geodesic,
}

/// The `DistortionCheck` of the Python `distance`, `length`, `area`, and `centroid`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct DistortionCheck {
    pub(crate) max_distortion: f64,
    pub(crate) on_distorted: OnOutside,
}

/// Where a kernel measures, as [resolve_distance_method] resolved `distance_method` for it.
/// The kernels take it as their `measure_on` kwarg.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum MeasureOn {
    /// See [`Planar`].
    Planar,
    /// See [`GeodesicMetric`].
    Geodesic,
    /// On the plane, checking every coordinate against `region`, see [CheckedMethod].
    Checked {
        region: Bounds,
        #[serde(with = "OnOutsideDef")]
        on_outside: OnOutside,
        max_distortion: f64,
    },
}

/// Resolves where `method` measures a geometry with `metadata`, and whether it checks the coordinates there.
/// It implements `distance_method` and `distortion` as the Common arguments page describes them.
pub(crate) fn resolve_distance_method(
    method: DistanceMethod,
    distortion: Option<DistortionCheck>,
    metadata: &ExtensionMetadata,
    measuring: Measuring,
) -> PolarsResult<MeasureOn> {
    if !metadata.declares_crs() {
        return Ok(match method {
            DistanceMethod::Geodesic => MeasureOn::Geodesic,
            DistanceMethod::Auto | DistanceMethod::Planar => MeasureOn::Planar,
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
        return Ok(MeasureOn::Geodesic);
    }
    let Some(check) = distortion else {
        return Ok(MeasureOn::Planar);
    };
    let crs = metadata.crs()?;
    // PROJ cannot take longitude/latitude into some CRSes, such as EPSG:3145,
    // which only the plane can measure then.
    let region = low_distortion_region(crs, measuring, check.max_distortion).map_err(|e| {
        polars_err!(
            ComputeError: "{e}, so `distortion` cannot find where {crs} measures {measuring} \
            on its plane to check against; pass `distortion=None` to measure on the plane unchecked"
        )
    })?;
    let tolerance = percentage(check.max_distortion);
    match region {
        // A geographic CRS measured on its plane is in degrees, so there is no distortion to check.
        Region::NotProjected | Region::Unbounded => Ok(MeasureOn::Planar),
        Region::Within { region } => Ok(MeasureOn::Checked {
            region,
            on_outside: check.on_distorted,
            max_distortion: check.max_distortion,
        }),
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

/// `fraction` in percent, rounded so that `0.007` reads `0.7` rather than `0.7000000000000001`.
fn percentage(fraction: f64) -> f64 {
    (fraction * 100.0 * 1e9).round() / 1e9
}

const INSTEAD_OF_CHECKING: &str =
    "pass `distance_method=\"geodesic\"` to measure along the ellipsoid, \
    or `distortion=None` to measure on the plane anyway";

/// Measures on the plane of a projected CRS, checking the coordinates against a `DistortionCheck`.
/// A row fails if a coordinate lies outside the region [low_distortion_region] finds within the area of use of the CRS.
pub(crate) struct CheckedMethod {
    check: RegionCheck,
    max_distortion: f64,
    measuring: Measuring,
    crs_label: String,
}

impl CheckedMethod {
    /// Prepares the check for a geometry column `field` with a CRS.
    /// `region`, `on_outside`, and `max_distortion` come from the [MeasureOn::Checked]
    /// that [resolve_distance_method] gave for that CRS while the plan was built.
    pub(crate) fn new(
        region: Bounds,
        on_outside: OnOutside,
        max_distortion: f64,
        measuring: Measuring,
        field: &Field,
    ) -> PolarsResult<Self> {
        let metadata = describe(field.dtype())?.metadata;
        let crs = metadata.crs()?;
        Ok(Self {
            check: RegionCheck { region, on_outside },
            max_distortion,
            measuring,
            crs_label: metadata.crs_label().unwrap_or(crs).to_owned(),
        })
    }

    /// Measures one chunk with `measure`, which fails the rows outside the region of the [RegionCheck] it gets.
    /// When that raises, the error names the CRS.
    pub(crate) fn check_chunk(
        &self,
        measure: impl FnOnce(RegionCheck) -> PolarsResult<Result<PrimitiveArray<f64>, OutsideRegion>>,
    ) -> PolarsResult<PrimitiveArray<f64>> {
        measure(self.check)?.map_err(|outside| self.check_chunk_outside_error(outside))
    }

    fn check_chunk_outside_error(&self, OutsideRegion { x, y }: OutsideRegion) -> PolarsError {
        let crs = &self.crs_label;
        let measuring = self.measuring;
        let tolerance = percentage(self.max_distortion);
        polars_err!(
            ComputeError: "the coordinate ({x}, {y}) lies outside the region {crs} is checked against, \
            the rectangle within its area of use where it measures {measuring} \
            on its plane to within {tolerance}%; {INSTEAD_OF_CHECKING}. \
            Pass `on_distorted=\"null\"` to its `geo.DistortionCheck` to make such a row null instead"
        )
    }

    fn distances(
        &self,
        pair: ChunkPair<'_>,
        on_row_error: OnRowError,
    ) -> PolarsResult<PrimitiveArray<f64>> {
        self.check_chunk(|check| match pair {
            ChunkPair::Pairwise(a, b) => checked_pairwise_distances(a, b, on_row_error, check),
            ChunkPair::ToOne { one, many } => {
                checked_distances_to_one(one, many, on_row_error, check)
            }
        })
    }
}

/// The keyword arguments of the Python `distance`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DistanceKwargs {
    pub(crate) measure_on: MeasureOn,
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
        MeasureOn::Planar | MeasureOn::Checked { .. } => {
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
        metric: &impl DistanceMetric<Error: Display>,
        on_row_error: OnRowError,
    ) -> PolarsResult<PrimitiveArray<f64>> {
        match *self {
            ChunkPair::Pairwise(a, b) => pairwise_distances(a, b, metric, on_row_error),
            ChunkPair::ToOne { one, many } => distances_to_one(one, many, metric, on_row_error),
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
            measure(inputs, |pair| pair.distances(&Planar, on_row_error))
        }
        MeasureOn::Geodesic => {
            let metric = geodesic_metric(&geodesic_crs(&fields)?)?;
            measure(inputs, |pair| pair.distances(&*metric, on_row_error))
        }
        MeasureOn::Checked {
            region,
            on_outside,
            max_distortion,
        } => {
            shared_crs(&fields)?;
            let checked = CheckedMethod::new(
                region,
                on_outside,
                max_distortion,
                Measuring::Lengths,
                &fields[0],
            )?;
            measure(inputs, |pair| checked.distances(pair, on_row_error))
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
