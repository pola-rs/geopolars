//! How far apart two points are.
//! Implements the Python `distance`.
//! Also holds the [`geodesic_metric`] cache and [CheckedMethod], which `area` and `length` measure with too.

use std::fmt::Display;
use std::rc::Rc;

use geopolars_compute::native::{Bounds, CheckedPlanar, DistanceMetric};
use geopolars_compute::proj::Transformation;
use geopolars_compute::{GeodesicMetric, Planar};
use geopolars_core::{distances_to_one, pairwise_distances};
use geopolars_views::Kind;
use polars::prelude::*;
use polars_arrow::array::{Array, PrimitiveArray};
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::cache::ThreadCache;
use crate::geoarrow::{
    aligned_pairs, describe, ensure_same_crs_unless_bare, pairs_per_chunk, Pairing,
};
use crate::proj::{GeodeticCrs, Measuring, DISTORTION_TOLERANCE};

thread_local! {
    /// Per thread, because a [`Transformation`] can't be shared between threads.
    static METRICS: ThreadCache<String, GeodesicMetric> = ThreadCache::default();
}

/// Populates or gets the metric for `crs` from the cache.
///
/// `crs` is anything PROJ accepts, as [`ExtensionMetadata::crs`](crate::geoarrow::crs::ExtensionMetadata::crs) gives it.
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
    geodesic_metric(geo.metadata.crs()?)
}

fn build(crs: &str) -> PolarsResult<GeodesicMetric> {
    let geodetic = GeodeticCrs::of(crs)?;
    let to_lonlat = Transformation::new(crs, &geodetic.definition).map_err(
        |e| polars_err!(ComputeError: "cannot measure along the ellipsoid in {crs}: {e}"),
    )?;
    Ok(GeodesicMetric::new(
        to_lonlat,
        geodetic.semi_major,
        geodetic.flattening,
    ))
}

/// The `distance_method` of the Python `distance`, `length`, and `area`.
/// The Python side resolves `"strict"` and `"adaptive"` to `"planar"` or `"geodesic"`
/// for a CRS that needs no check, so only a projected CRS gets here with them.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum DistanceMethod {
    /// See [`Planar`].
    Planar,
    /// See [`GeodesicMetric`].
    Geodesic,
    /// See [CheckedMethod].
    Strict,
    /// See [CheckedMethod].
    Adaptive,
}

/// `distance_method="strict"` or `"adaptive"` for a column in a projected CRS.
/// Each chunk is measured on the plane, unless a coordinate of the chunk lies outside the region
/// where the plane measures within [DISTORTION_TOLERANCE].
/// `"strict"` then raises, and `"adaptive"` measures that chunk along the ellipsoid instead.
pub(crate) struct CheckedMethod {
    adaptive: bool,
    region: Bounds,
    measuring: Measuring,
    crs: String,
    crs_label: String,
}

impl CheckedMethod {
    /// Prepares `method`, which must be `Strict` or `Adaptive`, for a geometry column `field` with a CRS.
    /// `region` is the one the Python side looked up for that CRS while building the plan.
    pub(crate) fn new(
        method: DistanceMethod,
        region: Option<Bounds>,
        measuring: Measuring,
        field: &Field,
    ) -> PolarsResult<Self> {
        let region = region.ok_or_else(|| {
            polars_err!(ComputeError: "`distance_method={method:?}` needs the region to check against")
        })?;
        let metadata = describe(field.dtype())?.metadata;
        let crs = metadata.crs()?;
        Ok(Self {
            adaptive: matches!(method, DistanceMethod::Adaptive),
            region,
            measuring,
            crs: crs.to_owned(),
            crs_label: metadata.crs_label().unwrap_or(crs).to_owned(),
        })
    }

    /// Measures one chunk with `planar`, or with `geodesic` where [CheckedMethod] says.
    /// `"strict"` measures the chunk again with `locating` to name the coordinate in its error.
    pub(crate) fn measure_chunk<A>(
        &self,
        planar: impl FnOnce(&CheckedPlanar<false>) -> PolarsResult<A>,
        locating: impl FnOnce(&CheckedPlanar<true>) -> PolarsResult<A>,
        geodesic: impl FnOnce(&GeodesicMetric) -> PolarsResult<A>,
    ) -> PolarsResult<A> {
        let checked = CheckedPlanar::new(self.region);
        let measured = planar(&checked)?;
        if !checked.is_any_outside() {
            return Ok(measured);
        }
        if self.adaptive {
            return geodesic(&*geodesic_metric(&self.crs)?);
        }
        let located = CheckedPlanar::new(self.region);
        locating(&located)?;
        let coordinate = match located.first_outside() {
            Some((x, y)) => format!("the coordinate ({x}, {y})"),
            None => "a coordinate".to_owned(),
        };
        let measuring = match self.measuring {
            Measuring::Lengths => "lengths",
            Measuring::Areas => "areas",
        };
        polars_bail!(
            ComputeError: "{coordinate} lies outside the region where {} measures {measuring} \
            on its plane to within {}%, or outside its area of use; \
            pass `distance_method=\"adaptive\"` to measure such chunks along the ellipsoid instead, \
            `\"geodesic\"` to measure everything along it, or `\"planar\"` to measure on the plane anyway",
            self.crs_label, DISTORTION_TOLERANCE * 100.0
        )
    }
}

/// The keyword arguments of the Python `distance`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DistanceKwargs {
    pub(crate) distance_method: DistanceMethod,
    /// Only for `"strict"` and `"adaptive"`, see [CheckedMethod::new].
    pub(crate) region: Option<Bounds>,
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
    match kwargs.distance_method {
        DistanceMethod::Planar | DistanceMethod::Strict => {
            shared_crs(input_fields)?;
        }
        DistanceMethod::Geodesic | DistanceMethod::Adaptive => {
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
    ) -> PolarsResult<PrimitiveArray<f64>> {
        match *self {
            ChunkPair::Pairwise(a, b) => pairwise_distances(a, b, metric),
            ChunkPair::ToOne { one, many } => distances_to_one(one, many, metric),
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
    match kwargs.distance_method {
        DistanceMethod::Planar => {
            shared_crs(&fields)?;
            measure(inputs, |pair| pair.distances(&Planar))
        }
        DistanceMethod::Geodesic => {
            let metric = geodesic_metric(&geodesic_crs(&fields)?)?;
            measure(inputs, |pair| pair.distances(&*metric))
        }
        DistanceMethod::Strict | DistanceMethod::Adaptive => {
            geodesic_crs(&fields)?;
            let checked = CheckedMethod::new(
                kwargs.distance_method,
                kwargs.region,
                Measuring::Lengths,
                &fields[0],
            )?;
            measure(inputs, |pair| {
                checked.measure_chunk(
                    |planar| pair.distances(planar),
                    |locating| pair.distances(locating),
                    |geodesic| pair.distances(geodesic),
                )
            })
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
