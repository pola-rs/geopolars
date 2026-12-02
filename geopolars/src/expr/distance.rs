//! How far apart two points are.
//! Implements the Python `distance`.
//! Also holds the [`geodesic_metric`] cache and [CheckedMethod], which `area` and `length` measure with too.

use std::fmt::Display;
use std::rc::Rc;

use geopolars_compute::native::{Bounds, DistanceMetric, Outside};
use geopolars_compute::proj::Transformation;
use geopolars_compute::{GeodesicMetric, OnRowError, Planar};
use geopolars_core::{
    checked_distances_to_one, checked_pairwise_distances, distances_to_one, pairwise_distances,
};
use geopolars_views::Kind;
use polars::prelude::*;
use polars_arrow::array::{Array, PrimitiveArray};
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::cache::{SharedCache, ThreadCache};
use crate::common_arguments::OnRowErrorDef;
use crate::geoarrow::crs::ExtensionMetadata;
use crate::geoarrow::{
    aligned_pairs, describe, ensure_same_crs_unless_bare, pairs_per_chunk, Pairing,
};
use crate::proj::{
    is_projected, low_distortion_region, GeodeticCrs, Measuring, Region, DISTORTION_TOLERANCE,
};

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

/// The `distance_method` of the Python `distance`, `length`, `area` and `centroid`,
/// which [resolve_distance_method] turns into a [MeasureOn] while the plan is built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DistanceMethod {
    /// On the plane in a projected CRS, and along the ellipsoid in any other.
    Auto,
    Planar,
    Geodesic,
}

impl DistanceMethod {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Planar => "planar",
            Self::Geodesic => "geodesic",
        }
    }
}

/// The `distortion` of the Python `distance`, `length`, `area` and `centroid`:
/// whether a measurement on the plane is checked against the region [low_distortion_region] finds,
/// and what becomes of a row that fails the check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Distortion {
    /// Fails the row, which goes to `on_row_error`.
    Error,
    /// Nulls the row, whatever `on_row_error` says.
    Null,
    Ignore,
}

impl Distortion {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Null => "null",
            Self::Ignore => "ignore",
        }
    }
}

/// Where a kernel measures, as [resolve_distance_method] resolved `distance_method` for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum MeasureOn {
    /// See [`Planar`], or [CheckedMethod] with a region to check against.
    Planar,
    /// See [`GeodesicMetric`].
    Geodesic,
}

/// What `distance_method` measures a geometry with, see [resolve_distance_method].
pub(crate) enum Resolved {
    /// The region to check against, only ever with [MeasureOn::Planar].
    Method(MeasureOn, Option<Bounds>),
    /// `distortion="error"` or `"null"` refuses to measure on the plane of this CRS:
    /// why, as the message of the error to raise.
    Refused(String),
}

/// What `method` measures a geometry with `metadata` with,
/// as described under `distance_method` and `distortion` on the Common arguments page.
/// `"auto"` measures on the plane of a projected CRS, and along the ellipsoid of any other.
/// Without a CRS, everything but `"geodesic"` measures on the plane, and there is nothing to check.
/// On the plane of a CRS, `distortion="error"` and `"null"` check against the region [low_distortion_region] finds,
/// unless what is `measuring` is kept everywhere, and refuses a CRS without such a region.
pub(crate) fn resolve_distance_method(
    method: DistanceMethod,
    distortion: Distortion,
    metadata: &ExtensionMetadata,
    measuring: Measuring,
) -> PolarsResult<Resolved> {
    if !metadata.declares_crs() {
        let on = match method {
            DistanceMethod::Geodesic => MeasureOn::Geodesic,
            DistanceMethod::Auto | DistanceMethod::Planar => MeasureOn::Planar,
        };
        return Ok(Resolved::Method(on, None));
    }
    let crs = metadata.crs()?;
    if method == DistanceMethod::Geodesic {
        return Ok(Resolved::Method(MeasureOn::Geodesic, None));
    }
    if distortion == Distortion::Ignore {
        let on = if method == DistanceMethod::Auto && !is_projected(crs)? {
            MeasureOn::Geodesic
        } else {
            MeasureOn::Planar
        };
        return Ok(Resolved::Method(on, None));
    }
    let crs_label = metadata.crs_label().unwrap_or(crs);
    // The region also tells whether the CRS is projected, and is cached, unlike [is_projected].
    let reason = match low_distortion_region(crs, measuring)? {
        Region::Unbounded => return Ok(Resolved::Method(MeasureOn::Planar, None)),
        Region::Within(region) => return Ok(Resolved::Method(MeasureOn::Planar, Some(region))),
        Region::NotProjected if method == DistanceMethod::Auto => {
            return Ok(Resolved::Method(MeasureOn::Geodesic, None))
        }
        Region::NotProjected => {
            "it is not projected, so its coordinates are not lengths on a plane".to_owned()
        }
        Region::NoAreaOfUse => {
            "PROJ knows no area of use for it to check the coordinates against".to_owned()
        }
        Region::Distorted => format!(
            "it distorts {measuring} by more than {}% everywhere in its area of use",
            measuring.tolerance() * 100.0
        ),
    };
    Ok(Resolved::Refused(format!(
        "`distance_method=\"{}\"` measures on the plane of {crs_label}, \
        which `distortion=\"{}\"` refuses, as {reason}; {INSTEAD_OF_CHECKING}",
        method.name(),
        distortion.name()
    )))
}

const INSTEAD_OF_CHECKING: &str =
    "pass `distance_method=\"geodesic\"` to measure along the ellipsoid, \
    or `distortion=\"ignore\"` to measure on the plane anyway";

/// `distortion="error"` or `"null"` on the plane of a projected CRS.
/// Each chunk is measured on the plane, and then checked.
/// A row fails if a coordinate lies outside the region where the plane measures within [Measuring::tolerance],
/// or, for [checking_pairs](Self::checking_pairs), if two points lie further apart than [max_planar_separation].
pub(crate) struct CheckedMethod {
    region: Bounds,
    max_separation: f64,
    /// What becomes of a row that fails the check.
    /// The rest of the measurement goes by the `on_row_error` the user passed.
    on_failed_check: OnRowError,
    measuring: Measuring,
    crs: String,
    crs_label: String,
}

impl CheckedMethod {
    /// Prepares the check for a geometry column `field` with a CRS.
    /// `region` is the one [resolve_distance_method] gave the Python side for that CRS while building the plan.
    pub(crate) fn new(
        region: Bounds,
        measuring: Measuring,
        field: &Field,
        distortion: Distortion,
        on_row_error: OnRowError,
    ) -> PolarsResult<Self> {
        let metadata = describe(field.dtype())?.metadata;
        let crs = metadata.crs()?;
        let on_failed_check = match distortion {
            Distortion::Null => OnRowError::Null,
            Distortion::Error | Distortion::Ignore => on_row_error,
        };
        Ok(Self {
            region,
            max_separation: f64::INFINITY,
            on_failed_check,
            measuring,
            crs: crs.to_owned(),
            crs_label: metadata.crs_label().unwrap_or(crs).to_owned(),
        })
    }

    /// Also checks that the two points of a distance lie close enough together.
    /// A line or a polygon is not checked like this:
    /// on the plane, it is measured along the straight edges it is drawn with,
    /// and those stay within the region.
    pub(crate) fn checking_pairs(self) -> PolarsResult<Self> {
        let max_separation = max_planar_separation(&self.crs, self.region)?;
        Ok(Self {
            max_separation,
            ..self
        })
    }

    /// Fails the rows of one chunk that `check` finds outside the region,
    /// as the [OnRowError] it is given says, with an error that names the CRS for the first one.
    pub(crate) fn check_chunk(
        &self,
        check: impl FnOnce(Bounds, OnRowError) -> PolarsResult<Result<PrimitiveArray<f64>, Outside>>,
    ) -> PolarsResult<PrimitiveArray<f64>> {
        check(self.region, self.on_failed_check)?.map_err(|outside| self.outside_error(outside))
    }

    fn distances(&self, pair: ChunkPair<'_>) -> PolarsResult<PrimitiveArray<f64>> {
        let max_separation = self.max_separation;
        // On the plane, nothing but the check can fail a row.
        self.check_chunk(|region, on_row_error| match pair {
            ChunkPair::Pairwise(a, b) => {
                checked_pairwise_distances(a, b, region, max_separation, on_row_error)
            }
            ChunkPair::ToOne { one, many } => {
                checked_distances_to_one(one, many, region, max_separation, on_row_error)
            }
        })
    }

    fn outside_error(&self, outside: Outside) -> PolarsError {
        let crs = &self.crs_label;
        let measuring = self.measuring;
        let problem = match outside {
            Outside::Pair((ax, ay), (bx, by)) => format!(
                "the points ({ax}, {ay}) and ({bx}, {by}) lie too far apart for {crs} \
                to measure the distance between them on its plane to within {}%",
                DISTORTION_TOLERANCE * 100.0
            ),
            Outside::Coordinate(x, y) => format!(
                "the coordinate ({x}, {y}) lies outside the region where {crs} measures {measuring} \
                on its plane to within {}%",
                measuring.tolerance() * 100.0
            ),
        };
        polars_err!(
            ComputeError: "{problem}; {INSTEAD_OF_CHECKING}. \
            Pass `distortion=\"null\"` to make such a row null instead"
        )
    }
}

static MAX_SEPARATIONS: SharedCache<String, f64> = SharedCache::new();

/// The points per axis of the region from which [max_planar_separation] tries pairs.
const SEPARATION_STARTS_PER_AXIS: usize = 9;

/// The directions, over half a turn, in which [max_planar_separation] tries pairs.
const SEPARATION_DIRECTIONS: usize = 8;

/// How often [max_planar_separation] halves the separation down from the diagonal of the region.
const SEPARATION_HALVINGS: usize = 12;

/// How often [max_planar_separation] bisects between the last separation that holds and the first that does not.
const SEPARATION_REFINE_STEPS: usize = 16;

/// How far apart two points within `region` of `crs` may lie
/// for their distance on its plane to stay within [DISTORTION_TOLERANCE] of the geodesic between them,
/// found by trying pairs from points across `region` in several directions.
/// Further apart, the geodesic can stray from the straight line between them on the plane,
/// or even run the other way round the world, across the antimeridian.
/// Infinite if every pair tried holds.
///
/// `region` must be the one for [Measuring::Distances].
/// The scale there is off by at most [Measuring::tolerance], which leaves every pair the rest of [DISTORTION_TOLERANCE] to stray,
/// so that the separation follows from how the geodesic strays, and not from how close the scale already is to the tolerance.
fn max_planar_separation(crs: &str, region: Bounds) -> PolarsResult<f64> {
    MAX_SEPARATIONS.with_or_build(
        crs,
        || max_planar_separation_uncached(crs, region),
        |&max_separation| Ok(max_separation),
    )
}

fn max_planar_separation_uncached(crs: &str, region: Bounds) -> PolarsResult<f64> {
    let metric = geodesic_metric(crs)?;
    let [xmin, ymin, xmax, ymax] = region;
    let steps = (SEPARATION_STARTS_PER_AXIS - 1) as f64;
    let starts: Vec<[f64; 2]> = (0..SEPARATION_STARTS_PER_AXIS)
        .flat_map(|i| {
            (0..SEPARATION_STARTS_PER_AXIS).map(move |j| {
                [
                    xmin + (xmax - xmin) * i as f64 / steps,
                    ymin + (ymax - ymin) * j as f64 / steps,
                ]
            })
        })
        .collect();
    let directions: Vec<[f64; 2]> = (0..SEPARATION_DIRECTIONS)
        .map(|k| {
            let angle = std::f64::consts::PI * k as f64 / SEPARATION_DIRECTIONS as f64;
            [angle.cos(), angle.sin()]
        })
        .collect();
    let is_within = |x: f64, y: f64| (xmin..=xmax).contains(&x) && (ymin..=ymax).contains(&y);
    // A pair that does not fit in the region is skipped, as its far point fails the region check anyway.
    // A pair PROJ cannot reproject fails.
    let holds_at = |separation: f64| {
        starts.iter().all(|&[x, y]| {
            directions.iter().all(|&[dx, dy]| {
                let [far_x, far_y] = [x + dx * separation, y + dy * separation];
                if !is_within(far_x, far_y) {
                    return true;
                }
                let (Ok(start), Ok(far)) = (
                    metric.vertex([x, y, 0.0]),
                    metric.vertex([far_x, far_y, 0.0]),
                ) else {
                    return false;
                };
                let geodesic = metric.segment::<false>(start, far);
                (separation / geodesic - 1.0).abs() <= DISTORTION_TOLERANCE
            })
        })
    };
    // Up from a short separation, assuming that a separation that holds also holds for every shorter one.
    // That need not be exact, as a pair whose far point leaves the region is skipped,
    // so the longest separations are tried with the fewest pairs.
    let diagonal = (xmax - xmin).hypot(ymax - ymin);
    let mut holds = 0.0;
    let mut fails = None;
    for halvings in (0..=SEPARATION_HALVINGS).rev() {
        let separation = diagonal / 2f64.powi(halvings as i32);
        if !holds_at(separation) {
            fails = Some(separation);
            break;
        }
        holds = separation;
    }
    let Some(mut fails) = fails else {
        return Ok(f64::INFINITY);
    };
    for _ in 0..SEPARATION_REFINE_STEPS {
        let middle = (holds + fails) / 2.0;
        if holds_at(middle) {
            holds = middle;
        } else {
            fails = middle;
        }
    }
    Ok(holds)
}

/// The keyword arguments of the Python `distance`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DistanceKwargs {
    pub(crate) distance_method: MeasureOn,
    /// To check against, see [CheckedMethod::new].
    pub(crate) region: Option<Bounds>,
    /// Only read with a `region`.
    pub(crate) distortion: Distortion,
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
    match kwargs.distance_method {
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
    match (kwargs.distance_method, kwargs.region) {
        (MeasureOn::Planar, None) => {
            shared_crs(&fields)?;
            measure(inputs, |pair| pair.distances(&Planar, on_row_error))
        }
        (MeasureOn::Geodesic, _) => {
            let metric = geodesic_metric(&geodesic_crs(&fields)?)?;
            measure(inputs, |pair| pair.distances(&*metric, on_row_error))
        }
        (MeasureOn::Planar, Some(region)) => {
            geodesic_crs(&fields)?;
            let checked = CheckedMethod::new(
                region,
                Measuring::Distances,
                &fields[0],
                kwargs.distortion,
                on_row_error,
            )?
            .checking_pairs()?;
            measure(inputs, |pair| checked.distances(pair))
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
