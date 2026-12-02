//! Where a projected CRS measures closely enough on its plane,
//! which decides whether `distance_method="auto"` measures on it,
//! where `distortion="error"` and `"null"` let a measurement on the plane through,
//! and how far apart two points there may lie ([max_planar_separation]).

use std::ffi::CString;
use std::fmt;
use std::ptr;

use geopolars_compute::native::DistanceMetric;
use polars::prelude::*;
use proj_sys::{
    proj_create, proj_factors, proj_get_prime_meridian, proj_log_level,
    proj_prime_meridian_get_parameters, proj_trans, PJ_COORD, PJ_DIRECTION_PJ_INV,
    PJ_LOG_LEVEL_PJ_LOG_NONE, PJ_LP,
};

use super::{build_geodesic_metric, is_equal_area, Context, Object};
use crate::cache::SharedCache;

/// The largest relative error the plane may make in a short length, or in a small area.
/// UTM zones stay below 0.1%, but wide conformal grids come close (SWEREF99 TM reaches 0.38%, NZTM 0.42%).
pub const DISTORTION_TOLERANCE: f64 = 0.005;

/// The part of [DISTORTION_TOLERANCE] that [Measuring::Distances] keeps back
/// for the geodesic between two points straying from the straight line between them on the plane.
/// Without it, two points where the scale is already at the tolerance could not stray at all.
pub const STRAY_TOLERANCE: f64 = 0.001;

/// The share of its area of use that a CRS must measure within [Measuring::tolerance]
/// for `distance_method="auto"` to measure on its plane, see [Region::Within].
/// It lies in the wide gap between the CRSes made for measuring,
/// of which Lambert-93 keeps the least for areas (0.84),
/// and the rest, of which CONUS Albers keeps the most for distances (0.24).
/// The rest includes polar and conic CRSes, whose accurate part a rectangle fits badly.
pub const MIN_ACCURATE_SHARE: f64 = 0.5;

const SAMPLES_PER_AXIS: usize = 41;

/// How often an edge of the region is halved towards the first distorted sample beyond it.
const REFINE_STEPS: usize = 20;

/// What the plane has to keep close to the ellipsoid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Measuring {
    Lengths,
    /// Lengths, measured between two separate points rather than along a line, see [STRAY_TOLERANCE].
    Distances,
    Areas,
}

impl Measuring {
    /// The largest relative error the plane may make in what is measured, at any point of the region.
    pub fn tolerance(self) -> f64 {
        match self {
            Self::Distances => DISTORTION_TOLERANCE - STRAY_TOLERANCE,
            Self::Lengths | Self::Areas => DISTORTION_TOLERANCE,
        }
    }
}

impl fmt::Display for Measuring {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Lengths => "lengths",
            Self::Distances => "distances",
            Self::Areas => "areas",
        })
    }
}

/// Where a CRS measures within [Measuring::tolerance] on its plane, see [low_distortion_region].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Region {
    NotProjected,
    NoAreaOfUse,
    /// Distorted beyond the tolerance everywhere in its area of use.
    Distorted,
    /// Everywhere, as for areas in an equal-area CRS.
    Unbounded,
    Within {
        /// `[xmin, ymin, xmax, ymax]` in the normalised `x` and `y` of the CRS.
        region: [f64; 4],
        /// The share of the samples over the bounds of the area of use at which the plane is within the tolerance,
        /// whether they lie in `region` or not.
        accurate_share: f64,
    },
}

static LENGTH_REGIONS: SharedCache<String, Region> = SharedCache::new();
static DISTANCE_REGIONS: SharedCache<String, Region> = SharedCache::new();
static AREA_REGIONS: SharedCache<String, Region> = SharedCache::new();

/// The largest rectangle within the bounds of the area of use of `crs` on its plane
/// in which its plane measures within [Measuring::tolerance].
/// A CRS without an area of use of its own takes one as the Python `fix_out_of_bounds` describes
/// under `crs_bounds="area_of_use"`.
///
/// `crs` is anything PROJ accepts.
pub fn low_distortion_region(crs: &str, measuring: Measuring) -> PolarsResult<Region> {
    let regions = match measuring {
        Measuring::Lengths => &LENGTH_REGIONS,
        Measuring::Distances => &DISTANCE_REGIONS,
        Measuring::Areas => &AREA_REGIONS,
    };
    regions.with_or_build(
        crs,
        || low_distortion_region_uncached(crs, measuring),
        |&region| Ok(region),
    )
}

fn low_distortion_region_uncached(crs: &str, measuring: Measuring) -> PolarsResult<Region> {
    let ctx = Context::new()?;
    let c_crs = CString::new(crs)
        .map_err(|_| polars_err!(ComputeError: "a CRS cannot contain a NUL byte: {crs:?}"))?;

    // SAFETY: as in `GeodeticCrs::of`.
    unsafe {
        let parsed = ctx.object(proj_create(ctx.0, c_crs.as_ptr()), crs)?;
        let horizontal = ctx.horizontal(&parsed, crs)?;
        if !horizontal.is_projected() {
            return Ok(Region::NotProjected);
        }
        if measuring == Measuring::Areas && is_equal_area(crs)? {
            return Ok(Region::Unbounded);
        }
        let Some(area) = ctx.area_of_use_degrees(&parsed, crs)? else {
            return Ok(Region::NoAreaOfUse);
        };
        let from_lonlat = ctx.transformation_from_lonlat(&parsed, crs)?;
        let extent = ctx.bounds_from_lonlat(&from_lonlat, area, crs)?;
        // `proj_factors` takes longitudes from the prime meridian of the CRS (17°40' west for Ferro),
        // and `from_lonlat` gives them from Greenwich.
        let prime_meridian =
            low_distortion_region_uncached_prime_meridian_radians(&ctx, horizontal.crs(), crs)?;

        // PROJ logs a point it fails on to stderr.
        // That is only noise here, as such a point already counts as distorting.
        proj_log_level(ctx.0, PJ_LOG_LEVEL_PJ_LOG_NONE);
        let is_close = |x: f64, y: f64| {
            let lonlat = proj_trans(
                from_lonlat.0,
                PJ_DIRECTION_PJ_INV,
                PJ_COORD {
                    v: [x, y, 0.0, 0.0],
                },
            );
            let [lon, lat, ..] = lonlat.v;
            if !(lon.is_finite() && lat.is_finite()) {
                return false;
            }
            let lp = PJ_LP {
                lam: lon.to_radians() - prime_meridian,
                phi: lat.to_radians(),
            };
            let factors = proj_factors(horizontal.crs().0, PJ_COORD { lp });
            // A failed point gives all zeros, so it never passes.
            let error = match measuring {
                // The Tissot semi-axes are the largest and smallest scale at this point,
                // so a short length in any direction is off by at most this much.
                Measuring::Lengths | Measuring::Distances => f64::max(
                    factors.tissot_semimajor - 1.0,
                    1.0 - factors.tissot_semiminor,
                ),
                Measuring::Areas => (factors.areal_scale - 1.0).abs(),
            };
            error <= measuring.tolerance()
        };
        Ok(match largest_close_region(extent, is_close) {
            Some((region, accurate_share)) => Region::Within {
                region,
                accurate_share,
            },
            None => Region::Distorted,
        })
    }
}

/// # Safety
/// `crs` must be a CRS created in `ctx`.
unsafe fn low_distortion_region_uncached_prime_meridian_radians(
    ctx: &Context,
    crs: &Object<'_>,
    name: &str,
) -> PolarsResult<f64> {
    let prime_meridian = ctx.object(proj_get_prime_meridian(ctx.0, crs.0), name)?;
    let (mut longitude, mut to_radians) = (0.0, 0.0);
    let ok = proj_prime_meridian_get_parameters(
        ctx.0,
        prime_meridian.0,
        &mut longitude,
        &mut to_radians,
        ptr::null_mut(),
    );
    if ok == 0 {
        return Err(ctx.error(name));
    }
    Ok(longitude * to_radians)
}

/// The largest rectangle within `extent` in which `is_close` holds at every sample,
/// as `[xmin, ymin, xmax, ymax]`, with the share of all samples at which it holds.
/// `None` if it holds at no sample.
fn largest_close_region(
    extent: [f64; 4],
    is_close: impl Fn(f64, f64) -> bool,
) -> Option<([f64; 4], f64)> {
    let [xmin, ymin, xmax, ymax] = extent;
    let xs = samples_between(xmin, xmax);
    let ys = samples_between(ymin, ymax);
    let close: Vec<Vec<bool>> = xs
        .iter()
        .map(|&x| ys.iter().map(|&y| is_close(x, y)).collect())
        .collect();
    let close_samples = close.iter().flatten().filter(|&&close| close).count();
    let accurate_share = close_samples as f64 / (SAMPLES_PER_AXIS * SAMPLES_PER_AXIS) as f64;
    let [i0, j0, i1, j1] = largest_close_region_in_samples(&close)?;
    // The grid can be far coarser than the region, such as the band of about 1300 km around the equator
    // of World Mercator between samples 850 km apart.
    // Each edge with a sample beyond it is therefore moved outwards,
    // halfway towards that sample at a time, as long as `is_close` holds along the whole edge.
    let mut region = [xs[i0], ys[j0], xs[i1], ys[j1]];
    let last = SAMPLES_PER_AXIS - 1;
    let beyond = [
        (i0 > 0).then(|| xs[i0 - 1]),
        (j0 > 0).then(|| ys[j0 - 1]),
        (i1 < last).then(|| xs[i1 + 1]),
        (j1 < last).then(|| ys[j1 + 1]),
    ];
    for (edge, beyond) in beyond.into_iter().enumerate() {
        if let Some(mut distorted) = beyond {
            let mut close = region[edge];
            for _ in 0..REFINE_STEPS {
                let middle = (close + distorted) / 2.0;
                let mut moved = region;
                moved[edge] = middle;
                if is_edge_close(&moved, edge, &is_close) {
                    close = middle;
                } else {
                    distorted = middle;
                }
            }
            region[edge] = close;
        }
    }
    Some((region, accurate_share))
}

fn samples_between(from: f64, to: f64) -> Vec<f64> {
    let steps = (SAMPLES_PER_AXIS - 1) as f64;
    (0..SAMPLES_PER_AXIS)
        .map(|i| from + (to - from) * i as f64 / steps)
        .collect()
}

/// Whether `is_close` holds along edge `edge` of `region`, which indexes `[xmin, ymin, xmax, ymax]`.
fn is_edge_close(region: &[f64; 4], edge: usize, is_close: impl Fn(f64, f64) -> bool) -> bool {
    let [xmin, ymin, xmax, ymax] = *region;
    if edge.is_multiple_of(2) {
        samples_between(ymin, ymax)
            .into_iter()
            .all(|y| is_close(region[edge], y))
    } else {
        samples_between(xmin, xmax)
            .into_iter()
            .all(|x| is_close(x, region[edge]))
    }
}

/// [largest_close_region] on the grid `close[i][j]`, as `[i0, j0, i1, j1]`, ends included.
/// The largest is the one with the most samples.
fn largest_close_region_in_samples(close: &[Vec<bool>]) -> Option<[usize; 4]> {
    let n = close.len();
    let mut best = None;
    let mut best_samples = 0;
    for j0 in 0..n {
        // Whether every sample of column `i` from `j0` up to `j1` is close.
        let mut columns = vec![true; n];
        for j1 in j0..n {
            for (column, close) in columns.iter_mut().zip(close) {
                *column &= close[j1];
            }
            let mut i0 = 0;
            for (i, &column) in columns.iter().enumerate() {
                if !column {
                    i0 = i + 1;
                    continue;
                }
                let samples = (i - i0 + 1) * (j1 - j0 + 1);
                if samples > best_samples {
                    best = Some([i0, j0, i, j1]);
                    best_samples = samples;
                }
            }
        }
    }
    best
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

/// How far apart two points within the [Measuring::Distances] region of `crs` may lie
/// for their distance on its plane to stay within [DISTORTION_TOLERANCE] of the geodesic between them,
/// found by trying pairs from points across that region in several directions.
/// Further apart, the geodesic can stray from the straight line between them on the plane,
/// or even run the other way round the world, across the antimeridian.
/// Infinite if every pair tried holds.
///
/// The scale in that region is off by at most [Measuring::tolerance], which leaves every pair the rest of [DISTORTION_TOLERANCE] to stray,
/// so that the separation follows from how the geodesic strays, and not from how close the scale already is to the tolerance.
///
/// `crs` is anything PROJ accepts.
pub fn max_planar_separation(crs: &str) -> PolarsResult<f64> {
    MAX_SEPARATIONS.with_or_build(
        crs,
        || match low_distortion_region(crs, Measuring::Distances)? {
            Region::Within { region, .. } => max_planar_separation_uncached(crs, region),
            // `distance` only checks pairs with a region, which `low_distortion_region` gave it.
            other => polars_bail!(
                ComputeError: "cannot check distances on the plane of {crs}, which has no region for them: {other:?}"
            ),
        },
        |&max_separation| Ok(max_separation),
    )
}

fn max_planar_separation_uncached(crs: &str, region: [f64; 4]) -> PolarsResult<f64> {
    let metric = build_geodesic_metric(crs)?;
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

#[cfg(test)]
mod tests {
    //! What the Python suite cannot see: the shape of the region.

    use super::*;

    fn region(crs: &str, measuring: Measuring) -> [f64; 4] {
        match low_distortion_region(crs, measuring).unwrap() {
            Region::Within { region, .. } => region,
            other => panic!("{crs}: {other:?}"),
        }
    }

    #[test]
    fn the_region_is_the_largest_close_rectangle() {
        // Close within the disc of radius 1 around the origin.
        let within_disc = |x: f64, y: f64| x * x + y * y <= 1.0;

        let ([xmin, ymin, xmax, ymax], _) =
            largest_close_region([-2.0, -2.0, 2.0, 2.0], within_disc).unwrap();

        // A square inscribed in the disc reaches about 0.707 out.
        for bound in [-xmin, -ymin, xmax, ymax] {
            assert!((0.6..=0.75).contains(&bound), "{bound}");
        }
    }

    #[test]
    fn a_band_is_refined_beyond_the_samples() {
        // Close only within 0.1 of y=0, far less than the 1.0 between two samples.
        let band = |_x: f64, y: f64| y.abs() <= 0.1;

        let (region, _) = largest_close_region([-20.0, -20.0, 20.0, 20.0], band).unwrap();

        assert_eq!([region[0], region[2]], [-20.0, 20.0]);
        assert!((region[1] + 0.1).abs() < 1e-4, "{region:?}");
        assert!((region[3] - 0.1).abs() < 1e-4, "{region:?}");
    }

    #[test]
    fn a_region_need_not_hold_the_centre() {
        let right_half = |x: f64, _y: f64| x >= 0.5;

        let (region, _) = largest_close_region([-1.0, -1.0, 1.0, 1.0], right_half).unwrap();

        assert!((region[0] - 0.5).abs() < 1e-4, "{region:?}");
        assert_eq!(&region[1..], &[-1.0, 1.0, 1.0]);
    }

    #[test]
    fn the_share_counts_every_close_sample_also_outside_the_region() {
        // Close in the columns of samples from x=0.5 to x=1.0, 11 of the 41, and in the one at x=-1.0.
        let two_strips = |x: f64, _y: f64| x >= 0.5 || x == -1.0;

        let (_, share) = largest_close_region([-1.0, -1.0, 1.0, 1.0], two_strips).unwrap();

        assert!((share - 12.0 / 41.0).abs() < 1e-12, "{share}");
    }

    #[test]
    fn there_is_no_region_where_nothing_is_close() {
        assert_eq!(
            largest_close_region([-1.0, -1.0, 1.0, 1.0], |_, _| false),
            None
        );
    }

    #[test]
    fn a_utm_zone_keeps_lengths_in_all_of_its_area_of_use() {
        let [xmin, ymin, xmax, ymax] = region("EPSG:32631", Measuring::Lengths);

        // From 0°E to 6°E, and from the equator to 84°N.
        assert!(xmin < 300_000.0 && xmax > 700_000.0, "{xmin}, {xmax}");
        assert!(ymin <= 0.0 && ymax > 9_000_000.0, "{ymin}, {ymax}");
    }

    #[test]
    fn mercator_keeps_lengths_only_near_the_equator() {
        // World Mercator, whose area of use runs from 80°S to 84°N.
        let [xmin, ymin, xmax, ymax] = region("EPSG:3395", Measuring::Lengths);

        // The whole width of the world.
        assert!(
            xmin < -20_000_000.0 && xmax > 20_000_000.0,
            "{xmin}, {xmax}"
        );
        // The scale reaches 1.005 at about 5.7° north and south.
        assert!((550_000.0..700_000.0).contains(&-ymin), "{ymin}");
        assert!((550_000.0..700_000.0).contains(&ymax), "{ymax}");
    }

    #[test]
    fn mercator_holds_distances_to_a_narrower_band_than_lengths() {
        let [_, ymin, _, ymax] = region("EPSG:3395", Measuring::Distances);

        // The scale reaches 1.004 at about 5.1° north and south.
        assert!((530_000.0..600_000.0).contains(&-ymin), "{ymin}");
        assert!((530_000.0..600_000.0).contains(&ymax), "{ymax}");
    }
}
