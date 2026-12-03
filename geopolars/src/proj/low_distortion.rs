//! Finds where a projected CRS measures closely enough on its plane.
//! That decides whether `distance_method="auto"` measures on the plane at all,
//! and where `distortion="error"` and `"null"` let a measurement there through.
//!
//! Each coordinate is checked on its own, not how far apart the points of a distance lie.
//! In a CRS made for measuring, the two points furthest apart in the region still measure within about the tolerance.
//! At the default of 0.5%, this was tried on UTM 31N, NZTM, SWEREF99, BNG, RD New, EPSG:2263, Lambert-93,
//! Swiss LV95, Gauss-Krüger, and Fiji.
//! The worst is Fiji (EPSG:3460), at 0.501% off.

use std::ffi::CString;
use std::fmt;
use std::ptr;

use polars::prelude::*;
use proj_sys::{
    proj_create, proj_factors, proj_get_prime_meridian, proj_log_level,
    proj_prime_meridian_get_parameters, proj_trans, PJ_COORD, PJ_DIRECTION_PJ_INV,
    PJ_LOG_LEVEL_PJ_LOG_NONE, PJ_LP,
};

use super::{is_equal_area, Context, Object};
use crate::cache::SharedCache;

/// The default `max_distortion` of [low_distortion_region],
/// the largest relative error the plane may make in a short length, or in a small area.
/// UTM zones stay below 0.1%, but wide conformal grids come close (SWEREF99 TM reaches 0.38%, NZTM 0.42%).
pub const DISTORTION_TOLERANCE: f64 = 0.005;

/// The share of the bounds of its area of use that a CRS with a [Region::Within] must measure within the tolerance it was searched with
/// for `distance_method="auto"` to check it on its plane, rather than measure along the ellipsoid.
/// CRSes made for measuring keep far more (NZTM, the lowest, 0.83 for areas),
/// and the others far less (CONUS Albers, the highest, 0.30 for lengths).
pub const MIN_ACCURATE_SHARE: f64 = 0.5;

const SAMPLES_PER_AXIS: usize = 41;

/// How many times the gap between an edge of the region and the distorted sample beyond it is halved.
const REFINE_STEPS: usize = 20;

/// What the plane has to keep close to the ellipsoid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Measuring {
    /// Lengths, also those between two separate points.
    Lengths,
    Areas,
}

impl fmt::Display for Measuring {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Lengths => "lengths",
            Self::Areas => "areas",
        })
    }
}

/// Where a CRS measures within a tolerance on its plane, see [low_distortion_region].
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

/// Keyed on the CRS, what is measured, and the bits of `max_distortion`.
static REGIONS: SharedCache<(String, Measuring, u64), Region> = SharedCache::new();

/// Finds the largest rectangle on the plane of `crs` that measures within `max_distortion`
/// and lies within the bounds of its area of use.
/// `max_distortion` is a relative error, such as [DISTORTION_TOLERANCE].
/// A CRS without an area of use of its own takes one as [Context::area_of_use_degrees] does.
///
/// `crs` is anything PROJ accepts.
pub fn low_distortion_region(
    crs: &str,
    measuring: Measuring,
    max_distortion: f64,
) -> PolarsResult<Region> {
    REGIONS.with_or_build(
        &(crs.to_owned(), measuring, max_distortion.to_bits()),
        || low_distortion_region_uncached(crs, measuring, max_distortion),
        |&region| Ok(region),
    )
}

fn low_distortion_region_uncached(
    crs: &str,
    measuring: Measuring,
    max_distortion: f64,
) -> PolarsResult<Region> {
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
                Measuring::Lengths => f64::max(
                    factors.tissot_semimajor - 1.0,
                    1.0 - factors.tissot_semiminor,
                ),
                Measuring::Areas => (factors.areal_scale - 1.0).abs(),
            };
            error <= max_distortion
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
    // Each edge with a sample beyond it is therefore moved outwards by bisection towards that sample,
    // as far as `is_close` holds at every sample along the moved edge.
    // The strip the edge sweeps is not sampled.
    // The edges are moved one after another, so a later edge spans the new position of an earlier one.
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
                if largest_close_region_is_edge_close(&moved, edge, &is_close) {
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

/// Whether `is_close` holds along edge `edge` of `region`, which indexes `[xmin, ymin, xmax, ymax]`.
fn largest_close_region_is_edge_close(
    region: &[f64; 4],
    edge: usize,
    is_close: impl Fn(f64, f64) -> bool,
) -> bool {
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

fn samples_between(from: f64, to: f64) -> Vec<f64> {
    let steps = (SAMPLES_PER_AXIS - 1) as f64;
    (0..SAMPLES_PER_AXIS)
        .map(|i| from + (to - from) * i as f64 / steps)
        .collect()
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

#[cfg(test)]
mod tests {
    //! Tests the shape of the region, which the Python suite cannot see.

    use super::*;

    fn within_bounds_of(crs: &str, measuring: Measuring, max_distortion: f64) -> [f64; 4] {
        match low_distortion_region(crs, measuring, max_distortion).unwrap() {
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

        // The largest square of samples, 0.1 apart, reaches 0.7 out, and refining only grows it.
        for bound in [-xmin, -ymin, xmax, ymax] {
            assert!(bound >= 0.7 - 1e-9, "{bound}");
        }
        for (x, y) in [(xmin, ymin), (xmin, ymax), (xmax, ymin), (xmax, ymax)] {
            assert!(within_disc(x, y), "({x}, {y})");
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
        let [xmin, ymin, xmax, ymax] =
            within_bounds_of("EPSG:32631", Measuring::Lengths, DISTORTION_TOLERANCE);

        // From 0°E to 6°E, and from the equator to 84°N.
        assert!(xmin < 300_000.0 && xmax > 700_000.0, "{xmin}, {xmax}");
        assert!(ymin <= 0.0 && ymax > 9_000_000.0, "{ymin}, {ymax}");
    }

    #[test]
    fn mercator_keeps_lengths_only_near_the_equator() {
        // World Mercator, whose area of use runs from 80°S to 84°N.
        let [xmin, ymin, xmax, ymax] =
            within_bounds_of("EPSG:3395", Measuring::Lengths, DISTORTION_TOLERANCE);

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
    fn a_larger_tolerance_widens_the_region() {
        // World Mercator, whose scale reaches 1.005 at about 5.7°, and 1.01 at about 8.1° north and south.
        let [_, _, _, ymax_at_half_percent] =
            within_bounds_of("EPSG:3395", Measuring::Lengths, 0.005);
        let [_, ymin, _, ymax] = within_bounds_of("EPSG:3395", Measuring::Lengths, 0.01);

        assert!(
            (550_000.0..700_000.0).contains(&ymax_at_half_percent),
            "{ymax_at_half_percent}"
        );
        assert!((850_000.0..950_000.0).contains(&-ymin), "{ymin}");
        assert!((850_000.0..950_000.0).contains(&ymax), "{ymax}");
    }
}
