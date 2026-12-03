//! Finds where a projected CRS measures closely enough on its plane,
//! which is where a measurement there with a `DistortionCheck` lets a coordinate through.
//!
//! Each coordinate is checked on its own, not how far apart the points of a distance lie.
//! A distance between two points in the region still measures within `max_distortion` on the plane,
//! as long as the geodesic between them stays in the region too.
//! Within the region, the plane scales a short length in any direction by `1 - max_distortion` to `1 + max_distortion`.
//! The straight line between the two points stays within the rectangle.
//! On the plane, it is therefore at least `1 - max_distortion` times as long as the curve it maps to on the ellipsoid,
//! which is no shorter than the geodesic.
//! The geodesic is at most `1 + max_distortion` times as long on the plane as on the ellipsoid,
//! and the straight line is shorter still.
//! The geodesic barely strays from the straight line in a compact region, such as that of a UTM zone or a national grid.
//! It can leave a band such as that of World Mercator, though, or run the other way round the world.
//! The check then passes, although the plane can be off by far more than `max_distortion`.

use std::ffi::CString;
use std::fmt;
use std::ptr;

use polars::prelude::*;
use proj_sys::{
    proj_create, proj_factors, proj_get_prime_meridian, proj_log_level,
    proj_prime_meridian_get_parameters, proj_trans, PJ_COORD, PJ_DIRECTION_PJ_INV,
    PJ_LOG_LEVEL_PJ_LOG_NONE, PJ_LP,
};
use serde::Deserialize;

use super::{is_equal_area, Context, Object};
use crate::cache::SharedCache;

const SAMPLES_PER_AXIS: usize = 41;

/// How many times the gap between an edge of the region and the distorted sample beyond it is halved.
const REFINE_STEPS: usize = 20;

/// How many times the grid zooms in on its least distorted sample when no sample is close,
/// each time about 20 times finer.
const ZOOM_STEPS: usize = 5;

/// What the plane has to keep close to the ellipsoid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Deserialize)]
#[serde(rename_all = "lowercase")]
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
    /// Within the tolerance nowhere in its area of use.
    Distorted,
    /// Everywhere, as for areas in an equal-area CRS.
    Unbounded,
    Within {
        /// `[xmin, ymin, xmax, ymax]` in the normalised `x` and `y` of the CRS.
        region: [f64; 4],
    },
}

/// Keyed on the CRS, what is measured, and the bits of `max_distortion`.
static REGIONS: SharedCache<(String, Measuring, u64), Region> = SharedCache::new();

/// Finds the largest rectangle on the plane of `crs` that measures within `max_distortion`
/// and lies within the bounds of its area of use.
/// `max_distortion` is the largest relative error the plane may make in a short length, or in a small area.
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
        let distortion_at = |x: f64, y: f64| {
            let lonlat = proj_trans(
                from_lonlat.0,
                PJ_DIRECTION_PJ_INV,
                PJ_COORD {
                    v: [x, y, 0.0, 0.0],
                },
            );
            let [lon, lat, ..] = lonlat.v;
            if !(lon.is_finite() && lat.is_finite()) {
                return f64::INFINITY;
            }
            let lp = PJ_LP {
                lam: lon.to_radians() - prime_meridian,
                phi: lat.to_radians(),
            };
            let factors = proj_factors(horizontal.crs().0, PJ_COORD { lp });
            // PROJ gives all zeros for a point it fails on, which no point it can measure has.
            if factors.areal_scale == 0.0 {
                return f64::INFINITY;
            }
            match measuring {
                // The Tissot semi-axes are the largest and smallest scale at this point,
                // so a short length in any direction is off by at most this much.
                Measuring::Lengths => f64::max(
                    factors.tissot_semimajor - 1.0,
                    1.0 - factors.tissot_semiminor,
                ),
                Measuring::Areas => (factors.areal_scale - 1.0).abs(),
            }
        };
        let region = largest_close_region(extent, distortion_at, max_distortion);
        Ok(region.map_or(Region::Distorted, |region| Region::Within { region }))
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

/// The largest rectangle within `extent` in which `distortion_at` stays within `max_distortion` at every sample,
/// as `[xmin, ymin, xmax, ymax]`.
/// `None` if it does so at no sample, not even after zooming in on the least distorted one.
fn largest_close_region(
    extent: [f64; 4],
    distortion_at: impl Fn(f64, f64) -> f64,
    max_distortion: f64,
) -> Option<[f64; 4]> {
    let is_close = |x, y| distortion_at(x, y) <= max_distortion;
    let [xmin, ymin, xmax, ymax] = extent;
    let xs = samples_between(xmin, xmax);
    let ys = samples_between(ymin, ymax);
    let distortions = distortions_on_grid(&xs, &ys, &distortion_at);
    let close: Vec<Vec<bool>> = distortions
        .iter()
        .map(|column| column.iter().map(|&d| d <= max_distortion).collect())
        .collect();
    let Some([i0, j0, i1, j1]) = largest_close_region_in_samples(&close) else {
        // A region narrower than the grid can lie between the samples,
        // such as the band of World Mercator within 0.003% of the equator, 49 km either side of it.
        // The region then grows from a close point near the least distorted sample out towards the edges of `extent`.
        let (x, y) =
            largest_close_region_seed(xs, ys, distortions, &distortion_at, max_distortion)?;
        return Some(largest_close_region_grow(
            [x, y, x, y],
            extent.map(Some),
            &is_close,
        ));
    };
    // The grid can be far coarser than the region, such as the band of about 1300 km around the equator
    // of World Mercator between samples 850 km apart.
    // Each edge with a sample beyond it is therefore moved outwards by bisection towards that sample,
    // as far as `is_close` holds at every sample along the moved edge.
    // The strip the edge sweeps is not sampled.
    // The edges are moved one after another, so a later edge spans the new position of an earlier one.
    let region = [xs[i0], ys[j0], xs[i1], ys[j1]];
    let last = SAMPLES_PER_AXIS - 1;
    let beyond = [
        (i0 > 0).then(|| xs[i0 - 1]),
        (j0 > 0).then(|| ys[j0 - 1]),
        (i1 < last).then(|| xs[i1 + 1]),
        (j1 < last).then(|| ys[j1 + 1]),
    ];
    Some(largest_close_region_grow(region, beyond, &is_close))
}

/// A point within `max_distortion`, found by sampling ever finer grids
/// over the cells around the least distorted sample of the grid `xs` by `ys`.
fn largest_close_region_seed(
    mut xs: Vec<f64>,
    mut ys: Vec<f64>,
    mut distortions: Vec<Vec<f64>>,
    distortion_at: impl Fn(f64, f64) -> f64,
    max_distortion: f64,
) -> Option<(f64, f64)> {
    let last = SAMPLES_PER_AXIS - 1;
    for _ in 0..ZOOM_STEPS {
        let (i, j) = least_distorted_sample(&distortions);
        xs = samples_between(xs[i.saturating_sub(1)], xs[(i + 1).min(last)]);
        ys = samples_between(ys[j.saturating_sub(1)], ys[(j + 1).min(last)]);
        distortions = distortions_on_grid(&xs, &ys, &distortion_at);
        let (i, j) = least_distorted_sample(&distortions);
        if distortions[i][j] <= max_distortion {
            return Some((xs[i], ys[j]));
        }
    }
    None
}

/// The index `(i, j)` of the least distorted sample, counting a NaN as distorted.
fn least_distorted_sample(distortions: &[Vec<f64>]) -> (usize, usize) {
    let distortion = |(i, j): (usize, usize)| {
        let distortion = distortions[i][j];
        if distortion.is_nan() {
            f64::INFINITY
        } else {
            distortion
        }
    };
    (0..distortions.len())
        .flat_map(|i| (0..distortions[i].len()).map(move |j| (i, j)))
        .min_by(|&a, &b| distortion(a).total_cmp(&distortion(b)))
        .expect("a grid has samples")
}

fn distortions_on_grid(
    xs: &[f64],
    ys: &[f64],
    distortion_at: impl Fn(f64, f64) -> f64,
) -> Vec<Vec<f64>> {
    xs.iter()
        .map(|&x| ys.iter().map(|&y| distortion_at(x, y)).collect())
        .collect()
}

/// Moves each edge of `region` outwards towards its value in `beyond`,
/// as far as `is_close` holds at every sample along the moved edge.
/// An edge that is close all the way to `beyond` ends on it.
fn largest_close_region_grow(
    mut region: [f64; 4],
    beyond: [Option<f64>; 4],
    is_close: impl Fn(f64, f64) -> bool,
) -> [f64; 4] {
    for (edge, beyond) in beyond.into_iter().enumerate() {
        let Some(mut distorted) = beyond else {
            continue;
        };
        let is_close_moved_to = |position: f64| {
            let mut moved = region;
            moved[edge] = position;
            largest_close_region_is_edge_close(&moved, edge, &is_close)
        };
        if is_close_moved_to(distorted) {
            region[edge] = distorted;
            continue;
        }
        let mut close = region[edge];
        for _ in 0..REFINE_STEPS {
            let middle = (close + distorted) / 2.0;
            if is_close_moved_to(middle) {
                close = middle;
            } else {
                distorted = middle;
            }
        }
        region[edge] = close;
    }
    region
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
            Region::Within { region } => region,
            other => panic!("{crs}: {other:?}"),
        }
    }

    #[test]
    fn the_region_is_the_largest_close_rectangle() {
        // Close within the disc of radius 1 around the origin.
        let squared_radius = |x: f64, y: f64| x * x + y * y;

        let [xmin, ymin, xmax, ymax] =
            largest_close_region([-2.0, -2.0, 2.0, 2.0], squared_radius, 1.0).unwrap();

        // The largest square of samples, 0.1 apart, reaches 0.7 out, and refining only grows it.
        for bound in [-xmin, -ymin, xmax, ymax] {
            assert!(bound >= 0.7 - 1e-9, "{bound}");
        }
        for (x, y) in [(xmin, ymin), (xmin, ymax), (xmax, ymin), (xmax, ymax)] {
            assert!(squared_radius(x, y) <= 1.0, "({x}, {y})");
        }
    }

    #[test]
    fn a_band_is_refined_beyond_the_samples() {
        // Close only within 0.1 of y=0, far less than the 1.0 between two samples.
        let from_the_band = |_x: f64, y: f64| y.abs();

        let region = largest_close_region([-20.0, -20.0, 20.0, 20.0], from_the_band, 0.1).unwrap();

        assert_eq!([region[0], region[2]], [-20.0, 20.0]);
        assert!((region[1] + 0.1).abs() < 1e-4, "{region:?}");
        assert!((region[3] - 0.1).abs() < 1e-4, "{region:?}");
    }

    #[test]
    fn a_band_between_the_samples_is_still_found() {
        // Close only within 0.01 of y=0.3, which lies between the samples at y=0 and y=1.
        let from_the_band = |_x: f64, y: f64| (y - 0.3).abs();

        let region = largest_close_region([-20.0, -20.0, 20.0, 20.0], from_the_band, 0.01).unwrap();

        assert_eq!([region[0], region[2]], [-20.0, 20.0]);
        assert!((region[1] - 0.29).abs() < 1e-4, "{region:?}");
        assert!((region[3] - 0.31).abs() < 1e-4, "{region:?}");
    }

    #[test]
    fn a_region_need_not_hold_the_centre() {
        let left_of_the_right_half = |x: f64, _y: f64| 0.5 - x;

        let region =
            largest_close_region([-1.0, -1.0, 1.0, 1.0], left_of_the_right_half, 0.0).unwrap();

        assert!((region[0] - 0.5).abs() < 1e-4, "{region:?}");
        assert_eq!(&region[1..], &[-1.0, 1.0, 1.0]);
    }

    #[test]
    fn there_is_no_region_where_nothing_is_close() {
        assert_eq!(
            largest_close_region([-1.0, -1.0, 1.0, 1.0], |_, _| 1.0, 0.0),
            None
        );
    }

    #[test]
    fn a_utm_zone_keeps_lengths_in_all_of_its_area_of_use() {
        let [xmin, ymin, xmax, ymax] = within_bounds_of("EPSG:32631", Measuring::Lengths, 0.005);

        // From 0°E to 6°E, and from the equator to 84°N.
        assert!(xmin < 300_000.0 && xmax > 700_000.0, "{xmin}, {xmax}");
        assert!(ymin <= 0.0 && ymax > 9_000_000.0, "{ymin}, {ymax}");
    }

    #[test]
    fn mercator_keeps_lengths_only_near_the_equator() {
        // World Mercator, whose area of use runs from 80°S to 84°N.
        let [xmin, ymin, xmax, ymax] = within_bounds_of("EPSG:3395", Measuring::Lengths, 0.005);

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
