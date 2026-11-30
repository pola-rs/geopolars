//! Whether a projected CRS keeps distances on its plane,
//! which decides how `distance_method="auto"` measures a length.

use std::ffi::CString;

use polars::prelude::*;
use proj_sys::{
    proj_create, proj_factors, proj_get_type, proj_log_level, PJ_COORD, PJ_LOG_LEVEL_PJ_LOG_NONE,
    PJ_LP, PJ_TYPE_PJ_TYPE_PROJECTED_CRS,
};

use super::Context;
use crate::cache::SharedCache;

/// The largest relative error of a planar distance that [keeps_distances] accepts.
/// UTM zones and national grids stay below it.
const DISTANCE_TOLERANCE: f64 = 0.005;

/// [keeps_distances] measures on a grid of this many longitudes by this many latitudes.
const SAMPLES_PER_AXIS: usize = 41;

static KEEPS_DISTANCES: SharedCache<String, bool> = SharedCache::new();

/// Whether `crs` is projected so that distances on its plane are close to those on the ellipsoid
/// (within [DISTANCE_TOLERANCE]) everywhere in its area of use.
/// That holds for a UTM zone, but not for Web Mercator.
/// A projected CRS without a known area of use is taken to keep its distances.
///
/// `crs` is anything PROJ accepts.
pub fn keeps_distances(crs: &str) -> PolarsResult<bool> {
    KEEPS_DISTANCES.with_or_build(crs, || keeps_distances_uncached(crs), |&keeps| Ok(keeps))
}

fn keeps_distances_uncached(crs: &str) -> PolarsResult<bool> {
    let ctx = Context::new()?;
    let c_crs = CString::new(crs)
        .map_err(|_| polars_err!(ComputeError: "a CRS cannot contain a NUL byte: {crs:?}"))?;

    // SAFETY: as in `GeodeticCrs::of`.
    unsafe {
        let parsed = ctx.object(proj_create(ctx.0, c_crs.as_ptr()), crs)?;
        let horizontal = ctx.horizontal(&parsed, crs)?;
        if proj_get_type(horizontal.crs().0) != PJ_TYPE_PJ_TYPE_PROJECTED_CRS {
            return Ok(false);
        }
        let Some([west, south, mut east, north]) = ctx.area_of_use_degrees(&parsed) else {
            return Ok(true);
        };
        if west > east {
            east += 360.0;
        }
        let interpolate = |from: f64, to: f64, i: usize| {
            from + (to - from) * i as f64 / (SAMPLES_PER_AXIS - 1) as f64
        };

        // PROJ logs a point it fails on to stderr.
        // That is only noise here, as such a point already counts as distorting.
        let log_level = proj_log_level(ctx.0, PJ_LOG_LEVEL_PJ_LOG_NONE);
        let keeps = (0..SAMPLES_PER_AXIS).all(|i| {
            (0..SAMPLES_PER_AXIS).all(|j| {
                let lp = PJ_LP {
                    lam: interpolate(west, east, i).to_radians(),
                    phi: interpolate(south, north, j).to_radians(),
                };
                let factors = proj_factors(horizontal.crs().0, PJ_COORD { lp });
                // A failed point gives all zeros, so it never passes.
                let error = f64::max(
                    factors.tissot_semimajor - 1.0,
                    1.0 - factors.tissot_semiminor,
                );
                error <= DISTANCE_TOLERANCE
            })
        });
        proj_log_level(ctx.0, log_level);
        Ok(keeps)
    }
}
