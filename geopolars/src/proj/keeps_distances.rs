//! Whether a projected CRS keeps distances,
//! which decides whether `distance_method="auto"` measures a length on its plane.

use std::ffi::CString;
use std::ptr;

use polars::prelude::*;
use proj_sys::{
    proj_create, proj_factors, proj_get_prime_meridian, proj_get_type, proj_log_level,
    proj_prime_meridian_get_parameters, PJ_COORD, PJ_LOG_LEVEL_PJ_LOG_NONE, PJ_LP,
    PJ_TYPE_PJ_TYPE_PROJECTED_CRS,
};

use super::{Context, Object};
use crate::cache::SharedCache;

/// The largest relative error of a short distance on the plane that [keeps_distances] accepts anywhere.
/// UTM zones stay below 0.1%, but wide conformal grids come close (SWEREF99 TM reaches 0.38%, NZTM 0.42%).
/// Grids that are not conformal can exceed it, such as Conus Albers (1.4%).
const DISTANCE_TOLERANCE: f64 = 0.005;

/// [keeps_distances] measures on a grid of this many longitudes by this many latitudes.
const SAMPLES_PER_AXIS: usize = 41;

static KEEPS_DISTANCES: SharedCache<String, bool> = SharedCache::new();

/// Whether `crs` is projected so that distances on its plane are close to those on the ellipsoid
/// (within [DISTANCE_TOLERANCE]) everywhere in its area of use.
/// A projected CRS without an area of use (see [Context::area_of_use_degrees]) is taken not to keep them,
/// as there is nowhere to check: geodesic is only slower where it was not needed,
/// but planar can be far off, as in a hand-written Mercator.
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
        let Some([west, south, mut east, north]) = ctx.area_of_use_degrees(&parsed, crs)? else {
            return Ok(false);
        };
        if west > east {
            east += 360.0;
        }
        let interpolate = |from: f64, to: f64, i: usize| {
            from + (to - from) * i as f64 / (SAMPLES_PER_AXIS - 1) as f64
        };
        // The area of use is in longitudes from Greenwich,
        // but `proj_factors` takes them from the prime meridian of the CRS (17°40′ west for Ferro).
        let prime_meridian = prime_meridian_radians(&ctx, horizontal.crs(), crs)?;

        // PROJ logs a point it fails on to stderr.
        // That is only noise here, as such a point already counts as distorting.
        proj_log_level(ctx.0, PJ_LOG_LEVEL_PJ_LOG_NONE);
        Ok((0..SAMPLES_PER_AXIS).all(|i| {
            (0..SAMPLES_PER_AXIS).all(|j| {
                let lp = PJ_LP {
                    lam: interpolate(west, east, i).to_radians() - prime_meridian,
                    phi: interpolate(south, north, j).to_radians(),
                };
                let factors = proj_factors(horizontal.crs().0, PJ_COORD { lp });
                // The Tissot semi-axes are the largest and smallest scale at this point,
                // so a short distance in any direction is off by at most this much.
                // A failed point gives all zeros, so it never passes.
                let error = f64::max(
                    factors.tissot_semimajor - 1.0,
                    1.0 - factors.tissot_semiminor,
                );
                error <= DISTANCE_TOLERANCE
            })
        }))
    }
}

/// # Safety
/// `crs` must be a CRS created in `ctx`.
unsafe fn prime_meridian_radians(ctx: &Context, crs: &Object<'_>, name: &str) -> PolarsResult<f64> {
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
