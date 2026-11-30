//! Where PROJ says a CRS is meant to be used, see [Context::area_of_use_degrees].

use std::ffi::CStr;
use std::os::raw::c_int;
use std::ptr;

use polars::prelude::*;
use proj_sys::{
    proj_create_from_database, proj_get_area_of_use, proj_get_id_auth_name, proj_get_id_code,
    proj_identify, proj_int_list_destroy, proj_list_destroy, proj_list_get, proj_list_get_count,
    proj_log_level, PJ_CATEGORY_PJ_CATEGORY_CRS, PJ_LOG_LEVEL_PJ_LOG_NONE,
};

use super::{Context, Horizontal, Object};

/// The least confidence (out of 100) at which a CRS without an area of use
/// takes the one of the database CRS that PROJ identifies it as.
/// Arbitrary: 70 still matches `+proj=utm +zone=31 +datum=WGS84` to EPSG:32631,
/// but not a hand-made `+proj=tmerc` that only shares its method with EPSG:2311 (25).
const MIN_IDENTIFY_CONFIDENCE: c_int = 70;

impl Context {
    /// Where PROJ says `crs` is meant to be used, as `[west, south, east, north]` in degrees.
    /// `west` is greater than `east` for an area across the antimeridian.
    ///
    /// A compound CRS put together on the fly, such as `EPSG:3857+5773`, has no area of its own,
    /// so it takes the one of its horizontal part.
    /// A CRS written without one (WKT1, a PROJ string, PROJJSON without `usages`)
    /// takes the one of the database CRS with the code it carries,
    /// or else of the one that PROJ identifies it as (an EPSG one if PROJ finds several).
    ///
    /// # Safety
    /// `crs` must be a CRS created in this context.
    pub unsafe fn area_of_use_degrees(
        &self,
        crs: &Object<'_>,
        name: &str,
    ) -> PolarsResult<Option<[f64; 4]>> {
        if let Some(area) = self.own_area_of_use_degrees(crs) {
            return Ok(Some(area));
        }
        let horizontal = self.horizontal(crs, name)?;
        if let Horizontal::Part(part) = &horizontal {
            if let Some(area) = self.own_area_of_use_degrees(part) {
                return Ok(Some(area));
            }
        }
        // PROJ cannot always identify a CRS by its definition alone:
        // it gives GDAL's WKT1 of EPSG:3035 a confidence of only 25, although it says `AUTHORITY["EPSG","3035"]`.
        if let Some(area) = self.database_area_of_use_degrees(horizontal.crs()) {
            return Ok(Some(area));
        }
        Ok(self.identified_area_of_use_degrees(horizontal.crs(), name))
    }

    /// See [Context::area_of_use_degrees] and [MIN_IDENTIFY_CONFIDENCE].
    ///
    /// # Safety
    /// `crs` must be a CRS created in this context.
    unsafe fn identified_area_of_use_degrees(
        &self,
        crs: &Object<'_>,
        name: &str,
    ) -> Option<[f64; 4]> {
        let mut confidence = ptr::null_mut();
        // Asks every authority, not only EPSG.
        // Restricting it to "EPSG" would be faster,
        // but would miss a CRS that only ESRI has, such as Mollweide written as ESRI WKT1.
        let matches = proj_identify(self.0, crs.0, ptr::null(), ptr::null(), &mut confidence);
        if matches.is_null() {
            return None;
        }
        // PROJ sorts the matches by decreasing confidence,
        // but often gives several authorities the same one, each with their own area of use:
        // a PROJ string of Lambert-93 matches IGNF:LAMB93 (from 5.5°W) as well as EPSG:2154 (from 9.86°W).
        // EPSG goes first among those, so that the CRS gets the same area as when written as an EPSG code.
        let count = proj_list_get_count(matches).max(0) as usize;
        let area = if count > 0 && *confidence >= MIN_IDENTIFY_CONFIDENCE {
            let tied: Vec<_> = (0..count)
                .take_while(|&i| *confidence.add(i) == *confidence)
                .filter_map(|i| {
                    self.object(proj_list_get(self.0, matches, i as c_int), name)
                        .ok()
                })
                .collect();
            tied.iter()
                .find(|crs| is_epsg(crs))
                .or(tied.first())
                .and_then(|best| self.database_area_of_use_degrees(best))
        } else {
            None
        };
        proj_int_list_destroy(confidence);
        proj_list_destroy(matches);
        area
    }

    /// # Safety
    /// `crs` must be a CRS created in this context.
    unsafe fn own_area_of_use_degrees(&self, crs: &Object<'_>) -> Option<[f64; 4]> {
        let (mut west, mut south, mut east, mut north) = (0.0, 0.0, 0.0, 0.0);
        let known = proj_get_area_of_use(
            self.0,
            crs.0,
            &mut west,
            &mut south,
            &mut east,
            &mut north,
            ptr::null_mut(),
        );
        // PROJ fills in -1000 for what it does not know.
        (known != 0 && west != -1000.0).then_some([west, south, east, north])
    }

    /// The area of use of `crs` as the database has it, looked up by the code `crs` carries.
    /// This is also needed for a match from `proj_identify`, which can lack one itself:
    /// EPSG:32631 does, as the match for UTM zone 31N in ESRI WKT1.
    ///
    /// # Safety
    /// `crs` must be a CRS created in this context.
    unsafe fn database_area_of_use_degrees(&self, crs: &Object<'_>) -> Option<[f64; 4]> {
        let auth_name = proj_get_id_auth_name(crs.0, 0);
        let code = proj_get_id_code(crs.0, 0);
        if auth_name.is_null() || code.is_null() {
            return None;
        }
        // A code that is not in the database only means there is no area to take from it,
        // so PROJ should not print it to stderr as an error.
        let log_level = proj_log_level(self.0, PJ_LOG_LEVEL_PJ_LOG_NONE);
        let stored = proj_create_from_database(
            self.0,
            auth_name,
            code,
            PJ_CATEGORY_PJ_CATEGORY_CRS,
            0,
            ptr::null(),
        );
        proj_log_level(self.0, log_level);
        let stored = self.object(stored, "").ok()?;
        self.own_area_of_use_degrees(&stored)
    }
}

/// # Safety
/// `crs` must be a live PROJ object.
unsafe fn is_epsg(crs: &Object<'_>) -> bool {
    let auth_name = proj_get_id_auth_name(crs.0, 0);
    !auth_name.is_null() && CStr::from_ptr(auth_name).to_bytes() == b"EPSG"
}
