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

/// The minimum confidence (out of 100) at which a CRS without an area of use
/// takes the one of a database CRS that PROJ finds similar to it.
/// PROJ gives 100 when their definitions and names match, 90 when the names are only alike,
/// and 70 when the names differ, as they always do for a PROJ string, which has none
/// (`+proj=utm +zone=31 +datum=WGS84` and EPSG:32631).
/// A definition whose datum has no name can match on its ellipsoid alone,
/// so 70 does not mean the two are equivalent.
/// Below 70, only the names are alike: a bare `+proj=tmerc +lon_0=6` matches EPSG:2311 at only 25.
const MIN_IDENTIFY_CONFIDENCE: c_int = 70;

impl Context {
    /// Where PROJ says `crs` is meant to be used, as `[west, south, east, north]` in degrees.
    /// `west` is greater than `east` for an area across the antimeridian.
    /// A CRS without an area of its own takes one as the Python `fix_out_of_bounds` describes
    /// under `crs_bounds="area_of_use"`.
    ///
    /// # Safety
    /// `crs` must be a CRS created in this context.
    pub unsafe fn area_of_use_degrees(
        &self,
        crs: &Object<'_>,
        name: &str,
    ) -> PolarsResult<Option<[f64; 4]>> {
        // The whole CRS goes before its horizontal part, also for its code,
        // so that it gets the same area whether it is written with its area of use or only with its code.
        // EPSG:7405 (British National Grid + ODN height) only covers Great Britain onshore,
        // while its horizontal part EPSG:27700 also covers the sea around it.
        if let Some(area) = self.own_or_database_area_of_use_degrees(crs) {
            return Ok(Some(area));
        }
        let horizontal = self.horizontal(crs, name)?;
        if let Horizontal::Part(part) = &horizontal {
            if let Some(area) = self.own_or_database_area_of_use_degrees(part) {
                return Ok(Some(area));
            }
        }
        self.area_of_use_degrees_identified(horizontal.crs(), name)
    }

    /// # Safety
    /// `crs` must be a CRS created in this context.
    unsafe fn own_or_database_area_of_use_degrees(&self, crs: &Object<'_>) -> Option<[f64; 4]> {
        // The code the CRS carries goes before identifying it,
        // as PROJ also compares the axis order, which a CRS is often written without:
        // GDAL's WKT1 of EPSG:3035 leaves out its northing-first axes,
        // so PROJ matches it to EPSG:3035 at only 25, although it says `AUTHORITY["EPSG","3035"]`.
        self.own_area_of_use_degrees(crs)
            .or_else(|| self.database_area_of_use_degrees(crs))
    }

    /// The area of use of the database CRS that PROJ finds most similar to `crs`,
    /// `None` if PROJ finds none similar enough.
    /// Fails if several are equally similar, and their areas of use differ.
    ///
    /// # Safety
    /// `crs` must be a CRS created in this context.
    unsafe fn area_of_use_degrees_identified(
        &self,
        crs: &Object<'_>,
        name: &str,
    ) -> PolarsResult<Option<[f64; 4]>> {
        let mut confidence = ptr::null_mut();
        // Asks every authority, not only EPSG.
        // Restricting it to "EPSG" would be faster,
        // but would miss a CRS that only ESRI has, such as Mollweide written as ESRI WKT1.
        let matches = proj_identify(self.0, crs.0, ptr::null(), ptr::null(), &mut confidence);
        if matches.is_null() {
            return Ok(None);
        }
        // PROJ sorts the matches by decreasing confidence.
        let count = proj_list_get_count(matches).max(0) as usize;
        let tied: Vec<_> = if count > 0 && *confidence >= MIN_IDENTIFY_CONFIDENCE {
            (0..count)
                .take_while(|&i| *confidence.add(i) == *confidence)
                .filter_map(|i| {
                    self.object(proj_list_get(self.0, matches, i as c_int), name)
                        .ok()
                })
                .collect()
        } else {
            Vec::new()
        };
        // Each match holds its own reference, so it outlives the list.
        proj_int_list_destroy(confidence);
        proj_list_destroy(matches);

        // A match can lack an area of use itself,
        // as EPSG:32631 does when it is the match for UTM zone 31N in ESRI WKT1.
        // Its area is therefore taken from the database.
        let areas: Vec<_> = tied
            .iter()
            .filter_map(|tied| Some((code_of(tied)?, self.database_area_of_use_degrees(tied)?)))
            .collect();
        let Some(&(_, area)) = areas.first() else {
            return Ok(None);
        };
        // PROJ often finds several equally similar, each with their own area of use.
        // A PROJ string of PNG94 zone 55, for one, is as similar to EPSG:5551 (Papua New Guinea)
        // as to EPSG:7855 (Australia).
        // Picking either would silently bound the data by the wrong area, so that is up to the user.
        if areas.iter().all(|&(_, other)| other == area) {
            return Ok(Some(area));
        }
        let codes: Vec<&str> = areas.iter().map(|(code, _)| code.as_str()).collect();
        polars_bail!(
            ComputeError: "PROJ finds the CRS {name} equally similar to {}, whose areas of use differ; \
            declare it by the code it is meant as, with `set_crs(..., force=True)`",
            codes.join(", ")
        )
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
/// `crs` must still be alive in its context.
unsafe fn code_of(crs: &Object<'_>) -> Option<String> {
    let auth_name = proj_get_id_auth_name(crs.0, 0);
    let code = proj_get_id_code(crs.0, 0);
    if auth_name.is_null() || code.is_null() {
        return None;
    }
    let [auth_name, code] = [auth_name, code].map(|s| CStr::from_ptr(s).to_string_lossy());
    Some(format!("{auth_name}:{code}"))
}
