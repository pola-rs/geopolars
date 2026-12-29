//! What PROJ knows about a CRS:
//! the longitude/latitude CRS behind it and its ellipsoid, its bounds and where it is meant to be used
//! ([Context::area_of_use_degrees]), and whether it is equal-area.
//!
//! The `proj` crate only exposes transformations,
//! so we interface directly through `proj-sys`.

mod area_of_use;

use std::ffi::{CStr, CString};
use std::marker::PhantomData;
use std::os::raw::c_int;
use std::ptr;

use polars::prelude::*;
use proj_sys::{
    proj_as_projjson, proj_context_create, proj_context_destroy, proj_context_errno,
    proj_context_errno_string, proj_coordoperation_get_method_info, proj_create,
    proj_create_crs_to_crs_from_pj, proj_crs_get_coordinate_system, proj_crs_get_coordoperation,
    proj_crs_get_geodetic_crs, proj_crs_get_sub_crs, proj_cs_get_axis_count, proj_cs_get_axis_info,
    proj_cs_get_type, proj_destroy, proj_ellipsoid_get_parameters, proj_get_ellipsoid,
    proj_get_source_crs, proj_get_type, proj_normalize_for_visualization, proj_trans_bounds, PJ,
    PJ_CONTEXT, PJ_COORDINATE_SYSTEM_TYPE_PJ_CS_TYPE_ELLIPSOIDAL, PJ_DIRECTION_PJ_FWD,
    PJ_TYPE_PJ_TYPE_BOUND_CRS, PJ_TYPE_PJ_TYPE_COMPOUND_CRS, PJ_TYPE_PJ_TYPE_GEOGRAPHIC_2D_CRS,
    PJ_TYPE_PJ_TYPE_GEOGRAPHIC_3D_CRS, PJ_TYPE_PJ_TYPE_PROJECTED_CRS, PJ_TYPE_PJ_TYPE_VERTICAL_CRS,
};

/// The geographic CRS a CRS is defined on: the CRS itself if it is one already,
/// the CRS it projects from if it is projected.
///
/// Going from a CRS to its own geographic CRS never shifts datum:
/// it only undoes the projection, so no accuracy is lost on the way.
#[derive(Clone, Debug, PartialEq)]
pub struct GeodeticCrs {
    /// The geographic CRS, as PROJJSON.
    pub definition: String,
    /// The ellipsoid's equatorial radius, in the unit of the CRS's own `x` and `y`,
    /// or in metres when those are degrees.
    /// Everything measured on this ellipsoid comes out in that unit.
    pub semi_major: f64,
    /// The ellipsoid's flattening; `0.0` for a sphere.
    pub flattening: f64,
}

impl GeodeticCrs {
    /// `crs` is anything PROJ accepts.
    pub fn of(crs: &str) -> PolarsResult<Self> {
        let ctx = Context::new()?;
        let c_crs = CString::new(crs)
            .map_err(|_| polars_err!(ComputeError: "a CRS cannot contain a NUL byte: {crs:?}"))?;

        // SAFETY: every pointer handed to PROJ comes from `ctx` and is checked
        // for null by `Object::new`, which also frees it again.
        unsafe {
            let parsed = ctx.object(proj_create(ctx.0, c_crs.as_ptr()), crs)?;
            let geodetic = ctx.object(proj_crs_get_geodetic_crs(ctx.0, parsed.0), crs)?;
            // Degrees measure along the ellipsoid in metres.
            let meters_per_unit = ctx.meters_per_horizontal_unit(&parsed, crs)?.unwrap_or(1.0);

            let kind = proj_get_type(geodetic.0);
            polars_ensure!(
                kind == PJ_TYPE_PJ_TYPE_GEOGRAPHIC_2D_CRS || kind == PJ_TYPE_PJ_TYPE_GEOGRAPHIC_3D_CRS,
                ComputeError: "{crs} is not defined on longitude/latitude, so there is no ellipsoid to measure on"
            );

            let ellipsoid = ctx.object(proj_get_ellipsoid(ctx.0, geodetic.0), crs)?;
            let (mut semi_major, mut inverse_flattening) = (0.0, 0.0);
            let ok = proj_ellipsoid_get_parameters(
                ctx.0,
                ellipsoid.0,
                &mut semi_major,
                ptr::null_mut(),
                ptr::null_mut(),
                &mut inverse_flattening,
            );
            if ok == 0 {
                return Err(ctx.error(crs));
            }

            let json = proj_as_projjson(ctx.0, geodetic.0, ptr::null());
            if json.is_null() {
                return Err(ctx.error(crs));
            }
            // Owned by `geodetic`: copy it out before that is freed.
            let definition = CStr::from_ptr(json).to_string_lossy().into_owned();

            Ok(Self {
                definition,
                // PROJ gives it in metres.
                semi_major: semi_major / meters_per_unit,
                // PROJ gives an inverse flattening of 0 for a sphere.
                flattening: if inverse_flattening == 0.0 {
                    0.0
                } else {
                    1.0 / inverse_flattening
                },
            })
        }
    }
}

/// How far `x` goes in one full turn around the globe, in the CRS's own unit:
/// `360.0` for degrees, `400.0` for grads.
/// `None` if `x` is not a longitude, as in a projected CRS.
///
/// `crs` is anything PROJ accepts.
pub fn longitude_turn(crs: &str) -> PolarsResult<Option<f64>> {
    Ok(geographic_turns(crs)?.map(|[x, _]| x))
}

/// Whether `crs` is a geographic longitude/latitude CRS whose `x` and `y` axes are both
/// in degrees: both axis turns are exactly `360.0`.
///
/// GeoArrow stores longitude as `x` and latitude as `y` whatever the CRS axis order
/// (see [`geographic_turns`]). A projected or other non-geographic CRS gives `Ok(false)`;
/// a CRS PROJ cannot read is an error.
///
/// `crs` is anything PROJ accepts.
pub fn is_longitude_latitude_degrees(crs: &str) -> PolarsResult<bool> {
    Ok(geographic_turns(crs)?.is_some_and(|[x_turn, y_turn]| x_turn == 360.0 && y_turn == 360.0))
}

/// How far `x` and `y` go in one full turn around the globe, each in the unit of its own axis.
/// `None` if they are not a longitude and latitude, as in a projected CRS.
///
/// GeoArrow always stores longitude as `x` and latitude as `y`,
/// whatever axis order the CRS declares (EPSG:4326 declares latitude first).
/// So the axes are read from the CRS normalised to that order.
///
/// `crs` is anything PROJ accepts.
fn geographic_turns(crs: &str) -> PolarsResult<Option<[f64; 2]>> {
    let ctx = Context::new()?;
    let c_crs = CString::new(crs)
        .map_err(|_| polars_err!(ComputeError: "a CRS cannot contain a NUL byte: {crs:?}"))?;

    // SAFETY: as in `GeodeticCrs::of`.
    unsafe {
        let parsed = ctx.object(proj_create(ctx.0, c_crs.as_ptr()), crs)?;
        let horizontal = ctx.horizontal(&parsed, crs)?;
        let normalized = ctx.object(
            proj_normalize_for_visualization(ctx.0, horizontal.crs().0),
            crs,
        )?;
        let cs = ctx.object(proj_crs_get_coordinate_system(ctx.0, normalized.0), crs)?;
        if proj_cs_get_type(ctx.0, cs.0) != PJ_COORDINATE_SYSTEM_TYPE_PJ_CS_TYPE_ELLIPSOIDAL {
            return Ok(None);
        }
        let turn_of = |axis| -> PolarsResult<f64> {
            let turn = std::f64::consts::TAU / ctx.unit_factor(&cs, axis, crs)?;
            // EPSG rounds a unit's size to 15 digits, which would make a degree's turn
            // 359.99999999999994. Units with a whole turn get it back exactly.
            let whole = turn.round();
            Ok(if (turn - whole).abs() <= 1e-12 * whole {
                whole
            } else {
                turn
            })
        };
        Ok(Some([turn_of(0)?, turn_of(1)?]))
    }
}

/// Gets a bounding box of the CRS provided, as `[xmin, ymin, xmax, ymax]`.
/// The flags pick one of the `crs_bounds` of the Python `fix_out_of_bounds`, which documents them.
/// A geographic CRS is bounded in the unit of its own axes (see [geographic_turns]).
///
/// `crs` is anything PROJ accepts.
pub fn crs_bounds(
    crs: &str,
    allow_wrapped_longitude: bool,
    within_area_of_use: bool,
) -> PolarsResult<Option<[f64; 4]>> {
    let globe = geographic_turns(crs)?.map(|[x_turn, y_turn]| {
        let east = if allow_wrapped_longitude {
            x_turn
        } else {
            x_turn / 2.0
        };
        [-x_turn / 2.0, -y_turn / 4.0, east, y_turn / 4.0]
    });
    if !within_area_of_use {
        return Ok(globe);
    }
    let [xmin, ymin, xmax, ymax] = crs_bounds_area_of_use(crs)?;
    let area = if xmin > xmax {
        // Crossing the antimeridian: only a geographic CRS gives that back.
        [f64::NEG_INFINITY, ymin, f64::INFINITY, ymax]
    } else {
        [xmin, ymin, xmax, ymax]
    };
    Ok(Some(match globe {
        None => area,
        Some(globe) => [
            globe[0].max(area[0]),
            globe[1].max(area[1]),
            globe[2].min(area[2]),
            globe[3].min(area[3]),
        ],
    }))
}

/// The area PROJ says `crs` is meant for, as `[xmin, ymin, xmax, ymax]` in its own normalised `x` and `y`.
fn crs_bounds_area_of_use(crs: &str) -> PolarsResult<[f64; 4]> {
    let ctx = Context::new()?;
    let c_crs = CString::new(crs)
        .map_err(|_| polars_err!(ComputeError: "a CRS cannot contain a NUL byte: {crs:?}"))?;

    // SAFETY: as in `GeodeticCrs::of`.
    unsafe {
        let parsed = ctx.object(proj_create(ctx.0, c_crs.as_ptr()), crs)?;
        let Some(area) = ctx.area_of_use_degrees(&parsed, crs)? else {
            polars_bail!(ComputeError: "PROJ knows no area of use for the CRS {crs}");
        };
        let from_lonlat = ctx.transformation_from_lonlat(&parsed, crs)?;
        ctx.bounds_from_lonlat(&from_lonlat, area, crs)
    }
}

/// Whether `crs` says what `z` means.
/// That is the case when it is compound (horizontal + vertical),
/// or when its coordinate system has three axes.
pub fn specifies_z(crs: &str) -> PolarsResult<bool> {
    let ctx = Context::new()?;
    let c_crs = CString::new(crs)
        .map_err(|_| polars_err!(ComputeError: "a CRS cannot contain a NUL byte: {crs:?}"))?;

    // SAFETY: as in `GeodeticCrs::of`.
    unsafe {
        let parsed = ctx.object(proj_create(ctx.0, c_crs.as_ptr()), crs)?;
        if proj_get_type(parsed.0) == PJ_TYPE_PJ_TYPE_COMPOUND_CRS {
            return Ok(true);
        }
        let cs = ctx.object(proj_crs_get_coordinate_system(ctx.0, parsed.0), crs)?;
        Ok(proj_cs_get_axis_count(ctx.0, cs.0) == 3)
    }
}

/// How many units of `x` and `y` one unit of `z` is in a CRS,
/// to measure `z` together with them. `None` where no factor makes sense.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZScale {
    /// Along the ellipsoid, which measures in metres when `x` and `y` are angles.
    /// `None` if the CRS declares no vertical unit.
    pub geodesic: Option<f64>,
    /// On the plane of `x` and `y`.
    /// Also `None` when `x` and `y` are angles, as no factor turns a height into degrees.
    pub planar: Option<f64>,
}

/// The [`ZScale`] of `crs`, from its vertical unit:
/// the unit of the vertical part of a compound CRS, or of the third axis of a 3D CRS.
///
/// `crs` is anything PROJ accepts.
pub fn z_scale(crs: &str) -> PolarsResult<ZScale> {
    let ctx = Context::new()?;
    let c_crs = CString::new(crs)
        .map_err(|_| polars_err!(ComputeError: "a CRS cannot contain a NUL byte: {crs:?}"))?;

    // SAFETY: as in `GeodeticCrs::of`.
    unsafe {
        let parsed = ctx.object(proj_create(ctx.0, c_crs.as_ptr()), crs)?;
        let Some(vertical) = ctx.meters_per_vertical_unit(&parsed, crs)? else {
            return Ok(ZScale {
                geodesic: None,
                planar: None,
            });
        };
        let horizontal = ctx.meters_per_horizontal_unit(&parsed, crs)?;
        Ok(ZScale {
            geodesic: Some(vertical / horizontal.unwrap_or(1.0)),
            planar: horizontal.map(|horizontal| vertical / horizontal),
        })
    }
}

/// Equal-area projection methods whose name does not say "Equal Area".
const EQUAL_AREA_METHODS: &[&str] = &[
    "Equal Earth",
    "Mollweide",
    "Sinusoidal",
    "Eckert IV",
    "Eckert VI",
    "Goode Homolosine",
    "Interrupted Goode Homolosine",
    "Bonne",
];

/// Whether `crs` is projected, so that its `x` and `y` lie on a plane.
/// A compound or bound CRS counts as projected when its horizontal part is.
///
/// `crs` is anything PROJ accepts.
pub fn is_projected(crs: &str) -> PolarsResult<bool> {
    let ctx = Context::new()?;
    let c_crs = CString::new(crs)
        .map_err(|_| polars_err!(ComputeError: "a CRS cannot contain a NUL byte: {crs:?}"))?;

    // SAFETY: as in `GeodeticCrs::of`.
    unsafe {
        let parsed = ctx.object(proj_create(ctx.0, c_crs.as_ptr()), crs)?;
        let horizontal = ctx.horizontal(&parsed, crs)?;
        Ok(horizontal.is_projected())
    }
}

/// Whether `crs` is projected with an equal-area projection,
/// so that areas on its plane are areas on the ellipsoid.
/// `false` for a CRS that is not projected, such as one in longitude/latitude.
///
/// `crs` is anything PROJ accepts.
pub fn is_equal_area(crs: &str) -> PolarsResult<bool> {
    let ctx = Context::new()?;
    let c_crs = CString::new(crs)
        .map_err(|_| polars_err!(ComputeError: "a CRS cannot contain a NUL byte: {crs:?}"))?;

    // SAFETY: as in `GeodeticCrs::of`.
    unsafe {
        let parsed = ctx.object(proj_create(ctx.0, c_crs.as_ptr()), crs)?;
        let horizontal = ctx.horizontal(&parsed, crs)?;
        if !horizontal.is_projected() {
            return Ok(false);
        }
        let conversion = ctx.object(proj_crs_get_coordoperation(ctx.0, horizontal.crs().0), crs)?;
        let mut name = ptr::null();
        let ok = proj_coordoperation_get_method_info(
            ctx.0,
            conversion.0,
            &mut name,
            ptr::null_mut(),
            ptr::null_mut(),
        );
        if ok == 0 || name.is_null() {
            return Err(ctx.error(crs));
        }
        // Owned by `conversion`, which is still alive.
        let name = CStr::from_ptr(name).to_string_lossy();
        Ok(name.contains("Equal Area") || EQUAL_AREA_METHODS.contains(&name.as_ref()))
    }
}

/// A PROJ context of our own.
/// Cannot be shared between threads.
struct Context(*mut PJ_CONTEXT);

impl Context {
    fn new() -> PolarsResult<Self> {
        // SAFETY: no preconditions; null is checked.
        let ctx = unsafe { proj_context_create() };
        polars_ensure!(!ctx.is_null(), ComputeError: "failed to create a PROJ context");
        Ok(Self(ctx))
    }

    /// Takes ownership of `pj`, which PROJ created in this context.
    fn object(&self, pj: *mut PJ, crs: &str) -> PolarsResult<Object<'_>> {
        if pj.is_null() {
            return Err(self.error(crs));
        }
        Ok(Object(pj, PhantomData))
    }

    /// How many metres one unit of `crs`'s `x` and `y` is, `None` if they are angles.
    ///
    /// # Safety
    /// `crs` must be a CRS created in this context.
    unsafe fn meters_per_horizontal_unit(
        &self,
        crs: &Object<'_>,
        name: &str,
    ) -> PolarsResult<Option<f64>> {
        let horizontal = self.horizontal(crs, name)?;
        let cs = self.object(
            proj_crs_get_coordinate_system(self.0, horizontal.crs().0),
            name,
        )?;
        if proj_cs_get_type(self.0, cs.0) == PJ_COORDINATE_SYSTEM_TYPE_PJ_CS_TYPE_ELLIPSOIDAL {
            return Ok(None);
        }
        self.unit_factor(&cs, 0, name).map(Some)
    }

    /// How many metres one unit of `crs`'s `z` is: the unit of the vertical part of a compound CRS,
    /// or of the third axis of a 3D CRS. `None` if `crs` declares neither.
    ///
    /// # Safety
    /// `crs` must be a CRS created in this context.
    unsafe fn meters_per_vertical_unit(
        &self,
        crs: &Object<'_>,
        name: &str,
    ) -> PolarsResult<Option<f64>> {
        // As in `horizontal`, but into the second part of a compound CRS.
        let mut part: Option<Object<'_>> = None;
        loop {
            let current = part.as_ref().unwrap_or(crs);
            let inner = match proj_get_type(current.0) {
                PJ_TYPE_PJ_TYPE_COMPOUND_CRS => proj_crs_get_sub_crs(self.0, current.0, 1),
                PJ_TYPE_PJ_TYPE_BOUND_CRS => proj_get_source_crs(self.0, current.0),
                _ => break,
            };
            part = Some(self.object(inner, name)?);
        }
        let crs = part.as_ref().unwrap_or(crs);
        let cs = self.object(proj_crs_get_coordinate_system(self.0, crs.0), name)?;
        let axis = match (proj_get_type(crs.0), proj_cs_get_axis_count(self.0, cs.0)) {
            (PJ_TYPE_PJ_TYPE_VERTICAL_CRS, 1) => 0,
            (_, 3) => 2,
            _ => return Ok(None),
        };
        self.unit_factor(&cs, axis, name).map(Some)
    }

    /// The part of `crs` that holds `x` and `y`.
    /// A compound CRS (horizontal + vertical) puts them in its first part,
    /// and a bound CRS in the CRS it wraps.
    /// PROJ reads a WKT1 CRS with a `TOWGS84` as a bound CRS, which only adds the shift to WGS 84.
    ///
    /// # Safety
    /// `crs` must be a CRS created in this context.
    unsafe fn horizontal<'a>(
        &'a self,
        crs: &'a Object<'a>,
        name: &str,
    ) -> PolarsResult<Horizontal<'a>> {
        // A loop, as either can wrap the other
        // (a compound CRS with a bound horizontal part, or a bound compound CRS).
        let mut part: Option<Object<'a>> = None;
        loop {
            let current = part.as_ref().unwrap_or(crs);
            let inner = match proj_get_type(current.0) {
                PJ_TYPE_PJ_TYPE_COMPOUND_CRS => proj_crs_get_sub_crs(self.0, current.0, 0),
                PJ_TYPE_PJ_TYPE_BOUND_CRS => proj_get_source_crs(self.0, current.0),
                _ => break,
            };
            part = Some(self.object(inner, name)?);
        }
        Ok(match part {
            Some(part) => Horizontal::Part(part),
            None => Horizontal::Whole(crs),
        })
    }

    /// The transformation from WGS 84 longitude/latitude to the normalised `x` and `y` of `crs`,
    /// so that `x` is the longitude or easting whatever the axis order.
    ///
    /// # Safety
    /// `crs` must be a CRS created in this context.
    unsafe fn transformation_from_lonlat<'a>(
        &'a self,
        crs: &'a Object<'a>,
        name: &str,
    ) -> PolarsResult<Object<'a>> {
        let lonlat = CString::new("EPSG:4326").unwrap();
        let horizontal = self.horizontal(crs, name)?;
        let to = self.object(
            proj_normalize_for_visualization(self.0, horizontal.crs().0),
            name,
        )?;
        let from = self.object(proj_create(self.0, lonlat.as_ptr()), name)?;
        let from = self.object(proj_normalize_for_visualization(self.0, from.0), name)?;
        // NOTE: Deliberately not as strict as `to_crs` with `accuracy="best"` (`ONLY_BEST=YES`).
        // A datum shift without its grid is off by metres at most,
        // while areas of use are only given to about 0.01° (about 1 km).
        // Being strict would also fail the bounds checks of CRSs such as EPSG:27700 without OSTN15,
        // even for users who never reproject.
        self.object(
            proj_create_crs_to_crs_from_pj(self.0, from.0, to.0, ptr::null_mut(), ptr::null()),
            name,
        )
    }

    /// Projects the area `[west, south, east, north]` in degrees through `from_lonlat`,
    /// as the bounds `[xmin, ymin, xmax, ymax]` it covers in the normalised `x` and `y` of the CRS.
    ///
    /// # Safety
    /// `from_lonlat` must come from [transformation_from_lonlat](Self::transformation_from_lonlat) in this context.
    unsafe fn bounds_from_lonlat(
        &self,
        from_lonlat: &Object<'_>,
        [west, south, east, north]: [f64; 4],
        name: &str,
    ) -> PolarsResult<[f64; 4]> {
        let mut out = [0.0; 4];
        let [xmin, ymin, xmax, ymax] = &mut out;
        let ok = proj_trans_bounds(
            self.0,
            from_lonlat.0,
            PJ_DIRECTION_PJ_FWD,
            west,
            south,
            east,
            north,
            xmin,
            ymin,
            xmax,
            ymax,
            // The edges are sampled at this many points, as PROJ recommends.
            21,
        );
        if ok == 0 {
            return Err(self.error(name));
        }
        Ok(out)
    }

    /// The size of one unit of axis `axis` of the coordinate system `cs`:
    /// in metres for a length, in radians for an angle.
    ///
    /// # Safety
    /// `cs` must be a coordinate system created in this context.
    unsafe fn unit_factor(&self, cs: &Object<'_>, axis: c_int, name: &str) -> PolarsResult<f64> {
        let mut factor = 0.0;
        let ok = proj_cs_get_axis_info(
            self.0,
            cs.0,
            axis,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
            &mut factor,
            ptr::null_mut(),
            ptr::null_mut(),
            ptr::null_mut(),
        );
        if ok == 0 {
            return Err(self.error(name));
        }
        Ok(factor)
    }

    /// What PROJ last reported going wrong in this context.
    fn error(&self, crs: &str) -> PolarsError {
        // SAFETY: the context is alive; PROJ owns the message, which is copied out.
        let message = unsafe {
            let errno: c_int = proj_context_errno(self.0);
            let message = proj_context_errno_string(self.0, errno);
            if message.is_null() {
                "unknown error".to_owned()
            } else {
                CStr::from_ptr(message).to_string_lossy().into_owned()
            }
        };
        polars_err!(ComputeError: "PROJ cannot use the CRS {crs}: {message}")
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: every `Object` borrows the context, so they are all gone by now.
        unsafe { proj_context_destroy(self.0) };
    }
}

/// See [`Context::horizontal`].
enum Horizontal<'a> {
    Whole(&'a Object<'a>),
    Part(Object<'a>),
}

impl Horizontal<'_> {
    fn crs(&self) -> &Object<'_> {
        match self {
            Horizontal::Whole(crs) => crs,
            Horizontal::Part(crs) => crs,
        }
    }

    /// # Safety
    /// The CRS must still be alive in its context.
    unsafe fn is_projected(&self) -> bool {
        proj_get_type(self.crs().0) == PJ_TYPE_PJ_TYPE_PROJECTED_CRS
    }
}

/// A PROJ object, freed when dropped. It cannot outlive its context.
struct Object<'ctx>(*mut PJ, PhantomData<&'ctx Context>);

impl Drop for Object<'_> {
    fn drop(&mut self) {
        // SAFETY: owned, non-null, and its context is still alive.
        unsafe { proj_destroy(self.0) };
    }
}

#[cfg(test)]
mod tests {
    //! What the Python suite cannot see: which ellipsoid PROJ handed back.

    use super::*;

    #[test]
    fn a_geographic_crs_is_its_own_geodetic_crs() {
        let wgs84 = GeodeticCrs::of("EPSG:4326").unwrap();

        assert_eq!(wgs84.semi_major, 6_378_137.0);
        assert!((wgs84.flattening - 1.0 / 298.257_223_563).abs() < 1e-15);
    }

    #[test]
    fn a_projected_crs_is_measured_on_the_ellipsoid_it_projects_from() {
        // The Dutch national grid lies on Bessel 1841, not WGS 84.
        let rd = GeodeticCrs::of("EPSG:28992").unwrap();

        assert_eq!(rd.semi_major, 6_377_397.155);
        assert!((rd.flattening - 1.0 / 299.152_812_8).abs() < 1e-12);
        assert!(rd.definition.contains("Amersfoort"), "{}", rd.definition);
    }

    #[test]
    fn the_ellipsoid_is_in_the_unit_of_x_and_y() {
        // GRS 1980, which NAD83 lies on, in US survey feet.
        let grs80_in_feet = 6_378_137.0 * 3937.0 / 1200.0;
        // New York Long Island, in US survey feet.
        let ny = GeodeticCrs::of("EPSG:2263").unwrap();
        assert!(
            (ny.semi_major - grs80_in_feet).abs() < 1e-6,
            "{}",
            ny.semi_major
        );
        // The same, with NAVD88 heights in US survey feet on top.
        let compound = GeodeticCrs::of("EPSG:2263+6360").unwrap();
        assert!(
            (compound.semi_major - grs80_in_feet).abs() < 1e-6,
            "{}",
            compound.semi_major
        );
        // Its own longitude/latitude: degrees, so metres.
        assert_eq!(
            GeodeticCrs::of("EPSG:4269").unwrap().semi_major,
            6_378_137.0
        );
    }

    #[test]
    fn a_sphere_has_no_flattening() {
        let sphere = GeodeticCrs::of("+proj=longlat +R=1000 +type=crs").unwrap();

        assert_eq!((sphere.semi_major, sphere.flattening), (1000.0, 0.0));
    }

    #[test]
    fn a_turn_is_counted_in_the_unit_of_the_longitude() {
        assert_eq!(longitude_turn("EPSG:4326").unwrap(), Some(360.0));
        // NTF (Paris), in grads.
        assert_eq!(longitude_turn("EPSG:4807").unwrap(), Some(400.0));
        // WGS 84 with EGM96 heights on top: still longitude/latitude.
        assert_eq!(longitude_turn("EPSG:4326+5773").unwrap(), Some(360.0));
    }

    #[test]
    fn only_a_longitude_has_a_turn() {
        assert_eq!(longitude_turn("EPSG:28992").unwrap(), None);
        // Earth-centred XYZ.
        assert_eq!(longitude_turn("EPSG:4978").unwrap(), None);
        assert!(longitude_turn("EPSG:not-a-code").is_err());
    }

    #[test]
    fn spherical_degrees_accepts_geographic_lon_lat_in_degrees() {
        assert!(is_longitude_latitude_degrees("EPSG:4326").unwrap());
        // Another geographic degree CRS, not hard-coded to EPSG:4326.
        assert!(is_longitude_latitude_degrees("EPSG:4269").unwrap());
        // Geographic with heights on top.
        assert!(is_longitude_latitude_degrees("EPSG:4326+5773").unwrap());
    }

    #[test]
    fn spherical_degrees_rejects_grads_projected_and_other_crs() {
        // NTF (Paris) has both axes in grads: turn 400.
        assert!(!is_longitude_latitude_degrees("EPSG:4807").unwrap());
        assert!(!is_longitude_latitude_degrees("EPSG:3857").unwrap());
        assert!(!is_longitude_latitude_degrees("EPSG:28992").unwrap());
        assert!(!is_longitude_latitude_degrees("EPSG:4978").unwrap());
        assert!(is_longitude_latitude_degrees("EPSG:not-a-code").is_err());
    }

    #[test]
    fn spherical_degrees_rejects_mixed_axis_units() {
        let mixed = r#"GEOGCRS["Mixed",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],CS[ellipsoidal,2],AXIS["longitude",east,ORDER[1],ANGLEUNIT["degree",0.0174532925199433]],AXIS["latitude",north,ORDER[2],ANGLEUNIT["grad",0.015707963267948967]],USAGE[SCOPE["unknown"],AREA["World"],BBOX[-90,-180,90,180]]]"#;
        assert!(!is_longitude_latitude_degrees(mixed).unwrap());
    }

    #[test]
    fn refuses_what_is_not_on_longitude_latitude() {
        // Earth-centred XYZ: geodetic, but not geographic.
        assert!(GeodeticCrs::of("EPSG:4978").is_err());
        assert!(GeodeticCrs::of("EPSG:not-a-code").is_err());
    }
}
