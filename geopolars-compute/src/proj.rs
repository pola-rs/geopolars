//! Interfacing with PROJ, to move coordinates from one CRS to another.
//!
//! PROJ takes a coordinate as four floats: `x`, `y`, `z` and the time `t`.
//! It does so even for a 2D transformation.
//! `x` and `y` always go through it.
//! `z` only goes through it if `z=true` (see below).
//! `m` never does.
//! What does not go through PROJ keeps its buffer.
//! `t` is the coordinate epoch, as a decimal year.
//! It is always `f64::INFINITY`, which PROJ reads as "no time given".
//!
//! # `z`
//!
//! If `z=true`, `z` goes through PROJ too, which needs coordinates with a `z`.
//! If `z=false`, PROJ gets `0.0` for `z`, and there is no new `z`.

// TODO: Add support for CRSes that have a time/epoch

use std::ffi::{CStr, CString};
use std::ops::Range;
use std::os::raw::c_int;
use std::ptr;

use geopolars_views::{Coords, ValidCoords};
use polars_arrow::bitmap::utils::SlicesIterator;
use polars_arrow::bitmap::Bitmap;
use proj::ProjError;
use proj_sys::{
    proj_clone, proj_context_create, proj_context_destroy, proj_context_errno,
    proj_context_errno_string, proj_coordoperation_get_accuracy, proj_coordoperation_get_grid_used,
    proj_coordoperation_get_grid_used_count, proj_coordoperation_is_instantiable, proj_create,
    proj_create_crs_to_crs_from_pj, proj_create_operation_factory_context, proj_create_operations,
    proj_destroy, proj_errno, proj_errno_reset, proj_get_area_of_use, proj_list_destroy,
    proj_list_get, proj_list_get_count, proj_log_level, proj_normalize_for_visualization,
    proj_operation_factory_context_destroy,
    proj_operation_factory_context_set_allow_ballpark_transformations,
    proj_operation_factory_context_set_grid_availability_use,
    proj_operation_factory_context_set_spatial_criterion, proj_trans, proj_trans_generic, PJ,
    PJ_CONTEXT, PJ_COORD, PJ_DIRECTION_PJ_FWD, PJ_LOG_LEVEL_PJ_LOG_NONE, PJ_XYZT,
    PROJ_ERR_COORD_TRANSFM_NO_OPERATION,
    PROJ_GRID_AVAILABILITY_USE_PROJ_GRID_AVAILABILITY_KNOWN_AVAILABLE,
    PROJ_SPATIAL_CRITERION_PROJ_SPATIAL_CRITERION_PARTIAL_INTERSECTION,
};

use crate::{GeoComputeError, GeoComputeResult};

/// How accurate an operation a [`Transformation`] may use.
/// Implements `accuracy` of the Python `to_crs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Accuracy {
    Best,
    Any,
}

/// A PROJ transformation from one CRS to another.
/// `x` is the easting or longitude, and `y` the northing or latitude, whatever the CRSs' axis order.
/// Can be moved to another thread, but not shared between threads.
pub struct Transformation {
    ctx: *mut PJ_CONTEXT,
    pj: *mut PJ,
    from: String,
    to: String,
    accuracy: Accuracy,
}

// SAFETY: a `Transformation` owns its context and every PROJ object in it.
// PROJ lets a context move between threads, as long as one thread at a time uses it,
// which holds as `Transformation` is not `Sync`.
unsafe impl Send for Transformation {}

impl Transformation {
    /// Looks up the transformation from the CRS `from` to the CRS `to` in PROJ's database,
    /// with each CRS in any form PROJ accepts.
    /// Only uses the best operation with [`Accuracy::Best`]
    pub fn new(from: &str, to: &str, accuracy: Accuracy) -> GeoComputeResult<Self> {
        let nul = |_| GeoComputeError::Transformation {
            from: from.to_owned(),
            to: to.to_owned(),
            message: "a CRS cannot contain a NUL byte".to_owned(),
        };
        let (c_from, c_to) = (
            CString::new(with_type_crs(from)).map_err(nul)?,
            CString::new(with_type_crs(to)).map_err(nul)?,
        );
        // A null-terminated list, as PROJ takes it.
        let options = match accuracy {
            Accuracy::Best => vec![
                c"ONLY_BEST=YES".as_ptr(),
                c"ALLOW_BALLPARK=NO".as_ptr(),
                ptr::null(),
            ],
            // Explicit, as `PROJ_ONLY_BEST_DEFAULT` or `proj.ini` may otherwise make it strict.
            Accuracy::Any => vec![c"ONLY_BEST=NO".as_ptr(), ptr::null()],
        };
        let mut best_usable = Ok(());
        // SAFETY: `ctx` is alive, every PJ made here other than the one returned is freed here,
        // and a null PJ is not used.
        let transformation = Self::in_new_context(from, to, accuracy, |ctx| unsafe {
            let source = proj_create(ctx, c_from.as_ptr());
            let target = proj_create(ctx, c_to.as_ptr());
            let mut pj = ptr::null_mut();
            if !source.is_null() && !target.is_null() {
                if accuracy == Accuracy::Best {
                    // Checking whether each operation can be used makes PROJ log every missing grid.
                    let log_level = proj_log_level(ctx, PJ_LOG_LEVEL_PJ_LOG_NONE);
                    best_usable = check_best_usable(ctx, source, target, from, to);
                    proj_log_level(ctx, log_level);
                }
                if best_usable.is_ok() {
                    pj = proj_create_crs_to_crs_from_pj(
                        ctx,
                        source,
                        target,
                        ptr::null_mut(),
                        options.as_ptr(),
                    );
                }
            }
            proj_destroy(source);
            proj_destroy(target);
            if pj.is_null() {
                return pj;
            }
            let normalised = proj_normalize_for_visualization(ctx, pj);
            proj_destroy(pj);
            normalised
        });
        best_usable?;
        transformation
    }

    /// The same transformation, in a PROJ context of its own.
    /// This costs a few percent of [new](Self::new), which has to look the transformation up in PROJ's database.
    pub fn try_clone(&self) -> GeoComputeResult<Self> {
        // SAFETY: `self.pj` is alive while `self` is, and PROJ only reads it.
        // The clone keeps the options it was created with.
        Self::in_new_context(&self.from, &self.to, self.accuracy, |ctx| unsafe {
            proj_clone(ctx, self.pj)
        })
    }

    /// Creates a transformation in a new PROJ context, with the PJ that `create_pj` makes in it.
    fn in_new_context(
        from: &str,
        to: &str,
        accuracy: Accuracy,
        create_pj: impl FnOnce(*mut PJ_CONTEXT) -> *mut PJ,
    ) -> GeoComputeResult<Self> {
        let error = |message: String| GeoComputeError::Transformation {
            from: from.to_owned(),
            to: to.to_owned(),
            message,
        };
        // SAFETY: no preconditions; null is checked.
        let ctx = unsafe { proj_context_create() };
        if ctx.is_null() {
            return Err(error("failed to create a PROJ context".to_owned()));
        }
        // Owns `ctx` from here on, so it is freed on every return below.
        let mut transformation = Self {
            ctx,
            pj: ptr::null_mut(),
            from: from.to_owned(),
            to: to.to_owned(),
            accuracy,
        };

        // `create_pj` returns null when PROJ fails, and this then returns the error PROJ reported.
        let pj = create_pj(ctx);
        if pj.is_null() {
            // SAFETY: `ctx` is alive.
            return Err(error(unsafe { context_error(ctx) }));
        }
        transformation.pj = pj;
        Ok(transformation)
    }
}

/// Adds `+type=crs` to a PROJ string, as `proj_create_crs_to_crs` does,
/// since `proj_create` would otherwise read it as an operation rather than a CRS.
fn with_type_crs(crs: &str) -> String {
    let is_proj_string = ["proj=", "+proj=", "+init=", "+title="]
        .iter()
        .any(|start| crs.starts_with(start));
    if is_proj_string && !crs.contains("type=crs") {
        format!("{crs} +type=crs")
    } else {
        crs.to_owned()
    }
}

/// Checks that, with [`Accuracy::Best`], PROJ can use the best operation from `source` to `target`.
///
/// This has to be done while the plan is built,
/// as PROJ itself only fails with `ONLY_BEST=YES` once it transforms a coordinate.
/// It only picks the operation then, by the area the coordinate lies in.
///
/// # Safety
/// `ctx` must be alive, and `source` and `target` CRSs created in it.
unsafe fn check_best_usable(
    ctx: *mut PJ_CONTEXT,
    source: *const PJ,
    target: *const PJ,
    from: &str,
    to: &str,
) -> GeoComputeResult<()> {
    let candidates = operations(ctx, source, target, false);
    if candidates.is_empty() {
        // Without any operation at all, even a ballpark one,
        // the error PROJ gives on creating the transformation says more.
        return if operations(ctx, source, target, true).is_empty() {
            Ok(())
        } else {
            Err(GeoComputeError::NoAccurateOperation {
                from: from.to_owned(),
                to: to.to_owned(),
            })
        };
    }
    let mut grids = Vec::new();
    // This looks at every operation PROJ might pick, as we do not know yet where the data lies.
    for (i, operation) in candidates.iter().enumerate() {
        let hidden = candidates
            .iter()
            .enumerate()
            .any(|(j, other)| other.hides(operation, j < i));
        if operation.instantiable || hidden {
            continue;
        }
        for grid in &operation.missing_grids {
            if !grids.contains(grid) {
                grids.push(grid.clone());
            }
        }
    }
    if grids.is_empty() {
        return Ok(());
    }
    // TODO: Use the grids rather than fail on them, by one of these, which each needs a PR upstream:
    // - download them as needed, with PROJ's network access. The `proj` crate only sets that up
    //   through its `ProjBuilder`, not for a context of our own (`set_network_callbacks`).
    // - read them from `PROJ_DATA` once the user has downloaded them (e.g. with `projsync`).
    //   Nearly every grid is a GeoTIFF, which the bundled PROJ only reads with libtiff.
    //   `proj-sys` links libtiff dynamically (its `tiff` feature), so every wheel would have to ship it.
    //   A `proj-sys` option to link it statically avoids that.
    // - embed the most used ones in PROJ itself (`EMBED_GRIDS_DIRECTORY`, PROJ 9.6+),
    //   which `proj-sys` does not expose.
    // The user can then be pointed to that here, rather than to `accuracy="any"` only.
    Err(GeoComputeError::MissingGrids {
        from: from.to_owned(),
        to: to.to_owned(),
        grids,
    })
}

/// What [check_best_usable] needs to know of one operation PROJ might pick.
struct Operation {
    /// `[west, south, east, north]` in degrees, with `east` past 180 if it crosses the antimeridian.
    area: Option<[f64; 4]>,
    /// In metres, or negative if unknown.
    accuracy: f64,
    instantiable: bool,
    missing_grids: Vec<String>,
}

impl Operation {
    /// Whether PROJ will never use `other`, because this one is always a better pick.
    /// `earlier` says whether this one comes before `other` in PROJ's list.
    fn hides(&self, other: &Operation, earlier: bool) -> bool {
        // For each coordinate, PROJ looks at the operations whose area holds it
        // and picks the most accurate one (`pj_get_suggested_operation`).
        let better_pick = if self.accuracy == other.accuracy {
            // PROJ then picks the smaller area, or the first of two the same.
            earlier && self.area == other.area
        } else if self.accuracy < 0.0 || other.accuracy < 0.0 {
            // A pick of unknown accuracy is never replaced, and never replaces one.
            earlier
        } else {
            self.accuracy < other.accuracy
        };
        better_pick && contains(self.area, other.area)
    }
}

/// Whether area `outer` holds all of `inner` (see [`Operation::area`]).
fn contains(outer: Option<[f64; 4]>, inner: Option<[f64; 4]>) -> bool {
    // `None` is an unknown area, which PROJ takes as the whole world.
    let Some([west, south, east, north]) = outer else {
        return true;
    };
    let Some([inner_west, inner_south, inner_east, inner_north]) = inner else {
        return false;
    };
    // `inner` may lie past the antimeridian of `outer`.
    south <= inner_south
        && north >= inner_north
        && [0.0, 360.0]
            .iter()
            .any(|shift| west <= inner_west + shift && east >= inner_east + shift)
}

/// The operations PROJ might pick from `source` to `target`.
/// Like `proj_create_crs_to_crs` with `ONLY_BEST=YES`, it treats a grid PROJ cannot find as available.
///
/// # Safety
/// As in [check_best_usable].
unsafe fn operations(
    ctx: *mut PJ_CONTEXT,
    source: *const PJ,
    target: *const PJ,
    allow_ballpark: bool,
) -> Vec<Operation> {
    let factory = proj_create_operation_factory_context(ctx, ptr::null());
    if factory.is_null() {
        return Vec::new();
    }
    proj_operation_factory_context_set_allow_ballpark_transformations(
        ctx,
        factory,
        allow_ballpark.into(),
    );
    proj_operation_factory_context_set_spatial_criterion(
        ctx,
        factory,
        PROJ_SPATIAL_CRITERION_PROJ_SPATIAL_CRITERION_PARTIAL_INTERSECTION,
    );
    proj_operation_factory_context_set_grid_availability_use(
        ctx,
        factory,
        PROJ_GRID_AVAILABILITY_USE_PROJ_GRID_AVAILABILITY_KNOWN_AVAILABLE,
    );
    let list = proj_create_operations(ctx, source, target, factory);
    proj_operation_factory_context_destroy(factory);
    if list.is_null() {
        return Vec::new();
    }
    let operations = (0..proj_list_get_count(list))
        .filter_map(|i| {
            let pj = proj_list_get(ctx, list, i);
            if pj.is_null() {
                return None;
            }
            let operation = Operation {
                area: area_of_use(ctx, pj),
                accuracy: proj_coordoperation_get_accuracy(ctx, pj),
                instantiable: proj_coordoperation_is_instantiable(ctx, pj) != 0,
                missing_grids: missing_grids(ctx, pj),
            };
            proj_destroy(pj);
            Some(operation)
        })
        .collect();
    proj_list_destroy(list);
    operations
}

/// The area `operation` can be used in (see [`Operation::area`]).
///
/// # Safety
/// `ctx` must be alive, and `operation` created in it.
unsafe fn area_of_use(ctx: *mut PJ_CONTEXT, operation: *const PJ) -> Option<[f64; 4]> {
    let [mut west, mut south, mut east, mut north] = [0.0; 4];
    let known = proj_get_area_of_use(
        ctx,
        operation,
        &mut west,
        &mut south,
        &mut east,
        &mut north,
        ptr::null_mut(),
    ) != 0;
    // PROJ gives -1000 for each when the operation has an area without a box.
    (known && west > -1000.0).then(|| {
        let east = if east < west { east + 360.0 } else { east };
        [west, south, east, north]
    })
}

/// The names of the grids `operation` needs that PROJ cannot find.
///
/// # Safety
/// `ctx` must be alive, and `operation` created in it.
unsafe fn missing_grids(ctx: *mut PJ_CONTEXT, operation: *const PJ) -> Vec<String> {
    (0..proj_coordoperation_get_grid_used_count(ctx, operation))
        .filter_map(|i| {
            let mut name = ptr::null();
            let mut available = 0;
            let ok = proj_coordoperation_get_grid_used(
                ctx,
                operation,
                i,
                &mut name,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                &mut available,
            ) != 0;
            // `name` is owned by `operation`, so it is copied out before that is freed.
            (ok && available == 0 && !name.is_null())
                .then(|| CStr::from_ptr(name).to_string_lossy().into_owned())
        })
        .collect()
}

impl Drop for Transformation {
    fn drop(&mut self) {
        // SAFETY: both are owned, and the PJ is freed before the context it lives in.
        unsafe {
            if !self.pj.is_null() {
                proj_destroy(self.pj);
            }
            proj_context_destroy(self.ctx);
        }
    }
}

/// For a column of points.
/// A null point keeps its coordinates, and never fails.
pub fn reproject_coords(
    transformation: &Transformation,
    coords: &Coords,
    z: bool,
) -> GeoComputeResult<Coords> {
    assert!(
        !z || coords.dim().has_z(),
        "a z for coordinates without one"
    );
    let positions = reprojected(
        transformation,
        coords.ignoring_validity(),
        coords.validity(),
        z,
    )?;
    let axes = coords.ignoring_validity().with_positions(positions);
    Ok(Coords::from_valid(axes, coords.validity().cloned()))
}

/// [`reproject_coords`], for the coordinates of a nested kind, which are never null.
pub fn reproject_valid_coords(
    transformation: &Transformation,
    coords: &ValidCoords,
    z: bool,
) -> GeoComputeResult<ValidCoords> {
    assert!(
        !z || coords.dim().has_z(),
        "a z for coordinates without one"
    );
    let positions = reprojected(transformation, coords, None, z)?;
    Ok(coords.with_positions(positions))
}

/// The new positions of [`reproject_coords`] and [`reproject_valid_coords`].
/// Only the coordinates that `validity` has are reprojected.
fn reprojected(
    transformation: &Transformation,
    coords: &ValidCoords,
    validity: Option<&Bitmap>,
    z: bool,
) -> GeoComputeResult<[Option<Vec<f64>>; 3]> {
    let mut positions = copied_positions(coords, z);
    // Only the runs of points that are there go to PROJ,
    // so a null point keeps the coordinates it was copied with.
    reprojected_for_each_run(coords.len(), validity, |run| {
        reproject_positions_in_place(transformation, &mut positions, run, z);
        Ok(())
    })?;
    // One scan over every `x` rather than one per run,
    // so that many short runs between nulls stay cheap.
    if !did_batch_reproject_all(&positions[0]) {
        reprojected_for_each_run(coords.len(), validity, |run| {
            check_batch(transformation, coords, &positions[0][run.clone()], run, z)
        })?;
    }
    let [xs, ys, zs] = positions;
    Ok([Some(xs), Some(ys), z.then_some(zs)])
}

fn reprojected_for_each_run(
    len: usize,
    validity: Option<&Bitmap>,
    mut f: impl FnMut(Range<usize>) -> GeoComputeResult<()>,
) -> GeoComputeResult<()> {
    match validity {
        Some(validity) => {
            SlicesIterator::new(validity).try_for_each(|(start, len)| f(start..start + len))
        }
        None => f(0..len),
    }
}

fn copied_positions(coords: &ValidCoords, z: bool) -> [Vec<f64>; 3] {
    let zs = if z {
        coords.z().unwrap().to_vec()
    } else {
        Vec::new()
    };
    [coords.x().to_vec(), coords.y().to_vec(), zs]
}

/// Moves the positions in `range` through PROJ in a single call.
/// A coordinate PROJ fails on is marked as [failed_in_batch] rather than giving an error,
/// so [check_batch] has to follow.
fn reproject_positions_in_place(
    transformation: &Transformation,
    [xs, ys, zs]: &mut [Vec<f64>; 3],
    range: Range<usize>,
    z: bool,
) {
    let len = range.len();
    let stride = size_of::<f64>();
    let (zs, z_len) = if z {
        (zs[range.clone()].as_mut_ptr(), len)
    } else {
        (ptr::null_mut(), 0)
    };
    let (xs, ys) = (&mut xs[range.clone()], &mut ys[range]);
    // SAFETY: `pj` and its context are alive while `transformation` is.
    // PROJ reads and writes `len` values of each buffer it gets, which all hold that many.
    // A null buffer it reads as `0.0` for `z` and as "no time given" for `t`.
    unsafe {
        // PROJ logs every coordinate it fails on to stderr.
        // It is silenced here, so that only the retry of a failed coordinate logs it.
        let log_level = proj_log_level(transformation.ctx, PJ_LOG_LEVEL_PJ_LOG_NONE);
        proj_trans_generic(
            transformation.pj,
            PJ_DIRECTION_PJ_FWD,
            xs.as_mut_ptr(),
            stride,
            len,
            ys.as_mut_ptr(),
            stride,
            len,
            zs,
            stride,
            z_len,
            ptr::null_mut(),
            0,
            0,
        );
        proj_log_level(transformation.ctx, log_level);
    }
}

/// Whether [reproject_positions_in_place] failed on the position whose new `x` this is.
/// A coordinate can also come out infinite without failing, e.g. one that went in infinite.
/// On its own, it then comes out the same again.
#[inline(always)]
fn failed_in_batch(x: f64) -> bool {
    x == f64::INFINITY
}

#[inline(always)]
fn did_batch_reproject_all(new_xs: &[f64]) -> bool {
    // Does not stop at the first that failed, so that it vectorises.
    new_xs.iter().fold(true, |ok, &x| ok & !failed_in_batch(x))
}

/// Gives PROJ's error for the first of `vertices` that [reproject_positions_in_place] failed on,
/// by reprojecting it once more, on its own.
/// `new_xs` holds the new `x` the batch gave each of `vertices`.
#[inline(always)]
fn check_batch(
    transformation: &Transformation,
    original: &ValidCoords,
    new_xs: &[f64],
    vertices: Range<usize>,
    z: bool,
) -> GeoComputeResult<()> {
    if did_batch_reproject_all(new_xs) {
        return Ok(());
    }
    for (i, &x) in vertices.zip(new_xs) {
        if failed_in_batch(x) {
            // PERF: `position` checks z for every vertex; the axis slices, taken once, would skip
            // that (as in `distance`). Only failed vertices get here, so it is rarely worth it.
            let position = if z {
                original.position::<true>(i)
            } else {
                original.position::<false>(i)
            };
            // Comes back fine for one that went in infinite, which keeps its value from the batch.
            reproject_position(transformation, position)?;
        }
    }
    Ok(())
}

/// Checks that PROJ reprojected each of the `vertices` in `reprojected`.
/// It is [ReprojectedXy::check] for coordinates made with [ReprojectedXy::into_coords].
#[inline(always)]
pub(crate) fn check_reprojected(
    transformation: &Transformation,
    original: &ValidCoords,
    reprojected: &ValidCoords,
    vertices: Range<usize>,
) -> GeoComputeResult<()> {
    let x = &reprojected.x()[vertices.clone()];
    check_batch(transformation, original, x, vertices, false)
}

/// A run of vertices, with their `x` and `y` moved through PROJ in a single call.
pub struct ReprojectedXy {
    x: Vec<f64>,
    y: Vec<f64>,
    first_vertex: usize,
}

impl ReprojectedXy {
    pub(crate) fn new(
        transformation: &Transformation,
        coords: &ValidCoords,
        vertices: Range<usize>,
    ) -> Self {
        let mut positions = [
            coords.x()[vertices.clone()].to_vec(),
            coords.y()[vertices.clone()].to_vec(),
            Vec::new(),
        ];
        reproject_positions_in_place(transformation, &mut positions, 0..vertices.len(), false);
        let [x, y, _] = positions;
        Self {
            x,
            y,
            first_vertex: vertices.start,
        }
    }

    /// Checks that PROJ reprojected every one of `vertices`, giving the error of the first it failed on.
    /// `transformation` and `coords` must be the ones it was made with.
    #[inline(always)]
    pub(crate) fn check(
        &self,
        transformation: &Transformation,
        coords: &ValidCoords,
        vertices: Range<usize>,
    ) -> GeoComputeResult<()> {
        let x = &self.x[vertices.start - self.first_vertex..vertices.end - self.first_vertex];
        check_batch(transformation, coords, x, vertices, false)
    }

    /// Builds coordinates from `original`, with the reprojected `x` and `y` in place of its own.
    /// They share its other axes.
    ///
    /// `original` must be all of the coordinates this was made from.
    pub(crate) fn into_coords(self, original: &ValidCoords) -> ValidCoords {
        debug_assert!(
            self.first_vertex == 0 && self.x.len() == original.len(),
            "made from every coordinate of `original`"
        );
        original.with_positions([Some(self.x), Some(self.y), None])
    }

    /// The `x` and `y` of vertex `i` of the coordinates.
    /// `i` must lie in its vertices, in a run that passed [check](Self::check).
    #[inline(always)]
    pub(crate) fn xy(&self, i: usize) -> (f64, f64) {
        let j = i - self.first_vertex;
        (self.x[j], self.y[j])
    }
}

/// Reprojects one `[x, y, z]` through PROJ (see the module docs).
pub(crate) fn reproject_position(
    transformation: &Transformation,
    [x, y, z]: [f64; 3],
) -> GeoComputeResult<[f64; 3]> {
    let pj = transformation.pj;
    // SAFETY: `pj` is alive while `transformation` is. Every field of the union is 4 f64s.
    let (out, errno) = unsafe {
        proj_errno_reset(pj);
        let xyzt = PJ_XYZT {
            x,
            y,
            z,
            t: f64::INFINITY,
        };
        let out = proj_trans(pj, PJ_DIRECTION_PJ_FWD, PJ_COORD { xyzt });
        (out.xyzt, proj_errno(pj))
    };
    if errno != 0 {
        return Err(GeoComputeError::Reproject {
            position: (x, y),
            // PROJ's error when the best operation fails with `ONLY_BEST=YES`, rather than the coordinate.
            best_unavailable: transformation.accuracy == Accuracy::Best
                && errno == PROJ_ERR_COORD_TRANSFM_NO_OPERATION as c_int,
            // SAFETY: the context is alive while `transformation` is.
            source: ProjError::Conversion(unsafe { errno_string(transformation.ctx, errno) }),
        });
    }
    Ok([out.x, out.y, out.z])
}

/// What PROJ last reported going wrong in `ctx`.
///
/// # Safety
/// `ctx` must be alive.
unsafe fn context_error(ctx: *mut PJ_CONTEXT) -> String {
    errno_string(ctx, proj_context_errno(ctx))
}

/// PROJ's message for `errno`, copied out.
///
/// # Safety
/// `ctx` must be alive.
unsafe fn errno_string(ctx: *mut PJ_CONTEXT, errno: c_int) -> String {
    // PROJ owns the message, which is copied out before the next call.
    let message = proj_context_errno_string(ctx, errno);
    if message.is_null() {
        "unknown error".to_owned()
    } else {
        CStr::from_ptr(message).to_string_lossy().into_owned()
    }
}

// Rust-only: no CRS pair reachable from Python is known to hit these cases.
#[cfg(test)]
mod tests {
    use super::*;

    fn operation(area: Option<[f64; 4]>, accuracy: f64) -> Operation {
        Operation {
            area,
            accuracy,
            instantiable: true,
            missing_grids: Vec::new(),
        }
    }

    #[test]
    fn an_area_across_the_antimeridian_holds_one_past_it() {
        let pacific = Some([170.0, -50.0, 190.0, 0.0]);
        assert!(contains(pacific, Some([-175.0, -40.0, -172.0, -30.0])));
        assert!(!contains(pacific, Some([-165.0, -40.0, -160.0, -30.0])));
        assert!(!contains(pacific, None));
        assert!(contains(None, pacific));
    }

    // Mirrors the choice in `pj_get_suggested_operation` (PROJ's `trans.cpp`).
    #[test]
    fn only_the_operation_proj_would_pick_hides_another() {
        let conus = Some([-125.0, 24.0, -66.0, 50.0]);
        let new_york = Some([-80.0, 40.0, -71.0, 45.0]);
        assert!(operation(conus, 0.1).hides(&operation(new_york, 1.0), false));
        assert!(!operation(new_york, 0.1).hides(&operation(conus, 1.0), true));
        assert!(!operation(conus, 1.0).hides(&operation(new_york, 0.1), true));
        // A first pick of unknown accuracy is kept, whatever comes after it.
        assert!(operation(conus, -1.0).hides(&operation(new_york, 1.0), true));
        assert!(operation(conus, 1.0).hides(&operation(new_york, -1.0), true));
        assert!(!operation(conus, 1.0).hides(&operation(new_york, -1.0), false));
        // Of the same accuracy, known or not, the smaller area wins.
        assert!(!operation(conus, -1.0).hides(&operation(new_york, -1.0), true));
        assert!(!operation(conus, 1.0).hides(&operation(new_york, 1.0), true));
        assert!(operation(conus, 1.0).hides(&operation(conus, 1.0), true));
    }
}
