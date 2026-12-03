//! The rules for single coordinates.
//! They decide which coordinate is the empty point, which is not finite, and which lies outside the bounds,
//! as the Python `filter_coordinates` and `fix_out_of_bounds` document.
//!
//! [selected_coords] marks the coordinates a [CoordinateSelection] selects, in one pass.
//! [super::selected_coords](mod@super::selected_coords) acts on them.
//! The validity checks reject the rows holding one ([which_are_not_selected]).
//! A measuring kernel fails the rows holding one outside a [BoundsCheck] ([failed_bounds_check]).

use geopolars_views::ValidCoords;
use polars_arrow::bitmap::Bitmap;

use crate::{GeoComputeError, GeoComputeResult, OnOutOfBounds, OnOutside};

/// Where `x` and `y` may lie, as `[xmin, ymin, xmax, ymax]`, ends included.
pub type Bounds = [f64; 4];

/// Which coordinates to select for not being finite, or for being empty.
/// See `NonFinite` in Python, without its `action` and `short_lines`.
#[derive(Debug, Clone, Copy, Default)]
pub struct NonFinite {
    pub select_non_finite: bool,
    pub select_empty: bool,
    pub include_z: bool,
    pub include_m: bool,
}

/// Which coordinates to select.
/// A coordinate is selected if either check selects it.
#[derive(Debug, Clone, Copy, Default)]
pub struct CoordinateSelection {
    pub non_finite: Option<NonFinite>,
    /// The bounds outside which a coordinate is selected.
    /// The empty point is never selected for lying outside them.
    pub bounds: Option<Bounds>,
}

impl CoordinateSelection {
    pub fn selects_anything(&self) -> bool {
        self.non_finite.is_some() || self.bounds.is_some()
    }
}

/// Whether a coordinate is NaN on every axis it has, which makes it the empty point.
/// Pass `None` for an axis that is not there.
#[inline(always)]
fn is_empty_value(x: f64, y: f64, z: Option<f64>, m: Option<f64>) -> bool {
    x.is_nan() & y.is_nan() & z.is_none_or(f64::is_nan) & m.is_none_or(f64::is_nan)
}

/// [is_empty_value] for coordinate `i`.
#[inline(always)]
pub(crate) fn is_empty_point(coords: &ValidCoords, i: usize) -> bool {
    let (z, m) = (coords.z().map(|z| z[i]), coords.m().map(|m| m[i]));
    is_empty_value(coords.x()[i], coords.y()[i], z, m)
}

/// Whether a coordinate has a NaN or infinite value.
/// Pass `None` for an axis that is not there, or that is left out.
#[inline(always)]
pub(crate) fn is_non_finite_value(x: f64, y: f64, z: Option<f64>, m: Option<f64>) -> bool {
    !(x.is_finite() & y.is_finite() & z.is_none_or(f64::is_finite) & m.is_none_or(f64::is_finite))
}

/// Whether a finite `x` or `y` lies outside `bounds`.
/// A NaN or infinite value never does, so neither does the empty point.
/// [NonFinite] selects those instead.
#[inline(always)]
pub(crate) fn is_outside(bounds: &Bounds, x: f64, y: f64) -> bool {
    let [xmin, ymin, xmax, ymax] = *bounds;
    ((x < xmin) | (xmax < x)) & x.is_finite() | ((y < ymin) | (ymax < y)) & y.is_finite()
}

/// Whether none of `x` and `y` lies outside `bounds`.
#[inline(always)]
fn has_none_outside(bounds: &Bounds, x: &[f64], y: &[f64]) -> bool {
    // Does not stop at the first outside, so that it vectorises.
    x.iter()
        .zip(y)
        .fold(true, |ok, (&x, &y)| ok & !is_outside(bounds, x, y))
}

/// The first `x` and `y` that lie outside `bounds`, if any.
#[inline(always)]
fn first_outside(bounds: &Bounds, x: &[f64], y: &[f64]) -> Option<(f64, f64)> {
    if has_none_outside(bounds, x, y) {
        return None;
    }
    x.iter()
        .zip(y)
        .map(|(&x, &y)| (x, y))
        .find(|&(x, y)| is_outside(bounds, x, y))
}

/// A check that a measured row has no coordinate outside `bounds` (see [is_outside]),
/// and what becomes of a row that does.
/// Implements `on_out_of_bounds` and `distortion`, which `geopolars/docs/source/reference/common_arguments.rst` documents.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundsCheck {
    pub bounds: Bounds,
    pub on_outside: OnOutside,
    pub against: CheckedAgainst,
}

/// What [BoundsCheck::bounds] are, which decides the error a row outside them fails with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CheckedAgainst {
    /// The bounds of the CRS, for `on_out_of_bounds`.
    CrsBounds,
    /// The region where the CRS distorts by at most `max_distortion`, for `distortion`.
    LowDistortion { max_distortion: f64 },
}

impl BoundsCheck {
    /// The check of `on_out_of_bounds`, `None` when it checks nothing.
    pub fn crs_bounds(bounds: Option<Bounds>, on_out_of_bounds: OnOutOfBounds) -> Option<Self> {
        let on_outside = match on_out_of_bounds {
            OnOutOfBounds::Ignore => return None,
            OnOutOfBounds::Error => OnOutside::Error,
            OnOutOfBounds::Null => OnOutside::Null,
        };
        Some(Self {
            bounds: bounds?,
            on_outside,
            against: CheckedAgainst::CrsBounds,
        })
    }

    /// The check of a `DistortionCheck`, against the region `resolve_distance_method` found.
    pub fn low_distortion(region: Bounds, on_outside: OnOutside, max_distortion: f64) -> Self {
        Self {
            bounds: region,
            on_outside,
            against: CheckedAgainst::LowDistortion { max_distortion },
        }
    }

    /// What a row with a coordinate at `position` outside the bounds gets instead of its measurement.
    /// A row that fails goes to `on_row_error`.
    pub(crate) fn row_outside_at<T>(&self, position: (f64, f64)) -> GeoComputeResult<Option<T>> {
        match self.on_outside {
            OnOutside::Null => Ok(None),
            OnOutside::Error => Err(match self.against {
                CheckedAgainst::CrsBounds => GeoComputeError::OutOfBounds {
                    position,
                    bounds: self.bounds,
                },
                CheckedAgainst::LowDistortion { max_distortion } => {
                    GeoComputeError::OutsideRegion {
                        position,
                        region: self.bounds,
                        max_distortion,
                    }
                }
            }),
        }
    }
}

/// What a row with the coordinates `x` and `y` gets instead of its measurement,
/// if one lies outside the bounds of `check`.
/// Never fails a row if `CHECK=false`, so that the check compiles away.
#[inline(always)]
pub(crate) fn failed_bounds_check<const CHECK: bool>(
    check: Option<&BoundsCheck>,
    x: &[f64],
    y: &[f64],
) -> Option<GeoComputeResult<Option<f64>>> {
    let check = check.filter(|_| CHECK)?;
    first_outside(&check.bounds, x, y).map(|position| check.row_outside_at(position))
}

/// Packs `bits` bits into a word.
/// Bit `j` is set where `is_set(start + j)`.
#[inline(always)]
fn word_from_fn(start: usize, bits: usize, is_set: &impl Fn(usize) -> bool) -> u64 {
    (0..bits).fold(0u64, |word, j| word | (u64::from(is_set(start + j)) << j))
}

/// A bitmap of `len` bits, with bit `i` set where `is_set(i)`.
/// The bits are packed 64 at a time, which lets a branchless `is_set` compile to SIMD.
/// `may_be_set` has to hold wherever `is_set` does.
/// It is tested first, and `is_set` only for the 64 bits around one where it holds.
#[inline(always)]
fn bitmap_from_fn(
    len: usize,
    may_be_set: impl Fn(usize) -> bool,
    is_set: impl Fn(usize) -> bool,
) -> Bitmap {
    let word_of = |start: usize, bits: usize| {
        if word_from_fn(start, bits, &may_be_set) == 0 {
            0
        } else {
            word_from_fn(start, bits, &is_set)
        }
    };
    let mut bytes = Vec::with_capacity(len.div_ceil(64) * 8);
    for start in (0..len - len % 64).step_by(64) {
        bytes.extend_from_slice(&word_of(start, 64).to_le_bytes());
    }
    if !len.is_multiple_of(64) {
        bytes.extend_from_slice(&word_of(len - len % 64, len % 64).to_le_bytes());
    }
    Bitmap::from_u8_vec(bytes, len)
}

/// Marks the selected coordinates as [selected_coords] does, with each check as a const flag.
/// `filter` is only read with `CHECK_NON_FINITE=true`, and `bounds` with `CHECK_BOUNDS=true`.
fn selected_coords_with<
    const CHECK_NON_FINITE: bool,
    const CHECK_BOUNDS: bool,
    const Z: bool,
    const M: bool,
>(
    coords: &ValidCoords,
    filter: NonFinite,
    bounds: &Bounds,
) -> Bitmap {
    let len = coords.len();
    // Sliced to `len` up front, so that indexing them below needs no bounds checks.
    let (x, y) = (&coords.x()[..len], &coords.y()[..len]);
    let z = if Z {
        &coords.z().expect("a z, with `Z`")[..len]
    } else {
        &[]
    };
    let m = if M {
        &coords.m().expect("an m, with `M`")[..len]
    } else {
        &[]
    };
    let NonFinite {
        select_non_finite,
        select_empty,
        include_z,
        include_m,
    } = filter;
    // The rules below take values rather than `ValidCoords`,
    // so that the pass has no branches within a run of 64 coordinates, and compiles to SIMD.
    let z_of = |i: usize| Z.then(|| z[i]);
    let m_of = |i: usize| M.then(|| m[i]);
    let is_non_finite = |i: usize| {
        let (z, m) = (z_of(i).filter(|_| include_z), m_of(i).filter(|_| include_m));
        CHECK_NON_FINITE & is_non_finite_value(x[i], y[i], z, m)
    };
    let is_out_of_bounds = |i: usize| CHECK_BOUNDS & is_outside(bounds, x[i], y[i]);
    // The empty point is NaN in x, so it is never finite, but never outside any bounds either.
    // Whether a coordinate is empty therefore only matters for one that is not finite.
    bitmap_from_fn(
        len,
        |i| is_non_finite(i) | is_out_of_bounds(i),
        |i| {
            let empty = is_empty_value(x[i], y[i], z_of(i), m_of(i));
            let selected_by_non_finite =
                is_non_finite(i) & ((empty & select_empty) | (!empty & select_non_finite));
            selected_by_non_finite | is_out_of_bounds(i)
        },
    )
}

/// Which of `coords` `selection` selects, as set bits.
/// `None` when it does not [select anything](CoordinateSelection::selects_anything).
pub fn selected_coords(coords: &ValidCoords, selection: &CoordinateSelection) -> Option<Bitmap> {
    if !selection.selects_anything() {
        return None;
    }
    let filter = selection.non_finite.unwrap_or_default();
    let bounds = selection.bounds.unwrap_or_default();
    let dim = coords.dim();
    let check_non_finite = selection.non_finite.is_some();
    let check_bounds = selection.bounds.is_some();
    Some(with_const_flags!(
        CHECK_NON_FINITE = check_non_finite,
        CHECK_BOUNDS = check_bounds,
        Z = dim.has_z(),
        M = dim.has_m();
        selected_coords_with::<CHECK_NON_FINITE, CHECK_BOUNDS, Z, M>(coords, filter, &bounds)
    ))
}

pub(crate) fn which_are_not_selected(
    coords: &ValidCoords,
    selection: &CoordinateSelection,
) -> Option<Bitmap> {
    selected_coords(coords, selection).map(|selected| !&selected)
}
