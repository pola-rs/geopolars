//! `on_out_of_bounds`: the option itself, and the check that `area`, `distance`, and `length` share.

#[cfg(feature = "native")]
use std::ops::Range;

#[cfg(feature = "native")]
use geopolars_views::ValidCoords;

#[cfg(feature = "native")]
use crate::native::{first_outside, Bounds};
#[cfg(feature = "native")]
use crate::{GeoComputeError, GeoComputeResult};

/// What a kernel does with a row holding a coordinate outside the bounds of its CRS.
/// Implements `on_out_of_bounds`, which `geopolars/docs/source/reference/common_arguments.rst` documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnOutOfBounds {
    Ignore,
    Error,
    Null,
}

/// Splits `bounds` into whether to check them (the `CHECK_BOUNDS` of [out_of_bounds_outcome])
/// and the bounds themselves, dropping them for [OnOutOfBounds::Ignore].
/// The bounds are a placeholder when there is no check.
#[cfg(feature = "native")]
pub(crate) fn split_bounds(
    bounds: Option<Bounds>,
    on_out_of_bounds: OnOutOfBounds,
) -> (bool, Bounds) {
    let bounds = bounds.filter(|_| on_out_of_bounds != OnOutOfBounds::Ignore);
    (bounds.is_some(), bounds.unwrap_or_default())
}

/// What a row gets instead of being measured, if one of `vertices` of `coords` lies outside `bounds`:
/// null, or an [OutOfBounds](GeoComputeError::OutOfBounds) error for `on_row_error` to handle.
/// `None` if none does, or without `CHECK_BOUNDS`.
#[cfg(feature = "native")]
#[inline(always)]
pub(crate) fn out_of_bounds_outcome<const CHECK_BOUNDS: bool, T>(
    coords: &ValidCoords,
    vertices: Range<usize>,
    bounds: &Bounds,
    on_out_of_bounds: OnOutOfBounds,
) -> Option<GeoComputeResult<Option<T>>> {
    if !CHECK_BOUNDS {
        return None;
    }
    let (x, y) = (&coords.x()[vertices.clone()], &coords.y()[vertices]);
    let position = first_outside(bounds, x, y)?;
    // `Ignore` never gets here, as it gives `CHECK_BOUNDS=false`.
    Some(match on_out_of_bounds {
        OnOutOfBounds::Null => Ok(None),
        _ => Err(GeoComputeError::OutOfBounds {
            position,
            bounds: *bounds,
        }),
    })
}
