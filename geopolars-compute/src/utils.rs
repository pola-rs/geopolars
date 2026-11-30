//! Helpers shared by kernels.
//! See "Helpers" in docs/source/development/geo/kernel-implementation-guide.md.

use std::ops::Range;

use geopolars_views::output::succeeded;
use geopolars_views::{List, ValidCoords};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::compute::utils::combine_validities_and;
use polars_arrow::offset::{Offsets, OffsetsBuffer};

/// Builds the offsets of a list array from the length of each list, starting at zero.
pub(crate) fn offsets_of(lengths: impl Iterator<Item = usize>) -> OffsetsBuffer<i64> {
    Offsets::try_from_lengths(lengths)
        .unwrap_or_else(|_| unreachable!("no more items than the input"))
        .into()
}

/// Copies the coordinates into new buffers, reversing each of `ranges`.
/// `ranges` is iterated once per axis.
pub(crate) fn with_ranges_reversed(
    coords: &ValidCoords,
    ranges: impl Iterator<Item = Range<usize>> + Clone,
) -> ValidCoords {
    let reversed = |axis: &[f64]| {
        let mut axis = axis.to_vec();
        for range in ranges.clone() {
            axis[range].reverse();
        }
        axis
    };
    ValidCoords::from_axes((
        reversed(coords.x()),
        reversed(coords.y()),
        coords.z().map(reversed),
        coords.m().map(reversed),
    ))
}

/// Copies the coordinates at `ranges` into new buffers, in order.
/// `ranges` is iterated twice, once to size the buffers and once to copy.
pub(crate) fn copy_ranges(
    coords: &ValidCoords,
    ranges: impl Iterator<Item = Range<usize>> + Clone,
) -> ValidCoords {
    copy_ranges_of_len(coords, ranges.clone(), ranges_len(ranges))
}

fn ranges_len(ranges: impl Iterator<Item = Range<usize>>) -> usize {
    ranges.map(|range| range.len()).sum()
}

/// [copy_ranges], for a caller that already knows the `len` coordinates `ranges` hold in total.
pub(crate) fn copy_ranges_of_len(
    coords: &ValidCoords,
    ranges: impl Iterator<Item = Range<usize>>,
    len: usize,
) -> ValidCoords {
    match (coords.z().is_some(), coords.m().is_some()) {
        (false, false) => copy_ranges_with::<false, false>(coords, ranges, len),
        (true, false) => copy_ranges_with::<true, false>(coords, ranges, len),
        (false, true) => copy_ranges_with::<false, true>(coords, ranges, len),
        (true, true) => copy_ranges_with::<true, true>(coords, ranges, len),
    }
}

/// [copy_ranges_of_len], copying z only if `Z=true`, and m only if `M=true`.
/// `coords` must have every axis that is copied.
#[inline(always)]
fn copy_ranges_with<const Z: bool, const M: bool>(
    coords: &ValidCoords,
    ranges: impl Iterator<Item = Range<usize>>,
    len: usize,
) -> ValidCoords {
    let (src_x, src_y) = (coords.x(), coords.y());
    let (src_z, src_m) = (
        coords.z().filter(|_| Z).unwrap_or_default(),
        coords.m().filter(|_| M).unwrap_or_default(),
    );
    let (mut x, mut y) = (Vec::with_capacity(len), Vec::with_capacity(len));
    let mut z = Vec::with_capacity(if Z { len } else { 0 });
    let mut m = Vec::with_capacity(if M { len } else { 0 });
    for range in ranges {
        x.extend_from_slice(&src_x[range.clone()]);
        y.extend_from_slice(&src_y[range.clone()]);
        if Z {
            z.extend_from_slice(&src_z[range.clone()]);
        }
        if M {
            m.extend_from_slice(&src_m[range]);
        }
    }
    debug_assert_eq!(x.len(), len);
    ValidCoords::from_axes((x, y, Z.then_some(z), M.then_some(m)))
}

/// The most coordinates [merged_where_contiguous] merges runs up to.
/// `copy_ranges` copies a run one axis at a time, so this is 2 KB per copy.
/// From about 4 KB on (depending on the CPU), glibc's `memcpy` switches to `rep movsb`.
/// That is slow here: after a dropped coordinate, the copy's destination is no longer aligned like its source.
const MAX_MERGED_RUN: usize = 256;

/// `runs`, with neighbouring runs merged: one that starts where the previous one ends is joined to it.
/// A merged run holds at most [MAX_MERGED_RUN] coordinates; a longer run stays as it is.
/// Where most runs touch, this turns them into far fewer copies.
pub(crate) fn merged_where_contiguous(
    runs: impl Iterator<Item = Range<usize>> + Clone,
) -> impl Iterator<Item = Range<usize>> + Clone {
    let mut runs = runs.peekable();
    std::iter::from_fn(move || {
        let mut merged = runs.next()?;
        while let Some(next) = runs
            .next_if(|next| next.start == merged.end && next.end - merged.start <= MAX_MERGED_RUN)
        {
            merged.end = next.end;
        }
        Some(merged)
    })
}

/// Copies the coordinates at `indices` into new buffers, in that order.
pub(crate) fn gathered(coords: &ValidCoords, indices: &[usize]) -> ValidCoords {
    let gather = |axis: &[f64]| indices.iter().map(|&i| axis[i]).collect::<Vec<_>>();
    ValidCoords::from_axes((
        gather(coords.x()),
        gather(coords.y()),
        coords.z().map(gather),
        coords.m().map(gather),
    ))
}

/// Marks the rows at `failed` as null, on top of those that already are.
pub(crate) fn with_null_at(rows: List, failed: &[usize]) -> List {
    let validity = validity_with_null_at(&rows, failed);
    rows.with_validity(validity)
}

pub(crate) fn validity_with_null_at(rows: &List, failed: &[usize]) -> Option<Bitmap> {
    combine_validities_and(rows.validity(), succeeded(rows.len(), failed).as_ref())
}
