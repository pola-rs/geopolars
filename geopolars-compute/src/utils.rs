//! Helpers shared by kernels.
//! See "Helpers" in docs/source/development/geo/kernel-implementation-guide.md.

use std::ops::Range;

use geopolars_views::output::succeeded;
use geopolars_views::{List, ValidCoords, ValidList};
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
///
/// `len` must be the number of coordinates `ranges` hold in total.
pub(crate) fn copy_ranges(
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

/// [copy_ranges], copying z only if `Z=true`, and m only if `M=true`.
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

/// Copies the rings of each of `runs` (a range of `rings`).
///
/// Does one list of rings per run, in the order of `runs`.
/// returns the offsets of the resulting lists, the offsets of the copied rings, and the copied coordinates.
pub(crate) fn copy_ring_runs(
    rings: &ValidList,
    coords: &ValidCoords,
    runs: impl Iterator<Item = Range<usize>> + Clone,
) -> (OffsetsBuffer<i64>, ValidList, ValidCoords) {
    let run_offsets = offsets_of(runs.clone().map(|run| run.len()));
    let ring_lengths = runs
        .clone()
        .flat_map(|run| run.map(|ring| rings.range(ring).len()));
    // Sized from the number of rings, as a `flat_map` gives no size hint.
    let mut ring_offsets = Offsets::with_capacity(*run_offsets.last() as usize);
    ring_offsets
        .try_extend_from_lengths(ring_lengths)
        .unwrap_or_else(|_| unreachable!("no more items than the input"));
    let len = *ring_offsets.last() as usize;
    // The rings of a run sit next to each other, so its coordinates are one slice per axis.
    let coords = copy_ranges(coords, runs.map(|run| rings.span(run)), len);
    (
        run_offsets,
        ValidList::from_offsets(ring_offsets.into()),
        coords,
    )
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
