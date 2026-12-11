//! Helpers shared by kernels.
//! See "Helpers" in docs/source/geo/development/kernel-implementation-guide.md.

use std::ops::Range;
use std::{array, mem};

use geopolars_views::{
    LineStringArray, List, MultiLineStringArray, MultiPointArray, MultiPolygonArray, PointArray,
    PolygonArray, ValidCoords, ValidList,
};
use polars_arrow::array::PrimitiveArray;

use crate::inner_nulls::MaskedParts;
use polars_arrow::bitmap::{Bitmap, MutableBitmap};
use polars_arrow::compute::utils::{combine_validities_and, combine_validities_and3};
use polars_arrow::offset::{Offsets, OffsetsBuffer};

/// Builds the offsets of a list array from the length of each list, starting at zero.
pub(crate) fn offsets_of(lengths: impl Iterator<Item = usize>) -> OffsetsBuffer<i64> {
    Offsets::try_from_lengths(lengths)
        .unwrap_or_else(|_| unreachable!("no more items than the input"))
        .into()
}

#[inline(always)]
fn word_from_fn(start: usize, bits: usize, is_set: &impl Fn(usize) -> bool) -> u64 {
    (0..bits).fold(0u64, |word, j| word | (u64::from(is_set(start + j)) << j))
}

/// Builds a bitmap of `len` bits, setting bit `i` where `is_set(i)`.
/// The bits are packed 64 at a time, which lets a branchless `is_set` compile to SIMD.
///
/// `may_be_set` has to hold wherever `is_set` does.
#[inline(always)]
pub(crate) fn bitmap_from_fn(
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

pub fn one_per_row(len: usize, validity: Option<&Bitmap>) -> List {
    List::from_offsets(offsets_of(std::iter::repeat_n(1, len)), validity.cloned())
}

/// Each linestring as a multilinestring of that one linestring.
pub fn one_line_per_row(lines: LineStringArray) -> MultiLineStringArray {
    MultiLineStringArray::from_parts(
        one_per_row(lines.rows.len(), lines.rows.validity()),
        lines.rows.ignoring_validity().clone(),
        lines.coords,
    )
}

pub fn one_polygon_per_row(polygons: PolygonArray) -> MultiPolygonArray {
    MultiPolygonArray::from_parts(
        one_per_row(polygons.rows.len(), polygons.rows.validity()),
        polygons.rows.ignoring_validity().clone(),
        polygons.rings,
        polygons.coords,
    )
}

/// Combines the validity of `base` and `parts` into that of a result built out of them.
/// A null row of `parts` only makes the result null with [NullParts::Null](crate::NullParts::Null).
/// Each takes the validity of its rows.
pub fn rows_validity(
    base: Option<&Bitmap>,
    parts: Option<&Bitmap>,
    null_parts: crate::NullParts,
) -> Option<Bitmap> {
    match null_parts {
        crate::NullParts::Drop => base.cloned(),
        crate::NullParts::Null => combine_validities_and(base, parts),
    }
}

/// Whether the `x` or `y` of `position` is NaN, or its `z` if `Z=true`.
#[inline(always)]
pub(crate) fn has_nan<const Z: bool>([x, y, z]: [f64; 3]) -> bool {
    x.is_nan() || y.is_nan() || (Z && z.is_nan())
}

/// Whether the `x` and `y` of `position` are finite, and its `z` if `Z=true`.
#[inline(always)]
pub fn is_finite<const Z: bool>([x, y, z]: [f64; 3]) -> bool {
    x.is_finite() && y.is_finite() && (!Z || z.is_finite())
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

/// [f64_array](geopolars_views::output::f64_array), with a row null where `a` or `b` is, and at the rows in `failed`.
pub(crate) fn f64_array_masked(
    values: Vec<f64>,
    a: Option<&Bitmap>,
    b: Option<&Bitmap>,
    failed: &[usize],
) -> PrimitiveArray<f64> {
    let measured = succeeded(values.len(), failed);
    let validity = combine_validities_and3(a, b, measured.as_ref());
    PrimitiveArray::from_vec(values).with_validity(validity)
}

/// Every one of `len` rows but those in `failed`.
/// `None` when nothing failed.
pub(crate) fn succeeded(len: usize, failed: &[usize]) -> Option<Bitmap> {
    (!failed.is_empty()).then(|| {
        let mut succeeded = MutableBitmap::from_len_set(len);
        for &i in failed {
            succeeded.set(i, false);
        }
        Bitmap::from(succeeded)
    })
}

const NO_OVERFLOW: &str = "no more items than the input";

/// A geometry array as its rows, the `N` list levels below them (outermost first),
/// and its coordinates.
pub(crate) struct Nested<'a, const N: usize> {
    /// `None` if row `i` is coordinate `i`, as for points.
    rows: Option<&'a List>,
    pub(crate) validity: Option<&'a Bitmap>,
    pub(crate) levels: [&'a ValidList; N],
    pub(crate) coords: &'a ValidCoords,
}

impl<const N: usize> Nested<'_, N> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.rows.map_or(self.coords.len(), List::len)
    }

    #[inline(always)]
    fn items(&self, i: usize) -> Range<usize> {
        self.rows.map_or(i..i + 1, |rows| rows.range(i))
    }

    #[inline(always)]
    fn is_valid(&self, i: usize) -> bool {
        self.validity.is_none_or(|validity| validity.get_bit(i))
    }
}

impl<'a> From<&'a PointArray> for Nested<'a, 0> {
    fn from(array: &'a PointArray) -> Self {
        Nested {
            rows: None,
            validity: array.coords.validity(),
            levels: [],
            coords: array.coords.ignoring_validity(),
        }
    }
}

impl<'a> From<&'a MultiPointArray> for Nested<'a, 0> {
    fn from(array: &'a MultiPointArray) -> Self {
        Nested {
            rows: Some(&array.rows),
            validity: array.rows.validity(),
            levels: [],
            coords: &array.coords,
        }
    }
}

impl<'a> From<&'a MultiLineStringArray> for Nested<'a, 1> {
    fn from(array: &'a MultiLineStringArray) -> Self {
        Nested {
            rows: Some(&array.rows),
            validity: array.rows.validity(),
            levels: [&array.lines],
            coords: &array.coords,
        }
    }
}

impl<'a> From<&'a PolygonArray> for Nested<'a, 1> {
    fn from(array: &'a PolygonArray) -> Self {
        Nested {
            rows: Some(&array.rows),
            validity: array.rows.validity(),
            levels: [&array.rings],
            coords: &array.coords,
        }
    }
}

impl<'a> From<&'a MultiPolygonArray> for Nested<'a, 2> {
    fn from(array: &'a MultiPolygonArray) -> Self {
        Nested {
            rows: Some(&array.rows),
            validity: array.rows.validity(),
            levels: [&array.polygons, &array.rings],
            coords: &array.coords,
        }
    }
}

impl<T> MaskedParts<T> {
    /// The view as a [Nested], with its mask.
    pub(crate) fn nested<'a, const N: usize>(&'a self) -> (Nested<'a, N>, Option<&'a Bitmap>)
    where
        &'a T: Into<Nested<'a, N>>,
    {
        ((&self.view).into(), self.keep.as_ref())
    }
}

/// The rows, list levels, and coordinates [concatenate_parts_onto_geometry] builds.
pub(crate) struct Built<const N: usize> {
    pub(crate) rows: List,
    pub(crate) levels: [ValidList; N],
    pub(crate) coords: ValidCoords,
}

/// Performs a per-row concatenation of parts
/// (the rings of a polygon, or the linestrings of a multilinestring)
/// onto a base geometry.
/// Only the parts set in `base_keep` and in the mask of `parts_added` are kept,
/// so without `parts_added` this only filters `base_geometry`.
///
/// `base_geometry` and `parts_added` must have the same length and dimension.
/// `output_validity` must mark every null row of `base_geometry` as null.
pub(crate) fn concatenate_parts_onto_geometry<const N: usize>(
    base_geometry: Nested<N>,
    base_keep: Option<&Bitmap>,
    parts_added: Option<(Nested<N>, Option<&Bitmap>)>,
    output_validity: Option<Bitmap>,
) -> Built<N> {
    let (parts_added, parts_keep) = parts_added.unzip();
    let base_keep = base_keep.filter(|keep| keep.unset_bits() > 0);
    let parts_keep = parts_keep.flatten().filter(|keep| keep.unset_bits() > 0);
    let len = base_geometry.len();
    if let Some(added) = &parts_added {
        assert_eq!(added.len(), len, "the arrays differ in length");
        assert_eq!(
            added.coords.dim(),
            base_geometry.coords.dim(),
            "the arrays differ in dimension"
        );
    }
    with_const_flags!(
        FILTER_BASE = base_keep.is_some(), FILTER_PARTS = parts_keep.is_some();
        concatenate_parts_onto_geometry_internal::<N, FILTER_BASE, FILTER_PARTS>(
            base_geometry,
            base_keep,
            parts_added,
            parts_keep,
            output_validity,
        )
    )
}

/// Only filters by `base_keep` if `FILTER_BASE=true`, and by `parts_keep` if `FILTER_PARTS=true`.
fn concatenate_parts_onto_geometry_internal<
    const N: usize,
    const FILTER_BASE: bool,
    const FILTER_PARTS: bool,
>(
    base_geometry: Nested<N>,
    base_keep: Option<&Bitmap>,
    parts_added: Option<Nested<N>>,
    parts_keep: Option<&Bitmap>,
    output_validity: Option<Bitmap>,
) -> Built<N> {
    let len = base_geometry.len();
    let no_mask = Bitmap::new();
    let base_keep = base_keep.unwrap_or(&no_mask);
    let parts_keep = parts_keep.unwrap_or(&no_mask);
    let is_valid = |i: usize| {
        output_validity
            .as_ref()
            .is_none_or(|validity| validity.get_bit(i))
    };

    // One pass builds the offsets of every level, and the vertex ranges to copy.
    // The coordinates are copied per axis afterwards from those ranges.
    let added_items = |level: usize| {
        parts_added
            .as_ref()
            .map_or(0, |added| added.levels[level].len())
    };
    let mut row_offsets = Offsets::<i64>::with_capacity(len);
    let mut offsets = concatenate_parts_onto_geometry_offsets_with_capacity(|level| {
        base_geometry.levels[level].len() + added_items(level)
    });
    // One entry per row, and one more per later run of a row, which follows an unset item.
    let mut copies = Vec::with_capacity(len + base_keep.unset_bits() + parts_keep.unset_bits());
    let mut coords_len = 0;
    for i in 0..len {
        // A null row's offsets point anywhere, so it takes nothing.
        if !is_valid(i) {
            row_offsets.try_push(0).expect(NO_OVERFLOW);
            continue;
        }
        let items = base_geometry.items(i);
        let mut item_count = 0;
        let mut copy = CopiedVertices::default();
        if !FILTER_BASE {
            item_count = items.len();
            copy.base = concatenate_parts_onto_geometry_copied_offsets(
                &base_geometry.levels,
                items,
                &mut offsets,
            );
        }
        // A single item, as every row of a single geometry has, needs no search for runs.
        else if items.len() == 1 {
            if base_keep.get_bit(items.start) {
                item_count = 1;
                copy.base = concatenate_parts_onto_geometry_copied_offsets(
                    &base_geometry.levels,
                    items,
                    &mut offsets,
                );
            }
        }
        // As for the added items below, every run is a slice of its own.
        // The last run shares its `CopiedVertices` with the first run of the added items.
        // Untested, as nothing masks a base of more than one item per row yet.
        // It is there for dropping parts of a multi base, such as its empty ones.
        else {
            for run in concatenate_parts_onto_geometry_kept_runs(base_keep, items) {
                if item_count > 0 {
                    coords_len += copy.base.len();
                    copies.push(mem::take(&mut copy));
                }
                item_count += run.len();
                copy.base = concatenate_parts_onto_geometry_copied_offsets(
                    &base_geometry.levels,
                    run,
                    &mut offsets,
                );
            }
        }
        let added = parts_added.as_ref().filter(|added| added.is_valid(i));
        let Some(added) = added else {
            row_offsets.try_push(item_count).expect(NO_OVERFLOW);
            coords_len += copy.base.len();
            copies.push(copy);
            continue;
        };
        if !FILTER_PARTS {
            let items = added.items(i);
            item_count += items.len();
            copy.added =
                concatenate_parts_onto_geometry_copied_offsets(&added.levels, items, &mut offsets);
            row_offsets.try_push(item_count).expect(NO_OVERFLOW);
            coords_len += copy.base.len() + copy.added.len();
            copies.push(copy);
            continue;
        }
        // The vertices of the items unset in `parts_keep` lie between the runs,
        // and must not be copied.
        // Every run is therefore a slice of its own.
        // The first run shares the base's `CopiedVertices`.
        // Every later run gets one of its own.
        let mut runs = concatenate_parts_onto_geometry_kept_runs(parts_keep, added.items(i));
        if let Some(run) = runs.next() {
            item_count += run.len();
            copy.added =
                concatenate_parts_onto_geometry_copied_offsets(&added.levels, run, &mut offsets);
        }
        coords_len += copy.base.len() + copy.added.len();
        copies.push(copy);
        for run in runs {
            item_count += run.len();
            let added_vertices =
                concatenate_parts_onto_geometry_copied_offsets(&added.levels, run, &mut offsets);
            coords_len += added_vertices.len();
            copies.push(CopiedVertices {
                base: 0..0,
                added: added_vertices,
            });
        }
        row_offsets.try_push(item_count).expect(NO_OVERFLOW);
    }

    let base_coords = base_geometry.coords;
    let added_coords = parts_added.as_ref().map(|added| added.coords);
    let axis = |base: &[f64], added: Option<&[f64]>| {
        concatenate_parts_onto_geometry_assembled_axis(
            base,
            added.unwrap_or_default(),
            &copies,
            coords_len,
        )
    };
    Built {
        rows: List::from_offsets(row_offsets.into(), output_validity),
        levels: offsets.map(|offsets| ValidList::from_offsets(offsets.into())),
        coords: ValidCoords::from_axes((
            axis(base_coords.x(), added_coords.map(ValidCoords::x)),
            axis(base_coords.y(), added_coords.map(ValidCoords::y)),
            (base_coords.z()).map(|z| axis(z, added_coords.and_then(ValidCoords::z))),
            (base_coords.m()).map(|m| axis(m, added_coords.and_then(ValidCoords::m))),
        )),
    }
}

/// Copies the offsets of `items`, and of every level below them, onto `offsets`.
/// Returns the range of their vertices.
#[inline(always)]
fn concatenate_parts_onto_geometry_copied_offsets<const N: usize>(
    levels: &[&ValidList; N],
    mut items: Range<usize>,
    offsets: &mut [Offsets<i64>; N],
) -> Range<usize> {
    for (level, offsets) in levels.iter().zip(offsets) {
        // PERF: `try_extend_from_slice` is not inlined.
        // With only a few items per call, the call overhead is a large part of its cost.
        // It took ~5.5 ns/row of ~52 in a release profile of `add_holes`
        // (1M polygons with 1 exterior + 2-3 holes of 5 vertices).
        // An inlined loop of our own could win most of that back,
        // or we can contribute upstream?
        offsets
            .try_extend_from_slice(level.offsets(), items.start, items.len())
            .expect(NO_OVERFLOW);
        items = level.span(items);
    }
    items
}

fn concatenate_parts_onto_geometry_offsets_with_capacity<const N: usize>(
    capacity: impl Fn(usize) -> usize,
) -> [Offsets<i64>; N] {
    array::from_fn(|level| Offsets::with_capacity(capacity(level)))
}

#[derive(Default)]
struct CopiedVertices {
    /// In the coordinates of the base.
    base: Range<usize>,
    /// In the coordinates of the added parts.
    added: Range<usize>,
}

fn concatenate_parts_onto_geometry_assembled_axis(
    base: &[f64],
    added: &[f64],
    copies: &[CopiedVertices],
    assembled_len: usize,
) -> Vec<f64> {
    let mut assembled = Vec::with_capacity(assembled_len);
    for copy in copies {
        assembled.extend_from_slice(&base[copy.base.clone()]);
        assembled.extend_from_slice(&added[copy.added.clone()]);
    }
    assembled
}

fn concatenate_parts_onto_geometry_kept_runs(
    keep: &Bitmap,
    items: Range<usize>,
) -> impl Iterator<Item = Range<usize>> + '_ {
    let end = items.end;
    let mut next = items.start;
    std::iter::from_fn(move || {
        let start = (next..end).find(|&j| keep.get_bit(j))?;
        let stop = (start..end).find(|&j| !keep.get_bit(j)).unwrap_or(end);
        next = stop;
        Some(start..stop)
    })
}
