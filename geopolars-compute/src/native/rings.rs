//! The rings of a polygon: its exterior (its first ring), and its interior (the rest).
//! Implements the Python `exterior` and `interior`,
//! and the handling of rings for `close_rings` and `add_holes`.
//!
//! A null row is processed like any other, as its value is masked anyway.
//!
//! # Const generic flags
//!
//! ## `Z`
//!
//! [close_open_rings] is generic over `Z`.
//! See [same_place] for `Z`.

use std::ops::Range;

use geopolars_views::output::list_array;
use geopolars_views::{
    exterior_of, same_place, LineStringArray, List, MultiLineStringArray, MultiPolygonArray,
    PolygonArray, Untrimmed, ValidCoords, ValidList,
};
use polars_arrow::array::ListArray;
use polars_arrow::bitmap::Bitmap;

use super::concatenated::{concatenate_parts_onto_geometry, Built, Nested};
use crate::inner_nulls::MaskedParts;
use crate::utils::{copy_ranges, merged_where_contiguous, offsets_of};

#[inline(always)]
fn interior_of(rings: Range<usize>) -> Range<usize> {
    (rings.start + 1).min(rings.end)..rings.end
}

/// The rings every row of `array` keeps.
#[inline(always)]
fn kept_rings_of_polygons(
    array: &Untrimmed<PolygonArray>,
    keep: impl Fn(Range<usize>) -> Range<usize> + Copy + 'static,
) -> impl Iterator<Item = Range<usize>> + Clone + '_ {
    let rows = array.rows();
    (0..rows.len()).map(move |i| keep(rows.range(i)))
}

/// The rings every polygon of the rows of `array` keeps.
#[inline(always)]
fn kept_rings_of_multi_polygons(
    array: &Untrimmed<MultiPolygonArray>,
    keep: impl Fn(Range<usize>) -> Range<usize> + Copy + 'static,
) -> impl Iterator<Item = Range<usize>> + Clone + '_ {
    let polygons = array.polygons();
    array
        .rows()
        .span(0..array.rows().len())
        .map(move |j| keep(polygons.range(j)))
}

/// Whether each of the `polygons` of `rings_per_polygon` has at most one ring,
/// so that its exterior is all of its coordinates.
fn has_no_holes(rings_per_polygon: &ValidList, polygons: Range<usize>) -> bool {
    let offsets = &rings_per_polygon.offsets().buffer()[polygons.start..=polygons.end];
    // A fold instead of `all`, so it does not stop early and can compile to SIMD.
    offsets[1..]
        .iter()
        .zip(offsets)
        .fold(0, |most, (end, start)| most.max(end - start))
        <= 1
}

/// One linestring per item of `kept` (a single ring or none),
/// with its row null where `validity` says.
/// `whole` is the coordinates of all the items, given only when none has holes.
#[inline(always)]
fn exteriors(
    rings: &ValidList,
    coords: &ValidCoords,
    kept: impl Iterator<Item = Range<usize>> + Clone,
    validity: Option<Bitmap>,
    whole: Option<Range<usize>>,
) -> LineStringArray {
    // Without holes, every coordinate is part of an exterior,
    // so the output shares the input's coordinate buffers.
    // Otherwise it cannot: in an Arrow list, each list ends where the next one starts,
    // meaning there is no way to leave out the dropped rings in between.
    // Instead, the coordinates of the kept rings are copied into new buffers.
    // The rings a polygon keeps (its exterior, or all of its holes) sit next to each other.
    // So for each polygon, its kept coordinates are one slice per axis.
    // The slices of neighbouring polygons without holes touch, so they are copied together.
    // This is much faster than Polars' own `take` on the rings,
    // which copies ring by ring (~1.5 µs per ring).
    let spans = kept.map(|kept| rings.span(kept));
    let offsets = offsets_of(spans.clone().map(|span| span.len()));
    let coords = match whole {
        Some(whole) => coords.sliced(whole),
        None => copy_ranges(coords, merged_where_contiguous(spans)),
    };
    LineStringArray::from_parts(List::from_offsets(offsets, validity), coords)
}

/// One multilinestring per item of `kept`,
/// with its row null where `validity` says.
#[inline(always)]
fn interiors(
    rings: &ValidList,
    coords: &ValidCoords,
    kept: impl Iterator<Item = Range<usize>> + Clone,
    validity: Option<Bitmap>,
) -> MultiLineStringArray {
    let ring_lengths = kept
        .clone()
        .flat_map(|kept| kept.map(|ring| rings.range(ring).len()));
    MultiLineStringArray::from_parts(
        List::from_offsets(offsets_of(kept.clone().map(|kept| kept.len())), validity),
        ValidList::from_offsets(offsets_of(ring_lengths)),
        // Copied one slice per polygon, as in `exteriors`, but not merged:
        // the holes of neighbouring polygons rarely touch, as an exterior lies between them.
        copy_ranges(coords, kept.map(|kept| rings.span(kept))),
    )
}

/// `parts`, one list per row of `rows`.
fn per_multi_polygon(rows: &List, parts: ListArray<i64>) -> ListArray<i64> {
    let rows = rows.rebased();
    list_array(
        parts.boxed(),
        rows.ignoring_validity().offsets().clone(),
        rows.validity().cloned(),
    )
}

pub fn polygon_exteriors(array: &Untrimmed<PolygonArray>) -> LineStringArray {
    let rows = array.rows();
    let whole = has_no_holes(rows.ignoring_validity(), 0..rows.len())
        .then(|| array.rows_vertices(0..rows.len()));
    exteriors(
        array.rings(),
        array.coords(),
        kept_rings_of_polygons(array, exterior_of),
        rows.validity().cloned(),
        whole,
    )
}

pub fn polygon_interiors(array: &Untrimmed<PolygonArray>) -> MultiLineStringArray {
    let validity = array.rows().validity().cloned();
    interiors(
        array.rings(),
        array.coords(),
        kept_rings_of_polygons(array, interior_of),
        validity,
    )
}

/// A list of linestrings per row, one per polygon.
pub fn multi_polygon_exteriors(array: &Untrimmed<MultiPolygonArray>) -> ListArray<i64> {
    let rows = array.rows();
    let whole = has_no_holes(array.polygons(), rows.span(0..rows.len()))
        .then(|| array.rows_vertices(0..rows.len()));
    let kept = kept_rings_of_multi_polygons(array, exterior_of);
    let parts = exteriors(array.rings(), array.coords(), kept, None, whole);
    per_multi_polygon(array.rows(), parts.into_list_array())
}

/// A list of multilinestrings per row, one per polygon.
pub fn multi_polygon_interiors(array: &Untrimmed<MultiPolygonArray>) -> ListArray<i64> {
    let kept = kept_rings_of_multi_polygons(array, interior_of);
    let parts = interiors(array.rings(), array.coords(), kept, None);
    per_multi_polygon(array.rows(), parts.into_list_array())
}

// TODO: Not yet converted to bitmask pass, but is a minor candidate for it.
// Mark the rings that get their first vertex appended in one mask, and the rings that snap in another.
// `close_open_rings` then reads the masks, rather than calling `closing_of` again in every pass.
// With `snap_z=false` and `snap_m=false`, the first mask is the inverse of `rings_are_closed`.
/// What [close_open_rings] does with one ring.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Closing {
    Keep,
    AppendFirst,
    SnapLast,
}

#[inline(always)]
fn closing_of<const Z: bool>(
    coords: &ValidCoords,
    vertices: Range<usize>,
    snap_z: bool,
    snap_m: bool,
) -> Closing {
    if vertices.is_empty() {
        return Closing::Keep;
    }
    let (first, last) = (vertices.start, vertices.end - 1);
    let differs = |axis: Option<&[f64]>| axis.is_some_and(|axis| axis[first] != axis[last]);
    let z_differs = Z && differs(coords.z());
    let m_differs = snap_m && differs(coords.m());
    if !same_place::<false>(coords, first, last) || (z_differs && !snap_z) {
        Closing::AppendFirst
    } else if z_differs || m_differs {
        Closing::SnapLast
    } else {
        Closing::Keep
    }
}

/// `axis`, with every ring of `rings` closed as `closing` says, in `len` values.
/// If `snaps=true`, a snapped ring's last value is replaced with its first.
fn closed_axis(
    axis: &[f64],
    rings: &ValidList,
    closing: &impl Fn(usize) -> Closing,
    snaps: bool,
    len: usize,
) -> Vec<f64> {
    let mut closed = Vec::with_capacity(len);
    for ring in 0..rings.len() {
        let vertices = rings.range(ring);
        closed.extend_from_slice(&axis[vertices.clone()]);
        match closing(ring) {
            Closing::AppendFirst => closed.push(axis[vertices.start]),
            Closing::SnapLast if snaps => {
                *closed.last_mut().expect("a snapped ring has vertices") = axis[vertices.start];
            }
            _ => {}
        }
    }
    closed
}

/// Closes every open ring of `rings`, or gives `None` if no ring changes.
/// See the Python `close_rings` for how a ring is closed, and for `snap_z` and `snap_m`.
pub fn close_open_rings<const Z: bool>(
    rings: &ValidList,
    coords: &ValidCoords,
    snap_z: bool,
    snap_m: bool,
) -> Option<LineStringArray> {
    // Checked again in every pass over the rings, rather than stored.
    let closing = |ring: usize| closing_of::<Z>(coords, rings.range(ring), snap_z, snap_m);
    if (0..rings.len()).all(|ring| closing(ring) == Closing::Keep) {
        return None;
    }
    let lengths = (0..rings.len())
        .map(|ring| rings.range(ring).len() + usize::from(closing(ring) == Closing::AppendFirst));
    let offsets = offsets_of(lengths);
    let len = *offsets.last() as usize;
    let closed = |axis: &[f64], snaps: bool| closed_axis(axis, rings, &closing, snaps, len);
    Some(LineStringArray::from_parts(
        List::from_offsets(offsets, None),
        ValidCoords::from_axes((
            closed(coords.x(), false),
            closed(coords.y(), false),
            coords.z().map(|z| closed(z, snap_z)),
            coords.m().map(|m| closed(m, snap_m)),
        )),
    ))
}

/// Appends the linestrings of `holes` to the polygon on the same row of `polygons`, as holes.
/// Only the linestrings set in the mask of `holes` are added.
///
/// `polygons` and `holes` must have the same length and dimension.
/// `output_validity` must mark every null row of `polygons` as null.
pub fn polygons_with_added_holes(
    polygons: &PolygonArray,
    holes: Option<&MaskedParts<MultiLineStringArray>>,
    output_validity: Option<Bitmap>,
) -> PolygonArray {
    let keep = holes.and_then(|holes| holes.keep.as_ref());
    let holes = holes.map(|holes| Nested::from(&holes.view));
    let Built {
        rows,
        levels: [rings],
        coords,
    } = concatenate_parts_onto_geometry(polygons.into(), None, holes, keep, output_validity);
    PolygonArray::from_parts(rows, rings, coords)
}
