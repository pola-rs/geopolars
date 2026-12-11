//! Whether a geometry is empty.
//! Implements the Python `is_empty`.
//!
//! # Const generic flags
//!
//! ## `CHECK_NESTED`
//!
//! Every kernel but the one of points is generic over `CHECK_NESTED`, the Python `check_nested`.
//! With `CHECK_NESTED=false`, a kernel only reads the offsets.
//! With `CHECK_NESTED=true`, it also reads every vertex,
//! to see whether it is the [empty point](is_empty_point).

use std::ops::Range;

use geopolars_views::{
    LineStringArray, List, MultiLineStringArray, MultiPointArray, MultiPolygonArray, PointArray,
    PolygonArray, Untrimmed, ValidCoords,
};
use polars_arrow::array::BooleanArray;
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::ArrowDataType;

use super::coordinate_selection::is_empty_point;
use crate::per_row::per_row_bool;
use crate::utils::bitmap_from_fn;

/// Whether every one of `vertices` is the empty point, which also holds when there are none.
#[inline(always)]
fn only_empty_points(coords: &ValidCoords, mut vertices: Range<usize>) -> bool {
    vertices.all(|i| is_empty_point(coords, i))
}

/// Bit `i` set where `vertices(i)` is empty: a part or row without vertices.
/// Only reads the offsets, packing the bits 64 at a time.
#[inline(always)]
pub(crate) fn without_vertices(len: usize, vertices: impl Fn(usize) -> Range<usize>) -> Bitmap {
    bitmap_from_fn(len, |_| true, |i| vertices(i).is_empty())
}

// TODO: Not yet converted to bitmask pass, but is a good candidate for it.
// With `CHECK_NESTED=true`, mark the empty points in a mask,
// and fold it with `rows_passing` (as `has_repeats_in_succession` does).
// `rows_passing` needs trimmed lists, so the kernels would trim their `Untrimmed` views first.
/// Whether each row has no vertices, or with `CHECK_NESTED=true` only empty points.
#[inline(always)]
fn rows_are_empty<const CHECK_NESTED: bool>(
    rows: &List,
    coords: &ValidCoords,
    vertices: impl Fn(usize) -> Range<usize>,
) -> BooleanArray {
    if CHECK_NESTED {
        per_row_bool(rows, |i| only_empty_points(coords, vertices(i)))
    } else {
        // A null row is tested too, but its value is masked by the validity.
        let values = without_vertices(rows.len(), vertices);
        BooleanArray::new(ArrowDataType::Boolean, values, rows.validity().cloned())
    }
}

pub fn points_are_empty(array: &PointArray) -> BooleanArray {
    let coords = array.coords.ignoring_validity();
    // A null point is tested too, but its value is masked by the validity.
    let values = Bitmap::from_iter((0..coords.len()).map(|i| is_empty_point(coords, i)));
    BooleanArray::new(
        ArrowDataType::Boolean,
        values,
        array.coords.validity().cloned(),
    )
}

pub fn line_strings_are_empty<const CHECK_NESTED: bool>(
    array: &Untrimmed<LineStringArray>,
) -> BooleanArray {
    rows_are_empty::<CHECK_NESTED>(array.rows(), array.coords(), |i| array.row_vertices(i))
}

pub fn multi_points_are_empty<const CHECK_NESTED: bool>(
    array: &Untrimmed<MultiPointArray>,
) -> BooleanArray {
    rows_are_empty::<CHECK_NESTED>(array.rows(), array.coords(), |i| array.row_vertices(i))
}

pub fn multi_line_strings_are_empty<const CHECK_NESTED: bool>(
    array: &Untrimmed<MultiLineStringArray>,
) -> BooleanArray {
    rows_are_empty::<CHECK_NESTED>(array.rows(), array.coords(), |i| array.row_vertices(i))
}

pub fn polygons_are_empty<const CHECK_NESTED: bool>(
    array: &Untrimmed<PolygonArray>,
) -> BooleanArray {
    rows_are_empty::<CHECK_NESTED>(array.rows(), array.coords(), |i| array.row_vertices(i))
}

pub fn multi_polygons_are_empty<const CHECK_NESTED: bool>(
    array: &Untrimmed<MultiPolygonArray>,
) -> BooleanArray {
    rows_are_empty::<CHECK_NESTED>(array.rows(), array.coords(), |i| array.row_vertices(i))
}
