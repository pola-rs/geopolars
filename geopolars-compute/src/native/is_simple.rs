//! Whether a point or multipoint is simple.
//! Implements the Python `is_simple` for these kinds.

use std::ops::Range;

use geopolars_views::{MultiPointArray, PointArray, ValidCoords};
use polars_arrow::array::BooleanArray;
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::ArrowDataType;

use crate::per_row::per_row_bool;

// TODO: turn this into its own expression (whether all points of a geometry are unique).
#[inline(always)]
fn has_coinciding_points(points: Range<usize>, coincide: impl Fn(usize, usize) -> bool) -> bool {
    points
        .clone()
        .any(|i| (i + 1..points.end).any(|j| coincide(i, j)))
}

pub fn points_are_simple(array: &PointArray) -> BooleanArray {
    let coords = &array.coords;
    let values = Bitmap::new_with_value(true, coords.ignoring_validity().len());
    BooleanArray::new(ArrowDataType::Boolean, values, coords.validity().cloned())
}

pub fn multi_points_are_simple(array: &MultiPointArray) -> BooleanArray {
    per_row_bool(&array.rows, |i| {
        !has_coinciding_points(array.row_vertices(i), |i, j| {
            multi_points_are_simple_points_coincide(&array.coords, i, j)
        })
    })
}

/// Whether points `i` and `j` lie at the same place in x and y.
/// Unlike [same_place](geopolars_views::same_place), a NaN lies nowhere,
/// so empty points never coincide.
#[inline(always)]
fn multi_points_are_simple_points_coincide(coords: &ValidCoords, i: usize, j: usize) -> bool {
    // TODO: fixme: NaNs can be set to coincide
    coords.x()[i] == coords.x()[j] && coords.y()[i] == coords.y()[j]
}
