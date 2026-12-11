//! Adding the parts of one multi-geometry column to those of another.
//! Implements the Python `add_parts`.

use geopolars_views::{
    LineStringArray, List, MultiLineStringArray, MultiPointArray, MultiPolygonArray, PointArray,
    PolygonArray,
};
use polars_arrow::array::BooleanArray;
use polars_arrow::bitmap::Bitmap;
use polars_arrow::compute::utils::combine_validities_and;

use super::coordinate_selection::{which_are_not_selected, CoordinateSelection, NonFinite};
use super::is_empty::{line_strings_are_empty, polygons_are_empty};
use crate::inner_nulls::MaskedParts;
use crate::utils::{
    concatenate_parts_onto_geometry, one_line_per_row, one_point_per_row, one_polygon_per_row,
    rows_validity, Built, Nested,
};
use crate::{EmptyParts, NullParts};

fn keep_without_empty(keep: Option<Bitmap>, is_empty: BooleanArray) -> Option<Bitmap> {
    combine_validities_and(keep.as_ref(), Some(&!is_empty.values()))
}

/// Unsets the empty parts in the mask of a [MaskedParts].
trait WithoutEmptyParts {
    fn without_empty_parts(self) -> Self;
}

const EMPTY_POINTS: CoordinateSelection = CoordinateSelection {
    non_finite: Some(NonFinite {
        select_non_finite: false,
        select_empty: true,
        include_z: true,
        include_m: true,
    }),
    bounds: None,
};

impl WithoutEmptyParts for MaskedParts<MultiPointArray> {
    /// The empty points have every axis NaN.
    fn without_empty_parts(self) -> Self {
        let not_empty = which_are_not_selected(&self.view.coords, &EMPTY_POINTS);
        let keep = combine_validities_and(self.keep.as_ref(), not_empty.as_ref());
        Self { keep, ..self }
    }
}

impl WithoutEmptyParts for MaskedParts<MultiLineStringArray> {
    /// The empty linestrings have no vertices.
    fn without_empty_parts(self) -> Self {
        let lines = LineStringArray::from_parts(
            List::from_offsets(self.view.lines.offsets().clone(), None),
            self.view.coords.clone(),
        );
        let empty = line_strings_are_empty::<false>(&lines.into());
        let keep = keep_without_empty(self.keep, empty);
        Self { keep, ..self }
    }
}

impl WithoutEmptyParts for MaskedParts<MultiPolygonArray> {
    /// The empty polygons have no vertices.
    fn without_empty_parts(self) -> Self {
        let polygons = PolygonArray::from_parts(
            List::from_offsets(self.view.polygons.offsets().clone(), None),
            self.view.rings.clone(),
            self.view.coords.clone(),
        );
        let empty = polygons_are_empty::<false>(&polygons.into());
        let keep = keep_without_empty(self.keep, empty);
        Self { keep, ..self }
    }
}

fn without_empty_parts_if<T: WithoutEmptyParts>(empty_parts: EmptyParts, parts: T) -> T {
    match empty_parts {
        EmptyParts::Keep => parts,
        EmptyParts::Drop => parts.without_empty_parts(),
    }
}

/// [multi_line_strings_with_added_parts], for points.
pub fn points_with_added_parts(
    base_geometry: PointArray,
    parts_added: MaskedParts<MultiPointArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiPointArray {
    let base = without_empty_parts_if(
        empty_parts,
        MaskedParts::from(one_point_per_row(base_geometry)),
    );
    points_added(
        &base.view,
        base.keep.as_ref(),
        parts_added,
        null_parts,
        empty_parts,
    )
}

/// [multi_line_strings_with_added_parts], for multipoints.
pub fn multi_points_with_added_parts(
    base_geometry: &MultiPointArray,
    parts_added: MaskedParts<MultiPointArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiPointArray {
    points_added(base_geometry, None, parts_added, null_parts, empty_parts)
}

fn points_added(
    base: &MultiPointArray,
    base_keep: Option<&Bitmap>,
    parts_added: MaskedParts<MultiPointArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiPointArray {
    let parts = without_empty_parts_if(empty_parts, parts_added);
    let validity = rows_validity(&base.rows, parts.rows(), null_parts);
    let Built { rows, coords, .. } = concatenate_parts_onto_geometry(
        Nested::from(base),
        base_keep,
        Some((&parts.view).into()),
        parts.keep.as_ref(),
        validity,
    );
    MultiPointArray::from_parts(rows, coords)
}

/// [multi_line_strings_with_added_parts], for linestrings.
/// Each linestring becomes the first part of its row, so `empty_parts` applies to it too.
pub fn line_strings_with_added_parts(
    base_geometry: LineStringArray,
    parts_added: MaskedParts<MultiLineStringArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiLineStringArray {
    let base = without_empty_parts_if(
        empty_parts,
        MaskedParts::from(one_line_per_row(base_geometry)),
    );
    lines_added(
        &base.view,
        base.keep.as_ref(),
        parts_added,
        null_parts,
        empty_parts,
    )
}

/// Appends the linestrings of `parts_added` to the multilinestring on the same row of `base_geometry`.
/// The base keeps every linestring it has.
/// Of `parts_added`, only the linestrings set in its mask are added,
/// and with [EmptyParts::Drop] only the non-empty ones.
/// A null row of `parts_added` makes that of the result null with [NullParts::Null].
///
/// `base_geometry` and `parts_added` must have the same length and dimension.
pub fn multi_line_strings_with_added_parts(
    base_geometry: &MultiLineStringArray,
    parts_added: MaskedParts<MultiLineStringArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiLineStringArray {
    lines_added(base_geometry, None, parts_added, null_parts, empty_parts)
}

fn lines_added(
    base: &MultiLineStringArray,
    base_keep: Option<&Bitmap>,
    parts_added: MaskedParts<MultiLineStringArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiLineStringArray {
    let parts = without_empty_parts_if(empty_parts, parts_added);
    let validity = rows_validity(&base.rows, parts.rows(), null_parts);
    let Built {
        rows,
        levels: [lines],
        coords,
    } = concatenate_parts_onto_geometry(
        Nested::from(base),
        base_keep,
        Some((&parts.view).into()),
        parts.keep.as_ref(),
        validity,
    );
    MultiLineStringArray::from_parts(rows, lines, coords)
}

/// [multi_line_strings_with_added_parts], for polygons.
/// Each polygon becomes the first part of its row, so `empty_parts` applies to it too.
pub fn polygons_with_added_parts(
    base_geometry: PolygonArray,
    parts_added: MaskedParts<MultiPolygonArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiPolygonArray {
    let base = without_empty_parts_if(
        empty_parts,
        MaskedParts::from(one_polygon_per_row(base_geometry)),
    );
    polygons_added(
        &base.view,
        base.keep.as_ref(),
        parts_added,
        null_parts,
        empty_parts,
    )
}

/// [multi_line_strings_with_added_parts], for multipolygons.
pub fn multi_polygons_with_added_parts(
    base_geometry: &MultiPolygonArray,
    parts_added: MaskedParts<MultiPolygonArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiPolygonArray {
    polygons_added(base_geometry, None, parts_added, null_parts, empty_parts)
}

fn polygons_added(
    base: &MultiPolygonArray,
    base_keep: Option<&Bitmap>,
    parts_added: MaskedParts<MultiPolygonArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiPolygonArray {
    let parts = without_empty_parts_if(empty_parts, parts_added);
    let validity = rows_validity(&base.rows, parts.rows(), null_parts);
    let Built {
        rows,
        levels: [polygons, rings],
        coords,
    } = concatenate_parts_onto_geometry(
        Nested::from(base),
        base_keep,
        Some((&parts.view).into()),
        parts.keep.as_ref(),
        validity,
    );
    MultiPolygonArray::from_parts(rows, polygons, rings, coords)
}
