//! Adding the parts of one multi-geometry column to those of another.
//! Implements the Python `add_parts`.

use geopolars_views::{
    LineStringArray, MultiLineStringArray, MultiPointArray, MultiPolygonArray, PointArray,
    PolygonArray,
};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::compute::utils::combine_validities_and_not;

use super::coordinate_selection::{selected_coords, CoordinateSelection, NonFinite};
use super::is_empty::without_vertices;
use crate::inner_nulls::MaskedParts;
use crate::utils::{
    concatenate_parts_onto_geometry, one_line_per_row, one_polygon_per_row, rows_validity, Built,
    Nested,
};
use crate::{EmptyParts, NullParts};

/// The points to add: one per row, or a list of them per row.
/// A point is read as it is, not as a list of one.
pub enum PointParts {
    One(PointArray),
    Listed(MaskedParts<MultiPointArray>),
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

/// `keep`, without the empty items of `parts` with [EmptyParts::Drop]:
/// the empty points, or the parts without vertices.
fn kept<const N: usize>(
    parts: &Nested<N>,
    keep: Option<&Bitmap>,
    empty_parts: EmptyParts,
) -> Option<Bitmap> {
    if let EmptyParts::Keep = empty_parts {
        return keep.cloned();
    }
    let empty = match parts.levels.split_first() {
        None => selected_coords(parts.coords, &EMPTY_POINTS),
        Some((items, below)) => Some(without_vertices(items.len(), |j| {
            below
                .iter()
                .fold(items.range(j), |vertices, level| level.span(vertices))
        })),
    };
    combine_validities_and_not(keep, empty.as_ref())
}

/// Appends the items of `parts` set in `parts_keep` to the row of `base`.
/// `base_empty_parts` and `empty_parts` say whether the empty items of each are dropped.
fn added<const N: usize>(
    base: Nested<N>,
    base_empty_parts: EmptyParts,
    parts: Nested<N>,
    parts_keep: Option<&Bitmap>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> Built<N> {
    let base_keep = kept(&base, None, base_empty_parts);
    let parts_keep = kept(&parts, parts_keep, empty_parts);
    let validity = rows_validity(base.validity, parts.validity, null_parts);
    concatenate_parts_onto_geometry(
        base,
        base_keep.as_ref(),
        Some(parts),
        parts_keep.as_ref(),
        validity,
    )
}

/// [multi_line_strings_with_added_parts], for points.
/// Each point becomes the first part of its row, so `empty_parts` applies to it too.
pub fn points_with_added_parts(
    base_geometry: PointArray,
    parts_added: PointParts,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiPointArray {
    let base = Nested::from(&base_geometry);
    points_added(base, empty_parts, parts_added, null_parts, empty_parts)
}

/// [multi_line_strings_with_added_parts], for multipoints.
pub fn multi_points_with_added_parts(
    base_geometry: &MultiPointArray,
    parts_added: PointParts,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiPointArray {
    let base = Nested::from(base_geometry);
    points_added(base, EmptyParts::Keep, parts_added, null_parts, empty_parts)
}

fn points_added(
    base: Nested<0>,
    base_empty_parts: EmptyParts,
    parts_added: PointParts,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiPointArray {
    let (parts, parts_keep) = match &parts_added {
        PointParts::One(points) => (Nested::from(points), None),
        PointParts::Listed(points) => (Nested::from(&points.view), points.keep.as_ref()),
    };
    let Built { rows, coords, .. } = added(
        base,
        base_empty_parts,
        parts,
        parts_keep,
        null_parts,
        empty_parts,
    );
    MultiPointArray::from_parts(rows, coords)
}

/// [multi_line_strings_with_added_parts], for linestrings.
pub fn line_strings_with_added_parts(
    base_geometry: LineStringArray,
    parts_added: MaskedParts<MultiLineStringArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiLineStringArray {
    let base = one_line_per_row(base_geometry);
    lines_added(&base, empty_parts, parts_added, null_parts, empty_parts)
}

/// Appends the linestrings of `parts_added` to the multilinestring on the same row of `base_geometry`.
/// Only the linestrings set in the mask of `parts_added` are added.
///
/// `base_geometry` and `parts_added` must have the same length and dimension.
pub fn multi_line_strings_with_added_parts(
    base_geometry: &MultiLineStringArray,
    parts_added: MaskedParts<MultiLineStringArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiLineStringArray {
    lines_added(
        base_geometry,
        EmptyParts::Keep,
        parts_added,
        null_parts,
        empty_parts,
    )
}

fn lines_added(
    base: &MultiLineStringArray,
    base_empty_parts: EmptyParts,
    parts: MaskedParts<MultiLineStringArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiLineStringArray {
    let Built {
        rows,
        levels: [lines],
        coords,
    } = added(
        base.into(),
        base_empty_parts,
        (&parts.view).into(),
        parts.keep.as_ref(),
        null_parts,
        empty_parts,
    );
    MultiLineStringArray::from_parts(rows, lines, coords)
}

/// [multi_line_strings_with_added_parts], for polygons.
pub fn polygons_with_added_parts(
    base_geometry: PolygonArray,
    parts_added: MaskedParts<MultiPolygonArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiPolygonArray {
    let base = one_polygon_per_row(base_geometry);
    polygons_added(&base, empty_parts, parts_added, null_parts, empty_parts)
}

/// [multi_line_strings_with_added_parts], for multipolygons.
pub fn multi_polygons_with_added_parts(
    base_geometry: &MultiPolygonArray,
    parts_added: MaskedParts<MultiPolygonArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiPolygonArray {
    polygons_added(
        base_geometry,
        EmptyParts::Keep,
        parts_added,
        null_parts,
        empty_parts,
    )
}

fn polygons_added(
    base: &MultiPolygonArray,
    base_empty_parts: EmptyParts,
    parts: MaskedParts<MultiPolygonArray>,
    null_parts: NullParts,
    empty_parts: EmptyParts,
) -> MultiPolygonArray {
    let Built {
        rows,
        levels: [polygons, rings],
        coords,
    } = added(
        base.into(),
        base_empty_parts,
        (&parts.view).into(),
        parts.keep.as_ref(),
        null_parts,
        empty_parts,
    );
    MultiPolygonArray::from_parts(rows, polygons, rings, coords)
}
