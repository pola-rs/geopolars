//! Adding holes to polygons from another column.

use geopolars_views::{is_ring, List, MultiLineStringArray, PolygonArray, ValidList};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::compute::utils::combine_validities_and;
use polars_arrow::offset::Offsets;

use crate::inner_nulls::MaskedParts;
use crate::utils::{concatenate_parts_onto_geometry, offsets_of, Built, Nested};
use crate::{EmptyPolygonExterior, GeoComputeError, GeoComputeResult, OnRowError};

fn null_count(validity: &Option<Bitmap>) -> usize {
    validity.as_ref().map_or(0, Bitmap::unset_bits)
}

/// Makes the rows of `holes` that are unset in `rows` null too.
fn holes_only_on_rows(
    mut holes: MaskedParts<MultiLineStringArray>,
    rows: &Bitmap,
) -> MaskedParts<MultiLineStringArray> {
    let validity = combine_validities_and(holes.view.rows.validity(), Some(rows));
    holes.view.rows = holes.view.rows.with_validity(validity);
    holes
}

/// Adds `holes` to `polygons` as [polygons_with_added_holes] does,
/// treating a polygon with an empty exterior as `empty_polygon_exterior` asks.
/// A polygon is null if a hole it gets is neither empty nor a ring.
/// Implements the Python `add_holes`, once its holes are closed and oriented.
///
/// The arguments must uphold the preconditions of [polygons_with_added_holes].
pub fn holes_added_to_polygons(
    polygons: &PolygonArray,
    holes: MaskedParts<MultiLineStringArray>,
    output_validity: Option<Bitmap>,
    empty_polygon_exterior: EmptyPolygonExterior,
    on_row_error: OnRowError,
) -> GeoComputeResult<PolygonArray> {
    let room = holes_added_to_polygons_have_room(polygons, &holes);
    let mut with_empty_exteriors = None;
    let (holes, output_validity) = match empty_polygon_exterior {
        EmptyPolygonExterior::Keep => {
            // A polygon without rings would take its first hole as its exterior.
            if room.unset_bits() > 0 {
                with_empty_exteriors = Some(holes_added_to_polygons_with_empty_exteriors(
                    polygons, &!&room,
                ));
            }
            (holes, output_validity)
        }
        EmptyPolygonExterior::Empty => (holes_only_on_rows(holes, &room), output_validity),
        mode @ (EmptyPolygonExterior::Null | EmptyPolygonExterior::Error) => {
            let with_room = combine_validities_and(output_validity.as_ref(), Some(&room));
            // A row that is null already has no exterior to complain about.
            if mode == EmptyPolygonExterior::Error
                && on_row_error == OnRowError::Raise
                && null_count(&with_room) > null_count(&output_validity)
            {
                return Err(GeoComputeError::HoleInEmptyExterior);
            }
            (holes, with_room)
        }
    };
    // After the mode, as `"empty"` drops the holes of a polygon with an empty exterior,
    // and those must not null it.
    let z = holes.view.coords.dim().has_z();
    let are_rings = with_const_flags!(Z = z; kept_lines_are_rings_or_empty::<Z>(&holes));
    let output_validity = combine_validities_and(output_validity.as_ref(), Some(&are_rings));
    Ok(polygons_with_added_holes(
        with_empty_exteriors.as_ref().unwrap_or(polygons),
        Some(&holes),
        output_validity,
    ))
}

/// Marks the rows of `lines` whose linestrings set in the mask are all rings or empty.
/// A null row is marked too, as it holds no linestrings.
fn kept_lines_are_rings_or_empty<const Z: bool>(
    lines: &MaskedParts<MultiLineStringArray>,
) -> Bitmap {
    let MaskedParts { view, keep } = lines;
    let is_kept = |line: usize| keep.as_ref().is_none_or(|keep| keep.get_bit(line));
    (0..view.rows.len())
        .map(|i| {
            !view.rows.is_valid(i)
                || view.rows.range(i).all(|line| {
                    if !is_kept(line) {
                        return true;
                    }
                    let vertices = view.lines.range(line);
                    vertices.is_empty() || is_ring::<Z>(&view.coords, vertices)
                })
        })
        .collect()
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

/// Gives an empty exterior to each polygon without rings that is set in `marked`,
/// so that the holes it gets next stay holes.
fn holes_added_to_polygons_with_empty_exteriors(
    polygons: &PolygonArray,
    marked: &Bitmap,
) -> PolygonArray {
    let (rows, rings) = (&polygons.rows, &polygons.rings);
    let gets_exterior =
        |i: usize| marked.get_bit(i) && rows.is_valid(i) && rows.range(i).is_empty();
    let ring_counts = (0..rows.len()).map(|i| match gets_exterior(i) {
        true => 1,
        false => rows.range(i).len(),
    });
    let ring_lengths = (0..rows.len()).flat_map(|i| {
        let exterior = gets_exterior(i).then_some(0);
        exterior
            .into_iter()
            .chain(rows.range(i).map(|j| rings.range(j).len()))
    });
    // At most one exterior is added per marked row.
    let mut ring_offsets = Offsets::<i64>::with_capacity(rings.len() + marked.set_bits());
    ring_offsets
        .try_extend_from_lengths(ring_lengths)
        .expect("no more items than the input");
    PolygonArray::from_parts(
        List::from_offsets(offsets_of(ring_counts), rows.validity().cloned()),
        ValidList::from_offsets(ring_offsets.into()),
        polygons.coords.clone(),
    )
}

/// Marks the polygons that can take their holes.
/// Only an empty exterior cannot, and only if it gets a hole with vertices that is set in the mask of `holes`.
fn holes_added_to_polygons_have_room(
    polygons: &PolygonArray,
    holes: &MaskedParts<MultiLineStringArray>,
) -> Bitmap {
    let (rows, lines) = (&holes.view.rows, &holes.view.lines);
    let has_no_kept_vertices = |i: usize| match &holes.keep {
        None => holes.view.row_vertices(i).is_empty(),
        Some(keep) => rows
            .range(i)
            .all(|line| !keep.get_bit(line) || lines.range(line).is_empty()),
    };
    (0..polygons.rows.len())
        .map(|i| {
            !polygons.rows.is_valid(i)
                || !polygons.get(i).has_empty_exterior()
                || !rows.is_valid(i)
                || has_no_kept_vertices(i)
        })
        .collect()
}
