//! Polygons and multipolygons to GEOS, and back.
//!
//! # Const generic flags
//!
//! See [super] for `Z`, `REVERSED_EXTERIOR` and `REVERSED_HOLES`.
//!
//! Copying a polygon out of GEOS is also generic over `CHECK_FLAGGED_ORIENTATION`.
//! `CHECK_FLAGGED_ORIENTATION=true` checks the orientation of the rows with `maybe_wrong_orientation=true`
//! (see "Orientation of new rings" in `docs/source/geo/development/geos-kernel-implementation-guide.md`).
//! It is only `false` for `new_ring_orientation="keep"`.

use std::ops::Range;

use geopolars_views::output::SizeHint;
use geopolars_views::{
    same_value, List, MultiPolygonArray, PolygonArray, ScalarMultiPolygon, ScalarPolygon, ValidList,
};
use geos::{Geom, Geometry, GeometryTypes};
use polars_arrow::bitmap::Bitmap;

use super::{
    axes, coord_seq, reversed_rings, rows_to_geos, wrong_kind, Axes, CoordsBuilder, GeosGeometries,
    GeosRow, OffsetsBuilder, ToGeos, ToGeosRows, ValidityBuilder,
};
use crate::{
    EarlyCoordCheck, GeoComputeError, GeoComputeResult, GeometryOrientation, NewHoles,
    NewRingOrientation, OnRowError, Orientation,
};

impl ToGeos for ScalarPolygon<'_> {
    type Geos = Geometry;

    fn to_geos(&self) -> GeoComputeResult<Geometry> {
        polygon_to_geos(&axes(self.coords), self.rings, self.parts.clone())
    }
}

impl ToGeosRows for PolygonArray {
    fn to_geos_rows_skipping(
        &self,
        skipped: Option<&Bitmap>,
        on_row_error: OnRowError,
        early_coord_check: EarlyCoordCheck,
    ) -> GeoComputeResult<GeosGeometries> {
        let axes = axes(&self.coords);
        let size_hint = SizeHint {
            coords: self.coords.len(),
            parts: [self.rings.len(), 0],
        };
        let geometries = rows_to_geos(
            &self.rows,
            &axes,
            skipped,
            on_row_error,
            early_coord_check,
            |i| self.row_vertices(i),
            |parts| polygon_to_geos(&axes, &self.rings, parts),
        )?;
        Ok(GeosGeometries {
            geometries,
            size_hint,
            orientation: None,
        })
    }
}

impl ToGeos for ScalarMultiPolygon<'_> {
    type Geos = Geometry;

    fn to_geos(&self) -> GeoComputeResult<Geometry> {
        multi_polygon_to_geos(
            &axes(self.coords),
            self.polygons,
            self.rings,
            self.parts.clone(),
        )
    }
}

impl ToGeosRows for MultiPolygonArray {
    fn to_geos_rows_skipping(
        &self,
        skipped: Option<&Bitmap>,
        on_row_error: OnRowError,
        early_coord_check: EarlyCoordCheck,
    ) -> GeoComputeResult<GeosGeometries> {
        let axes = axes(&self.coords);
        let size_hint = SizeHint {
            coords: self.coords.len(),
            parts: [self.rings.len(), self.polygons.len()],
        };
        let geometries = rows_to_geos(
            &self.rows,
            &axes,
            skipped,
            on_row_error,
            early_coord_check,
            |i| self.row_vertices(i),
            |parts| multi_polygon_to_geos(&axes, &self.polygons, &self.rings, parts),
        )?;
        Ok(GeosGeometries {
            geometries,
            size_hint,
            orientation: None,
        })
    }
}

/// The polygon of `rings` `parts`, the first of which is the exterior.
/// No parts gives an empty polygon.
#[inline(always)]
pub(super) fn polygon_to_geos(
    axes: &Axes,
    rings: &ValidList,
    parts: Range<usize>,
) -> GeoComputeResult<Geometry> {
    let mut parts = parts.map(|j| linear_ring_to_geos(axes, rings.range(j)));
    // GEOS can't build a polygon without an exterior, so an empty one has its own constructor.
    let Some(exterior) = parts.next() else {
        return Ok(Geometry::create_empty_polygon()?);
    };
    Ok(Geometry::create_polygon(
        exterior?,
        parts.collect::<GeoComputeResult<_>>()?,
    )?)
}

#[inline(always)]
pub(super) fn polygon_enclosed_by_ring_to_geos(
    axes: &Axes,
    vertices: Range<usize>,
) -> GeoComputeResult<Geometry> {
    Ok(Geometry::create_polygon(
        linear_ring_to_geos(axes, vertices)?,
        vec![],
    )?)
}

#[inline(always)]
fn linear_ring_to_geos(axes: &Axes, vertices: Range<usize>) -> GeoComputeResult<Geometry> {
    let ring = Geometry::create_linear_ring(coord_seq(axes, vertices.clone())?);
    // The ends are only looked at once GEOS refuses the ring, keeping the check off every other ring.
    ring.map_err(|error| match ends_closed_by_nan(axes, vertices) {
        Some(position) => GeoComputeError::GeosNanRingEnds { position },
        None => error.into(),
    })
}

/// The first vertex of a ring that is closed only because a NaN counts as equal to a NaN.
/// GEOS compares the ends in x and y with `==`, so it does not take such a ring as closed.
fn ends_closed_by_nan(axes: &Axes, vertices: Range<usize>) -> Option<(f64, f64)> {
    if vertices.is_empty() {
        return None;
    }
    let (x, y, ..) = axes;
    let (first, last) = (vertices.start, vertices.end - 1);
    let closed = same_value(x[first], x[last]) && same_value(y[first], y[last]);
    let closed_for_geos = x[first] == x[last] && y[first] == y[last];
    (closed && !closed_for_geos).then_some((x[first], y[first]))
}

/// The multipolygon of `polygons` `parts`.
/// No parts gives an empty multipolygon.
#[inline(always)]
pub(super) fn multi_polygon_to_geos(
    axes: &Axes,
    polygons: &ValidList,
    rings: &ValidList,
    parts: Range<usize>,
) -> GeoComputeResult<Geometry> {
    // GEOS takes ownership of the parts, so they can't share a buffer across rows.
    let mut geometries = Vec::with_capacity(parts.len());
    for j in parts {
        geometries.push(polygon_to_geos(axes, rings, polygons.range(j))?);
    }
    Ok(Geometry::create_multipolygon(geometries)?)
}

impl GeosGeometries {
    /// Copies the GEOS geometries into a polygon array, one row each.
    /// A geometry that is not a polygon goes to `on_row_error`.
    /// The rings are oriented as `new_ring_orientation` and `new_holes` ask.
    ///
    /// `orientation` must give the direction the rings run in,
    /// and every row that may run otherwise must have `maybe_wrong_orientation=true`
    /// (see "Orientation of new rings" in `docs/source/geo/development/geos-kernel-implementation-guide.md`).
    pub fn into_polygon_array(
        mut self,
        z: bool,
        on_row_error: OnRowError,
        new_ring_orientation: NewRingOrientation,
        new_holes: NewHoles,
    ) -> GeoComputeResult<PolygonArray> {
        let Some(target) = new_ring_orientation.target(new_holes) else {
            return with_const_flags!(
                Z = z;
                into_polygon_array_with::<Z, false, false, false>(
                    self,
                    None,
                    on_row_error,
                )
            );
        };
        self.flag_every_row_if_unknown();
        let (exterior, holes) = reversed_rings(self.orientation, target);
        with_const_flags!(
            Z = z, REVERSED_EXTERIOR = exterior, REVERSED_HOLES = holes;
            into_polygon_array_with::<Z, REVERSED_EXTERIOR, REVERSED_HOLES, true>(
                self,
                Some(target),
                on_row_error,
            )
        )
    }

    /// See [`GeosGeometries::into_polygon_array`].
    /// GEOS gives a multipolygon of one part as a plain polygon.
    /// So a polygon is read as a single part, or as none if it is empty.
    /// A geometry that is not a polygon or multipolygon fails the same way.
    pub fn into_multi_polygon_array(
        mut self,
        z: bool,
        on_row_error: OnRowError,
        new_ring_orientation: NewRingOrientation,
        new_holes: NewHoles,
    ) -> GeoComputeResult<MultiPolygonArray> {
        let Some(target) = new_ring_orientation.target(new_holes) else {
            return with_const_flags!(
                Z = z;
                into_multi_polygon_array_with::<Z, false, false, false>(
                    self,
                    None,
                    on_row_error,
                )
            );
        };
        self.flag_every_row_if_unknown();
        let (exterior, holes) = reversed_rings(self.orientation, target);
        with_const_flags!(
            Z = z, REVERSED_EXTERIOR = exterior, REVERSED_HOLES = holes;
            into_multi_polygon_array_with::<Z, REVERSED_EXTERIOR, REVERSED_HOLES, true>(
                self,
                Some(target),
                on_row_error,
            )
        )
    }

    fn flag_every_row_if_unknown(&mut self) {
        if self.orientation.is_some() {
            return;
        }
        for row in &mut self.geometries {
            if let GeosRow::Geometry {
                maybe_wrong_orientation,
                ..
            } = row
            {
                *maybe_wrong_orientation = true;
            }
        }
    }
}

/// See [`GeosGeometries::into_multi_polygon_array`].
fn into_multi_polygon_array_with<
    const Z: bool,
    const REVERSED_EXTERIOR: bool,
    const REVERSED_HOLES: bool,
    const CHECK_FLAGGED_ORIENTATION: bool,
>(
    geometries: GeosGeometries,
    target: Option<GeometryOrientation>,
    on_row_error: OnRowError,
) -> GeoComputeResult<MultiPolygonArray> {
    let GeosGeometries {
        geometries,
        size_hint,
        ..
    } = geometries;
    let mut validity = ValidityBuilder::with_capacity(geometries.len());
    let mut coords = CoordsBuilder::with_capacity(Z, size_hint.coords);
    let mut rings = OffsetsBuilder::with_capacity(size_hint.parts[0]);
    let mut polygons = OffsetsBuilder::with_capacity(size_hint.parts[1]);
    let mut rows = OffsetsBuilder::with_capacity(geometries.len());
    for geometry in geometries {
        let is_valid = match geometry {
            GeosRow::Null | GeosRow::Failed => false,
            GeosRow::Empty => true,
            GeosRow::Skipped => unreachable!("a skipped row never reaches an output"),
            GeosRow::Geometry {
                geometry,
                maybe_wrong_orientation,
            } => {
                if CHECK_FLAGGED_ORIENTATION && maybe_wrong_orientation {
                    push_multi_polygon::<Z, false, false, true>(
                        &mut coords,
                        &mut rings,
                        &mut polygons,
                        &geometry,
                        target,
                        on_row_error,
                    )?
                } else {
                    push_multi_polygon::<Z, REVERSED_EXTERIOR, REVERSED_HOLES, false>(
                        &mut coords,
                        &mut rings,
                        &mut polygons,
                        &geometry,
                        target,
                        on_row_error,
                    )?
                }
            }
        };
        validity.push(is_valid);
        rows.push(polygons.len());
    }
    Ok(MultiPolygonArray::from_parts(
        List::from_offsets(rows.finish(), validity.finish()),
        ValidList::from_offsets(polygons.finish()),
        ValidList::from_offsets(rings.finish()),
        coords.finish(),
    ))
}

/// See [`GeosGeometries::into_polygon_array`].
fn into_polygon_array_with<
    const Z: bool,
    const REVERSED_EXTERIOR: bool,
    const REVERSED_HOLES: bool,
    const CHECK_FLAGGED_ORIENTATION: bool,
>(
    geometries: GeosGeometries,
    target: Option<GeometryOrientation>,
    on_row_error: OnRowError,
) -> GeoComputeResult<PolygonArray> {
    let GeosGeometries {
        geometries,
        size_hint,
        ..
    } = geometries;
    let mut validity = ValidityBuilder::with_capacity(geometries.len());
    let mut coords = CoordsBuilder::with_capacity(Z, size_hint.coords);
    let mut rings = OffsetsBuilder::with_capacity(size_hint.parts[0]);
    let mut rows = OffsetsBuilder::with_capacity(geometries.len());
    for geometry in geometries {
        let is_valid = match geometry {
            GeosRow::Null | GeosRow::Failed => false,
            GeosRow::Empty => true,
            GeosRow::Skipped => unreachable!("a skipped row never reaches an output"),
            GeosRow::Geometry {
                geometry: polygon,
                maybe_wrong_orientation,
            } => {
                if CHECK_FLAGGED_ORIENTATION && maybe_wrong_orientation {
                    push_polygon::<Z, false, false, true>(
                        &mut coords,
                        &mut rings,
                        &polygon,
                        target,
                        on_row_error,
                    )?
                } else {
                    push_polygon::<Z, REVERSED_EXTERIOR, REVERSED_HOLES, false>(
                        &mut coords,
                        &mut rings,
                        &polygon,
                        target,
                        on_row_error,
                    )?
                }
            }
        };
        validity.push(is_valid);
        rows.push(rings.len());
    }
    Ok(PolygonArray::from_parts(
        List::from_offsets(rows.finish(), validity.finish()),
        ValidList::from_offsets(rings.finish()),
        coords.finish(),
    ))
}

/// Appends a polygon or a multipolygon as the parts of one multipolygon.
/// Any other kind goes to [wrong_kind], which decides whether its row is valid.
#[inline(always)]
fn push_multi_polygon<
    const Z: bool,
    const REVERSED_EXTERIOR: bool,
    const REVERSED_HOLES: bool,
    const CHECK_ORIENTATION: bool,
>(
    coords: &mut CoordsBuilder,
    rings: &mut OffsetsBuilder,
    polygons: &mut OffsetsBuilder,
    geometry: &Geometry,
    target: Option<GeometryOrientation>,
    on_row_error: OnRowError,
) -> GeoComputeResult<bool> {
    match geometry.geometry_type()? {
        GeometryTypes::Polygon if geometry.is_empty()? => Ok(true),
        GeometryTypes::Polygon => {
            push_rings::<Z, REVERSED_EXTERIOR, REVERSED_HOLES, CHECK_ORIENTATION>(
                coords, rings, geometry, target,
            )?;
            polygons.push(rings.len());
            Ok(true)
        }
        GeometryTypes::MultiPolygon => {
            for n in 0..geometry.get_num_geometries()? {
                let polygon = geometry.get_geometry_n(n)?;
                push_rings::<Z, REVERSED_EXTERIOR, REVERSED_HOLES, CHECK_ORIENTATION>(
                    coords, rings, &polygon, target,
                )?;
                polygons.push(rings.len());
            }
            Ok(true)
        }
        other => wrong_kind("multipolygon", other, on_row_error),
    }
}

/// Appends a polygon.
/// Any other kind goes to [wrong_kind], which decides whether its row is valid.
#[inline(always)]
fn push_polygon<
    const Z: bool,
    const REVERSED_EXTERIOR: bool,
    const REVERSED_HOLES: bool,
    const CHECK_ORIENTATION: bool,
>(
    coords: &mut CoordsBuilder,
    rings: &mut OffsetsBuilder,
    geometry: &Geometry,
    target: Option<GeometryOrientation>,
    on_row_error: OnRowError,
) -> GeoComputeResult<bool> {
    match geometry.geometry_type()? {
        GeometryTypes::Polygon => {
            push_rings::<Z, REVERSED_EXTERIOR, REVERSED_HOLES, CHECK_ORIENTATION>(
                coords, rings, geometry, target,
            )?;
            Ok(true)
        }
        other => wrong_kind("polygon", other, on_row_error),
    }
}

/// Appends the rings of `polygon`, each ended in `rings`.
/// The exterior comes first, then the interiors.
/// An empty polygon has no rings.
/// With `CHECK_ORIENTATION=true`, each ring is copied to run as `target`, rather than reversed by `REVERSED_*`.
#[inline(always)]
fn push_rings<
    const Z: bool,
    const REVERSED_EXTERIOR: bool,
    const REVERSED_HOLES: bool,
    const CHECK_ORIENTATION: bool,
>(
    coords: &mut CoordsBuilder,
    rings: &mut OffsetsBuilder,
    polygon: &impl Geom,
    target: Option<GeometryOrientation>,
) -> GeoComputeResult<()> {
    // GEOS gives an empty polygon an empty exterior.
    // We would store that as a ring without vertices.
    if polygon.is_empty()? {
        return Ok(());
    }
    let exterior = polygon.get_exterior_ring()?;
    push_ring::<Z, REVERSED_EXTERIOR, CHECK_ORIENTATION>(
        coords,
        &exterior,
        target.map(|t| t.outer),
    )?;
    rings.push(coords.len());
    for n in 0..polygon.get_num_interior_rings()? {
        let hole = polygon.get_interior_ring_n(n)?;
        push_ring::<Z, REVERSED_HOLES, CHECK_ORIENTATION>(coords, &hole, target.map(|t| t.holes))?;
        rings.push(coords.len());
    }
    Ok(())
}

#[inline(always)]
fn push_ring<const Z: bool, const REVERSED: bool, const CHECK_ORIENTATION: bool>(
    coords: &mut CoordsBuilder,
    ring: &impl Geom,
    target: Option<Orientation>,
) -> GeoComputeResult<()> {
    if CHECK_ORIENTATION {
        coords.push_running::<Z>(ring, target)
    } else {
        coords.push::<Z, REVERSED>(ring)
    }
}
