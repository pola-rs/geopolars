//! The centroid of a linestring or polygon, or their multi-variants, in one pass over the storage.
//! Implements the Python `centroid`, which documents how every kind is weighted.
//!
//! # Const generic flags
//!
//! ## `Z`
//!
//! If `Z=true`, the z values are averaged too.
//!
//! ## `M`
//!
//! If `M=true`, the m values are averaged too.
//!
//! ## `MEASURE_Z`
//!
//! If `MEASURE_Z=true`, the lengths and areas that weigh a centroid are measured in 3D,
//! rather than on their footprint.
//! It is never set without `Z`.
//!
//! ## `ANCHOR`
//!
//! The [enum@CentroidAnchor] that every ring of a polygon fans out from.

use std::ops::Range;

use geopolars_views::{
    LineStringArray, List, MultiLineStringArray, MultiPolygonArray, PointArray, PolygonArray,
    ScalarLineString, ScalarPolygon, Untrimmed, ValidCoords,
};

use super::DistanceMetric;
use crate::per_row::per_row_point_or_null;
use crate::{CentroidWeight, GeoComputeError, GeoComputeResult, OnRowError, Planar};

/// Which axes measure the length or area that a centroid is weighted by.
/// Implements `weighing_method` of the Python `centroid`.
#[derive(Clone, Copy, Debug)]
pub enum CentroidWeighing {
    Footprint,
    ThreeD,
}

const_enum!(
    /// Which point every ring of a polygon is fanned out from.
    /// Implements `anchor` of the Python `centroid`.
    pub enum CentroidAnchor {
        LengthWeightedMean,
        VertexMean,
    }
);

const_enum!(
    /// Whether a centroid averages z, and whether it also measures its weight in z.
    enum ZAxis {
        Absent,
        Averaged,
        Measured,
    }
);

impl ZAxis {
    fn of(weighing_method: CentroidWeighing, coords: &ValidCoords) -> Self {
        match (coords.dim().has_z(), weighing_method) {
            (false, _) => ZAxis::Absent,
            (true, CentroidWeighing::Footprint) => ZAxis::Averaged,
            (true, CentroidWeighing::ThreeD) => ZAxis::Measured,
        }
    }

    const fn has_z(self) -> bool {
        !matches!(self, ZAxis::Absent)
    }

    const fn measures_z(self) -> bool {
        matches!(self, ZAxis::Measured)
    }
}

/// Used at compile to drop loops
#[inline(always)]
const fn has_axis<const Z: bool, const M: bool>(k: usize) -> bool {
    k < 2 || (k == 2 && Z) || (k == 3 && M)
}

/// The two sums a weighted average is taken from, which every segment, ring, and part of a row adds to.
struct Moment<const Z: bool, const M: bool> {
    /// Σ weight * centre per axis, which stays `0.0` for an axis that is not [there](has_axis).
    sum: [f64; 4],
    /// Σ weight, shared by every axis.
    weight: f64,
}

impl<const Z: bool, const M: bool> Moment<Z, M> {
    const ZERO: Self = Self {
        sum: [0.0; 4],
        weight: 0.0,
    };

    /// Whether the weight is 0 or negative, rather than positive, NaN, or infinite, which propagate.
    #[inline(always)]
    fn weighs_at_most_zero(&self) -> bool {
        // A hole with an infinite coordinate can weigh -inf.
        self.weight <= 0.0 && self.weight.is_finite()
    }

    #[inline(always)]
    fn average(&self) -> [f64; 4] {
        std::array::from_fn(|k| {
            if has_axis::<Z, M>(k) {
                self.sum[k] / self.weight
            } else {
                0.0
            }
        })
    }

    #[inline(always)]
    fn add(&mut self, weight: f64, centre: [f64; 4]) {
        for k in 0..4 {
            if has_axis::<Z, M>(k) {
                self.sum[k] += weight * centre[k];
            }
        }
        self.weight += weight;
    }

    #[inline(always)]
    fn add_scaled(&mut self, scale: f64, other: &Self) {
        for k in 0..4 {
            if has_axis::<Z, M>(k) {
                self.sum[k] += scale * other.sum[k];
            }
        }
        self.weight += scale * other.weight;
    }

    #[inline(always)]
    fn add_relative_to(&mut self, base: [f64; 4], relative: &Self) {
        for k in 0..4 {
            if has_axis::<Z, M>(k) {
                self.sum[k] += relative.sum[k] + base[k] * relative.weight;
            }
        }
        self.weight += relative.weight;
    }
}

#[inline(always)]
fn add_line<const Z: bool, const M: bool>(
    moment: &mut Moment<Z, M>,
    line: &ScalarLineString,
    segment_length: impl Fn([f64; 4], [f64; 4]) -> f64,
) {
    let mut coordinates = line.coordinates::<Z, M>();
    let Some(mut previous) = coordinates.next() else {
        return;
    };
    for here in coordinates {
        let len = segment_length(previous, here);
        moment.add(len, std::array::from_fn(|k| 0.5 * (previous[k] + here[k])));
        previous = here;
    }
}

#[inline(always)]
fn planar_segment_length<const Z: bool>(a: [f64; 4], b: [f64; 4]) -> f64 {
    Planar.segment::<Z>(xyz(a), xyz(b))
}

/// The point a ring fans out from, relative to the `base` of its polygon.
struct RingAnchor<const Z: bool, const M: bool, const ANCHOR: u8>(Moment<Z, M>);

impl<const Z: bool, const M: bool, const ANCHOR: u8> RingAnchor<Z, M, ANCHOR> {
    const ZERO: Self = Self(Moment::ZERO);

    #[inline(always)]
    fn add_edge(
        &mut self,
        d_p: [f64; 4],
        d_q: [f64; 4],
        segment_length: impl Fn([f64; 4], [f64; 4]) -> f64,
    ) {
        let (weight, centre) = match const { CentroidAnchor::from_u8(ANCHOR) } {
            // On a closed ring, every vertex ends exactly one edge.
            CentroidAnchor::VertexMean => (1.0, d_q),
            CentroidAnchor::LengthWeightedMean => (
                segment_length(d_p, d_q),
                std::array::from_fn(|k| 0.5 * (d_p[k] + d_q[k])),
            ),
        };
        self.0.add(weight, centre);
    }

    #[inline(always)]
    fn relative_to_base(&self) -> [f64; 4] {
        // A ring without length has no area either, so any point does.
        if self.0.weight == 0.0 {
            return [0.0; 4];
        }
        self.0.average()
    }
}

#[inline(always)]
fn xyz(a: [f64; 4]) -> [f64; 3] {
    [a[0], a[1], a[2]]
}

#[inline(always)]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline(always)]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
const fn has_normal_axis<const MEASURE_Z: bool>(j: usize) -> bool {
    // The z of the normal is all the footprint needs, as it is the footprint's area.
    MEASURE_Z || j == 2
}

/// The triangles a ring fans out into, summed per component `j` of their cross products before they are projected onto a plane.
/// Moment `j` sums the corners of every triangle weighted by that component, so its weight is twice the vector area of the ring along `j`.
type RingFan<const Z: bool, const M: bool> = [Moment<Z, M>; 3];

/// Adds the centroid of `polygon` to `moment`, weighted by its area without its holes.
#[inline(always)]
fn add_polygon<const Z: bool, const M: bool, const MEASURE_Z: bool, const ANCHOR: u8>(
    moment: &mut Moment<Z, M>,
    polygon: &ScalarPolygon,
) {
    let mut rings = polygon.rings();
    let (Some(exterior), Some(base)) = (rings.next(), add_polygon_first_vertex::<Z, M>(polygon))
    else {
        return;
    };
    let mut fan = add_polygon_ring_fan::<Z, M, MEASURE_Z, ANCHOR>(&exterior, base);
    let exterior_normal = add_polygon_fan_normal(&fan);
    for hole in rings {
        let hole = add_polygon_ring_fan::<Z, M, MEASURE_Z, ANCHOR>(&hole, base);
        // The hole is taken out whichever way it winds.
        // Against an exterior without area, it is taken out as it winds.
        let sign = if dot(add_polygon_fan_normal(&hole), exterior_normal) < 0.0 {
            -1.0
        } else {
            1.0
        };
        for j in 0..3 {
            if has_normal_axis::<MEASURE_Z>(j) {
                fan[j].add_scaled(-sign, &hole[j]);
            }
        }
    }
    // The polygon is measured on the plane facing along its vector area,
    // which is the x/y plane for the footprint.
    // A triangle's area on that plane is `n · normal / (2 |normal|)`, at the mean of its corners.
    let normal = add_polygon_fan_normal(&fan);
    let length = if MEASURE_Z {
        add_polygon_norm(normal)
    } else {
        normal[2].abs()
    };
    // Normalising before projecting keeps the sums from also scaling with the area,
    // so they only underflow for a smaller polygon.
    // A polygon without area is projected onto zero instead,
    // which still lets a NaN or infinity in any vertex through.
    let unit = if length == 0.0 {
        [0.0; 3]
    } else {
        normal.map(|n| n / length)
    };
    // Holes that take out more than the exterior flip the normal.
    // An exterior without area faces nowhere, so any hole with area takes out more than it holds.
    // Their area then counts against the weight.
    let sign = if dot(unit, exterior_normal) > 0.0 {
        1.0
    } else {
        -1.0
    };
    let mut relative = Moment::ZERO;
    for k in 0..4 {
        if has_axis::<Z, M>(k) {
            let along_normal: f64 = (0..3)
                .filter(|&j| has_normal_axis::<MEASURE_Z>(j))
                .map(|j| unit[j] * fan[j].sum[k])
                .sum();
            relative.sum[k] = sign * along_normal / 6.0;
        }
    }
    relative.weight = sign * length / 2.0;
    moment.add_relative_to(base, &relative);
}

/// Fans `ring` out from its anchor, as a [RingFan] relative to `base`.
#[inline(always)]
fn add_polygon_ring_fan<const Z: bool, const M: bool, const MEASURE_Z: bool, const ANCHOR: u8>(
    ring: &ScalarLineString,
    base: [f64; 4],
) -> RingFan<Z, M> {
    let mut fan = [Moment::ZERO; 3];
    let mut coordinates = ring
        .coordinates::<Z, M>()
        .map(|q| add_polygon_ring_fan_relative_to::<Z, M>(q, base));
    let Some(mut d_p) = coordinates.next() else {
        return fan;
    };
    // The ring is split into triangles that fan out from `base`.
    // The cross product `n` of a triangle is twice its vector area, and weighs the mean of its corners.
    // Summing these already gives the area,
    // so calling `twice_signed_area` would only pass over the ring a second time.
    // Taking the coordinates relative to `base` keeps their precision far from the origin.
    // As every ring of a polygon shares `base`,
    // taking a hole out of its exterior loses no precision there either.
    // `edge_moment[j][k]` sums each edge along `j` times the sum of its ends along `k`,
    // which is what moving the fan to the anchor after the loop needs.
    let mut anchor = RingAnchor::<Z, M, ANCHOR>::ZERO;
    let mut edge_moment = [[0.0; 4]; 3];
    // The repeated last vertex is only ever the `d_q`.
    for d_q in coordinates {
        let n = cross(xyz(d_p), xyz(d_q));
        if Z || M {
            anchor.add_edge(d_p, d_q, planar_segment_length::<MEASURE_Z>);
        }
        let corners: [f64; 4] = std::array::from_fn(|k| d_p[k] + d_q[k]);
        for j in 0..3 {
            if has_normal_axis::<MEASURE_Z>(j) {
                fan[j].add(n[j], corners);
            }
            // On the footprint, moving the z of the normal only needs the edge moment along x and y.
            if MEASURE_Z || j < 2 {
                for k in 0..4 {
                    if has_axis::<Z, M>(k) && add_polygon_ring_fan_depends_on_anchor::<MEASURE_Z>(k)
                    {
                        edge_moment[j][k] += (d_q[j] - d_p[j]) * corners[k];
                    }
                }
            }
        }
        d_p = d_q;
    }
    // Moving the tip of every triangle from `base` to `c` takes `c × (d_q - d_p)` off its `n`.
    // Over a closed ring, these add up to nothing, so the summed `n` in `fan[j].weight` stays the same.
    // Each triangle also gains `c` as a corner, which adds `c[k]` times that weight to `fan[j].sum[k]`.
    // The change in each `n` takes `c × edge_moment[..][k]` off that sum.
    let c = anchor.relative_to_base();
    for k in 0..4 {
        if has_axis::<Z, M>(k) && add_polygon_ring_fan_depends_on_anchor::<MEASURE_Z>(k) {
            let edge_moment_k = [edge_moment[0][k], edge_moment[1][k], edge_moment[2][k]];
            let shift = cross(xyz(c), edge_moment_k);
            for j in 0..3 {
                if has_normal_axis::<MEASURE_Z>(j) {
                    fan[j].sum[k] += c[k] * fan[j].weight - shift[j];
                }
            }
        }
    }
    fan
}

#[inline(always)]
fn add_polygon_ring_fan_relative_to<const Z: bool, const M: bool>(
    q: [f64; 4],
    base: [f64; 4],
) -> [f64; 4] {
    std::array::from_fn(|k| {
        if has_axis::<Z, M>(k) {
            q[k] - base[k]
        } else {
            0.0
        }
    })
}

#[inline(always)]
const fn add_polygon_ring_fan_depends_on_anchor<const MEASURE_Z: bool>(k: usize) -> bool {
    // On the footprint, x and y come out the same whichever point the fan starts from,
    // but z and m need not lie on a plane.
    MEASURE_Z || k >= 2
}

#[inline(always)]
fn add_polygon_first_vertex<const Z: bool, const M: bool>(
    polygon: &ScalarPolygon,
) -> Option<[f64; 4]> {
    polygon
        .rings()
        .find_map(|ring| ring.coordinates::<Z, M>().next())
}

#[inline(always)]
fn add_polygon_fan_normal<const Z: bool, const M: bool>(fan: &RingFan<Z, M>) -> [f64; 3] {
    fan.each_ref().map(|moment| moment.weight)
}

#[inline(always)]
fn add_polygon_norm(v: [f64; 3]) -> f64 {
    // Scaling first keeps the squares from underflowing before the cross products do.
    let largest = v.iter().fold(0.0_f64, |largest, c| largest.max(c.abs()));
    if largest == 0.0 || !largest.is_finite() {
        return dot(v, v).sqrt();
    }
    let scaled = v.map(|c| c / largest);
    largest * dot(scaled, scaled).sqrt()
}

/// Finds the centroid of every row from the moment that `add_row` adds for it.
/// A row without a centroid goes to `on_row_error`.
#[inline(always)]
fn centroids<const Z: bool, const M: bool>(
    rows: &List,
    row_vertices: impl Fn(usize) -> Range<usize>,
    weighed_by: CentroidWeight,
    suggest_3d: bool,
    on_row_error: OnRowError,
    add_row: impl Fn(&mut Moment<Z, M>, usize),
) -> GeoComputeResult<PointArray> {
    per_row_point_or_null::<Z, M, _>(rows, on_row_error, |i| {
        let mut moment = Moment::ZERO;
        add_row(&mut moment, i);
        if moment.weighs_at_most_zero() {
            let error = centroids_row_error(row_vertices(i), moment.weight, weighed_by, suggest_3d);
            if let Some(error) = error {
                return Err(error);
            }
        }
        Ok(moment.average())
    })
}

/// Why a row whose weight is at most 0 has no centroid,
/// or `None` for an empty row, whose average `0 / 0` is already the empty point.
#[cold]
#[inline(never)]
fn centroids_row_error(
    vertices: Range<usize>,
    weight: f64,
    weighed_by: CentroidWeight,
    suggest_3d: bool,
) -> Option<GeoComputeError> {
    if vertices.is_empty() {
        return None;
    }
    Some(if weight < 0.0 {
        GeoComputeError::HolesExceedExterior
    } else {
        GeoComputeError::CentroidWithoutWeight {
            weighed_by,
            suggest_3d,
        }
    })
}

pub fn line_string_centroids(
    array: &Untrimmed<LineStringArray>,
    weighing_method: CentroidWeighing,
    on_row_error: OnRowError,
) -> GeoComputeResult<PointArray> {
    let coords = array.coords();
    with_const_flags!(
        Z_AXIS: ZAxis = ZAxis::of(weighing_method, coords), M = coords.dim().has_m();
        line_string_centroids_with::<
            { ZAxis::from_u8(Z_AXIS).has_z() },
            M,
            { ZAxis::from_u8(Z_AXIS).measures_z() },
        >(array, on_row_error)
    )
}

fn line_string_centroids_with<const Z: bool, const M: bool, const MEASURE_Z: bool>(
    array: &Untrimmed<LineStringArray>,
    on_row_error: OnRowError,
) -> GeoComputeResult<PointArray> {
    centroids::<Z, M>(
        array.rows(),
        |i| array.row_vertices(i),
        CentroidWeight::Length,
        Z && !MEASURE_Z,
        on_row_error,
        |moment, i| add_line(moment, &array.get(i), planar_segment_length::<MEASURE_Z>),
    )
}

pub fn multi_line_string_centroids(
    array: &Untrimmed<MultiLineStringArray>,
    weighing_method: CentroidWeighing,
    on_row_error: OnRowError,
) -> GeoComputeResult<PointArray> {
    let coords = array.coords();
    with_const_flags!(
        Z_AXIS: ZAxis = ZAxis::of(weighing_method, coords), M = coords.dim().has_m();
        multi_line_string_centroids_with::<
            { ZAxis::from_u8(Z_AXIS).has_z() },
            M,
            { ZAxis::from_u8(Z_AXIS).measures_z() },
        >(array, on_row_error)
    )
}

fn multi_line_string_centroids_with<const Z: bool, const M: bool, const MEASURE_Z: bool>(
    array: &Untrimmed<MultiLineStringArray>,
    on_row_error: OnRowError,
) -> GeoComputeResult<PointArray> {
    centroids::<Z, M>(
        array.rows(),
        |i| array.row_vertices(i),
        CentroidWeight::Length,
        Z && !MEASURE_Z,
        on_row_error,
        |moment, i| {
            for line in array.get(i).line_strings() {
                add_line(moment, &line, planar_segment_length::<MEASURE_Z>);
            }
        },
    )
}

pub fn polygon_centroids(
    array: &Untrimmed<PolygonArray>,
    weighing_method: CentroidWeighing,
    anchor: CentroidAnchor,
    on_row_error: OnRowError,
) -> GeoComputeResult<PointArray> {
    let coords = array.coords();
    with_const_flags!(
        Z_AXIS: ZAxis = ZAxis::of(weighing_method, coords),
        M = coords.dim().has_m(),
        ANCHOR: CentroidAnchor = anchor;
        polygon_centroids_with::<
            { ZAxis::from_u8(Z_AXIS).has_z() },
            M,
            { ZAxis::from_u8(Z_AXIS).measures_z() },
            ANCHOR,
        >(array, on_row_error)
    )
}

fn polygon_centroids_with<const Z: bool, const M: bool, const MEASURE_Z: bool, const ANCHOR: u8>(
    array: &Untrimmed<PolygonArray>,
    on_row_error: OnRowError,
) -> GeoComputeResult<PointArray> {
    centroids::<Z, M>(
        array.rows(),
        |i| array.row_vertices(i),
        CentroidWeight::Area,
        Z && !MEASURE_Z,
        on_row_error,
        |moment, i| add_polygon::<Z, M, MEASURE_Z, ANCHOR>(moment, &array.get(i)),
    )
}

pub fn multi_polygon_centroids(
    array: &Untrimmed<MultiPolygonArray>,
    weighing_method: CentroidWeighing,
    anchor: CentroidAnchor,
    on_row_error: OnRowError,
) -> GeoComputeResult<PointArray> {
    let coords = array.coords();
    with_const_flags!(
        Z_AXIS: ZAxis = ZAxis::of(weighing_method, coords),
        M = coords.dim().has_m(),
        ANCHOR: CentroidAnchor = anchor;
        multi_polygon_centroids_with::<
            { ZAxis::from_u8(Z_AXIS).has_z() },
            M,
            { ZAxis::from_u8(Z_AXIS).measures_z() },
            ANCHOR,
        >(array, on_row_error)
    )
}

fn multi_polygon_centroids_with<
    const Z: bool,
    const M: bool,
    const MEASURE_Z: bool,
    const ANCHOR: u8,
>(
    array: &Untrimmed<MultiPolygonArray>,
    on_row_error: OnRowError,
) -> GeoComputeResult<PointArray> {
    centroids::<Z, M>(
        array.rows(),
        |i| array.row_vertices(i),
        CentroidWeight::Area,
        Z && !MEASURE_Z,
        on_row_error,
        |moment, i| {
            for polygon in array.get(i).polygons() {
                add_polygon::<Z, M, MEASURE_Z, ANCHOR>(moment, &polygon);
            }
        },
    )
}
