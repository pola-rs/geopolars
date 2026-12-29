//! Trajectory distances between linestrings, as `traj-dist-rs` measures them,
//! either row by row ([pairwise_trajectory_distances]) or from one fixed trajectory
//! ([trajectory_distances_to_one]).
//!
//! Every row is measured through a [`SoACoords`] view borrowed straight from the
//! column's x and y buffers: no vertex is copied on the way to a distance.
//! One [`Scratch`] is created per chunk and reused for every row in it.
//!
//! # Null rows and errors
//!
//! A null row on either side short-circuits before the other side is validated or
//! measured: its output slot is `0.0` with no validity bit. Non-null invalid rows go
//! through [`enum@OnRowError`]. Errors carry the output chunk's row index and preserve
//! `traj-dist-rs`'s original input-side labels.

use geopolars_views::output::f64_array;
use geopolars_views::{LineStringArray, ValidCoords};
use polars_arrow::array::PrimitiveArray;
use polars_arrow::bitmap::Bitmap;
use traj_dist_rs::{DistanceAlgorithm, DistanceType, Metric, Scratch, SoACoords, TrajDistError};

use crate::per_row::per_slot_or_null;
use crate::{GeoComputeError, GeoComputeResult, OnRowError, TrajectoryDistanceError};

/// How the distance between two trajectory vertices is measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrajectoryDistanceType {
    /// Planar Euclidean distance in stored coordinate units.
    Euclidean,
    /// Haversine distance on a sphere of radius 6,378,137 m, expecting x=longitude and y=latitude in degrees.
    Spherical,
}

/// The trajectory distance algorithm to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TrajectoryDistanceAlgorithm {
    /// Dynamic Time Warping.
    Dtw,
}

/// The validated configuration of a trajectory distance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrajectoryDistanceConfig {
    pub algorithm: TrajectoryDistanceAlgorithm,
    pub distance_type: TrajectoryDistanceType,
}

impl TrajectoryDistanceConfig {
    /// Checks that `algorithm` supports `distance_type`.
    pub fn new(
        algorithm: TrajectoryDistanceAlgorithm,
        distance_type: TrajectoryDistanceType,
    ) -> GeoComputeResult<Self> {
        match (algorithm, distance_type) {
            (
                TrajectoryDistanceAlgorithm::Dtw,
                TrajectoryDistanceType::Euclidean | TrajectoryDistanceType::Spherical,
            ) => Ok(Self {
                algorithm,
                distance_type,
            }),
        }
    }

    fn metric(self) -> GeoComputeResult<Metric> {
        let algorithm = match self.algorithm {
            TrajectoryDistanceAlgorithm::Dtw => DistanceAlgorithm::Dtw,
        };
        let distance_type = match self.distance_type {
            TrajectoryDistanceType::Euclidean => DistanceType::Euclidean,
            TrajectoryDistanceType::Spherical => DistanceType::Spherical,
        };
        Metric::new(algorithm, distance_type).map_err(|error| {
            GeoComputeError::InvalidTrajectoryDistanceConfig {
                message: error.to_string(),
            }
        })
    }
}

/// One side of a kernel, with its row coordinates borrowed from its buffers.
struct Side<'a> {
    array: &'a LineStringArray,
    x: &'a [f64],
    y: &'a [f64],
}

impl<'a> Side<'a> {
    fn new(array: &'a LineStringArray) -> Self {
        let coords: &ValidCoords = &array.coords;
        Self {
            array,
            x: coords.x(),
            y: coords.y(),
        }
    }

    /// The vertices of row `i`, borrowed. Row `i` must be valid.
    #[inline(always)]
    fn row(&self, i: usize) -> SoACoords<'a> {
        let vertices = self.array.row_vertices(i);
        let x = self.x;
        let y = self.y;
        SoACoords::new(&x[vertices.clone()], &y[vertices])
    }
}

/// Maps an upstream row error to the compute error, optionally swapping the input
/// labels when `one` is the original second input.
fn row_error(row: usize, error: TrajDistError, swapped: bool) -> GeoComputeError {
    let source = TrajectoryDistanceError::new(error);
    let source = if swapped {
        source.swapped_inputs()
    } else {
        source
    };
    GeoComputeError::TrajectoryDistance { row, source }
}

/// Measures the distance between the trajectories on the same rows of `a` and `b`.
///
/// `a` and `b` must have the same length.
pub fn pairwise_trajectory_distances(
    a: &LineStringArray,
    b: &LineStringArray,
    config: &TrajectoryDistanceConfig,
    on_row_error: OnRowError,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    debug_assert_eq!(
        a.rows.len(),
        b.rows.len(),
        "`a` and `b` must have the same length"
    );
    let metric = config.metric()?;
    let mut scratch = Scratch::new();
    let (a, b) = (Side::new(a), Side::new(b));
    let len = a.array.rows.len();
    let validities = [a.array.rows.validity(), b.array.rows.validity()];
    let all_valid = a.array.rows.is_all_valid() && b.array.rows.is_all_valid();
    per_slot_or_null(len, validities, all_valid, on_row_error, |i| {
        let (first, second) = (a.row(i), b.row(i));
        metric
            .distance_with_scratch(&mut scratch, &first, &second)
            .map(Some)
            .map_err(|error| row_error(i, error, false))
    })
}

/// Measures the distance from the single trajectory in `one` to every row of `many`.
///
/// `one` is the first input unless `one_is_first` is false, in which case it is the
/// second input and upstream error labels are swapped back to the original sides.
/// `one` must hold a single row.
pub fn trajectory_distances_to_one(
    one: &LineStringArray,
    many: &LineStringArray,
    one_is_first: bool,
    config: &TrajectoryDistanceConfig,
    on_row_error: OnRowError,
) -> GeoComputeResult<PrimitiveArray<f64>> {
    assert_eq!(one.rows.len(), 1, "`one` must be a single row");
    let metric = config.metric()?;
    let len = many.rows.len();
    // A null single geometry makes every output row null without validating `many`.
    if !one.rows.is_valid(0) {
        let validity = Bitmap::new_zeroed(len);
        return Ok(f64_array(vec![0.0; len], Some(&validity)));
    }
    let mut scratch = Scratch::new();
    let (one, many) = (Side::new(one), Side::new(many));
    let validities = [many.array.rows.validity(), None];
    let all_valid = many.array.rows.is_all_valid();
    per_slot_or_null(len, validities, all_valid, on_row_error, |i| {
        let (first, second) = (one.row(0), many.row(i));
        metric
            .distance_with_scratch(&mut scratch, &first, &second)
            .map(Some)
            .map_err(|error| row_error(i, error, !one_is_first))
    })
}

#[cfg(test)]
mod tests {
    use geopolars_views::output::list_array;
    use geopolars_views::LineStringArray;
    use polars_arrow::array::{Array, ArrayRef, PrimitiveArray, StructArray};
    use polars_arrow::bitmap::Bitmap;
    use polars_arrow::datatypes::{ArrowDataType, Field};
    use polars_arrow::offset::Offsets;
    use traj_dist_rs::{DistanceAlgorithm, DistanceType, Metric, Scratch, TrajDistError};

    use super::*;
    use crate::{GeoComputeError, OnRowError};

    const X: &[f64] = &[0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 5.0, 6.0];
    const Y: &[f64] = &[0.0, 1.0, 2.0, 1.0, 0.0, 3.0, 5.0, 6.0];

    fn line_strings(
        rows: &[i64],
        x: &[f64],
        y: &[f64],
        validity: Option<&[bool]>,
    ) -> LineStringArray {
        line_strings_with_axes(rows, &[("x", x), ("y", y)], validity)
    }

    fn line_strings_with_axes(
        rows: &[i64],
        axes: &[(&str, &[f64])],
        validity: Option<&[bool]>,
    ) -> LineStringArray {
        let fields = axes
            .iter()
            .map(|(name, _)| Field::new((*name).into(), ArrowDataType::Float64, false))
            .collect();
        let arrays: Vec<ArrayRef> = axes
            .iter()
            .map(|(_, values)| -> ArrayRef { Box::new(PrimitiveArray::from_vec(values.to_vec())) })
            .collect();
        let len = axes[0].1.len();
        let coords = StructArray::new(ArrowDataType::Struct(fields), len, arrays, None);
        let validity = validity.map(|valid| Bitmap::from_iter(valid.iter().copied()));
        let rows = list_array(
            Box::new(coords),
            Offsets::try_from(rows.to_vec()).unwrap().into(),
            validity,
        );
        LineStringArray::new(&rows).unwrap()
    }

    fn config(distance_type: TrajectoryDistanceType) -> TrajectoryDistanceConfig {
        TrajectoryDistanceConfig::new(TrajectoryDistanceAlgorithm::Dtw, distance_type).unwrap()
    }

    fn owned(vertices: &[usize], x: &[f64], y: &[f64]) -> Vec<[f64; 2]> {
        let (start, end) = (vertices[0], vertices[1]);
        (start..end).map(|i| [x[i], y[i]]).collect()
    }

    fn error_source(error: GeoComputeError) -> TrajDistError {
        match error {
            GeoComputeError::TrajectoryDistance { source, .. } => source.into_upstream(),
            other => panic!("expected a trajectory distance error, got {other:?}"),
        }
    }

    #[test]
    fn config_accepts_dtw_with_both_distance_types() {
        for distance_type in [
            TrajectoryDistanceType::Euclidean,
            TrajectoryDistanceType::Spherical,
        ] {
            let config =
                TrajectoryDistanceConfig::new(TrajectoryDistanceAlgorithm::Dtw, distance_type)
                    .unwrap();
            assert_eq!(config.algorithm, TrajectoryDistanceAlgorithm::Dtw);
            assert_eq!(config.distance_type, distance_type);
        }
    }

    #[test]
    fn known_euclidean_dtw_value() {
        let a = line_strings(&[0, 2], &[0.0, 1.0], &[0.0, 0.0], None);
        let b = line_strings(&[0, 2], &[0.0, 0.0], &[0.0, 1.0], None);

        let distances = pairwise_trajectory_distances(
            &a,
            &b,
            &config(TrajectoryDistanceType::Euclidean),
            OnRowError::Raise,
        )
        .unwrap();

        assert_eq!(distances.value(0), 2.0_f64.sqrt());
    }

    #[test]
    fn known_spherical_dtw_value() {
        // One degree of longitude and latitude at the equator, on a sphere of 6,378,137 m.
        let expected = 157_425.537_108_412;
        let a = line_strings(&[0, 2], &[0.0, 1.0], &[0.0, 0.0], None);
        let b = line_strings(&[0, 2], &[0.0, 0.0], &[0.0, 1.0], None);

        let distances = pairwise_trajectory_distances(
            &a,
            &b,
            &config(TrajectoryDistanceType::Spherical),
            OnRowError::Raise,
        )
        .unwrap();

        assert!((distances.value(0) - expected).abs() < 1e-6);
    }

    #[test]
    fn borrowed_rows_measure_like_owned_trajectories() {
        let a = line_strings(&[0, 3, 6], X, Y, None);
        let b = line_strings(&[3, 6, 8], X, Y, None);

        for (distance_type, upstream) in [
            (TrajectoryDistanceType::Euclidean, DistanceType::Euclidean),
            (TrajectoryDistanceType::Spherical, DistanceType::Spherical),
        ] {
            let distances =
                pairwise_trajectory_distances(&a, &b, &config(distance_type), OnRowError::Raise)
                    .unwrap();
            let metric = Metric::new(DistanceAlgorithm::Dtw, upstream).unwrap();
            let rows = [((0, 3), (3, 6)), ((3, 6), (6, 8))];
            for (row, (a_row, b_row)) in rows.iter().enumerate() {
                let a_owned = owned(&[a_row.0, a_row.1], X, Y);
                let b_owned = owned(&[b_row.0, b_row.1], X, Y);
                assert_eq!(
                    distances.value(row),
                    metric.distance(&a_owned, &b_owned).unwrap()
                );
            }
        }
    }

    #[test]
    fn reused_scratch_matches_fresh_calls() {
        let a_owned = owned(&[0, 3], X, Y);
        let b_owned = owned(&[3, 6], X, Y);
        let c_owned = owned(&[6, 8], X, Y);

        for upstream in [DistanceType::Euclidean, DistanceType::Spherical] {
            let metric = Metric::new(DistanceAlgorithm::Dtw, upstream).unwrap();
            let mut scratch = Scratch::new();
            for (first, second) in [
                (&a_owned, &b_owned),
                (&a_owned, &c_owned),
                (&b_owned, &c_owned),
            ] {
                let fresh = metric.distance(first, second).unwrap();
                let reused = metric
                    .distance_with_scratch(&mut scratch, first, second)
                    .unwrap();
                assert_eq!(fresh.to_bits(), reused.to_bits());
            }
        }
    }

    #[test]
    fn scratch_is_reusable_after_an_error() {
        let good = vec![[0.0, 0.0], [1.0, 1.0]];
        let empty: Vec<[f64; 2]> = Vec::new();
        let other = vec![[0.0, 1.0], [1.0, 0.0]];
        let metric = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Euclidean).unwrap();
        let mut scratch = Scratch::new();

        let before = metric
            .distance_with_scratch(&mut scratch, &good, &other)
            .unwrap();
        assert!(metric
            .distance_with_scratch(&mut scratch, &empty, &other)
            .is_err());
        let after = metric
            .distance_with_scratch(&mut scratch, &good, &other)
            .unwrap();
        assert_eq!(before.to_bits(), after.to_bits());
    }

    #[test]
    fn raise_stops_a_chunk_at_the_first_invalid_row() {
        // Row 0 is valid, row 1 is empty (invalid), row 2 is also invalid.
        // The error must name row 1, proving row 2 was not reached.
        let a = line_strings(
            &[0, 1, 1, 1],
            &[0.0, 1.0, 2.0, 3.0],
            &[0.0, 1.0, 2.0, 3.0],
            None,
        );
        let b = line_strings(
            &[0, 2, 2, 4],
            &[0.0, 1.0, 0.0, 1.0],
            &[0.0, 1.0, 0.0, 1.0],
            None,
        );

        let error = pairwise_trajectory_distances(
            &a,
            &b,
            &config(TrajectoryDistanceType::Euclidean),
            OnRowError::Raise,
        )
        .unwrap_err();

        let GeoComputeError::TrajectoryDistance { row, source } = error else {
            panic!("expected trajectory distance error");
        };
        assert_eq!(row, 1);
        assert_eq!(
            source.to_string(),
            "Invalid trajectory at FirstInput: Empty"
        );
    }

    #[test]
    fn null_masks_only_the_invalid_row_and_continues() {
        // Row 0 valid, row 1 empty on `a`, row 2 valid.
        let a = line_strings(&[0, 2, 2, 4], &[0.0, 1.0, 2.0, 3.0], &[0.0; 4], None);
        let b = line_strings(
            &[0, 1, 2, 3],
            &[0.0, 0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0, 0.0],
            None,
        );
        let config = config(TrajectoryDistanceType::Euclidean);

        let distances = pairwise_trajectory_distances(&a, &b, &config, OnRowError::Null).unwrap();
        assert_eq!(distances.value(0), 1.0);
        assert!(distances.is_null(1));
        assert_eq!(distances.value(2), 5.0);

        // The same chunk raises on a later call and still masks on another call.
        let again = pairwise_trajectory_distances(&a, &b, &config, OnRowError::Raise);
        assert!(again.is_err());
        let fine = pairwise_trajectory_distances(&a, &b, &config, OnRowError::Null).unwrap();
        assert_eq!(distances.values(), fine.values());
    }

    #[test]
    fn pairwise_and_both_broadcast_directions_agree() {
        let many = line_strings(&[0, 3, 6], X, Y, None);
        let one = line_strings(&[3, 6], X, Y, None);
        let config = config(TrajectoryDistanceType::Euclidean);

        let from_first =
            trajectory_distances_to_one(&one, &many, true, &config, OnRowError::Raise).unwrap();
        let from_second =
            trajectory_distances_to_one(&one, &many, false, &config, OnRowError::Raise).unwrap();

        let ranges = [(0, 3), (3, 6)];
        for (i, (start, end)) in ranges.iter().enumerate() {
            let row = line_strings(&[*start as i64, *end as i64], X, Y, None);
            let expected = pairwise_trajectory_distances(&row, &one, &config, OnRowError::Raise)
                .unwrap()
                .value(0);
            assert_eq!(from_first.value(i), expected);
            assert_eq!(from_second.value(i), expected);
        }
    }

    #[test]
    fn null_partner_short_circuits_an_invalid_row() {
        // Row 0 is valid; row 1 has a null on `b`, whose partner `a` has a NaN x.
        let a = line_strings(
            &[0, 2, 4],
            &[0.0, 1.0, f64::NAN, 0.0],
            &[0.0, 0.0, 0.0, 0.0],
            None,
        );
        let b = line_strings(
            &[0, 2, 4],
            &[0.0, 2.0, 100.0, 100.0],
            &[0.0, 0.0, 100.0, 100.0],
            Some(&[true, false]),
        );
        let config = config(TrajectoryDistanceType::Euclidean);

        let distances = pairwise_trajectory_distances(&a, &b, &config, OnRowError::Raise).unwrap();
        assert_eq!(distances.value(0), 1.0);
        assert!(distances.is_null(1));

        // And the other way around: a null on `a` hides an invalid `b`.
        let a_null = line_strings(
            &[0, 2, 4],
            &[0.0, 2.0, 100.0, 100.0],
            &[0.0, 0.0, 100.0, 100.0],
            Some(&[true, false]),
        );
        let b_invalid = line_strings(
            &[0, 2, 4],
            &[0.0, 1.0, f64::NAN, 0.0],
            &[0.0, 0.0, 0.0, 0.0],
            None,
        );
        let distances =
            pairwise_trajectory_distances(&a_null, &b_invalid, &config, OnRowError::Raise).unwrap();
        assert_eq!(distances.value(0), 1.0);
        assert!(distances.is_null(1));
    }

    #[test]
    fn a_null_single_trajectory_nulls_every_row() {
        let one = line_strings(&[0, 0], &[], &[], Some(&[false]));
        let many = line_strings(&[0, 3], X, Y, None);
        for one_is_first in [true, false] {
            let distances = trajectory_distances_to_one(
                &one,
                &many,
                one_is_first,
                &config(TrajectoryDistanceType::Spherical),
                OnRowError::Raise,
            )
            .unwrap();
            assert!(distances.is_null(0));
            assert_eq!(distances.value(0), 0.0);
        }
    }

    #[test]
    fn a_null_many_row_short_circuits_an_invalid_single() {
        let one = line_strings(&[0, 0], &[], &[], None);
        let many = line_strings(&[0, 0, 0], &[], &[], Some(&[false, false]));
        let distances = trajectory_distances_to_one(
            &one,
            &many,
            true,
            &config(TrajectoryDistanceType::Euclidean),
            OnRowError::Raise,
        )
        .unwrap();
        assert_eq!(distances.len(), 2);
        assert!(distances.is_null(0));
        assert!(distances.is_null(1));
    }

    #[test]
    fn shared_buffers_measure_the_same_rows() {
        let a = line_strings(&[0, 3], X, Y, None);
        let b = line_strings(&[3, 6], X, Y, None);
        let distances = pairwise_trajectory_distances(
            &a,
            &b,
            &config(TrajectoryDistanceType::Spherical),
            OnRowError::Raise,
        )
        .unwrap();
        let owned_a = owned(&[0, 3], X, Y);
        let owned_b = owned(&[3, 6], X, Y);
        let expected = Metric::new(DistanceAlgorithm::Dtw, DistanceType::Spherical)
            .unwrap()
            .distance(&owned_a, &owned_b)
            .unwrap();
        assert_eq!(distances.value(0), expected);
    }

    #[test]
    fn cross_dimension_pairs_ignore_z_and_m() {
        // a is XY: [(0, 0), (1, 0)]. b has XYZM coordinates with x/y [(0, 0), (0, 1)]
        // and z/m values that must be ignored.
        let a = line_strings(&[0, 2], &[0.0, 1.0], &[0.0, 0.0], None);
        let x = [0.0, 0.0];
        let y = [0.0, 1.0];
        let z = [f64::NAN, 99.0];
        let m = [1.0, 2.0];
        let b =
            line_strings_with_axes(&[0, 2], &[("x", &x), ("y", &y), ("z", &z), ("m", &m)], None);
        let b_xy = line_strings(&[0, 2], &x, &y, None);
        let config = config(TrajectoryDistanceType::Euclidean);

        let with_zm = pairwise_trajectory_distances(&a, &b, &config, OnRowError::Raise).unwrap();
        let projected =
            pairwise_trajectory_distances(&a, &b_xy, &config, OnRowError::Raise).unwrap();
        assert_eq!(with_zm.value(0), projected.value(0));
        assert_eq!(with_zm.value(0), 2.0_f64.sqrt());
    }

    #[test]
    fn extreme_finite_coordinates_overflow_to_non_finite_result() {
        let a = line_strings(&[0, 1], &[f64::MAX], &[0.0], None);
        let b = line_strings(&[0, 1], &[-f64::MAX], &[0.0], None);
        let error = pairwise_trajectory_distances(
            &a,
            &b,
            &config(TrajectoryDistanceType::Euclidean),
            OnRowError::Raise,
        )
        .unwrap_err();
        let GeoComputeError::TrajectoryDistance { row, source } = error else {
            panic!("expected trajectory distance error");
        };
        assert_eq!(row, 0);
        assert!(matches!(
            source.upstream(),
            TrajDistError::NonFiniteResult(inf) if inf.is_infinite()
        ));
    }

    #[test]
    fn one_vertex_dtw_is_finite_but_extreme_overflow_is_not() {
        let a = line_strings(&[0, 1], &[1.0], &[2.0], None);
        let b = line_strings(&[0, 1], &[4.0], &[6.0], None);
        let distances = pairwise_trajectory_distances(
            &a,
            &b,
            &config(TrajectoryDistanceType::Euclidean),
            OnRowError::Raise,
        )
        .unwrap();
        assert_eq!(distances.value(0), 5.0);

        let extreme = line_strings(&[0, 1], &[f64::MAX], &[0.0], None);
        let other = line_strings(&[0, 1], &[-f64::MAX], &[0.0], None);
        let error = pairwise_trajectory_distances(
            &extreme,
            &other,
            &config(TrajectoryDistanceType::Euclidean),
            OnRowError::Raise,
        )
        .unwrap_err();
        assert!(matches!(
            error_source(error),
            TrajDistError::NonFiniteResult(_)
        ));
    }

    #[test]
    fn invalid_coordinates_are_structured_errors() {
        let spherical = config(TrajectoryDistanceType::Spherical);
        let a = line_strings(&[0, 1], &[f64::NAN], &[0.0], None);
        let b = line_strings(&[0, 1], &[0.0], &[0.0], None);
        let error =
            pairwise_trajectory_distances(&a, &b, &spherical, OnRowError::Raise).unwrap_err();
        let GeoComputeError::TrajectoryDistance { row, source } = error else {
            panic!("expected trajectory distance error");
        };
        assert_eq!(row, 0);
        assert!(matches!(
            source.upstream(),
            TrajDistError::InvalidTrajectory {
                location: traj_dist_rs::TrajectoryLocation::FirstInput,
                issue: traj_dist_rs::TrajectoryIssue::NonFiniteCoordinate { index: 0, .. },
            }
        ));

        let inf = line_strings(&[0, 1], &[0.0], &[f64::INFINITY], None);
        let error = pairwise_trajectory_distances(
            &b,
            &inf,
            &config(TrajectoryDistanceType::Euclidean),
            OnRowError::Raise,
        )
        .unwrap_err();
        assert!(matches!(
            error_source(error),
            TrajDistError::InvalidTrajectory {
                location: traj_dist_rs::TrajectoryLocation::SecondInput,
                issue: traj_dist_rs::TrajectoryIssue::NonFiniteCoordinate { .. },
            }
        ));

        let high_lat = line_strings(&[0, 1], &[0.0], &[91.0], None);
        let error = pairwise_trajectory_distances(&high_lat, &b, &spherical, OnRowError::Raise)
            .unwrap_err();
        assert!(matches!(
            error_source(error),
            TrajDistError::InvalidTrajectory {
                location: traj_dist_rs::TrajectoryLocation::FirstInput,
                issue: traj_dist_rs::TrajectoryIssue::LatitudeOutOfRange { index: 0, .. },
            }
        ));

        let empty = line_strings(&[0, 0], &[], &[], None);
        let error =
            pairwise_trajectory_distances(&empty, &b, &spherical, OnRowError::Raise).unwrap_err();
        assert!(matches!(
            error_source(error),
            TrajDistError::InvalidTrajectory {
                location: traj_dist_rs::TrajectoryLocation::FirstInput,
                issue: traj_dist_rs::TrajectoryIssue::Empty,
            }
        ));
    }

    #[test]
    fn broadcast_errors_preserve_the_original_input_side() {
        let config = config(TrajectoryDistanceType::Euclidean);
        let invalid_one = line_strings(&[0, 0], &[], &[], None);
        let many = line_strings(&[0, 1], &[0.0], &[0.0], None);

        // `one` is the first input.
        let error =
            trajectory_distances_to_one(&invalid_one, &many, true, &config, OnRowError::Raise)
                .unwrap_err();
        assert!(matches!(
            error_source(error),
            TrajDistError::InvalidTrajectory {
                location: traj_dist_rs::TrajectoryLocation::FirstInput,
                issue: traj_dist_rs::TrajectoryIssue::Empty,
            }
        ));

        // `one` is the second input.
        let error =
            trajectory_distances_to_one(&invalid_one, &many, false, &config, OnRowError::Raise)
                .unwrap_err();
        assert!(matches!(
            error_source(error),
            TrajDistError::InvalidTrajectory {
                location: traj_dist_rs::TrajectoryLocation::SecondInput,
                issue: traj_dist_rs::TrajectoryIssue::Empty,
            }
        ));

        // An invalid row of `many` is the second input when `one_is_first`.
        let valid_one = line_strings(&[0, 1], &[0.0], &[0.0], None);
        let invalid_many = line_strings(&[0, 0], &[], &[], None);
        let error = trajectory_distances_to_one(
            &valid_one,
            &invalid_many,
            true,
            &config,
            OnRowError::Raise,
        )
        .unwrap_err();
        assert!(matches!(
            error_source(error),
            TrajDistError::InvalidTrajectory {
                location: traj_dist_rs::TrajectoryLocation::SecondInput,
                issue: traj_dist_rs::TrajectoryIssue::Empty,
            }
        ));

        // An invalid row of `many` is the first input when `one` is the second.
        let error = trajectory_distances_to_one(
            &valid_one,
            &invalid_many,
            false,
            &config,
            OnRowError::Raise,
        )
        .unwrap_err();
        assert!(matches!(
            error_source(error),
            TrajDistError::InvalidTrajectory {
                location: traj_dist_rs::TrajectoryLocation::FirstInput,
                issue: traj_dist_rs::TrajectoryIssue::Empty,
            }
        ));
    }
}
