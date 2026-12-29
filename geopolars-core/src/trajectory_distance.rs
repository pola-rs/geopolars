//! Trajectory distances between linestring chunks.
//!
//! The kernels and config live in `geopolars-compute`; this layer validates the
//! geometry kind and turns the compute result into a Polars result.

use geopolars_compute::native::{
    pairwise_trajectory_distances as compute_pairwise_trajectory_distances,
    trajectory_distances_to_one as compute_trajectory_distances_to_one, TrajectoryDistanceConfig,
};
use geopolars_compute::OnRowError;
use geopolars_views::{GeometryArray, Kind, LineStringArray};
use polars_arrow::array::{Array, PrimitiveArray};
use polars_core::prelude::{polars_bail, PolarsResult};

use crate::IntoPolarsResult;

/// Validates that a chunk of `kind` storage holds linestrings.
fn line_strings(chunk: &dyn Array, kind: Kind, side: &str) -> PolarsResult<LineStringArray> {
    match GeometryArray::new(chunk, kind)? {
        GeometryArray::LineString(array) => Ok(array),
        _ => polars_bail!(
            SchemaMismatch: "a trajectory distance expects `{}` geometries, but {side} is `{}`",
            Kind::LineString.name(),
            kind.name(),
        ),
    }
}

/// Measures the distance between the trajectories on the same rows of two linestring chunks.
/// Implements the Python `trajectory_distance`.
///
/// `a` and `b` must have the same length.
pub fn pairwise_trajectory_distances(
    a: &dyn Array,
    a_kind: Kind,
    b: &dyn Array,
    b_kind: Kind,
    config: &TrajectoryDistanceConfig,
    on_row_error: OnRowError,
) -> PolarsResult<PrimitiveArray<f64>> {
    let (a, b) = (
        line_strings(a, a_kind, "the first input")?,
        line_strings(b, b_kind, "the second input")?,
    );
    compute_pairwise_trajectory_distances(&a, &b, config, on_row_error).into_polars()
}

/// Measures the distance from the single trajectory in `one` to every row of `many`.
/// Implements the Python `trajectory_distance`.
/// `one` is the first input unless `one_is_first` is false, in which case it is the second
/// input and error labels keep referring to the original sides.
///
/// `one` must hold a single row.
pub fn trajectory_distances_to_one(
    one: &dyn Array,
    one_kind: Kind,
    many: &dyn Array,
    many_kind: Kind,
    one_is_first: bool,
    config: &TrajectoryDistanceConfig,
    on_row_error: OnRowError,
) -> PolarsResult<PrimitiveArray<f64>> {
    let one = line_strings(one, one_kind, "the single input")?;
    let many = line_strings(many, many_kind, "the many input")?;
    compute_trajectory_distances_to_one(&one, &many, one_is_first, config, on_row_error)
        .into_polars()
}

#[cfg(test)]
mod tests {
    use geopolars_compute::native::{
        pairwise_trajectory_distances as compute_pairwise, TrajectoryDistanceAlgorithm,
        TrajectoryDistanceConfig, TrajectoryDistanceType,
    };
    use geopolars_compute::OnRowError;
    use geopolars_views::Kind;
    use polars_arrow::array::{ArrayRef, PrimitiveArray, StructArray};
    use polars_arrow::bitmap::Bitmap;
    use polars_arrow::datatypes::{ArrowDataType, Field};
    use polars_arrow::offset::Offsets;
    use polars_core::prelude::DataType;

    use super::*;
    use crate::IntoPolarsResult;

    fn config() -> TrajectoryDistanceConfig {
        TrajectoryDistanceConfig::new(
            TrajectoryDistanceAlgorithm::Dtw,
            TrajectoryDistanceType::Euclidean,
        )
        .unwrap()
    }

    fn coords_struct(x: &[f64], y: &[f64], validity: Option<&[bool]>) -> ArrayRef {
        let fields = vec![
            Field::new("x".into(), ArrowDataType::Float64, false),
            Field::new("y".into(), ArrowDataType::Float64, false),
        ];
        let arrays: Vec<ArrayRef> = [
            Box::new(PrimitiveArray::from_vec(x.to_vec())) as ArrayRef,
            Box::new(PrimitiveArray::from_vec(y.to_vec())) as ArrayRef,
        ]
        .to_vec();
        let validity = validity.map(|valid| Bitmap::from_iter(valid.iter().copied()));
        Box::new(StructArray::new(
            ArrowDataType::Struct(fields),
            x.len(),
            arrays,
            validity,
        ))
    }

    /// A chunk of linestring storage over the shared x/y buffers.
    fn line_storage(x: &[f64], y: &[f64], offsets: &[i64], validity: Option<&[bool]>) -> ArrayRef {
        let coords = coords_struct(x, y, None);
        let validity = validity.map(|valid| Bitmap::from_iter(valid.iter().copied()));
        let rows = polars_arrow::array::ListArray::try_new(
            ArrowDataType::LargeList(Box::new(Field::new(
                "item".into(),
                coords.dtype().clone(),
                true,
            ))),
            Offsets::try_from(offsets.to_vec()).unwrap().into(),
            coords,
            validity,
        )
        .unwrap();
        Box::new(rows)
    }

    fn point_storage(x: &[f64], y: &[f64]) -> ArrayRef {
        coords_struct(x, y, None)
    }

    const X: &[f64] = &[0.0, 1.0, 0.0, 0.0];
    const Y: &[f64] = &[0.0, 0.0, 0.0, 1.0];

    #[test]
    fn output_is_float64_with_known_value() {
        // a = [(0, 0), (1, 0)], b = [(0, 0), (0, 1)]: DTW = sqrt(2).
        let a = line_storage(&[0.0, 1.0], &[0.0, 0.0], &[0, 2], None);
        let b = line_storage(&[0.0, 0.0], &[0.0, 1.0], &[0, 2], None);

        let result = pairwise_trajectory_distances(
            a.as_ref(),
            Kind::LineString,
            b.as_ref(),
            Kind::LineString,
            &config(),
            OnRowError::Raise,
        )
        .unwrap();

        assert_eq!(
            DataType::from_arrow_dtype(result.dtype()),
            DataType::Float64
        );
        assert_eq!(result.value(0), 2.0_f64.sqrt());
    }

    #[test]
    fn rejects_non_linestring_kinds() {
        let points = point_storage(&[0.0, 1.0], &[0.0, 0.0]);
        let lines = line_storage(X, Y, &[0, 2], None);

        let error = pairwise_trajectory_distances(
            points.as_ref(),
            Kind::Point,
            lines.as_ref(),
            Kind::LineString,
            &config(),
            OnRowError::Raise,
        )
        .unwrap_err();
        assert!(error.to_string().contains("linestring"), "{error}");

        let error = trajectory_distances_to_one(
            lines.as_ref(),
            Kind::LineString,
            points.as_ref(),
            Kind::Point,
            true,
            &config(),
            OnRowError::Raise,
        )
        .unwrap_err();
        assert!(error.to_string().contains("linestring"), "{error}");
    }

    #[test]
    fn into_polars_converts_row_context_and_input_labels() {
        // Row 0 valid; row 1 empty on the first input.
        let a = line_storage(&[0.0, 1.0, 2.0], &[0.0, 0.0, 0.0], &[0, 2, 2], None);
        let b = line_storage(&[0.0, 0.0], &[0.0, 0.0], &[0, 1, 2], None);

        let error = pairwise_trajectory_distances(
            a.as_ref(),
            Kind::LineString,
            b.as_ref(),
            Kind::LineString,
            &config(),
            OnRowError::Raise,
        )
        .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("row 1 within the output chunk"),
            "{message}"
        );
        assert!(message.contains("FirstInput"), "{message}");

        // The same error through the direct `.into_polars()` conversion.
        let compute_a = geopolars_views::LineStringArray::new(
            polars_arrow::array::Array::as_any(a.as_ref())
                .downcast_ref::<polars_arrow::array::ListArray<i64>>()
                .unwrap(),
        )
        .unwrap();
        let compute_b = geopolars_views::LineStringArray::new(
            polars_arrow::array::Array::as_any(b.as_ref())
                .downcast_ref::<polars_arrow::array::ListArray<i64>>()
                .unwrap(),
        )
        .unwrap();
        let compute = compute_pairwise(&compute_a, &compute_b, &config(), OnRowError::Raise);
        let error = compute.into_polars().unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("row 1 within the output chunk"),
            "{message}"
        );
        assert!(message.contains("FirstInput"), "{message}");
    }

    #[test]
    fn right_hand_broadcast_error_keeps_second_input_label() {
        // The single geometry is the second input (`b`), and is empty.
        let many = line_storage(&[0.0, 1.0], &[0.0, 0.0], &[0, 2], None);
        let one = line_storage(&[], &[], &[0, 0], None);

        let error = trajectory_distances_to_one(
            one.as_ref(),
            Kind::LineString,
            many.as_ref(),
            Kind::LineString,
            false,
            &config(),
            OnRowError::Raise,
        )
        .unwrap_err();
        let message = error.to_string();
        assert!(message.contains("SecondInput"), "{message}");

        // An invalid row of the many side is the first input.
        let invalid_many = line_storage(&[], &[], &[0, 0, 0], None);
        let valid_one = line_storage(&[0.0], &[0.0], &[0, 1], None);
        let error = trajectory_distances_to_one(
            valid_one.as_ref(),
            Kind::LineString,
            invalid_many.as_ref(),
            Kind::LineString,
            false,
            &config(),
            OnRowError::Raise,
        )
        .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains("row 0 within the output chunk"),
            "{message}"
        );
        assert!(message.contains("FirstInput"), "{message}");
    }
}
