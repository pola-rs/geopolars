//! How far apart two linestrings are, row by row.
//! Implements the Python `trajectory_distance`.

use geopolars_compute::native::{
    TrajectoryDistanceAlgorithm, TrajectoryDistanceConfig, TrajectoryDistanceType,
};
use std::rc::Rc;

use geopolars_compute::OnRowError;
use geopolars_core::{pairwise_trajectory_distances, trajectory_distances_to_one};
use geopolars_views::Kind;
use polars::prelude::*;
use pyo3_polars::derive::polars_expr;
use serde::Deserialize;

use crate::cache::ThreadCache;
use crate::common_arguments::OnRowErrorDef;
use crate::geoarrow::crs::ExtensionMetadata;
use crate::geoarrow::{
    aligned_pairs, describe, ensure_same_crs, kind_of, pairs_per_chunk, Pairing,
};
use crate::proj;

/// The keyword arguments of the Python `trajectory_distance`.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TrajectoryDistanceKwargs {
    algorithm: String,
    distance_type: String,
    #[serde(with = "OnRowErrorDef")]
    on_row_error: OnRowError,
}

impl TrajectoryDistanceKwargs {
    /// Parses and checks the metric arguments. Called at plan time and execution time.
    fn config(&self) -> PolarsResult<TrajectoryDistanceConfig> {
        let algorithm = match self.algorithm.as_str() {
            "dtw" => TrajectoryDistanceAlgorithm::Dtw,
            other => polars_bail!(ComputeError: "`algorithm` must be \"dtw\", got {other:?}"),
        };
        let distance_type = match self.distance_type.as_str() {
            "euclidean" => TrajectoryDistanceType::Euclidean,
            "spherical" => TrajectoryDistanceType::Spherical,
            other => polars_bail!(
                ComputeError:
                "`distance_type` must be \"euclidean\" or \"spherical\", got {other:?}"
            ),
        };
        TrajectoryDistanceConfig::new(algorithm, distance_type)
            .map_err(|error| polars_err!(ComputeError: "{error}"))
    }
}

const EUCLIDEAN_HINT: &str =
    "use `distance_type=\"euclidean\"` to measure the stored x and y on the plane";
const SET_CRS_HINT: &str = "use `set_crs(\"EPSG:4326\")` only if the coordinates are already \
    known to actually be EPSG:4326 (not merely longitude/latitude in degrees), as it labels \
    without converting";
const SET_CRS_FORCE_HINT: &str = "to overwrite the existing declaration, use \
    `set_crs(\"EPSG:4326\", force=True)` only if the coordinates are independently known to \
    actually be EPSG:4326 (not merely longitude/latitude in degrees), as it relabels without \
    converting";
const TO_CRS_REQUIRES_SOURCE_HINT: &str =
    "`to_crs(\"EPSG:4326\")` requires a known source CRS that PROJ can read";

thread_local! {
    /// Per thread, because a PROJ context cannot be shared between threads.
    static SPHERICAL_CRS_IS_DEGREES: ThreadCache<String, bool> = ThreadCache::default();
}

/// Whether `crs` is a geographic longitude/latitude CRS whose `x` and `y` axes are both in
/// degrees, cached per thread.
fn spherical_crs_is_degrees(crs: &str) -> PolarsResult<Rc<bool>> {
    SPHERICAL_CRS_IS_DEGREES
        .with(|cache| cache.get_or_build(crs, || proj::is_longitude_latitude_degrees(crs)))
}

/// Checks that `metadata` declares a geographic longitude/latitude CRS whose `x` and `y` axes
/// are both in degrees, for a spherical trajectory distance.
fn ensure_spherical_crs(metadata: &ExtensionMetadata, side: &str) -> PolarsResult<()> {
    if !metadata.declares_crs() {
        polars_bail!(
            SchemaMismatch:
            "spherical trajectory distance needs {side} to declare a geographic longitude/latitude \
            CRS in degrees (such as EPSG:4326), but it declares no CRS; \
            {SET_CRS_HINT}; {TO_CRS_REQUIRES_SOURCE_HINT}; {EUCLIDEAN_HINT}"
        );
    }
    let label = metadata
        .crs_label()
        .unwrap_or_else(|| "an unknown CRS".to_owned());
    let crs = metadata.proj_crs().map_err(|error| {
        polars_err!(
            SchemaMismatch:
            "spherical trajectory distance needs {side} to declare a geographic longitude/latitude \
            CRS in degrees (such as EPSG:4326), but {side} declares {label}, which cannot be read \
            ({error}); {SET_CRS_FORCE_HINT}; {TO_CRS_REQUIRES_SOURCE_HINT}; {EUCLIDEAN_HINT}"
        )
    })?;
    let is_degrees = spherical_crs_is_degrees(&crs).map_err(|error| {
        polars_err!(
            SchemaMismatch:
            "spherical trajectory distance needs {side} to declare a geographic longitude/latitude \
            CRS in degrees (such as EPSG:4326), but {side} declares {label}, which cannot be read \
            ({error}); {SET_CRS_FORCE_HINT}; {TO_CRS_REQUIRES_SOURCE_HINT}; {EUCLIDEAN_HINT}"
        )
    })?;
    if *is_degrees {
        Ok(())
    } else {
        polars_bail!(
            SchemaMismatch:
            "spherical trajectory distance needs {side} to declare a geographic longitude/latitude \
            CRS whose x and y axes are both in degrees (such as EPSG:4326), but {side} declares \
            {label}, which is not one; use `to_crs(\"EPSG:4326\")` to convert the coordinates from \
            the declared CRS, or {EUCLIDEAN_HINT}"
        )
    }
}

/// Checks the inputs' count, kinds, CRS declaration equality and, for spherical distances,
/// that both sides declare a geographic longitude/latitude CRS in degrees.
pub(crate) fn validate_trajectory_distance(
    input_fields: &[Field],
    config: &TrajectoryDistanceConfig,
) -> PolarsResult<()> {
    let [a, b] = input_fields else {
        polars_bail!(
            ComputeError:
            "a trajectory distance is between two geometries, got {} inputs",
            input_fields.len()
        );
    };
    let (a_geo, b_geo) = (describe(a.dtype())?, describe(b.dtype())?);
    ensure_same_crs(&a_geo, &b_geo)?;
    for (side, geometry, field) in [
        ("the first input", &a_geo, a),
        ("the second input", &b_geo, b),
    ] {
        polars_ensure!(
            geometry.kind == Kind::LineString,
            SchemaMismatch:
            "a trajectory distance runs on `{}` geometries, but {side} is `{}`: {}",
            Kind::LineString.name(),
            geometry.kind.name(),
            field.dtype()
        );
    }
    if config.distance_type == TrajectoryDistanceType::Spherical {
        // `ensure_same_crs` above makes both sides declare the same CRS, so one check covers both.
        ensure_spherical_crs(a_geo.metadata, "the first input")?;
    }
    Ok(())
}

fn kernel_output_type_trajectory_distance(
    input_fields: &[Field],
    kwargs: TrajectoryDistanceKwargs,
) -> PolarsResult<Field> {
    let config = kwargs.config()?;
    validate_trajectory_distance(input_fields, &config)?;
    Ok(Field::new(
        input_fields[0].name().clone(),
        DataType::Float64,
    ))
}

#[polars_expr(output_type_func_with_kwargs=kernel_output_type_trajectory_distance)]
fn trajectory_distance(
    inputs: &[Series],
    kwargs: TrajectoryDistanceKwargs,
) -> PolarsResult<Series> {
    let [a, b] = inputs else {
        polars_bail!(
            ComputeError:
            "a trajectory distance is between two geometries, got {} inputs",
            inputs.len()
        );
    };
    let config = kwargs.config()?;
    let fields = [a.field().into_owned(), b.field().into_owned()];
    validate_trajectory_distance(&fields, &config)?;
    let on_row_error = kwargs.on_row_error;
    let name = a.name().clone();
    let (a_kind, b_kind) = (kind_of(a)?, kind_of(b)?);
    let pairs = aligned_pairs(a, b)?;
    pairs_per_chunk(
        name,
        pairs,
        &DataType::Float64,
        |a_chunk, b_chunk, pairing| {
            let distances = match pairing {
                Pairing::Pairwise => pairwise_trajectory_distances(
                    a_chunk,
                    a_kind,
                    b_chunk,
                    b_kind,
                    &config,
                    on_row_error,
                ),
                Pairing::OneAgainstMany => trajectory_distances_to_one(
                    a_chunk,
                    a_kind,
                    b_chunk,
                    b_kind,
                    true,
                    &config,
                    on_row_error,
                ),
                Pairing::ManyAgainstOne => trajectory_distances_to_one(
                    b_chunk,
                    b_kind,
                    a_chunk,
                    a_kind,
                    false,
                    &config,
                    on_row_error,
                ),
            }?;
            Ok(distances.boxed())
        },
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use geopolars_compute::native::{
        TrajectoryDistanceAlgorithm, TrajectoryDistanceConfig, TrajectoryDistanceType,
    };
    use geopolars_compute::OnRowError;
    use geopolars_views::{GeoDimension, Kind};

    use super::*;
    use crate::geoarrow::crs::ExtensionMetadata;
    use crate::geoarrow::Geo;

    fn field(name: &str, kind: Kind, dim: GeoDimension, metadata: ExtensionMetadata) -> Field {
        let dtype = Geo::new(kind, dim, Arc::new(metadata)).dtype();
        Field::new(name.into(), dtype)
    }

    fn line_field(name: &str, crs: Option<&str>) -> Field {
        let metadata = match crs {
            Some(crs) => ExtensionMetadata::default().with_crs(crs),
            None => ExtensionMetadata::default(),
        };
        field(name, Kind::LineString, GeoDimension::XY, metadata)
    }

    fn kwargs(
        algorithm: &str,
        distance_type: &str,
        on_row_error: OnRowError,
    ) -> TrajectoryDistanceKwargs {
        TrajectoryDistanceKwargs {
            algorithm: algorithm.into(),
            distance_type: distance_type.into(),
            on_row_error,
        }
    }

    fn euclidean() -> TrajectoryDistanceConfig {
        TrajectoryDistanceConfig::new(
            TrajectoryDistanceAlgorithm::Dtw,
            TrajectoryDistanceType::Euclidean,
        )
        .unwrap()
    }

    fn spherical() -> TrajectoryDistanceConfig {
        TrajectoryDistanceConfig::new(
            TrajectoryDistanceAlgorithm::Dtw,
            TrajectoryDistanceType::Spherical,
        )
        .unwrap()
    }

    #[test]
    fn kwargs_parse_supported_metrics_and_reject_others() {
        let parsed = kwargs("dtw", "euclidean", OnRowError::Raise)
            .config()
            .unwrap();
        assert_eq!(parsed, euclidean());
        let parsed = kwargs("dtw", "spherical", OnRowError::Raise)
            .config()
            .unwrap();
        assert_eq!(parsed, spherical());

        let error = kwargs("sspd", "euclidean", OnRowError::Raise)
            .config()
            .unwrap_err()
            .to_string();
        assert!(error.contains("algorithm"), "{error}");
        assert!(error.contains("dtw"), "{error}");

        let error = kwargs("dtw", "geodesic", OnRowError::Raise)
            .config()
            .unwrap_err()
            .to_string();
        assert!(error.contains("distance_type"), "{error}");
    }

    #[test]
    fn kwargs_reject_unknown_on_row_error_and_fields() {
        assert!(serde_json::from_str::<TrajectoryDistanceKwargs>(
            r#"{"algorithm":"dtw","distance_type":"euclidean","on_row_error":"drop"}"#
        )
        .is_err());
        assert!(serde_json::from_str::<TrajectoryDistanceKwargs>(
            r#"{"algorithm":"dtw","distance_type":"euclidean","on_row_error":"raise","extra":1}"#
        )
        .is_err());
        assert!(serde_json::from_str::<TrajectoryDistanceKwargs>(
            r#"{"algorithm":"dtw","distance_type":"euclidean","on_row_error":"raise"}"#
        )
        .is_ok());
    }

    #[test]
    fn plan_time_validation_checks_input_count_kind_and_name() {
        let a = line_field("a", Some("EPSG:4326"));
        let b = line_field("b", Some("EPSG:4326"));

        let out = kernel_output_type_trajectory_distance(
            &[a.clone(), b.clone()],
            kwargs("dtw", "euclidean", OnRowError::Raise),
        )
        .unwrap();
        assert_eq!(out.name().as_str(), "a");
        assert_eq!(out.dtype(), &DataType::Float64);

        let error = kernel_output_type_trajectory_distance(
            std::slice::from_ref(&a),
            kwargs("dtw", "euclidean", OnRowError::Raise),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("two"), "{error}");

        let point = field(
            "point",
            Kind::Point,
            GeoDimension::XY,
            ExtensionMetadata::default().with_crs("EPSG:4326"),
        );
        let error = kernel_output_type_trajectory_distance(
            &[point.clone(), b.clone()],
            kwargs("dtw", "euclidean", OnRowError::Raise),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("linestring"), "{error}");
        assert!(error.contains("first input"), "{error}");

        let error = kernel_output_type_trajectory_distance(
            &[a, point],
            kwargs("dtw", "euclidean", OnRowError::Raise),
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("linestring"), "{error}");
        assert!(error.contains("second input"), "{error}");
    }

    #[test]
    fn plan_time_validation_checks_crs_declaration_equality_and_cross_dimensions() {
        let a = line_field("a", Some("EPSG:4326"));
        let b = line_field("b", Some("EPSG:4269"));
        let config = euclidean();
        let error = validate_trajectory_distance(&[a.clone(), b], &config)
            .unwrap_err()
            .to_string();
        assert!(error.contains("different CRSs"), "{error}");

        let no_crs = line_field("b", None);
        let error = validate_trajectory_distance(&[a.clone(), no_crs], &config)
            .unwrap_err()
            .to_string();
        assert!(error.contains("only one"), "{error}");

        let xyz = field(
            "b",
            Kind::LineString,
            GeoDimension::XYZM,
            ExtensionMetadata::default().with_crs("EPSG:4326"),
        );
        validate_trajectory_distance(&[a, xyz], &config).unwrap();
    }

    #[test]
    fn spherical_validation_uses_both_axes_in_degrees() {
        let config = spherical();

        for crs in ["EPSG:4326", "EPSG:4269", "EPSG:4326+5773"] {
            let a = line_field("a", Some(crs));
            let b = line_field("b", Some(crs));
            validate_trajectory_distance(&[a, b], &config).unwrap();
        }

        // A readable CRS that can be converted with `to_crs`, though not a
        // longitude/latitude CRS in degrees.
        for crs in ["EPSG:4807", "EPSG:3857", "EPSG:28992"] {
            let a = line_field("a", Some(crs));
            let b = line_field("b", Some(crs));
            let error = validate_trajectory_distance(&[a, b], &config)
                .unwrap_err()
                .to_string();
            assert!(error.contains("to_crs(\"EPSG:4326\")"), "{crs}: {error}");
            assert!(
                error.contains("distance_type=\"euclidean\""),
                "{crs}: {error}"
            );
            assert!(!error.contains("set_crs"), "{crs}: {error}");
        }

        // Missing CRS: `set_crs` only if the coordinates are actually EPSG:4326,
        // `to_crs` needs a known source CRS, or measure on the plane.
        let a = line_field("a", None);
        let b = line_field("b", None);
        let error = validate_trajectory_distance(&[a, b], &config)
            .unwrap_err()
            .to_string();
        assert!(error.contains("to_crs(\"EPSG:4326\")"), "{error}");
        assert!(error.contains("set_crs(\"EPSG:4326\")"), "{error}");
        assert!(!error.contains("force=True"), "{error}");
        assert!(error.contains("known source CRS"), "{error}");
        assert!(
            error.contains("not merely longitude/latitude in degrees"),
            "{error}"
        );
        assert!(error.contains("distance_type=\"euclidean\""), "{error}");

        // Unreadable and opaque CRSs cannot be converted by PROJ as a source.
        for (label, metadata) in [
            (
                "not a crs",
                ExtensionMetadata::default().with_crs("not a crs"),
            ),
            (
                "opaque",
                ExtensionMetadata::parse(Some(r#"{"crs":"4326","crs_type":"srid"}"#)).unwrap(),
            ),
        ] {
            let a = field("a", Kind::LineString, GeoDimension::XY, metadata.clone());
            let b = field("b", Kind::LineString, GeoDimension::XY, metadata);
            let error = validate_trajectory_distance(&[a, b], &config)
                .unwrap_err()
                .to_string();
            assert!(error.contains("to_crs(\"EPSG:4326\")"), "{label}: {error}");
            assert!(
                error.contains("set_crs(\"EPSG:4326\", force=True)"),
                "{label}: {error}"
            );
            assert!(
                !error.contains("set_crs(\"EPSG:4326\")"),
                "{label}: {error}"
            );
            assert!(error.contains("independently known"), "{label}: {error}");
            assert!(
                error.contains("not merely longitude/latitude in degrees"),
                "{label}: {error}"
            );
            assert!(error.contains("known source CRS"), "{label}: {error}");
            assert!(
                error.contains("distance_type=\"euclidean\""),
                "{label}: {error}"
            );
            if label == "opaque" {
                assert!(error.contains("opaque SRID"), "{error}");
            }
        }

        let mixed = r#"GEOGCRS["Mixed",DATUM["World Geodetic System 1984",ELLIPSOID["WGS 84",6378137,298.257223563,LENGTHUNIT["metre",1]]],PRIMEM["Greenwich",0,ANGLEUNIT["degree",0.0174532925199433]],CS[ellipsoidal,2],AXIS["longitude",east,ORDER[1],ANGLEUNIT["degree",0.0174532925199433]],AXIS["latitude",north,ORDER[2],ANGLEUNIT["grad",0.015707963267948967]],USAGE[SCOPE["unknown"],AREA["World"],BBOX[-90,-180,90,180]]]"#;
        let a = line_field("a", Some(mixed));
        let b = line_field("b", Some(mixed));
        let error = validate_trajectory_distance(&[a, b], &config)
            .unwrap_err()
            .to_string();
        assert!(error.contains("to_crs(\"EPSG:4326\")"), "{error}");
        assert!(!error.contains("set_crs"), "{error}");
    }

    #[test]
    fn a_thread_checks_each_spherical_crs_once() {
        let first = spherical_crs_is_degrees("EPSG:4326").unwrap();

        assert!(*first);
        assert!(Rc::ptr_eq(
            &first,
            &spherical_crs_is_degrees("EPSG:4326").unwrap()
        ));
        assert!(!Rc::ptr_eq(
            &first,
            &spherical_crs_is_degrees("EPSG:4269").unwrap()
        ));
    }

    #[test]
    fn a_spherical_crs_that_fails_is_not_cached() {
        assert!(spherical_crs_is_degrees("EPSG:not-a-code").is_err());
        assert!(spherical_crs_is_degrees("EPSG:not-a-code").is_err());
    }

    #[test]
    fn the_spherical_crs_cache_starts_over_rather_than_growing() {
        for zone in 1..=crate::cache::CACHE_CAPACITY + 1 {
            spherical_crs_is_degrees(&format!("EPSG:{}", 32600 + zone)).unwrap();
        }

        assert!(SPHERICAL_CRS_IS_DEGREES.with(ThreadCache::len) <= crate::cache::CACHE_CAPACITY);
    }

    #[test]
    fn euclidean_accepts_any_crs_or_none() {
        for crs in [
            None,
            Some("EPSG:4326"),
            Some("EPSG:3857"),
            Some("EPSG:4807"),
        ] {
            let a = line_field("a", crs);
            let b = line_field("b", crs);
            validate_trajectory_distance(&[a, b], &euclidean()).unwrap();
        }
    }
}
