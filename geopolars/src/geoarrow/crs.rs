//! Home of [ExtensionMetadata].
use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use geoarrow_schema::{CrsType, Edges};
use polars::prelude::*;
use proj::Proj;
use serde::Deserialize;
use serde_json::{Map, Value};

/// Metadata for GeoArrow columns.
///
/// GeoArrow keeps metadata (such as the CRS) in `ARROW:extension:metadata`.
/// It is encoded as a JSON string, looking something like:
/// ```json
/// {"crs": ..., "crs_type": ..., "edges": ...}
/// ```
///
/// In GeoPolars, we keep this data as-is, but wrapped in a newtype [ExtensionMetadata].
/// This allows us to reconstruct it **losslessly** for fields we do not support, but others might,
/// while also giving an anchoring point for functionality that has to do with the metadata.
/// This is a slight deviation from the GeoArrow schema,
/// but makes chaining with proprietary data producers more versatile.
///
/// whitespace and key order do not make two metadata different,
/// and [`serialize`](Self::serialize) always writes compact JSON.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExtensionMetadata {
    map: Map<String, Value>,
}

impl ExtensionMetadata {
    /// Parses the raw metadata string.
    /// If no metadata is found, it produces an empty object.
    pub fn parse(metadata: Option<&str>) -> PolarsResult<Self> {
        // Some producers write an empty string rather than leaving it out.
        let metadata = match metadata.map(str::trim) {
            None | Some("") => return Ok(Self::default()),
            Some(metadata) => metadata,
        };
        match serde_json::from_str(metadata) {
            Ok(Value::Object(map)) => Ok(Self { map }),
            Ok(_) => polars_bail!(
                ComputeError: "GeoArrow extension metadata must be a JSON object, got: {metadata}"
            ),
            Err(e) => polars_bail!(
                ComputeError: "invalid GeoArrow extension metadata {metadata}: {e}"
            ),
        }
    }

    /// The metadata in a JSON-formatted string.
    /// If empty, this returns `None`.
    pub fn serialize(&self) -> Option<String> {
        (!self.map.is_empty()).then(|| serde_json::to_string(&self.map).unwrap())
    }

    /// The CRS as written, to compare or show. `None` without one.
    /// An opaque SRID is fine here; only malformed metadata errors.
    pub fn declared_crs(&self) -> PolarsResult<Option<DeclaredCrs<'_>>> {
        let crs_type = match self.map.get("crs_type") {
            None | Some(Value::Null) => None,
            Some(crs_type) => Some(CrsType::deserialize(crs_type).map_err(|e| {
                polars_err!(ComputeError: "invalid crs_type {crs_type} in GeoArrow metadata: {e}")
            })?),
        };
        Ok(Some(match (self.map.get("crs"), crs_type) {
            (None | Some(Value::Null), _) => return Ok(None),
            (Some(Value::String(srid)), Some(CrsType::Srid)) => {
                DeclaredCrs::OpaqueSrid(srid.into())
            }
            (Some(Value::Number(srid)), Some(CrsType::Srid)) => {
                DeclaredCrs::OpaqueSrid(srid.to_string().into())
            }
            (Some(Value::String(crs)), _) => DeclaredCrs::Text(crs),
            (Some(Value::Object(projjson)), _) => DeclaredCrs::Projjson(projjson),
            (Some(other), _) => polars_bail!(
                ComputeError: "a CRS must be a PROJJSON object or a string, got: {other}"
            ),
        }))
    }

    /// The CRS in a form PROJ accepts: the only way to hand a CRS to PROJ.
    ///
    /// Errors if there is no CRS, or if it is an opaque SRID.
    pub fn proj_crs(&self) -> PolarsResult<Cow<'_, str>> {
        match self.declared_crs()? {
            None => polars_bail!(
                ComputeError: "the column does not declare a CRS, so it cannot be reprojected"
            ),
            // Only the producer knows what an SRID refers to.
            Some(DeclaredCrs::OpaqueSrid(srid)) => polars_bail!(
                ComputeError: "the column's CRS is the opaque SRID {srid}, which PROJ cannot read"
            ),
            // PROJJSON, WKT, `AUTH:CODE`, or a string of unstated kind: PROJ gets to try.
            Some(crs) => Ok(crs.into_written()),
        }
    }

    /// A short name for the CRS, to display: see [`DeclaredCrs`]'s `Display`.
    /// `None` if the metadata declares no CRS.
    /// Malformed metadata still gets a label, so a dtype can always be shown.
    pub fn crs_label(&self) -> Option<String> {
        // TODO: add a little marker so that a string CRS can be differentiated from a PROJJSON one.
        // For PROJJSON, also make it so that in the debug view it also shows the rest of the json key,
        // not just the name/id
        match self.declared_crs() {
            Ok(crs) => crs.map(|crs| crs.to_string()),
            Err(_) => self.map.get("crs").map(Value::to_string),
        }
    }

    /// Whether the metadata names a CRS at all (whether or not PROJ can use it).
    pub fn declares_crs(&self) -> bool {
        self.map.get("crs").is_some_and(|crs| !crs.is_null())
    }

    /// Whether the CRS is an SRID, which only its producer can read.
    pub fn is_opaque_srid(&self) -> bool {
        matches!(self.declared_crs(), Ok(Some(DeclaredCrs::OpaqueSrid(_))))
    }

    /// Consuming setter for CRS.
    pub fn with_crs(self, crs: &str) -> Self {
        let mut map = self.map;
        map.insert("crs".to_owned(), crs_value(crs));
        map.shift_remove("crs_type");
        Self { map }
    }

    pub fn with_projjson_crs(self) -> PolarsResult<Self> {
        if matches!(
            self.map.get("crs"),
            None | Some(Value::Null | Value::Object(_))
        ) {
            return Ok(self);
        }
        let Some(projjson) = self.with_projjson_crs_convert()? else {
            return Ok(self);
        };
        Ok(self.with_crs(&Value::Object(projjson).to_string()))
    }

    fn with_projjson_crs_convert(&self) -> PolarsResult<Option<Map<String, Value>>> {
        match self.map.get("crs") {
            None | Some(Value::Null) => return Ok(None),
            Some(Value::Object(projjson)) => return Ok(Some(projjson.clone())),
            Some(_) => {}
        }
        let crs = self.proj_crs()?;
        let projjson = Proj::new(&crs)
            .map_err(|e| polars_err!(ComputeError: "PROJ cannot read the CRS {crs}: {e}"))?
            .to_projjson(None, None, None)
            .map_err(
                |e| polars_err!(ComputeError: "PROJ cannot write the CRS {crs} as PROJJSON: {e}"),
            )?;
        match serde_json::from_str(&projjson) {
            Ok(Value::Object(projjson)) => Ok(Some(projjson)),
            _ => polars_bail!(
                ComputeError: "PROJ wrote invalid PROJJSON for the CRS {crs}: {projjson}"
            ),
        }
    }

    /// How the edges between coordinates run. `None` means planar.
    // Unused until an operation depends on the edges.
    #[allow(dead_code)]
    pub fn edges(&self) -> PolarsResult<Option<Edges>> {
        match self.map.get("edges") {
            None | Some(Value::Null) => Ok(None),
            Some(edges) => Edges::deserialize(edges).map(Some).map_err(
                |e| polars_err!(ComputeError: "invalid edges {edges} in GeoArrow metadata: {e}"),
            ),
        }
    }
}

/// The CRS a column declares, which means it does not consider equivalent crses etc.
/// See [`ExtensionMetadata::declared_crs`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeclaredCrs<'a> {
    /// `AUTH:CODE`, WKT, or another string for PROJ to try.
    Text(&'a str),
    Projjson(&'a Map<String, Value>),
    /// A code only the producer can resolve, as text: `4326` and `"4326"` are the same SRID.
    OpaqueSrid(Cow<'a, str>),
}

impl<'a> DeclaredCrs<'a> {
    /// The CRS as text, as it is written in the metadata.
    pub fn into_written(self) -> Cow<'a, str> {
        match self {
            Self::Text(crs) => Cow::Borrowed(crs),
            Self::OpaqueSrid(srid) => srid,
            Self::Projjson(projjson) => Cow::Owned(serde_json::to_string(projjson).unwrap()),
        }
    }
}

/// A short name to show: a PROJJSON CRS by its id or name, an opaque SRID as `SRID:<code>`.
impl fmt::Display for DeclaredCrs<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text(crs) => f.write_str(crs),
            Self::OpaqueSrid(srid) => write!(f, "SRID:{srid}"),
            Self::Projjson(projjson) => {
                let id = projjson.get("id").and_then(|id| {
                    let authority = id.get("authority")?.as_str()?;
                    match id.get("code")? {
                        Value::String(code) => Some(format!("{authority}:{code}")),
                        code @ Value::Number(_) => Some(format!("{authority}:{code}")),
                        _ => None,
                    }
                });
                let name = || projjson.get("name")?.as_str().map(str::to_owned);
                let label = id
                    .or_else(name)
                    .unwrap_or_else(|| self.clone().into_written().into_owned());
                f.write_str(&label)
            }
        }
    }
}

fn crs_value(crs: &str) -> Value {
    match serde_json::from_str(crs) {
        Ok(object @ Value::Object(_)) => object,
        _ => Value::String(crs.to_owned()),
    }
}

/// The metadata fields a constructor for
/// one of our Arrow Extension types in the API can be asked to set, as keyword arguments.
/// These form a fixed set, not arbitrary keys.
/// These have to be mirrored on the python side.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MetadataKwargs {
    /// The CRS the coordinates are in, in any form PROJ accepts.
    pub crs: Option<String>,
}

impl MetadataKwargs {
    /// The metadata of a geometry built from parts carrying `metadata`.
    /// If empty, `metadata` comes back untouched.
    ///
    /// This labels and never reprojects. `metadata` that already declares a different
    /// CRS is an error rather than being relabelled into the wrong place.
    pub fn apply(
        &self,
        metadata: Arc<ExtensionMetadata>,
        name_in_err_msg: &str,
    ) -> PolarsResult<Arc<ExtensionMetadata>> {
        let Some(crs) = &self.crs else {
            return Ok(metadata);
        };

        let requested = ExtensionMetadata::default().with_crs(crs);
        let requested = requested.declared_crs()?;
        match metadata.declared_crs()? {
            None => Ok(Arc::new(Arc::unwrap_or_clone(metadata).with_crs(crs))),
            Some(declared) if requested.as_ref() == Some(&declared) => Ok(metadata),
            Some(declared) => polars_bail!(
                SchemaMismatch: "the CRS of the {name_in_err_msg} is already {declared}, not {crs}; \
                use `to_crs` to reproject instead"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    //! Only what the Python suite cannot reach: metadata other producers write.

    use super::*;

    fn crs_of(metadata: Option<&str>) -> PolarsResult<String> {
        ExtensionMetadata::parse(metadata)?
            .proj_crs()
            .map(Cow::into_owned)
    }

    fn with_crs(metadata: Option<&str>, crs: &str) -> Option<String> {
        ExtensionMetadata::parse(metadata)
            .unwrap()
            .with_crs(crs)
            .serialize()
    }

    #[test]
    fn reads_every_crs_representation() {
        let projjson = r#"{"crs":{"type":"GeographicCRS","name":"WGS 84"},"crs_type":"projjson"}"#;
        assert_eq!(
            crs_of(Some(projjson)).unwrap(),
            r#"{"type":"GeographicCRS","name":"WGS 84"}"#
        );
        let code = r#"{"crs":"EPSG:4326","crs_type":"authority_code"}"#;
        assert_eq!(crs_of(Some(code)).unwrap(), "EPSG:4326");
        assert_eq!(crs_of(Some(r#"{"crs":"OGC:CRS84"}"#)).unwrap(), "OGC:CRS84");
    }

    #[test]
    fn refuses_what_proj_cannot_use() {
        for metadata in [
            None,
            Some(""),
            Some("{}"),
            Some(r#"{"edges":"spherical"}"#),
            Some(r#"{"crs":null}"#),
            Some(r#"{"crs":"4326","crs_type":"srid"}"#),
            Some(r#"{"crs":4326}"#),
            Some(r#"["crs"]"#),
            Some("not json"),
        ] {
            assert!(crs_of(metadata).is_err(), "{metadata:?}");
        }
    }

    #[test]
    fn keeps_every_other_key_in_place() {
        let metadata = r#"{"vendor":{"a":[1,2]},"crs":"EPSG:4326","crs_type":"authority_code","edges":"karney","zz":true}"#;
        assert_eq!(
            with_crs(Some(metadata), "EPSG:3857").unwrap(),
            r#"{"vendor":{"a":[1,2]},"crs":"EPSG:3857","edges":"karney","zz":true}"#
        );
        // Even keys and values GeoArrow does not define.
        let metadata = r#"{"edges":"geodesic-ish","x-extra":1}"#;
        assert_eq!(
            with_crs(Some(metadata), "EPSG:3857").unwrap(),
            r#"{"edges":"geodesic-ish","x-extra":1,"crs":"EPSG:3857"}"#
        );
    }

    #[test]
    fn writes_a_json_crs_unescaped() {
        let out = with_crs(None, r#"{"type": "GeographicCRS"}"#).unwrap();
        assert_eq!(out, r#"{"crs":{"type":"GeographicCRS"}}"#);
        assert_eq!(crs_of(Some(&out)).unwrap(), r#"{"type":"GeographicCRS"}"#);
    }

    fn apply(metadata: Option<&str>, crs: Option<&str>) -> PolarsResult<Option<String>> {
        let kwargs = MetadataKwargs {
            crs: crs.map(str::to_owned),
        };
        let metadata = Arc::new(ExtensionMetadata::parse(metadata)?);
        Ok(kwargs.apply(metadata, "parts")?.serialize())
    }

    #[test]
    fn nothing_to_set_keeps_every_key() {
        let metadata = r#"{ "zz" : true, "crs" : "EPSG:4326", "x-extra": 1 }"#;
        assert_eq!(
            apply(Some(metadata), None).unwrap().unwrap(),
            r#"{"zz":true,"crs":"EPSG:4326","x-extra":1}"#
        );
        assert_eq!(apply(None, None).unwrap(), None);
    }

    /// This must hold, otherwise the python side might start disagreeing.
    #[test]
    fn spelling_does_not_make_metadata_different() {
        let a = ExtensionMetadata::parse(Some(r#"{"crs":"EPSG:4326","edges":"karney"}"#));
        let b = ExtensionMetadata::parse(Some(r#"{ "edges": "karney", "crs": "EPSG:4326" }"#));
        assert_eq!(a.unwrap(), b.unwrap());
    }

    #[test]
    fn sets_a_crs_next_to_the_other_keys() {
        assert_eq!(
            apply(None, Some("EPSG:4326")).unwrap().unwrap(),
            r#"{"crs":"EPSG:4326"}"#
        );
        assert_eq!(
            apply(Some(r#"{"edges":"spherical"}"#), Some("EPSG:4326"))
                .unwrap()
                .unwrap(),
            r#"{"edges":"spherical","crs":"EPSG:4326"}"#
        );
    }

    #[test]
    fn the_same_crs_again_is_not_a_conflict() {
        // Untouched: `crs_type` survives, where `with_crs` would have dropped it.
        let code = r#"{"crs":"EPSG:4326","crs_type":"authority_code"}"#;
        assert_eq!(apply(Some(code), Some("EPSG:4326")).unwrap().unwrap(), code);
        let projjson = r#"{"crs":{"type":"GeographicCRS"}}"#;
        assert_eq!(
            apply(Some(projjson), Some(r#"{ "type": "GeographicCRS" }"#))
                .unwrap()
                .unwrap(),
            projjson
        );
    }

    #[test]
    fn refuses_to_relabel_a_declared_crs() {
        let err = apply(Some(r#"{"crs":"EPSG:4326"}"#), Some("EPSG:28992")).unwrap_err();
        assert!(err.to_string().contains("to_crs"), "{err}");
    }

    fn same_crs(a: &str, b: &str) -> bool {
        let [a, b] = [a, b].map(|m| ExtensionMetadata::parse(Some(m)).unwrap());
        a.declared_crs().unwrap() == b.declared_crs().unwrap()
    }

    #[test]
    fn a_declared_crs_is_the_same_only_if_written_the_same() {
        let srid = r#"{"crs":"4326","crs_type":"srid"}"#;
        assert!(same_crs(srid, r#"{"crs":4326,"crs_type":"srid"}"#));
        assert!(!same_crs(srid, r#"{"crs":"4326"}"#));
        let srid = ExtensionMetadata::parse(Some(srid)).unwrap();
        assert_eq!(srid.crs_label().unwrap(), "SRID:4326");
        // Only `srid` changes what a CRS means.
        assert!(same_crs(
            r#"{"crs":"EPSG:4326","crs_type":"authority_code"}"#,
            r#"{"crs":"EPSG:4326"}"#
        ));
        assert!(same_crs(
            r#"{"crs":{"type":"GeographicCRS","name":"WGS 84"}}"#,
            r#"{"crs":{"name":"WGS 84","type":"GeographicCRS"}}"#
        ));
        assert!(same_crs(r#"{"crs":null}"#, "{}"));
    }

    #[test]
    fn a_malformed_crs_is_not_declared() {
        let metadata = ExtensionMetadata::parse(Some(r#"{"crs":5}"#)).unwrap();
        assert!(metadata.declared_crs().is_err());
        assert_eq!(metadata.crs_label().unwrap(), "5");
    }

    #[test]
    fn no_keys_is_no_metadata() {
        assert_eq!(
            ExtensionMetadata::parse(Some("{}")).unwrap().serialize(),
            None
        );
    }
}
