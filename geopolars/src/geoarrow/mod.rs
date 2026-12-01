//! Glue for the GeoArrow data types, and lining up the chunks of two geometry columns.
//!
//! Expressions never name a concrete geometry.
//! Instead, they ask [`describe`] what a column holds,
//! and hand the [`Kind`] and [`GeoDimension`] it reports to `geopolars_core`,
//! which picks the kernel.

pub mod bbox;
pub mod coord;
pub mod crs;
pub mod decode;
pub mod encoded;
mod geo;
mod pairs;

pub use geo::Geo;
pub use pairs::{
    aligned_pairs, geometry_pairs_per_chunk, pairs_per_chunk, single_chunk_pairs, Pairing,
};

use std::any::Any;
use std::sync::Arc;

use geopolars_views::{GeoDimension, GeometryArray, Kind};
use polars::prelude::*;
use polars_arrow::array::{new_null_array, Array};
use polars_core::datatypes::extension::{register_extension_type, ExtensionTypeInstance};

use bbox::BoxFactory;
use crs::ExtensionMetadata;
use encoded::{EncodedFactory, Encoding};
use geo::GeoFactory;

/// Populate this library's extension-type registry.
/// This exposes the types from this plugin's library.
/// This cannot run lazily.
///
/// Registering also needs to happen in the host `polars` wheel,
/// which is done with `pl.register_extension_type`.
/// Both are needed, and they must agree on names.
pub fn register() -> PolarsResult<()> {
    for kind in Kind::ALL {
        register_extension_type(kind.name(), Some(Arc::new(GeoFactory(kind))))?;
    }
    for encoding in Encoding::ALL {
        register_extension_type(encoding.name(), Some(Arc::new(EncodedFactory(encoding))))?;
    }
    register_extension_type(bbox::NAME, Some(Arc::new(BoxFactory)))?;
    Ok(())
}

/// A view of a geometry column, containing only what an expression over it needs.
pub struct GeoColumn<'a> {
    /// The [`ExtensionTypeInstance`] the column came in, so the result can be
    /// put back under it without losing metadata.
    pub typ: &'a ExtensionTypeInstance,
    pub kind: Kind,
    pub dim: GeoDimension,
    pub metadata: &'a Arc<ExtensionMetadata>,
}

/// Parses a geometry column's dtype (as a polars [DataType]) into a [GeoColumn].
pub fn describe(dtype: &DataType) -> PolarsResult<GeoColumn<'_>> {
    let DataType::Extension(typ, storage) = dtype else {
        polars_bail!(SchemaMismatch: "expected a {} column, got: {}", Kind::names(), dtype);
    };
    let Some(kind) = Kind::from_name(&typ.name()) else {
        polars_bail!(SchemaMismatch: "expected a {} column, got: {}", Kind::names(), dtype);
    };
    // `GeoFactory` already parsed everything, unless it had to give up.
    if let Some(geo) = (typ.0.as_ref() as &dyn Any).downcast_ref::<Geo>() {
        return Ok(GeoColumn {
            typ,
            kind: geo.kind(),
            dim: geo.dim(),
            metadata: geo.metadata(),
        });
    }

    polars_ensure!(
        coord::dimension_of_storage(storage, kind.nesting()).is_some(),
        // An interleaved encoding, most likely.
        SchemaMismatch: "expected a `{}` column with separated \
        x/y[/z][/m] coordinates, got: {}", kind.name(), dtype
    );
    ExtensionMetadata::parse(typ.serialize_metadata().as_deref())?;
    polars_bail!(
        SchemaMismatch: "`{}` is not registered with this library, got: {}", kind.name(), dtype
    )
}

impl GeoColumn<'_> {
    pub fn geo(&self) -> Geo {
        Geo::new(self.kind, self.dim, self.metadata.clone())
    }
}

/// Turns the chunks a kernel gave back into a `geo` column.
/// Errors if a chunk is of another kind or dimension than `geo`.
/// Such an error is a bug, as the output type function and the kernel then disagree.
pub fn geometry_series(
    name: PlSmallStr,
    geo: Geo,
    chunks: Vec<GeometryArray>,
) -> PolarsResult<Series> {
    let chunks = chunks
        .into_iter()
        .map(|chunk| storage_of_planned_geometry(chunk, &geo))
        .collect::<PolarsResult<Vec<_>>>()?;
    // SAFETY: every chunk is of `geo`'s kind and dimension,
    // and `into_storage` gives exactly the storage of those.
    Ok(unsafe { Series::from_chunks_and_dtype_unchecked(name, chunks, &geo.dtype()) })
}

fn storage_of_planned_geometry(chunk: GeometryArray, geo: &Geo) -> PolarsResult<ArrayRef> {
    polars_ensure!(
        (chunk.kind(), chunk.dim()) == (geo.kind(), geo.dim()),
        ComputeError: "the kernel gave `{}[{}]`, but `{}[{}]` was planned",
        chunk.kind().display(), chunk.dim().tag(), geo.kind().display(), geo.dim().tag()
    );
    Ok(chunk.into_storage())
}

/// Turns the chunks of storage a kernel gave back into a `dtype` column,
/// for output that is not a geometry, such as boxes or lists of geometries.
/// Errors if a chunk is not `dtype`'s storage.
/// Such an error is a bug, as the output type function and the kernel then disagree.
pub fn storage_series(
    name: PlSmallStr,
    chunks: Vec<ArrayRef>,
    dtype: &DataType,
) -> PolarsResult<Series> {
    let storage = storage_of(dtype);
    for chunk in &chunks {
        let given = DataType::from_arrow_dtype(chunk.dtype());
        polars_ensure!(
            given == storage,
            ComputeError: "the kernel gave `{given}`, but `{storage}` was planned"
        );
    }
    // SAFETY: every chunk is the storage of `dtype`.
    Ok(unsafe { Series::from_chunks_and_dtype_unchecked(name, chunks, dtype) })
}

/// Runs `kernel` on every chunk of a geometry column's storage,
/// and gives the result as a `dtype` column (see [storage_series]).
/// A chunk of only nulls skips `kernel`, and becomes a chunk of only nulls.
pub fn per_chunk(
    geometries: &Series,
    dtype: &DataType,
    mut kernel: impl FnMut(&dyn Array) -> PolarsResult<ArrayRef>,
) -> PolarsResult<Series> {
    let planned = storage_of(dtype).to_arrow(CompatLevel::newest());
    let chunks = (geometries.ext()?.storage().chunks().iter())
        .map(|chunk| {
            if chunk.null_count() == chunk.len() {
                Ok(new_null_array(planned.clone(), chunk.len()))
            } else {
                chunk_of_planned_dtype(kernel(chunk.as_ref())?, &planned)
            }
        })
        .collect::<PolarsResult<Vec<_>>>()?;
    storage_series(geometries.name().clone(), chunks, dtype)
}

/// Checks that a kernel's chunk has exactly the `planned` arrow dtype, and gives it back.
/// [storage_series] cannot catch this, as it only compares polars dtypes.
/// It lets through a `LargeUtf8` chunk for a `String` column, for example, though that needs `Utf8View`.
fn chunk_of_planned_dtype(chunk: ArrayRef, planned: &ArrowDataType) -> PolarsResult<ArrayRef> {
    polars_ensure!(
        chunk.dtype() == planned,
        ComputeError: "the kernel gave `{:?}`, but `{:?}` was planned", chunk.dtype(), planned
    );
    Ok(chunk)
}

/// [per_chunk] for a kernel that gives `geo` geometries.
/// Errors like [geometry_series] if a chunk is of another kind or dimension.
pub fn geometry_per_chunk(
    geometries: &Series,
    geo: Geo,
    mut kernel: impl FnMut(&dyn Array) -> PolarsResult<GeometryArray>,
) -> PolarsResult<Series> {
    per_chunk(geometries, &geo.clone().dtype(), |chunk| {
        storage_of_planned_geometry(kernel(chunk)?, &geo)
    })
}

/// `dtype` with every extension type replaced by its storage.
/// Unlike [`DataType::to_storage`], this also replaces one inside a list.
fn storage_of(dtype: &DataType) -> DataType {
    match dtype {
        DataType::Extension(_, storage) => storage_of(storage),
        DataType::List(inner) => DataType::List(Box::new(storage_of(inner))),
        _ => dtype.clone(),
    }
}

/// The [Kind] of a geometry column, see [describe].
pub fn kind_of(geometries: &Series) -> PolarsResult<Kind> {
    Ok(describe(geometries.dtype())?.kind)
}

/// The storage of a geometry column, rechunked into a single chunk.
fn storage_as_single_chunk(geometries: &Series) -> PolarsResult<ArrayRef> {
    Ok(geometries.ext()?.storage().rechunk().chunks()[0].clone())
}

/// Errors unless `a` and `b` declare the same CRS, or neither declares one.
/// Should be used as a backup, as this is runtime, not plan time.
pub fn ensure_same_crs(a: &GeoColumn, b: &GeoColumn) -> PolarsResult<()> {
    ensure_same_crs_unless_bare(
        Some(a.metadata),
        Some(b.metadata),
        ("first geometry", "second geometry"),
    )
}

/// [ensure_same_crs], but `None` (bare coordinates, or an untyped null) goes with any CRS.
pub fn ensure_same_crs_unless_bare(
    a: Option<&ExtensionMetadata>,
    b: Option<&ExtensionMetadata>,
    names_in_err_msg: (&str, &str),
) -> PolarsResult<()> {
    let (Some(a), Some(b)) = (a, b) else {
        return Ok(());
    };
    let (name_a, name_b) = names_in_err_msg;
    match (a.declares_crs(), b.declares_crs()) {
        (false, false) => Ok(()),
        (true, true) => {
            let (crs_a, crs_b) = (a.crs()?, b.crs()?);
            polars_ensure!(
                crs_a == crs_b,
                SchemaMismatch: "the {name_a} and the {name_b} declare different CRSs, {crs_a} and {crs_b}; \
                use `to_crs` to bring one onto the other first"
            );
            Ok(())
        }
        (true, false) | (false, true) => polars_bail!(
            SchemaMismatch: "only one of the {name_a} and the {name_b} declares a CRS; \
            declare the same one on both"
        ),
    }
}
