//! Lining up two geometry columns for a kernel (see [`GeometryPairs`]).

use geopolars_views::GeometryArray;
use polars::prelude::*;
use polars_arrow::array::{new_null_array, Array};
use polars_core::utils::align_chunks_binary;

use super::{
    chunk_of_planned_dtype, storage_as_single_chunk, storage_of, storage_of_planned_geometry,
    storage_series, Geo,
};

/// The storage chunks of two geometry columns, lined up for a kernel.
pub struct GeometryPairs {
    pairing: Pairing,
    chunks: Vec<(ArrayRef, ArrayRef)>,
}

/// How the chunks `a` and `b` of a [`GeometryPairs`] line up.
#[derive(Clone, Copy)]
pub enum Pairing {
    /// Chunks of the same length, to pair row by row.
    Pairwise,
    /// `a` is a single geometry, against every row of `b`.
    OneAgainstMany,
    /// `b` is a single geometry, against every row of `a`.
    ManyAgainstOne,
}

/// Lines up `a` and `b`, splitting columns of the same length at the same rows.
/// This only copies when both have several chunks that do not line up.
///
/// `a` and `b` must both be points, or both be stored as a list.
pub fn aligned_pairs(a: &Series, b: &Series) -> PolarsResult<GeometryPairs> {
    if a.len() != b.len() {
        return against_one_pairs(a, b);
    }
    let (a, b) = (a.ext()?.storage(), b.ext()?.storage());
    let zipped =
        |a: &[ArrayRef], b: &[ArrayRef]| a.iter().cloned().zip(b.iter().cloned()).collect();
    let chunks = match a.dtype() {
        DataType::Struct(_) => {
            let (a, b) = align_chunks_binary(a.struct_()?, b.struct_()?);
            zipped(a.chunks(), b.chunks())
        }
        _ => {
            let (a, b) = align_chunks_binary(a.list()?, b.list()?);
            zipped(a.chunks(), b.chunks())
        }
    };
    Ok(GeometryPairs {
        pairing: Pairing::Pairwise,
        chunks,
    })
}

/// Lines up `a` and `b`, rechunking columns of the same length into a single chunk each,
/// so they can be of any two kinds.
pub fn single_chunk_pairs(a: &Series, b: &Series) -> PolarsResult<GeometryPairs> {
    if a.len() != b.len() {
        return against_one_pairs(a, b);
    }
    Ok(GeometryPairs {
        pairing: Pairing::Pairwise,
        chunks: vec![(storage_as_single_chunk(a)?, storage_as_single_chunk(b)?)],
    })
}

fn against_one_pairs(a: &Series, b: &Series) -> PolarsResult<GeometryPairs> {
    let (one, many, pairing) = match (a.len(), b.len()) {
        (1, _) => (a, b, Pairing::OneAgainstMany),
        (_, 1) => (b, a, Pairing::ManyAgainstOne),
        (n, m) => polars_bail!(ShapeMismatch: "cannot pair {n} geometries with {m}"),
    };
    let one = storage_as_single_chunk(one)?;
    let many = many.ext()?.storage().chunks().iter().cloned();
    let chunks = match pairing {
        Pairing::OneAgainstMany => many.map(|many| (one.clone(), many)).collect(),
        _ => many.map(|many| (many, one.clone())).collect(),
    };
    Ok(GeometryPairs { pairing, chunks })
}

/// Runs `kernel` on every pair of chunks, and gives the result as a `dtype` column
/// (see [storage_series]).
/// A pair where either side has only nulls skips `kernel` and becomes a chunk of only nulls,
/// so this only suits an operation where a null on either side gives a null row.
/// The single geometry of [Pairing::OneAgainstMany] or [Pairing::ManyAgainstOne]
/// is therefore never null when `kernel` sees it.
pub fn pairs_per_chunk(
    name: PlSmallStr,
    pairs: GeometryPairs,
    dtype: &DataType,
    mut kernel: impl FnMut(&dyn Array, &dyn Array, Pairing) -> PolarsResult<ArrayRef>,
) -> PolarsResult<Series> {
    let planned = storage_of(dtype).to_arrow(CompatLevel::newest());
    let is_all_null = |chunk: &ArrayRef| chunk.null_count() == chunk.len();
    let chunks = (pairs.chunks.iter())
        .map(|(a, b)| {
            if is_all_null(a) || is_all_null(b) {
                let rows = match pairs.pairing {
                    Pairing::OneAgainstMany => b.len(),
                    _ => a.len(),
                };
                Ok(new_null_array(planned.clone(), rows))
            } else {
                chunk_of_planned_dtype(kernel(a.as_ref(), b.as_ref(), pairs.pairing)?, &planned)
            }
        })
        .collect::<PolarsResult<Vec<_>>>()?;
    storage_series(name, chunks, dtype)
}

/// [pairs_per_chunk] for a kernel that gives `geo` geometries.
/// Errors like [geometry_series](super::geometry_series) if a chunk is of another kind or dimension.
pub fn geometry_pairs_per_chunk(
    name: PlSmallStr,
    pairs: GeometryPairs,
    geo: Geo,
    mut kernel: impl FnMut(&dyn Array, &dyn Array, Pairing) -> PolarsResult<GeometryArray>,
) -> PolarsResult<Series> {
    pairs_per_chunk(name, pairs, &geo.clone().dtype(), |a, b, pairing| {
        storage_of_planned_geometry(kernel(a, b, pairing)?, &geo)
    })
}
