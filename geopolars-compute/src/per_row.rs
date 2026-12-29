//! Running a kernel over every row of a chunk.
//!
//! # Const generic flags
//!
//! ## `ALL_VALID`
//!
//! The loop over the rows is generic over `ALL_VALID`.
//! Each row is checked for being null, unless `ALL_VALID=true` says every row is valid.

use geopolars_views::output::{bool_array, list_array};
use geopolars_views::{Coords, List, PointArray, ValidCoords, ValidList};
use polars_arrow::array::{BooleanArray, ListArray, PrimitiveArray};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::offset::Offsets;

use crate::utils::{f64_array_masked, validity_with_null_at};
use crate::{row_or_null, OnRowError};

/// Measures every row of a chunk with `measure`.
/// `measure` can also null a row by returning `Ok(None)`.
/// `on_row_error`: see [enum@OnRowError]
#[inline(always)]
pub(crate) fn per_row_or_null<E>(
    rows: &List,
    on_row_error: OnRowError,
    measure: impl Fn(usize) -> Result<Option<f64>, E>,
) -> Result<PrimitiveArray<f64>, E> {
    let validities = [rows.validity(), None];
    per_slot_or_null(
        rows.len(),
        validities,
        rows.is_all_valid(),
        on_row_error,
        measure,
    )
}

/// Measures `len` slots (such as the points of two point arrays) like [per_row_or_null].
/// A slot is null where either of `validities` is null.
/// Each slot is checked for being null, unless `all_valid=true`.
/// Set it when every slot is valid, or when measuring a null slot is harmless.
#[inline(always)]
pub(crate) fn per_slot_or_null<E>(
    len: usize,
    validities: [Option<&Bitmap>; 2],
    all_valid: bool,
    on_row_error: OnRowError,
    measure: impl FnMut(usize) -> Result<Option<f64>, E>,
) -> Result<PrimitiveArray<f64>, E> {
    let (values, nulled) = with_const_flags!(
        ALL_VALID = all_valid;
        per_slot_or_null_with::<ALL_VALID, E>(len, validities, on_row_error, measure)
    )?;
    Ok(f64_array_masked(
        values,
        validities[0],
        validities[1],
        &nulled,
    ))
}

#[inline(always)]
fn per_slot_or_null_with<const ALL_VALID: bool, E>(
    len: usize,
    [a, b]: [Option<&Bitmap>; 2],
    on_row_error: OnRowError,
    mut measure: impl FnMut(usize) -> Result<Option<f64>, E>,
) -> Result<(Vec<f64>, Vec<usize>), E> {
    let is_valid = |i| a.is_none_or(|a| a.get_bit(i)) && b.is_none_or(|b| b.get_bit(i));
    // Filled by index, not collected, because collecting through `Result` loses the length.
    // Written into spare capacity rather than over zeros: zero-filling first cost 10-15% on planar.
    let mut values = Vec::with_capacity(len);
    let mut nulled = Vec::new();
    for (i, slot) in values.spare_capacity_mut()[..len].iter_mut().enumerate() {
        let value = if ALL_VALID || is_valid(i) {
            match row_or_null(measure(i), on_row_error)? {
                Some(measured) => measured,
                None => {
                    nulled.push(i);
                    0.0
                }
            }
        } else {
            0.0
        };
        slot.write(value);
    }
    // SAFETY: the loop wrote every slot in `0..len`; an early `?` returns before this.
    unsafe { values.set_len(len) };
    Ok((values, nulled))
}

/// [per_row_or_null] for a point per row.
/// `measure` gives the x, y, z, and m of each point.
/// Its z is only kept if `Z=true`, and its m only if `M=true`.
#[inline(always)]
pub(crate) fn per_row_point_or_null<const Z: bool, const M: bool, E>(
    rows: &List,
    on_row_error: OnRowError,
    measure: impl Fn(usize) -> Result<[f64; 4], E>,
) -> Result<PointArray, E> {
    with_const_flags!(
        ALL_VALID = rows.is_all_valid();
        per_row_point_or_null_with::<ALL_VALID, Z, M, E>(rows, on_row_error, measure)
    )
}

#[inline(always)]
fn per_row_point_or_null_with<const ALL_VALID: bool, const Z: bool, const M: bool, E>(
    rows: &List,
    on_row_error: OnRowError,
    measure: impl Fn(usize) -> Result<[f64; 4], E>,
) -> Result<PointArray, E> {
    let len = rows.len();
    let capacity_if = |present: bool| if present { len } else { 0 };
    let (mut x, mut y) = (Vec::with_capacity(len), Vec::with_capacity(len));
    let (mut z, mut m) = (
        Vec::with_capacity(capacity_if(Z)),
        Vec::with_capacity(capacity_if(M)),
    );
    let mut nulled = Vec::new();
    for i in 0..len {
        let point = if ALL_VALID || rows.is_valid(i) {
            row_or_null(measure(i).map(Some), on_row_error)?.unwrap_or_else(|| {
                nulled.push(i);
                [0.0; 4]
            })
        } else {
            [0.0; 4]
        };
        x.push(point[0]);
        y.push(point[1]);
        if Z {
            z.push(point[2]);
        }
        if M {
            m.push(point[3]);
        }
    }
    Ok(PointArray::new(Coords::from_valid(
        ValidCoords::from_axes((x, y, Z.then_some(z), M.then_some(m))),
        validity_with_null_at(rows, &nulled),
    )))
}

/// Tests every row of a chunk with `test`.
/// A null row stays null.
#[inline(always)]
pub(crate) fn try_per_row_bool<E>(
    rows: &List,
    test: impl Fn(usize) -> Result<bool, E>,
) -> Result<BooleanArray, E> {
    Ok(bool_array(per_row_values(rows, test)?, rows.validity()))
}

#[inline(always)]
pub(crate) fn per_row_bool(rows: &List, test: impl Fn(usize) -> bool) -> BooleanArray {
    let Ok(tested) = try_per_row_bool(rows, |i| Ok::<_, std::convert::Infallible>(test(i)));
    tested
}

/// Computes a count for every row of a chunk with `count`.
/// null rows are passed along unchanged
#[inline(always)]
pub(crate) fn per_row_count(rows: &List, count: impl Fn(usize) -> u32) -> PrimitiveArray<u32> {
    let Ok(counts) = per_row_values(rows, |i| Ok::<_, std::convert::Infallible>(count(i)));
    PrimitiveArray::from_vec(counts).with_validity(rows.validity().cloned())
}

/// A `bool` per item, null where it is `None`.
pub(crate) fn optional_bool_array(tested: &[Option<bool>]) -> BooleanArray {
    let values = tested
        .iter()
        .map(|tested| tested.unwrap_or(false))
        .collect();
    let validity = Bitmap::from_iter(tested.iter().map(Option::is_some));
    bool_array(values, Some(&validity))
}

/// `test` of every row of a chunk, null where the row is or where `test` gives `None`.
#[inline(always)]
pub(crate) fn per_row_optional_bool<E>(
    rows: &List,
    test: impl Fn(usize) -> Result<Option<bool>, E>,
) -> Result<BooleanArray, E> {
    Ok(optional_bool_array(&per_row_values(rows, test)?))
}

/// `measure` of every row of a chunk, with a default value for a null row.
#[inline(always)]
pub(crate) fn per_row_values<T: Default, E>(
    rows: &List,
    measure: impl Fn(usize) -> Result<T, E>,
) -> Result<Vec<T>, E> {
    with_const_flags!(
        ALL_VALID = rows.is_all_valid();
        per_row_values_with::<ALL_VALID, T, E>(rows, measure)
    )
}

#[inline(always)]
fn per_row_values_with<const ALL_VALID: bool, T: Default, E>(
    rows: &List,
    measure: impl Fn(usize) -> Result<T, E>,
) -> Result<Vec<T>, E> {
    // Pushed, not collected, because collecting through `Result` loses the length.
    let mut values = Vec::with_capacity(rows.len());
    for i in 0..rows.len() {
        // The vertices under a null row mean nothing, so it is not measured.
        values.push(if ALL_VALID || rows.is_valid(i) {
            measure(i)?
        } else {
            T::default()
        });
    }
    Ok(values)
}

/// [per_row_optional_bool], as a list per row of a chunk, one per part.
/// `parts` holds where the parts of each row sit, and `test` takes the index of a part.
pub(crate) fn per_part_optional_bool<E>(
    rows: &List,
    parts: &ValidList,
    test: impl Fn(usize) -> Result<Option<bool>, E>,
) -> Result<ListArray<i64>, E> {
    let mut tested = Vec::with_capacity(parts.len());
    let mut offsets = Vec::with_capacity(rows.len() + 1);
    offsets.push(0);
    for i in 0..rows.len() {
        // A null row's offsets point anywhere, so it gets no parts.
        if rows.is_valid(i) {
            for part in rows.range(i) {
                tested.push(test(part)?);
            }
        }
        offsets.push(tested.len() as i64);
    }
    // SAFETY: they start at 0, and every end is the number of values so far, which only grows.
    let offsets = unsafe { Offsets::new_unchecked(offsets) }.into();
    Ok(list_array(
        optional_bool_array(&tested).boxed(),
        offsets,
        rows.validity().cloned(),
    ))
}
