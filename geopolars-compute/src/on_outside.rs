/// What a kernel does with a row holding a coordinate outside a [BoundsCheck](crate::native::BoundsCheck).
/// Implements `on_out_of_bounds` (but for `"ignore"`, which checks nothing)
/// and `on_distorted` of `DistortionCheck`,
/// which `geopolars/docs/source/reference/common_arguments.rst` documents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnOutside {
    /// Fails the row, which goes to `on_row_error`.
    Error,
    /// Nulls the row, whatever `on_row_error` says.
    Null,
}
