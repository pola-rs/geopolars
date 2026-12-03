/// What a kernel does with a row holding a coordinate outside the region `distortion` checks against.
/// Implements `on_distorted="error"` and `"null"` of `DistortionCheck`,
/// which `geopolars/docs/source/reference/common_arguments.rst` documents under `distortion`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OnOutside {
    /// Fails the row, which goes to `on_row_error`.
    Error,
    /// Nulls the row, whatever `on_row_error` says.
    Null,
}
