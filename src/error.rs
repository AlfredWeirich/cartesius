//! Domain-specific error types for `cartesius`.
//!
//! All fallible constructors (such as [`crate::RawImage::try_new`] and
//! [`crate::SingleChart::try_with_x_range`]) and cache-invalidating mutators on
//! [`crate::MultiChart`] return [`CartesiusError`] instead of panicking on invalid indices,
//! mismatched tile variants, or malformed numeric/image inputs.

/// Typed errors returned by `cartesius` constructors and mutators.
///
/// Each variant carries the offending values (such as indices, dimensions, or axis bounds) so
/// callers can diagnose or present actionable error messages without parsing strings.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CartesiusError {
    /// A grid item index was outside the bounds of [`crate::MultiChart`].
    #[error("grid item index {idx} out of bounds (len: {len})")]
    IndexOutOfBounds {
        /// Requested item index.
        idx: usize,
        /// Current number of grid items.
        len: usize,
    },

    /// The grid item at `idx` was of a different variant than expected.
    #[error("grid item at index {idx} has unexpected kind (expected {expected})")]
    WrongItemKind {
        /// Requested item index.
        idx: usize,
        /// Expected grid item kind name.
        expected: &'static str,
    },

    /// The requested series index does not exist in the target chart.
    #[error("series index {series_idx} not found in chart {chart_idx} (len: {len})")]
    SeriesNotFound {
        /// Target chart index in the grid.
        chart_idx: usize,
        /// Requested series index.
        series_idx: usize,
        /// Number of series currently present in the chart.
        len: usize,
    },

    /// Image dimensions are zero or overflow `usize` byte calculations.
    #[error("invalid image dimensions: {width}x{height}")]
    InvalidImageDimensions {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
    },

    /// The supplied pixel buffer length does not match the expected byte count (`width * height * 3` for RGB8 or `width * height * 4` for RGBA8).
    #[error(
        "invalid image buffer length for {width}x{height}: expected {expected} bytes, got {actual}"
    )]
    InvalidImageBuffer {
        /// Image width in pixels.
        width: u32,
        /// Image height in pixels.
        height: u32,
        /// Expected byte length.
        expected: usize,
        /// Actual byte length supplied.
        actual: usize,
    },

    /// An axis range is non-finite or satisfies `min >= max`.
    #[error("invalid axis range [{min}, {max}]: bounds must be finite with min < max")]
    InvalidAxisRange {
        /// Lower bound.
        min: f32,
        /// Upper bound.
        max: f32,
    },

    /// A logarithmic axis range contains non-positive bounds (`<= 0.0`).
    #[error(
        "invalid logarithmic axis range [{min}, {max}]: bounds must be finite, strictly positive, and min < max"
    )]
    InvalidLogAxisRange {
        /// Lower bound.
        min: f32,
        /// Upper bound.
        max: f32,
    },

    /// Scalar grid dimensions (`nx × ny`) are zero, overflow `usize`, or do not match the supplied value buffer length.
    #[error("invalid scalar grid {nx}x{ny}: expected {expected} values, got {actual}")]
    InvalidGridData {
        /// Horizontal cell count.
        nx: usize,
        /// Vertical cell count.
        ny: usize,
        /// Expected number of `f32` values (`nx * ny`, or `0` when dimensions are zero or overflow).
        expected: usize,
        /// Actual number of `f32` values supplied.
        actual: usize,
    },
}
