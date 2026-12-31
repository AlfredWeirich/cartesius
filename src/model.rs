//! Core data structures for 2D charts, 3D charts, and raw RGB8 images.
//!
//! Types in this module follow a fluent builder pattern (`with_*`, `add_series`, `x_label`,
//! `y_label`) for ergonomic construction while enforcing invariants at the boundary (e.g.,
//! validated RGB8 buffer lengths in [`RawImage::try_new`], validated axis bounds in
//! [`SingleChart::try_with_x_range`], and bounded sliding windows in [`Series`] / [`Series3D`]).

use std::borrow::Cow;
use std::collections::VecDeque;
use std::fmt;
use std::fmt::Write as _;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::{BufMut, Bytes, BytesMut};

use crate::error::CartesiusError;

/// Monotonic unique ID generator for [`RawImage`] pixel contents (prevents GPU cache ABA collisions).
static NEXT_IMAGE_CONTENT_ID: AtomicU64 = AtomicU64::new(1);

/// Monotonic unique ID generator for [`Surface3D`] geometry grids (prevents GPU mesh cache collisions).
static NEXT_SURFACE_ID: AtomicU64 = AtomicU64::new(1);

/// Monotonic unique ID generator for [`Heatmap2D`] scalar/color contents (prevents GPU texture cache collisions).
static NEXT_HEATMAP_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_image_content_id() -> u64 {
    NEXT_IMAGE_CONTENT_ID.fetch_add(1, Ordering::Relaxed)
}

#[inline]
fn next_surface_id() -> u64 {
    NEXT_SURFACE_ID.fetch_add(1, Ordering::Relaxed)
}

#[inline]
fn next_heatmap_id() -> u64 {
    NEXT_HEATMAP_ID.fetch_add(1, Ordering::Relaxed)
}

/// Formats an `f32` value concisely using adaptive decimal or scientific notation.
///
/// Uses scientific notation (`1.23e4`, `1.23e-4`) for magnitudes `>= 10_000.0` or non-zero
/// magnitudes `< 0.001`, trims trailing fractional zeros otherwise, and normalizes `-0` to `"0"`.
#[must_use]
pub(crate) fn format_adaptive_f32(value: f32) -> String {
    if !value.is_finite() {
        return value.to_string();
    }
    let abs = value.abs();
    if abs >= 10_000.0 || (abs > 0.0 && abs < 0.001) {
        clean_negative_zero(format!("{value:.2e}"))
    } else {
        let s = format!("{value:.3}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" {
            "0".to_owned()
        } else {
            trimmed.to_owned()
        }
    }
}

/// Strips a leading `'-'` whenever a formatted number evaluates to zero (e.g. `"-0.00"`, `"-0.00e0"`).
fn clean_negative_zero(s: String) -> String {
    if let Some(rest) = s.strip_prefix('-') {
        let mantissa = rest.split(['e', 'E']).next().unwrap_or(rest);
        if !mantissa.is_empty() && mantissa.chars().all(|c| c == '0' || c == '.') {
            return rest.to_owned();
        }
    }
    s
}

/// Formats `value` with `decimals` fractional digits (clamped to `<= 12`) and normalizes `-0`.
fn format_fixed_clean(value: f64, decimals: usize) -> String {
    if !value.is_finite() {
        return value.to_string();
    }
    let d = decimals.min(12);
    clean_negative_zero(format!("{value:.d$}"))
}

/// Formats `value` in scientific notation with `decimals` fractional digits and normalizes `-0`.
fn format_scientific_clean(value: f64, decimals: usize) -> String {
    if !value.is_finite() {
        return value.to_string();
    }
    let d = decimals.min(12);
    clean_negative_zero(format!("{value:.d$e}"))
}

/// Converts whole days since Unix epoch (`1970-01-01`) into proleptic Gregorian `(year, month, day)`.
///
/// Uses Howard Hinnant's Euclidean civil-calendar algorithm with pure integer arithmetic so pre-1970
/// and modern dates are exact without external date crates.
fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days.saturating_add(719_468);
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let year = y + i64::from(m <= 2);
    (year, m, d)
}

/// Formats a floating-point axis tick value using an SI metric prefix (`y` through `Y`).
fn format_si(value: f32, decimals: usize, unit: &str) -> String {
    const PREFIXES: [&str; 17] = [
        "y", "z", "a", "f", "p", "n", "µ", "m", "", "k", "M", "G", "T", "P", "E", "Z", "Y",
    ];
    if !value.is_finite() {
        return value.to_string();
    }
    let abs = f64::from(value).abs();
    if abs == 0.0 {
        let num = format_fixed_clean(0.0, decimals);
        return if unit.is_empty() {
            num
        } else {
            format!("{num} {unit}")
        };
    }

    let exp3 = (abs.log10().floor() as i32).div_euclid(3);
    if (-8..=8).contains(&exp3) {
        let scaled = f64::from(value) / 10_f64.powi(exp3 * 3);
        let num = format_fixed_clean(scaled, decimals);
        let prefix = PREFIXES[(exp3 + 8) as usize];
        if prefix.is_empty() && unit.is_empty() {
            num
        } else {
            format!("{num} {prefix}{unit}")
        }
    } else {
        let num = format_scientific_clean(f64::from(value), decimals);
        if unit.is_empty() {
            num
        } else {
            format!("{num} {unit}")
        }
    }
}

/// Time/date formatting presets for axis ticks without external crate dependencies.
///
/// Because plot coordinates are stored in `f32` (~7 significant digits), large raw Unix timestamps
/// (around `1.8e9`) lose sub-minute resolution if stored directly as `f32`. Use
/// [`TimeFormat::UnixOffset`] with relative seconds since `base_unix_secs` to retain full
/// second-level precision in UTC timestamps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeFormat {
    /// Elapsed seconds formatted as `MM:SS` (or `-MM:SS` for negative values).
    MinutesSeconds,
    /// Elapsed seconds formatted as `HH:MM:SS` (or `-HH:MM:SS` for negative values).
    HoursMinutesSeconds,
    /// Seconds offset relative to `base_unix_secs` (64-bit UTC Unix epoch), formatted as
    /// `YYYY-MM-DD HH:MM:SS` when `show_date` is `true` or `HH:MM:SS` when `false`.
    UnixOffset {
        /// Reference UTC Unix timestamp in seconds (`x = 0.0` maps to this instant).
        base_unix_secs: i64,
        /// When `true`, prepends the UTC calendar date (`YYYY-MM-DD HH:MM:SS`).
        show_date: bool,
    },
}

impl TimeFormat {
    /// Formats a tick value `v` (in seconds) according to this time/date preset.
    #[must_use]
    pub fn format(self, value: f32) -> String {
        if !value.is_finite() {
            return value.to_string();
        }
        match self {
            Self::MinutesSeconds => {
                let total_secs = value.round() as i64;
                let sign = if total_secs < 0 { "-" } else { "" };
                let abs = total_secs.unsigned_abs();
                let mins = abs / 60;
                let secs = abs % 60;
                format!("{sign}{mins:02}:{secs:02}")
            }
            Self::HoursMinutesSeconds => {
                let total_secs = value.round() as i64;
                let sign = if total_secs < 0 { "-" } else { "" };
                let abs = total_secs.unsigned_abs();
                let hours = abs / 3_600;
                let mins = (abs % 3_600) / 60;
                let secs = abs % 60;
                format!("{sign}{hours:02}:{mins:02}:{secs:02}")
            }
            Self::UnixOffset {
                base_unix_secs,
                show_date,
            } => {
                let total_secs = base_unix_secs.saturating_add(value.round() as i64);
                let sec_of_day = total_secs.rem_euclid(86_400);
                let h = sec_of_day / 3_600;
                let m = (sec_of_day % 3_600) / 60;
                let s = sec_of_day % 60;
                if show_date {
                    let days = total_secs.div_euclid(86_400);
                    let (year, month, day) = civil_from_days(days);
                    let mut out = String::with_capacity(20);
                    let _ = write!(out, "{year:04}-{month:02}-{day:02} {h:02}:{m:02}:{s:02}");
                    out
                } else {
                    format!("{h:02}:{m:02}:{s:02}")
                }
            }
        }
    }
}

/// Configurable axis tick and hover-tooltip formatter shared across 2D (`SingleChart`, primary
/// and secondary Y axes) and 3D (`Chart3D`) charts.
///
/// Built-in variants automatically serialize to the interactive HTML/SVG browser export runtime as
/// well as native `iced`, SVG, PNG, and GIF renderers. The [`TickFormat::Custom`] variant runs in
/// all Rust renderers (and initial browser SVG output), falling back to adaptive formatting when
/// dynamically zoomed/panned in the browser.
#[derive(Clone, Default)]
pub enum TickFormat {
    /// Default formatting: preserves native `plotters` formatting on chart axes (including log ticks)
    /// and adaptive compact formatting in tooltips.
    #[default]
    Auto,
    /// Fixed decimal precision (e.g. `Fixed(2)` formats `3.5` as `"3.50"`).
    Fixed(usize),
    /// Scientific notation with explicit fractional digits (e.g. `Scientific(2)` -> `"1.25e-3"`).
    Scientific(usize),
    /// Appends a unit suffix with optional fixed decimal precision (e.g. `"21.5 °C"`).
    Unit {
        /// Optional decimal places; when `None`, uses adaptive trimmed notation before `suffix`.
        decimals: Option<usize>,
        /// Suffix appended verbatim after the formatted number (include a leading space if desired).
        suffix: String,
    },
    /// Formats values with SI metric prefixes (`y`..`Y`), e.g. `Si { decimals: 1, unit: "Hz" }` -> `"2.4 kHz"`.
    Si {
        /// Number of decimal places shown on the scaled mantissa.
        decimals: usize,
        /// Base unit symbol following the SI prefix (e.g. `"Hz"`, `"V"`, `"m"`).
        unit: String,
    },
    /// Multiplies values by `100.0` and appends `'%'` (e.g. `0.125` -> `"12.5%"`).
    Percent {
        /// Number of decimal places after multiplying by `100.0`.
        decimals: usize,
    },
    /// Formats values as elapsed durations or UTC timestamps relative to a base epoch.
    Time(TimeFormat),
    /// Arbitrary thread-safe Rust formatting closure (`Arc<dyn Fn(f32) -> String + Send + Sync>`).
    Custom(Arc<dyn Fn(f32) -> String + Send + Sync>),
}

impl fmt::Debug for TickFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("TickFormat::Auto"),
            Self::Fixed(d) => f.debug_tuple("TickFormat::Fixed").field(d).finish(),
            Self::Scientific(d) => f.debug_tuple("TickFormat::Scientific").field(d).finish(),
            Self::Unit { decimals, suffix } => f
                .debug_struct("TickFormat::Unit")
                .field("decimals", decimals)
                .field("suffix", suffix)
                .finish(),
            Self::Si { decimals, unit } => f
                .debug_struct("TickFormat::Si")
                .field("decimals", decimals)
                .field("unit", unit)
                .finish(),
            Self::Percent { decimals } => f
                .debug_struct("TickFormat::Percent")
                .field("decimals", decimals)
                .finish(),
            Self::Time(t) => f.debug_tuple("TickFormat::Time").field(t).finish(),
            Self::Custom(_) => f.debug_tuple("TickFormat::Custom").field(&"<fn>").finish(),
        }
    }
}

impl PartialEq for TickFormat {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Auto, Self::Auto) => true,
            (Self::Fixed(a), Self::Fixed(b)) => a == b,
            (Self::Scientific(a), Self::Scientific(b)) => a == b,
            (
                Self::Unit {
                    decimals: da,
                    suffix: sa,
                },
                Self::Unit {
                    decimals: db,
                    suffix: sb,
                },
            ) => da == db && sa == sb,
            (
                Self::Si {
                    decimals: da,
                    unit: ua,
                },
                Self::Si {
                    decimals: db,
                    unit: ub,
                },
            ) => da == db && ua == ub,
            (Self::Percent { decimals: da }, Self::Percent { decimals: db }) => da == db,
            (Self::Time(ta), Self::Time(tb)) => ta == tb,
            (Self::Custom(fa), Self::Custom(fb)) => Arc::ptr_eq(fa, fb),
            _ => false,
        }
    }
}

impl TickFormat {
    /// Creates a fixed-precision tick formatter (`TickFormat::Fixed`).
    #[must_use]
    pub fn fixed(decimals: usize) -> Self {
        Self::Fixed(decimals)
    }

    /// Creates a scientific-notation tick formatter (`TickFormat::Scientific`).
    #[must_use]
    pub fn scientific(decimals: usize) -> Self {
        Self::Scientific(decimals)
    }

    /// Creates a unit-suffixed tick formatter using adaptive numeric precision.
    #[must_use]
    pub fn unit(suffix: impl Into<String>) -> Self {
        Self::Unit {
            decimals: None,
            suffix: suffix.into(),
        }
    }

    /// Creates a unit-suffixed tick formatter with fixed decimal precision.
    #[must_use]
    pub fn unit_fixed(decimals: usize, suffix: impl Into<String>) -> Self {
        Self::Unit {
            decimals: Some(decimals),
            suffix: suffix.into(),
        }
    }

    /// Creates an SI-prefixed tick formatter (e.g. `TickFormat::si(1, "Hz")` -> `"2.4 kHz"`).
    #[must_use]
    pub fn si(decimals: usize, unit: impl Into<String>) -> Self {
        Self::Si {
            decimals,
            unit: unit.into(),
        }
    }

    /// Creates a percentage tick formatter (`0.25` with `decimals = 1` -> `"25.0%"`).
    #[must_use]
    pub fn percent(decimals: usize) -> Self {
        Self::Percent { decimals }
    }

    /// Creates a `MM:SS` elapsed-seconds formatter.
    #[must_use]
    pub fn minutes_seconds() -> Self {
        Self::Time(TimeFormat::MinutesSeconds)
    }

    /// Creates an `HH:MM:SS` elapsed-seconds formatter.
    #[must_use]
    pub fn hours_minutes_seconds() -> Self {
        Self::Time(TimeFormat::HoursMinutesSeconds)
    }

    /// Creates a UTC timestamp formatter for `x` offsets in seconds relative to `base_unix_secs`.
    #[must_use]
    pub fn unix_offset(base_unix_secs: i64, show_date: bool) -> Self {
        Self::Time(TimeFormat::UnixOffset {
            base_unix_secs,
            show_date,
        })
    }

    /// Wraps a custom closure into a shareable [`TickFormat::Custom`].
    #[must_use]
    pub fn custom<F>(f: F) -> Self
    where
        F: Fn(f32) -> String + Send + Sync + 'static,
    {
        Self::Custom(Arc::new(f))
    }

    /// Returns `true` if this formatter is [`TickFormat::Auto`].
    #[must_use]
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }

    /// Formats a single axis tick or coordinate value as a human-readable string.
    #[must_use]
    pub fn format(&self, value: f32) -> String {
        if !value.is_finite() {
            return value.to_string();
        }
        match self {
            Self::Auto => format_adaptive_f32(value),
            Self::Fixed(d) => format_fixed_clean(f64::from(value), *d),
            Self::Scientific(d) => format_scientific_clean(f64::from(value), *d),
            Self::Unit { decimals, suffix } => {
                let num = match decimals {
                    Some(d) => format_fixed_clean(f64::from(value), *d),
                    None => format_adaptive_f32(value),
                };
                format!("{num}{suffix}")
            }
            Self::Si { decimals, unit } => format_si(value, *decimals, unit),
            Self::Percent { decimals } => {
                let num = format_fixed_clean(f64::from(value) * 100.0, *decimals);
                format!("{num}%")
            }
            Self::Time(tf) => tf.format(value),
            Self::Custom(f) => f(value),
        }
    }

    /// Formats an uncertainty / delta magnitude (`± y_err`) compatibly with this axis formatter.
    ///
    /// Relative time/date and custom affine closures avoid nonsensical clock/date formatting on
    /// uncertainty bars by displaying elapsed seconds (`"± 1.5 s"`) or adaptive numbers.
    #[must_use]
    pub(crate) fn format_delta(&self, delta: f32) -> String {
        match self {
            Self::Time(_) => format!("{} s", format_adaptive_f32(delta)),
            Self::Custom(_) => format_adaptive_f32(delta),
            other => other.format(delta),
        }
    }

    /// Estimates a conservative upper-bound character count for layout margin / label-offset sizing.
    #[must_use]
    pub(crate) fn estimated_max_chars(&self) -> usize {
        match self {
            Self::Auto => 5,
            Self::Fixed(d) => 5 + (*d).min(12),
            Self::Scientific(d) => 6 + (*d).min(12),
            Self::Unit { decimals, suffix } => {
                5 + decimals.unwrap_or(2).min(12) + suffix.chars().count()
            }
            Self::Si { decimals, unit } => 6 + (*decimals).min(12) + unit.chars().count(),
            Self::Percent { decimals } => 6 + (*decimals).min(12),
            Self::Time(TimeFormat::MinutesSeconds) => 6,
            Self::Time(TimeFormat::HoursMinutesSeconds) => 9,
            Self::Time(TimeFormat::UnixOffset {
                show_date: false, ..
            }) => 8,
            Self::Time(TimeFormat::UnixOffset {
                show_date: true, ..
            }) => 19,
            Self::Custom(f) => f(-123.45_f32).chars().count().clamp(4, 24),
        }
    }
}

/// Selects whether a 2D [`Series`] is bound to the left (primary) or right (secondary) Y axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum YAxis {
    /// Left (primary) Y axis (default).
    #[default]
    Primary,
    /// Right (secondary) Y axis.
    Secondary,
}

/// Computes the expected byte length (`width * height * 3`) of an RGB8 pixel buffer
/// without risking `u32` multiplication overflow.
///
/// Returns `None` if the multiplication overflows `usize`.
///
/// # Examples
///
/// ```
/// use cartesius::expected_rgb_len;
///
/// assert_eq!(expected_rgb_len(100, 50), Some(15_000));
/// assert_eq!(expected_rgb_len(u32::MAX, u32::MAX), None);
/// ```
#[must_use]
pub fn expected_rgb_len(width: u32, height: u32) -> Option<usize> {
    (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(3)
}

/// Computes the expected byte length (`width * height * 4`) of an RGBA8 pixel buffer
/// without risking `u32` multiplication overflow.
///
/// Returns `None` if the multiplication overflows `usize`.
///
/// # Examples
///
/// ```
/// use cartesius::expected_rgba_len;
///
/// assert_eq!(expected_rgba_len(100, 50), Some(20_000));
/// assert_eq!(expected_rgba_len(u32::MAX, u32::MAX), None);
/// ```
#[must_use]
pub fn expected_rgba_len(width: u32, height: u32) -> Option<usize> {
    (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(4)
}

/// Internal pixel storage for [`RawImage`], supporting both compact RGB8 and zero-copy GPU-ready
/// RGBA8 [`Bytes`] buffers.
#[derive(Clone, Debug, PartialEq, Eq)]
enum PixelBuffer {
    Rgb8(Vec<u8>),
    Rgba8(Bytes),
}

/// Converts a tightly packed RGB8 slice into a tightly packed RGBA8 [`Bytes`] buffer (alpha = 255).
#[must_use]
pub(crate) fn rgb8_slice_to_rgba8_bytes(rgb: &[u8]) -> Bytes {
    let pixel_count = rgb.len() / 3;
    let mut out = BytesMut::with_capacity(pixel_count * 4);
    for chunk in rgb.as_chunks::<3>().0 {
        out.put_u8(chunk[0]);
        out.put_u8(chunk[1]);
        out.put_u8(chunk[2]);
        out.put_u8(255);
    }
    out.freeze()
}

/// Controls how a [`RawImage`] scales to fit its tile area inside [`crate::MultiChart`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImageFit {
    /// Scales the image uniformly to fit completely within the tile while preserving aspect ratio (default).
    #[default]
    Contain,
    /// Stretches the image to fill the entire tile area without preserving aspect ratio.
    Fill,
    /// Scales the image uniformly to cover the entire tile, cropping overflow while preserving aspect ratio.
    Cover,
    /// Displays the image at its native pixel size unless it exceeds the tile, in which case it behaves like [`ImageFit::Contain`].
    ScaleDown,
}

/// A validated raw RGB8 or zero-copy RGBA8 image buffer displayed inside a [`crate::MultiChart`] tile.
///
/// Images constructed with [`RawImage::try_new`] store tightly packed `R, G, B` triples
/// (`width * height * 3` bytes) in row-major order. For high-frequency live updates (such as
/// animations or real-time renderers), [`RawImage::try_new_rgba`] and
/// [`RawImage::try_replace_rgba`] accept pre-packed RGBA8 [`Bytes`] buffers (`width * height * 4`
/// bytes) that are uploaded to `iced` and `wgpu` with **zero per-frame RGB→RGBA conversion copy**.
#[derive(Clone, Debug)]
pub struct RawImage {
    /// Optional caption drawn above the image.
    pub title: String,
    width: u32,
    height: u32,
    buffer: PixelBuffer,
    fit: ImageFit,
    padding: u16,
    box_select: bool,
    content_id: u64,
}

impl PartialEq for RawImage {
    fn eq(&self, other: &Self) -> bool {
        self.title == other.title
            && self.width == other.width
            && self.height == other.height
            && self.buffer == other.buffer
            && self.fit == other.fit
            && self.padding == other.padding
            && self.box_select == other.box_select
    }
}

impl Eq for RawImage {}

impl RawImage {
    /// Creates a new validated RGB8 image buffer.
    ///
    /// # Examples
    ///
    /// ```
    /// use cartesius::RawImage;
    ///
    /// let pixels = vec![128u8; 4 * 4 * 3];
    /// let img = RawImage::try_new("Gray 4x4", 4, 4, pixels).expect("valid RGB8 buffer");
    /// assert_eq!(img.width(), 4);
    /// assert_eq!(img.height(), 4);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::InvalidImageDimensions`] if `width == 0`, `height == 0`,
    /// or `width * height * 3` overflows `usize`.
    /// Returns [`CartesiusError::InvalidImageBuffer`] if `pixels.len() != width * height * 3`.
    pub fn try_new(
        title: impl Into<String>,
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    ) -> Result<Self, CartesiusError> {
        if width == 0 || height == 0 {
            return Err(CartesiusError::InvalidImageDimensions { width, height });
        }
        let expected = expected_rgb_len(width, height)
            .ok_or(CartesiusError::InvalidImageDimensions { width, height })?;
        if pixels.len() != expected {
            return Err(CartesiusError::InvalidImageBuffer {
                width,
                height,
                expected,
                actual: pixels.len(),
            });
        }
        Ok(Self {
            title: title.into(),
            width,
            height,
            buffer: PixelBuffer::Rgb8(pixels),
            fit: ImageFit::Contain,
            padding: 6,
            box_select: false,
            content_id: next_image_content_id(),
        })
    }

    /// Creates a new validated zero-copy RGBA8 image buffer backed by [`Bytes`].
    ///
    /// Unlike [`Self::try_new`], the RGBA8 buffer is passed directly into `iced`'s GPU texture
    /// handle via O(1) reference-counted [`Bytes::clone`] without allocating or converting RGB→RGBA.
    ///
    /// # Examples
    ///
    /// ```
    /// use bytes::Bytes;
    /// use cartesius::RawImage;
    ///
    /// let rgba = Bytes::from(vec![255u8; 4 * 4 * 4]);
    /// let img = RawImage::try_new_rgba("White 4x4", 4, 4, rgba).expect("valid RGBA8 buffer");
    /// assert!(img.is_rgba());
    /// assert_eq!(img.width(), 4);
    /// assert_eq!(img.height(), 4);
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::InvalidImageDimensions`] if `width == 0`, `height == 0`,
    /// or `width * height * 4` overflows `usize`.
    /// Returns [`CartesiusError::InvalidImageBuffer`] if `pixels.len() != width * height * 4`.
    pub fn try_new_rgba(
        title: impl Into<String>,
        width: u32,
        height: u32,
        pixels: impl Into<Bytes>,
    ) -> Result<Self, CartesiusError> {
        if width == 0 || height == 0 {
            return Err(CartesiusError::InvalidImageDimensions { width, height });
        }
        let expected = expected_rgba_len(width, height)
            .ok_or(CartesiusError::InvalidImageDimensions { width, height })?;
        let bytes = pixels.into();
        if bytes.len() != expected {
            return Err(CartesiusError::InvalidImageBuffer {
                width,
                height,
                expected,
                actual: bytes.len(),
            });
        }
        Ok(Self {
            title: title.into(),
            width,
            height,
            buffer: PixelBuffer::Rgba8(bytes),
            fit: ImageFit::Contain,
            padding: 6,
            box_select: false,
            content_id: next_image_content_id(),
        })
    }

    /// Sets how the image scales within its tile area (defaults to [`ImageFit::Contain`]).
    #[must_use]
    pub fn with_fit(mut self, fit: ImageFit) -> Self {
        self.fit = fit;
        self
    }

    /// Returns the configured [`ImageFit`] scaling mode.
    #[must_use]
    pub fn fit(&self) -> ImageFit {
        self.fit
    }

    /// Sets the inner padding in logical pixels around this image tile (defaults to `6`).
    ///
    /// Pass `0` for edge-to-edge rendering (e.g. full-bleed pixel buffers or interactive canvases).
    #[must_use]
    pub fn with_padding(mut self, padding: u16) -> Self {
        self.padding = padding;
        self
    }

    /// Returns the configured inner padding in logical pixels.
    #[must_use]
    pub fn padding(&self) -> u16 {
        self.padding
    }

    /// Enables or disables interactive left-drag box selection when rendered via
    /// [`crate::MultiChart::to_element_with_image_events`] (defaults to `false`).
    ///
    /// When enabled, dragging with the left mouse button draws a selection rectangle over the
    /// image without re-uploading the GPU texture and emits [`crate::ImageEvent::BoxSelect`] on
    /// release (or [`crate::ImageEvent::Click`] if the pointer moved less than the drag threshold).
    #[must_use]
    pub fn with_box_select(mut self, enabled: bool) -> Self {
        self.box_select = enabled;
        self
    }

    /// Returns whether interactive left-drag box selection is enabled for this image.
    #[must_use]
    pub fn box_select(&self) -> bool {
        self.box_select
    }

    /// Returns the image width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Returns the image height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Returns the underlying pixel slice (`width * height * 3` bytes for RGB8 images, or
    /// `width * height * 4` bytes when [`Self::is_rgba`] is `true`).
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        match &self.buffer {
            PixelBuffer::Rgb8(rgb) => rgb.as_slice(),
            PixelBuffer::Rgba8(rgba) => rgba.as_ref(),
        }
    }

    /// Returns `true` if this image stores a zero-copy RGBA8 [`Bytes`] buffer rather than RGB8.
    #[must_use]
    pub fn is_rgba(&self) -> bool {
        matches!(self.buffer, PixelBuffer::Rgba8(_))
    }

    /// Returns a reference to the backing RGBA8 [`Bytes`] buffer if this image is stored as RGBA8.
    #[must_use]
    pub fn rgba_bytes(&self) -> Option<&Bytes> {
        match &self.buffer {
            PixelBuffer::Rgba8(rgba) => Some(rgba),
            PixelBuffer::Rgb8(_) => None,
        }
    }

    /// Returns an RGBA8 [`Bytes`] buffer ready for GPU upload.
    ///
    /// For RGBA8 images this is an O(1) zero-copy [`Bytes::clone`]; for RGB8 images it converts
    /// each RGB triple into opaque RGBA (`alpha = 255`).
    #[must_use]
    pub fn to_rgba_bytes(&self) -> Bytes {
        match &self.buffer {
            PixelBuffer::Rgba8(rgba) => rgba.clone(),
            PixelBuffer::Rgb8(rgb) => rgb8_slice_to_rgba8_bytes(rgb),
        }
    }

    /// Returns an RGB8 view of this image (`Cow::Borrowed` for RGB8 images, or strips the alpha
    /// channel into an owned `Vec<u8>` for RGBA8 images).
    #[must_use]
    pub fn to_rgb_bytes(&self) -> Cow<'_, [u8]> {
        match &self.buffer {
            PixelBuffer::Rgb8(rgb) => Cow::Borrowed(rgb.as_slice()),
            PixelBuffer::Rgba8(rgba) => {
                let mut rgb = Vec::with_capacity((rgba.len() / 4) * 3);
                for &[r, g, b, _] in rgba.as_chunks::<4>().0 {
                    rgb.extend_from_slice(&[r, g, b]);
                }
                Cow::Owned(rgb)
            }
        }
    }

    /// Returns the monotonic content identifier used for ABA-safe GPU texture caching.
    #[must_use]
    pub(crate) fn content_id(&self) -> u64 {
        self.content_id
    }

    /// Replaces the pixel buffer with validated RGB8 data matching the current dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::InvalidImageDimensions`] on overflow or
    /// [`CartesiusError::InvalidImageBuffer`] if `new_pixels.len()` does not match
    /// `width * height * 3`.
    pub fn set_pixels(&mut self, new_pixels: Vec<u8>) -> Result<(), CartesiusError> {
        let expected = expected_rgb_len(self.width, self.height).ok_or(
            CartesiusError::InvalidImageDimensions {
                width: self.width,
                height: self.height,
            },
        )?;
        if new_pixels.len() != expected {
            return Err(CartesiusError::InvalidImageBuffer {
                width: self.width,
                height: self.height,
                expected,
                actual: new_pixels.len(),
            });
        }
        self.buffer = PixelBuffer::Rgb8(new_pixels);
        self.content_id = next_image_content_id();
        Ok(())
    }

    /// Replaces the pixel buffer with validated zero-copy RGBA8 data matching the current dimensions.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::InvalidImageDimensions`] on overflow or
    /// [`CartesiusError::InvalidImageBuffer`] if `new_pixels.len()` does not match
    /// `width * height * 4`.
    pub fn set_rgba_pixels(&mut self, new_pixels: impl Into<Bytes>) -> Result<(), CartesiusError> {
        let expected = expected_rgba_len(self.width, self.height).ok_or(
            CartesiusError::InvalidImageDimensions {
                width: self.width,
                height: self.height,
            },
        )?;
        let bytes = new_pixels.into();
        if bytes.len() != expected {
            return Err(CartesiusError::InvalidImageBuffer {
                width: self.width,
                height: self.height,
                expected,
                actual: bytes.len(),
            });
        }
        self.buffer = PixelBuffer::Rgba8(bytes);
        self.content_id = next_image_content_id();
        Ok(())
    }

    /// Atomically replaces the image dimensions and RGB8 pixel buffer after validating both.
    ///
    /// Unlike [`Self::set_pixels`], this method supports resizing the underlying buffer (for
    /// example after a viewport resize) while preserving the title and display options
    /// (`fit`, `padding`, `box_select`).
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::InvalidImageDimensions`] if `width == 0`, `height == 0`, or
    /// `width * height * 3` overflows `usize`.
    /// Returns [`CartesiusError::InvalidImageBuffer`] if `new_pixels.len() != width * height * 3`.
    pub fn try_replace(
        &mut self,
        width: u32,
        height: u32,
        new_pixels: Vec<u8>,
    ) -> Result<(), CartesiusError> {
        if width == 0 || height == 0 {
            return Err(CartesiusError::InvalidImageDimensions { width, height });
        }
        let expected = expected_rgb_len(width, height)
            .ok_or(CartesiusError::InvalidImageDimensions { width, height })?;
        if new_pixels.len() != expected {
            return Err(CartesiusError::InvalidImageBuffer {
                width,
                height,
                expected,
                actual: new_pixels.len(),
            });
        }
        self.width = width;
        self.height = height;
        self.buffer = PixelBuffer::Rgb8(new_pixels);
        self.content_id = next_image_content_id();
        Ok(())
    }

    /// Atomically replaces the image dimensions and zero-copy RGBA8 pixel buffer after validating both.
    ///
    /// Preserves the title and display options (`fit`, `padding`, `box_select`) while allowing
    /// direct zero-copy GPU uploads.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::InvalidImageDimensions`] if `width == 0`, `height == 0`, or
    /// `width * height * 4` overflows `usize`.
    /// Returns [`CartesiusError::InvalidImageBuffer`] if `new_pixels.len() != width * height * 4`.
    pub fn try_replace_rgba(
        &mut self,
        width: u32,
        height: u32,
        new_pixels: impl Into<Bytes>,
    ) -> Result<(), CartesiusError> {
        if width == 0 || height == 0 {
            return Err(CartesiusError::InvalidImageDimensions { width, height });
        }
        let expected = expected_rgba_len(width, height)
            .ok_or(CartesiusError::InvalidImageDimensions { width, height })?;
        let bytes = new_pixels.into();
        if bytes.len() != expected {
            return Err(CartesiusError::InvalidImageBuffer {
                width,
                height,
                expected,
                actual: bytes.len(),
            });
        }
        self.width = width;
        self.height = height;
        self.buffer = PixelBuffer::Rgba8(bytes);
        self.content_id = next_image_content_id();
        Ok(())
    }

    /// Returns the `[r, g, b]` color at integer pixel coordinates `(px, py)` regardless of storage format.
    #[must_use]
    pub(crate) fn pixel_rgb(&self, px: usize, py: usize) -> Option<[u8; 3]> {
        let w = self.width as usize;
        let h = self.height as usize;
        if px >= w || py >= h {
            return None;
        }
        let pixel_idx = py.checked_mul(w)?.checked_add(px)?;
        match &self.buffer {
            PixelBuffer::Rgb8(rgb) => {
                let idx = pixel_idx.checked_mul(3)?;
                if idx + 2 < rgb.len() {
                    Some([rgb[idx], rgb[idx + 1], rgb[idx + 2]])
                } else {
                    None
                }
            }
            PixelBuffer::Rgba8(rgba) => {
                let idx = pixel_idx.checked_mul(4)?;
                if idx + 2 < rgba.len() {
                    Some([rgba[idx], rgba[idx + 1], rgba[idx + 2]])
                } else {
                    None
                }
            }
        }
    }

    /// Nearest-pixel RGB sample at normalized UV coordinates `(u, v)` in `0.0..=1.0`.
    #[must_use]
    pub(crate) fn sample_rgb(&self, u: f32, v: f32) -> [u8; 3] {
        if self.width == 0 || self.height == 0 {
            return [128, 128, 128];
        }
        let u = if u.is_finite() { u.clamp(0.0, 1.0) } else { 0.0 };
        let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
        let px = ((u * (self.width - 1) as f32).round() as usize).min(self.width as usize - 1);
        let py = ((v * (self.height - 1) as f32).round() as usize).min(self.height as usize - 1);
        self.pixel_rgb(px, py).unwrap_or([128, 128, 128])
    }
}

/// Data for a single sample in a 2D plot.
///
/// Can be constructed ergonomically via [`PointData::new`] with optional builder overrides
/// ([`PointData::with_color`], [`PointData::with_radius`], [`PointData::with_y_err`]), or
/// converted directly from `(f32, f32)` tuples via `From<(f32, f32)>`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointData {
    /// Horizontal coordinate.
    pub x: f32,
    /// Vertical coordinate.
    pub y: f32,
    /// Optional per-point RGB color override (used by scatter markers and error bars).
    pub color: Option<[u8; 3]>,
    /// Optional per-point marker radius override in pixels (used by scatter series).
    pub radius: Option<u32>,
    /// Optional symmetric vertical uncertainty (`y ± y_err`) rendered as a vertical error bar.
    ///
    /// Non-finite or non-positive values (`<= 0.0`) are ignored during bounds computation,
    /// rendering, and tooltip display.
    pub y_err: Option<f32>,
}

impl PointData {
    /// Creates a new 2D point without per-point style overrides or error bars.
    #[must_use]
    pub fn new(x: f32, y: f32) -> Self {
        Self {
            x,
            y,
            color: None,
            radius: None,
            y_err: None,
        }
    }

    /// Sets an RGB color override for this point.
    #[must_use]
    pub fn with_color(mut self, r: u8, g: u8, b: u8) -> Self {
        self.color = Some([r, g, b]);
        self
    }

    /// Sets a marker radius override (in pixels) for this point.
    #[must_use]
    pub fn with_radius(mut self, radius: u32) -> Self {
        self.radius = Some(radius);
        self
    }

    /// Sets the symmetric vertical uncertainty (`y ± err`) rendered as a vertical error bar.
    #[must_use]
    pub fn with_y_err(mut self, err: f32) -> Self {
        self.y_err = Some(err);
        self
    }
}

impl From<(f32, f32)> for PointData {
    fn from((x, y): (f32, f32)) -> Self {
        Self::new(x, y)
    }
}

/// Data for a single point in a 3D plot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Point3D {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
    /// Z coordinate.
    pub z: f32,
    /// Optional per-point RGB color override (used by 3D scatter series).
    pub color: Option<[u8; 3]>,
    /// Optional per-point marker radius override in pixels (used by 3D scatter series).
    pub radius: Option<u32>,
}

impl Point3D {
    /// Creates a new 3D point without per-point style overrides.
    #[must_use]
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self {
            x,
            y,
            z,
            color: None,
            radius: None,
        }
    }

    /// Sets an RGB color override for this point.
    #[must_use]
    pub fn with_color(mut self, r: u8, g: u8, b: u8) -> Self {
        self.color = Some([r, g, b]);
        self
    }

    /// Sets a marker radius override (in pixels) for this point.
    #[must_use]
    pub fn with_radius(mut self, radius: u32) -> Self {
        self.radius = Some(radius);
        self
    }
}

impl From<(f32, f32, f32)> for Point3D {
    fn from((x, y, z): (f32, f32, f32)) -> Self {
        Self::new(x, y, z)
    }
}

/// Placement of the series legend box inside a 2D or 3D chart.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LegendPosition {
    /// Upper-left corner of the plot area.
    UpperLeft,
    /// Upper-right corner of the plot area (default).
    #[default]
    UpperRight,
    /// Lower-left corner of the plot area.
    LowerLeft,
    /// Lower-right corner of the plot area.
    LowerRight,
    /// Hide the legend completely, even when series have non-empty labels.
    Hidden,
}

/// Perceptual, diverging, and scientific color maps for scalar fields ([`Heatmap2D`] and [`Surface3D`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorMap {
    /// Perceptually uniform dark-purple → teal → yellow palette (default).
    #[default]
    Viridis,
    /// Perceptually uniform indigo → magenta → bright-yellow palette.
    Plasma,
    /// Perceptually uniform black → deep-violet → fiery-orange → bright-yellow palette
    /// (ideal for spectrograms, intensity maps, and power spectral densities).
    Inferno,
    /// Colorblind-safe perceptually uniform navy → slate-olive → bright-yellow palette.
    Cividis,
    /// Diverging scientific blue → neutral light-gray (`t = 0.5`) → crimson-red palette
    /// (ideal for zero-centered residuals, wave amplitudes, electric potentials, and correlations).
    Coolwarm,
    /// High-contrast blue → cyan → green → yellow → red scientific palette.
    Turbo,
    /// Monochrome dark → bright luminance ramp.
    Grayscale,
}

impl ColorMap {
    /// Returns the ordered RGB control stops defining this colormap across `t ∈ [0.0, 1.0]`.
    #[must_use]
    pub(crate) const fn stops(self) -> &'static [[u8; 3]] {
        match self {
            Self::Viridis => &[
                [68, 1, 84],
                [59, 82, 139],
                [33, 145, 140],
                [94, 201, 98],
                [253, 231, 37],
            ],
            Self::Plasma => &[
                [13, 8, 135],
                [126, 3, 168],
                [204, 71, 120],
                [248, 149, 64],
                [240, 249, 33],
            ],
            Self::Inferno => &[
                [0, 0, 4],
                [87, 16, 110],
                [188, 55, 84],
                [249, 142, 9],
                [252, 255, 164],
            ],
            Self::Cividis => &[
                [0, 32, 77],
                [65, 77, 107],
                [124, 123, 120],
                [188, 175, 111],
                [253, 234, 69],
            ],
            Self::Coolwarm => &[
                [59, 76, 192],
                [124, 159, 249],
                [221, 221, 221],
                [244, 154, 123],
                [180, 4, 38],
            ],
            Self::Turbo => &[
                [48, 18, 59],
                [40, 188, 235],
                [164, 252, 60],
                [251, 126, 33],
                [122, 4, 3],
            ],
            Self::Grayscale => &[[20, 20, 20], [135, 135, 135], [245, 245, 245]],
        }
    }

    /// Samples an `[r, g, b]` color along this colormap for a normalized scalar `t ∈ [0.0, 1.0]`.
    ///
    /// Non-finite inputs map to `0.0`; out-of-range inputs are clamped to `0.0..=1.0`.
    #[must_use]
    pub fn sample(self, t: f32) -> [u8; 3] {
        let t = if t.is_finite() {
            t.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let stops = self.stops();

        let last = stops.len() - 1;
        let scaled = t * last as f32;
        let idx = (scaled.floor() as usize).min(last.saturating_sub(1));
        let frac = (scaled - idx as f32).clamp(0.0, 1.0);
        let a = stops[idx];
        let b = stops[idx + 1];
        let lerp = |c0: u8, c1: u8| -> u8 {
            (f32::from(c0) + (f32::from(c1) - f32::from(c0)) * frac).round() as u8
        };
        [lerp(a[0], b[0]), lerp(a[1], b[1]), lerp(a[2], b[2])]
    }
}

/// Configuration for a vertical numerical color scale bar rendered beside a 2D [`Heatmap2D`]
/// (on [`SingleChart`]) or a 3D [`Surface3D`] (on [`Chart3D`]).
///
/// # Examples
///
/// ```
/// use cartesius::{Colorbar, TickFormat};
///
/// let cb = Colorbar::labeled("Power")
///     .with_tick_format(TickFormat::unit_fixed(0, " dB"))
///     .with_ticks(6);
/// assert_eq!(cb.label.as_deref(), Some("Power"));
/// assert_eq!(cb.ticks(), Some(6));
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Colorbar {
    /// Optional description label drawn rotated alongside the colorbar.
    pub label: Option<String>,
    tick_format: TickFormat,
    ticks: Option<usize>,
}

impl Colorbar {
    /// Creates a new colorbar configuration with no label and automatic tick formatting.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a new colorbar configuration with the given axis description `label`.
    #[must_use]
    pub fn labeled(label: impl Into<String>) -> Self {
        Self {
            label: Some(label.into()),
            ..Self::default()
        }
    }

    /// Sets the rotated description label displayed beside the colorbar.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    /// Sets the [`TickFormat`] used to format scalar Z ticks along the colorbar.
    #[must_use]
    pub fn with_tick_format(mut self, format: TickFormat) -> Self {
        self.tick_format = format;
        self
    }

    /// Updates the colorbar [`TickFormat`] in place.
    pub fn set_tick_format(&mut self, format: TickFormat) {
        self.tick_format = format;
    }

    /// Returns the configured [`TickFormat`] for this colorbar.
    #[must_use]
    pub fn tick_format(&self) -> &TickFormat {
        &self.tick_format
    }

    /// Sets the target number of major tick labels drawn along the colorbar (clamped to `>= 2` at render time).
    #[must_use]
    pub fn with_ticks(mut self, count: usize) -> Self {
        self.ticks = Some(count);
        self
    }

    /// Returns the target number of tick labels along the colorbar, if explicitly set.
    #[must_use]
    pub fn ticks(&self) -> Option<usize> {
        self.ticks
    }
}

/// Internal specification of iso-contour levels for a [`Heatmap2D`].
#[derive(Clone, Debug, Default, PartialEq)]
enum ContourSpec {
    /// No contour lines (default).
    #[default]
    None,
    /// `count` evenly spaced interior iso-levels across the resolved Z range.
    Auto(usize),
    /// Explicit scalar Z iso-levels.
    Levels(Vec<f32>),
}

/// A regular 2D scalar field `z(x, y)` rendered as a color-mapped heatmap inside a [`SingleChart`],
/// with optional bilinear interpolation, logarithmic color scaling, Marching-Squares iso-contour
/// lines, `(x, y, z)` hover tooltips, and a vertical [`Colorbar`].
///
/// Cells are stored in row-major order (`z_values[iy * nx + ix]`), where `ix ∈ 0..nx` spans
/// `x_range.0..x_range.1` left-to-right and `iy ∈ 0..ny` spans `y_range.0..y_range.1`
/// bottom-to-top (standard Cartesian `+Y` upward). Call [`Heatmap2D::flip_y`] if your input matrix
/// is ordered top-to-bottom like image scanlines.
///
/// Non-finite values (`NaN`, `±∞`, or `<= 0.0` when [`Heatmap2D::log_z`] is enabled) are treated
/// as masked cells and rendered transparently.
///
/// # Examples
///
/// ```
/// use cartesius::{ColorMap, Heatmap2D, SingleChart, TickFormat};
///
/// let hm = Heatmap2D::from_fn((-2.0, 2.0), (-2.0, 2.0), 64, 64, |x, y| {
///     (-0.5 * (x * x + y * y)).exp()
/// })
/// .with_colormap(ColorMap::Inferno)
/// .with_interpolate(true)
/// .with_contours(6);
///
/// let chart = SingleChart::new("Gaussian Beam Profile")
///     .with_heatmap(hm)
///     .x_label("X (mm)")
///     .y_label("Y (mm)")
///     .z_label("Normalized Intensity")
///     .with_z_tick_format(TickFormat::fixed(2));
/// assert!(chart.has_colorbar());
/// ```
#[derive(Clone, Debug)]
pub struct Heatmap2D {
    /// Optional label shown as the header of the 2D hover tooltip when inspecting heatmap cells.
    pub label: String,
    x_range: (f32, f32),
    y_range: (f32, f32),
    nx: usize,
    ny: usize,
    z_values: Vec<f32>,
    colormap: ColorMap,
    z_min: Option<f32>,
    z_max: Option<f32>,
    log_z: bool,
    interpolate: bool,
    alpha: f64,
    contours: ContourSpec,
    contour_color: Option<[u8; 3]>,
    contour_alpha: f64,
    heatmap_id: u64,
}

impl PartialEq for Heatmap2D {
    fn eq(&self, other: &Self) -> bool {
        self.label == other.label
            && self.x_range == other.x_range
            && self.y_range == other.y_range
            && self.nx == other.nx
            && self.ny == other.ny
            && self.z_values == other.z_values
            && self.colormap == other.colormap
            && self.z_min == other.z_min
            && self.z_max == other.z_max
            && self.log_z == other.log_z
            && self.interpolate == other.interpolate
            && self.alpha == other.alpha
            && self.contours == other.contours
            && self.contour_color == other.contour_color
            && self.contour_alpha == other.contour_alpha
    }
}

impl Heatmap2D {
    /// Samples an analytical function `z = f(x, y)` at `nx × ny` cell centers spanning
    /// `x_range = (x_min, x_max)` and `y_range = (y_min, y_max)`.
    ///
    /// If `nx == 0`, `ny == 0`, or either range is non-finite or inverted (`min >= max`), returns
    /// an inert empty `Heatmap2D` instead of panicking.
    #[must_use]
    pub fn from_fn(
        x_range: (f32, f32),
        y_range: (f32, f32),
        nx: usize,
        ny: usize,
        f: impl Fn(f32, f32) -> f32,
    ) -> Self {
        let valid_ranges = x_range.0.is_finite()
            && x_range.1.is_finite()
            && x_range.0 < x_range.1
            && y_range.0.is_finite()
            && y_range.1.is_finite()
            && y_range.0 < y_range.1;
        let Some(total) = nx.checked_mul(ny).filter(|&n| n > 0 && valid_ranges) else {
            return Self {
                label: String::new(),
                x_range: (0.0, 1.0),
                y_range: (0.0, 1.0),
                nx: 0,
                ny: 0,
                z_values: Vec::new(),
                colormap: ColorMap::default(),
                z_min: None,
                z_max: None,
                log_z: false,
                interpolate: false,
                alpha: 1.0,
                contours: ContourSpec::None,
                contour_color: None,
                contour_alpha: 0.55,
                heatmap_id: next_heatmap_id(),
            };
        };

        let dx = (x_range.1 - x_range.0) / nx as f32;
        let dy = (y_range.1 - y_range.0) / ny as f32;
        let mut z_values = Vec::with_capacity(total);
        for iy in 0..ny {
            let y = y_range.0 + (iy as f32 + 0.5) * dy;
            for ix in 0..nx {
                let x = x_range.0 + (ix as f32 + 0.5) * dx;
                z_values.push(f(x, y));
            }
        }

        Self {
            label: String::new(),
            x_range,
            y_range,
            nx,
            ny,
            z_values,
            colormap: ColorMap::default(),
            z_min: None,
            z_max: None,
            log_z: false,
            interpolate: false,
            alpha: 1.0,
            contours: ContourSpec::None,
            contour_color: None,
            contour_alpha: 0.55,
            heatmap_id: next_heatmap_id(),
        }
    }

    /// Creates a validated [`Heatmap2D`] from explicit domain bounds and a row-major `z_values`
    /// vector of length `nx * ny` (`z_values[iy * nx + ix]`, bottom-to-top).
    ///
    /// # Errors
    ///
    /// - Returns [`CartesiusError::InvalidAxisRange`] if `x_range` or `y_range` is non-finite or `min >= max`.
    /// - Returns [`CartesiusError::InvalidGridData`] if `nx == 0`, `ny == 0`, `nx * ny` overflows,
    ///   or `z_values.len() != nx * ny`.
    pub fn try_from_grid(
        x_range: (f32, f32),
        y_range: (f32, f32),
        nx: usize,
        ny: usize,
        z_values: Vec<f32>,
    ) -> Result<Self, CartesiusError> {
        validate_axis_range(x_range.0, x_range.1, false)?;
        validate_axis_range(y_range.0, y_range.1, false)?;
        if nx == 0 || ny == 0 {
            return Err(CartesiusError::InvalidGridData {
                nx,
                ny,
                expected: 0,
                actual: z_values.len(),
            });
        }
        let expected = nx.checked_mul(ny).ok_or(CartesiusError::InvalidGridData {
            nx,
            ny,
            expected: 0,
            actual: z_values.len(),
        })?;
        if z_values.len() != expected {
            return Err(CartesiusError::InvalidGridData {
                nx,
                ny,
                expected,
                actual: z_values.len(),
            });
        }

        Ok(Self {
            label: String::new(),
            x_range,
            y_range,
            nx,
            ny,
            z_values,
            colormap: ColorMap::default(),
            z_min: None,
            z_max: None,
            log_z: false,
            interpolate: false,
            alpha: 1.0,
            contours: ContourSpec::None,
            contour_color: None,
            contour_alpha: 0.55,
            heatmap_id: next_heatmap_id(),
        })
    }

    /// Reverses the vertical row order (`iy`) in place so top-to-bottom matrix rows (such as
    /// conventional matrix/image indexing where row `0` is at the top) map to Cartesian
    /// bottom-to-top coordinates.
    #[must_use]
    pub fn flip_y(mut self) -> Self {
        if self.nx > 0 && self.ny > 1 && self.z_values.len() == self.nx * self.ny {
            for top in 0..(self.ny / 2) {
                let bot = self.ny - 1 - top;
                let (head, tail) = self.z_values.split_at_mut(bot * self.nx);
                let top_row = &mut head[top * self.nx..(top + 1) * self.nx];
                let bot_row = &mut tail[..self.nx];
                top_row.swap_with_slice(bot_row);
            }
            self.heatmap_id = next_heatmap_id();
        }
        self
    }

    /// Sets an optional tooltip header label for this heatmap.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    /// Sets the [`ColorMap`] used to color scalar values.
    #[must_use]
    pub fn with_colormap(mut self, colormap: ColorMap) -> Self {
        self.colormap = colormap;
        self.heatmap_id = next_heatmap_id();
        self
    }

    /// Updates the [`ColorMap`] in place and invalidates cached GPU texture contents.
    pub fn set_colormap(&mut self, colormap: ColorMap) {
        if self.colormap != colormap {
            self.colormap = colormap;
            self.heatmap_id = next_heatmap_id();
        }
    }

    /// Enables (`true`) or disables (`false`, default) smooth bilinear interpolation between
    /// adjacent cell centers.
    ///
    /// Leave `false` for discrete binned histograms or correlation matrices where crisp cell
    /// boundaries are desired; set `true` for continuous physical fields and spectrograms.
    #[must_use]
    pub fn with_interpolate(mut self, interpolate: bool) -> Self {
        self.interpolate = interpolate;
        self
    }

    /// Updates bilinear interpolation mode in place.
    pub fn set_interpolate(&mut self, interpolate: bool) {
        self.interpolate = interpolate;
    }

    /// Sets the heatmap opacity clamped to `0.05..=1.0` (defaults to `1.0`).
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = if alpha.is_finite() {
            alpha.clamp(0.05, 1.0)
        } else {
            1.0
        };
        self.heatmap_id = next_heatmap_id();
        self
    }

    /// Enables or disables logarithmic (`log10`) color normalization across `[z_min, z_max]`.
    ///
    /// When enabled, non-positive values (`z <= 0.0`) are treated as masked/transparent.
    #[must_use]
    pub fn with_log_z(mut self, enabled: bool) -> Self {
        self.log_z = enabled;
        self.heatmap_id = next_heatmap_id();
        self
    }

    /// Sets a validated manual scalar color range `[min, max]`.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::InvalidAxisRange`] if `min >= max` or non-finite, or
    /// [`CartesiusError::InvalidLogAxisRange`] when [`Self::log_z`] is enabled and `min <= 0.0`.
    pub fn try_with_z_range(mut self, min: f32, max: f32) -> Result<Self, CartesiusError> {
        validate_axis_range(min, max, self.log_z)?;
        self.z_min = Some(min);
        self.z_max = Some(max);
        self.heatmap_id = next_heatmap_id();
        Ok(self)
    }

    /// Sets a manual scalar color range `[min, max]` when valid (`min < max` and finite, plus
    /// `min > 0.0` if `log_z` is enabled), ignoring malformed bounds without panicking.
    #[must_use]
    pub fn with_z_range(mut self, min: f32, max: f32) -> Self {
        if validate_axis_range(min, max, self.log_z).is_ok() {
            self.z_min = Some(min);
            self.z_max = Some(max);
            self.heatmap_id = next_heatmap_id();
        }
        self
    }

    /// Clears any manual Z color bounds so color scaling adapts automatically to finite data extrema.
    pub fn clear_z_range(&mut self) {
        self.z_min = None;
        self.z_max = None;
        self.heatmap_id = next_heatmap_id();
    }

    /// Configures `levels` evenly spaced Marching-Squares iso-contour lines over the heatmap
    /// (`0` disables contour lines).
    #[must_use]
    pub fn with_contours(mut self, levels: usize) -> Self {
        self.contours = if levels == 0 {
            ContourSpec::None
        } else {
            ContourSpec::Auto(levels.min(64))
        };
        self
    }

    /// Updates the automatic Marching-Squares iso-contour count in place (`0` disables contours).
    pub fn set_contours(&mut self, levels: usize) {
        self.contours = if levels == 0 {
            ContourSpec::None
        } else {
            ContourSpec::Auto(levels.min(64))
        };
    }

    /// Configures explicit scalar Z values at which Marching-Squares iso-contour lines are drawn.
    #[must_use]
    pub fn with_contour_levels(mut self, levels: impl Into<Vec<f32>>) -> Self {
        let filtered: Vec<f32> = levels
            .into()
            .into_iter()
            .filter(|v| v.is_finite())
            .collect();
        self.contours = if filtered.is_empty() {
            ContourSpec::None
        } else {
            ContourSpec::Levels(filtered)
        };
        self
    }

    /// Overrides the RGB stroke color of iso-contour lines (`None` uses the active theme's foreground).
    #[must_use]
    pub fn with_contour_color(mut self, rgb: [u8; 3]) -> Self {
        self.contour_color = Some(rgb);
        self
    }

    /// Sets the stroke opacity (`0.05..=1.0`) of iso-contour lines (defaults to `0.55`).
    #[must_use]
    pub fn with_contour_alpha(mut self, alpha: f64) -> Self {
        self.contour_alpha = if alpha.is_finite() {
            alpha.clamp(0.05, 1.0)
        } else {
            0.55
        };
        self
    }

    /// Replaces all scalar Z values in place while keeping dimensions and options unchanged.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::InvalidGridData`] if `new_values.len() != self.nx * self.ny` or
    /// the heatmap is empty.
    pub fn set_z_values(&mut self, new_values: Vec<f32>) -> Result<(), CartesiusError> {
        let expected = self.nx.saturating_mul(self.ny);
        if expected == 0 || new_values.len() != expected {
            return Err(CartesiusError::InvalidGridData {
                nx: self.nx,
                ny: self.ny,
                expected,
                actual: new_values.len(),
            });
        }
        self.z_values = new_values;
        self.heatmap_id = next_heatmap_id();
        Ok(())
    }

    /// Shifts all existing columns one slot to the left, appends `column_y_values` (of length `ny`)
    /// as the rightmost column, and updates `x_range` to `new_x_range` with zero heap allocation.
    ///
    /// Ideal for real-time scrolling waterfall spectrograms.
    ///
    /// # Errors
    ///
    /// - Returns [`CartesiusError::InvalidAxisRange`] if `new_x_range` is non-finite or `min >= max`.
    /// - Returns [`CartesiusError::InvalidGridData`] if the heatmap is empty or `column_y_values.len() != ny`.
    pub fn push_column(
        &mut self,
        column_y_values: &[f32],
        new_x_range: (f32, f32),
    ) -> Result<(), CartesiusError> {
        validate_axis_range(new_x_range.0, new_x_range.1, false)?;
        if self.nx == 0 || self.ny == 0 || column_y_values.len() != self.ny {
            return Err(CartesiusError::InvalidGridData {
                nx: 1,
                ny: self.ny,
                expected: self.ny,
                actual: column_y_values.len(),
            });
        }
        for (iy, &val) in column_y_values.iter().enumerate() {
            let row_start = iy * self.nx;
            if self.nx > 1 {
                self.z_values
                    .copy_within((row_start + 1)..(row_start + self.nx), row_start);
            }
            self.z_values[row_start + self.nx - 1] = val;
        }
        self.x_range = new_x_range;
        self.heatmap_id = next_heatmap_id();
        Ok(())
    }

    /// Returns `true` if this heatmap has non-empty dimensions and backing values.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nx == 0 || self.ny == 0 || self.z_values.len() < self.nx.saturating_mul(self.ny)
    }

    /// Returns the horizontal domain `(x_min, x_max)` covered by this heatmap.
    #[must_use]
    pub const fn x_range(&self) -> (f32, f32) {
        self.x_range
    }

    /// Returns the vertical domain `(y_min, y_max)` covered by this heatmap.
    #[must_use]
    pub const fn y_range(&self) -> (f32, f32) {
        self.y_range
    }

    /// Returns the horizontal cell count `nx`.
    #[must_use]
    pub const fn nx(&self) -> usize {
        self.nx
    }

    /// Returns the vertical cell count `ny`.
    #[must_use]
    pub const fn ny(&self) -> usize {
        self.ny
    }

    /// Returns the row-major scalar Z values (`z[iy * nx + ix]`).
    #[must_use]
    pub fn z_values(&self) -> &[f32] {
        &self.z_values
    }

    /// Returns the active [`ColorMap`].
    #[must_use]
    pub const fn colormap(&self) -> ColorMap {
        self.colormap
    }

    /// Returns whether bilinear cell interpolation is enabled.
    #[must_use]
    pub const fn interpolate(&self) -> bool {
        self.interpolate
    }

    /// Returns the heatmap opacity (`0.05..=1.0`).
    #[must_use]
    pub const fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Returns whether logarithmic (`log10`) Z color scaling is enabled.
    #[must_use]
    pub const fn log_z(&self) -> bool {
        self.log_z
    }

    /// Returns the explicitly configured `(z_min, z_max)` bounds if both are set.
    #[must_use]
    pub const fn z_range(&self) -> Option<(f32, f32)> {
        match (self.z_min, self.z_max) {
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => None,
        }
    }

    /// Returns the optional explicit RGB stroke color for iso-contour lines.
    #[must_use]
    pub const fn contour_color(&self) -> Option<[u8; 3]> {
        self.contour_color
    }

    /// Returns the stroke opacity (`0.05..=1.0`) for iso-contour lines.
    #[must_use]
    pub const fn contour_alpha(&self) -> f64 {
        self.contour_alpha
    }

    /// Returns `true` if iso-contour lines are configured.
    #[must_use]
    pub fn has_contours(&self) -> bool {
        !matches!(self.contours, ContourSpec::None) && self.nx >= 2 && self.ny >= 2
    }

    /// Resolves the concrete scalar Z values at which iso-contour lines should be traced.
    #[must_use]
    pub fn resolved_contour_levels(&self, z_range: (f32, f32)) -> Vec<f32> {
        match &self.contours {
            ContourSpec::None => Vec::new(),
            ContourSpec::Levels(levels) => levels
                .iter()
                .copied()
                .filter(|&v| v.is_finite() && (!self.log_z || v > 0.0))
                .collect(),
            ContourSpec::Auto(count) => {
                let n = *count;
                if n == 0 {
                    return Vec::new();
                }
                let (lo, hi) = z_range;
                if self.log_z && lo > 0.0 && hi > lo {
                    let l0 = lo.log10();
                    let l1 = hi.log10();
                    (1..=n)
                        .map(|i| 10_f32.powf(l0 + (l1 - l0) * (i as f32 / (n + 1) as f32)))
                        .collect()
                } else if hi > lo {
                    (1..=n)
                        .map(|i| lo + (hi - lo) * (i as f32 / (n + 1) as f32))
                        .collect()
                } else {
                    Vec::new()
                }
            }
        }
    }

    /// Resolves finite `(z_min, z_max)` color bounds, combining any manual overrides with the
    /// finite data extrema (and enforcing `> 0.0` when [`Self::log_z`] is active).
    #[must_use]
    pub fn resolved_z_range(&self) -> (f32, f32) {
        let mut auto_lo = f32::INFINITY;
        let mut auto_hi = f32::NEG_INFINITY;
        for &z in &self.z_values {
            if z.is_finite() && (!self.log_z || z > 0.0) {
                auto_lo = auto_lo.min(z);
                auto_hi = auto_hi.max(z);
            }
        }
        let fallback = if self.log_z { (0.1, 10.0) } else { (0.0, 1.0) };
        if !auto_lo.is_finite() || !auto_hi.is_finite() {
            (auto_lo, auto_hi) = fallback;
        }

        let mut lo = self.z_min.unwrap_or(auto_lo);
        let mut hi = self.z_max.unwrap_or(auto_hi);
        if !lo.is_finite() || !hi.is_finite() || (self.log_z && (lo <= 0.0 || hi <= 0.0)) {
            return fallback;
        }
        if (hi - lo).abs() < f32::EPSILON {
            if self.log_z {
                lo = (lo * 0.5).max(f32::MIN_POSITIVE);
                hi *= 2.0;
            } else {
                lo -= 0.5;
                hi += 0.5;
            }
        } else if lo > hi {
            std::mem::swap(&mut lo, &mut hi);
        }
        (lo, hi)
    }

    /// Maps a scalar `z` value into `[0.0, 1.0]` across `z_range`, returning `None` if `z` is
    /// masked (`NaN`, `±∞`, or `<= 0.0` when `log_z` is enabled).
    #[must_use]
    pub fn normalize_z(&self, z: f32, z_range: (f32, f32)) -> Option<f32> {
        if !z.is_finite() {
            return None;
        }
        let (lo, hi) = z_range;
        if self.log_z {
            if z <= 0.0 || lo <= 0.0 || hi <= lo {
                return None;
            }
            let l_lo = lo.log10();
            let l_hi = hi.log10();
            let span = l_hi - l_lo;
            if span.abs() < f32::EPSILON {
                Some(0.5)
            } else {
                Some(((z.log10() - l_lo) / span).clamp(0.0, 1.0))
            }
        } else {
            let span = hi - lo;
            if span.abs() < f32::EPSILON {
                Some(0.5)
            } else {
                Some(((z - lo) / span).clamp(0.0, 1.0))
            }
        }
    }

    /// Samples the scalar `z` value at data coordinates `(x, y)`, returning `None` if `(x, y)` lies
    /// outside `[x_range] × [y_range]` or lands on a masked (`NaN`) cell.
    ///
    /// Uses exact cell lookup when [`Self::interpolate`] is `false` and valid-neighbor-weighted
    /// bilinear interpolation across cell centers when `true`.
    #[must_use]
    pub fn sample_value(&self, x: f32, y: f32) -> Option<f32> {
        if self.is_empty() || !x.is_finite() || !y.is_finite() {
            return None;
        }
        let (x0, x1) = self.x_range;
        let (y0, y1) = self.y_range;
        if x < x0 || x > x1 || y < y0 || y > y1 {
            return None;
        }
        let u = ((x - x0) / (x1 - x0)).clamp(0.0, 1.0);
        let v = ((y - y0) / (y1 - y0)).clamp(0.0, 1.0);

        if !self.interpolate || (self.nx == 1 && self.ny == 1) {
            let ix = ((u * self.nx as f32).floor() as usize).min(self.nx - 1);
            let iy = ((v * self.ny as f32).floor() as usize).min(self.ny - 1);
            let val = self.z_values[iy * self.nx + ix];
            return val.is_finite().then_some(val);
        }

        let gx = (u * self.nx as f32 - 0.5).clamp(0.0, (self.nx - 1) as f32);
        let gy = (v * self.ny as f32 - 0.5).clamp(0.0, (self.ny - 1) as f32);
        let ix0 = (gx.floor() as usize).min(self.nx - 1);
        let iy0 = (gy.floor() as usize).min(self.ny - 1);
        let ix1 = (ix0 + 1).min(self.nx - 1);
        let iy1 = (iy0 + 1).min(self.ny - 1);
        let tx = gx - ix0 as f32;
        let ty = gy - iy0 as f32;

        let candidates = [
            (self.z_values[iy0 * self.nx + ix0], (1.0 - tx) * (1.0 - ty)),
            (self.z_values[iy0 * self.nx + ix1], tx * (1.0 - ty)),
            (self.z_values[iy1 * self.nx + ix0], (1.0 - tx) * ty),
            (self.z_values[iy1 * self.nx + ix1], tx * ty),
        ];
        let mut weighted_sum = 0.0_f32;
        let mut weight_total = 0.0_f32;
        for (val, w) in candidates {
            if val.is_finite() && (!self.log_z || val > 0.0) && w > 0.0 {
                weighted_sum += val * w;
                weight_total += w;
            }
        }
        if weight_total > 0.0 {
            Some(weighted_sum / weight_total)
        } else {
            None
        }
    }

    /// Samples the colormapped `[r, g, b, a]` byte quadruple at data coordinates `(x, y)`.
    #[must_use]
    pub(crate) fn sample_rgba(&self, x: f32, y: f32, z_range: (f32, f32)) -> Option<[u8; 4]> {
        let z = self.sample_value(x, y)?;
        let t = self.normalize_z(z, z_range)?;
        let [r, g, b] = self.colormap.sample(t);
        let a = (self.alpha.clamp(0.05, 1.0) * 255.0).round() as u8;
        Some([r, g, b, a])
    }

    /// Packs this heatmap into a colormapped row-major RGBA8 [`Bytes`] texture (`row 0` = bottom
    /// `iy = 0`, `row h - 1` = top `iy = ny - 1`), downsampling cleanly if either dimension exceeds
    /// `max_dim` so GPU texture limits are never exceeded.
    #[must_use]
    pub(crate) fn to_rgba_texture_bytes(&self, max_dim: u32) -> Option<(u32, u32, Bytes)> {
        if self.is_empty() || max_dim == 0 {
            return None;
        }
        let limit = max_dim as usize;
        let out_w = self.nx.min(limit);
        let out_h = self.ny.min(limit);
        let z_range = self.resolved_z_range();
        let alpha_u8 = (self.alpha.clamp(0.05, 1.0) * 255.0).round() as u8;

        let mut buf = BytesMut::with_capacity(out_w * out_h * 4);
        for oy in 0..out_h {
            let iy = if out_h == self.ny {
                oy
            } else {
                ((oy * self.ny) / out_h).min(self.ny - 1)
            };
            let row_offset = iy * self.nx;
            for ox in 0..out_w {
                let ix = if out_w == self.nx {
                    ox
                } else {
                    ((ox * self.nx) / out_w).min(self.nx - 1)
                };
                let z = self.z_values[row_offset + ix];
                if let Some(t) = self.normalize_z(z, z_range) {
                    let [r, g, b] = self.colormap.sample(t);
                    buf.put_slice(&[r, g, b, alpha_u8]);
                } else {
                    buf.put_slice(&[0, 0, 0, 0]);
                }
            }
        }
        Some((out_w as u32, out_h as u32, buf.freeze()))
    }

    /// Packs this heatmap into a 16-bit normalized scalar RGBA8 [`Bytes`] texture (`R` = high byte,
    /// `G` = low byte of `(t * 65535.0).round() as u16`, `B = 0`, `A` = opacity or `0` for masked
    /// `NaN` cells) so the `wgpu` fragment shader can bilinearly interpolate the true scalar `t`
    /// before evaluating the [`ColorMap`] per screen pixel.
    #[must_use]
    pub(crate) fn to_scalar_texture_bytes(&self, max_dim: u32) -> Option<(u32, u32, Bytes)> {
        if self.is_empty() || max_dim == 0 {
            return None;
        }
        let limit = max_dim as usize;
        let out_w = self.nx.min(limit);
        let out_h = self.ny.min(limit);
        let z_range = self.resolved_z_range();
        let alpha_u8 = (self.alpha.clamp(0.05, 1.0) * 255.0).round() as u8;

        let mut buf = BytesMut::with_capacity(out_w * out_h * 4);
        for oy in 0..out_h {
            let iy = if out_h == self.ny {
                oy
            } else {
                ((oy * self.ny) / out_h).min(self.ny - 1)
            };
            let row_offset = iy * self.nx;
            for ox in 0..out_w {
                let ix = if out_w == self.nx {
                    ox
                } else {
                    ((ox * self.nx) / out_w).min(self.nx - 1)
                };
                let z = self.z_values[row_offset + ix];
                if let Some(t) = self.normalize_z(z, z_range) {
                    let q = (t.clamp(0.0, 1.0) * 65_535.0).round() as u16;
                    buf.put_slice(&[(q >> 8) as u8, (q & 0xFF) as u8, 0, alpha_u8]);
                } else {
                    buf.put_slice(&[0, 0, 0, 0]);
                }
            }
        }
        Some((out_w as u32, out_h as u32, buf.freeze()))
    }

    /// Returns the monotonic content identifier used for ABA-safe GPU texture caching.
    #[must_use]
    pub(crate) const fn heatmap_id(&self) -> u64 {
        self.heatmap_id
    }
}

/// Visual representation of a 2D or 3D data series.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SeriesStyle {
    /// Connected polyline segments.
    Line {
        /// Stroke width in pixels.
        width: u32,
        /// Optional RGB color; if `None`, a palette color is chosen automatically.
        color: Option<[u8; 3]>,
    },
    /// Individual circular markers (scatter / bubble plot).
    Scatter {
        /// Default marker radius in pixels (overridable per point).
        radius: u32,
        /// Whether markers are filled (`true`) or outlined (`false`).
        filled: bool,
        /// Optional default RGB color; if `None`, a palette color is chosen automatically.
        color: Option<[u8; 3]>,
    },
    /// Vertical bars for bar charts and histograms (2D charts).
    ///
    /// Each [`PointData`] `(x, y)` renders a filled bar centered at `x` spanning from `0.0` (or
    /// `ymin` on logarithmic Y axes) to `y`. When `bar_width` is `None`, the bar width is inferred
    /// automatically from the minimum positive horizontal spacing between consecutive points.
    Bars {
        /// Optional bar width in X data units (`None` = inferred from minimum positive X spacing).
        bar_width: Option<f32>,
        /// Optional default RGB fill color; if `None`, a palette color is chosen automatically.
        color: Option<[u8; 3]>,
    },
}

impl SeriesStyle {
    /// Creates a [`SeriesStyle::Line`] with the given pixel stroke `width` and automatic palette
    /// coloring (`color: None`).
    ///
    /// Chain [`SeriesStyle::with_color`] to assign an explicit RGB color.
    ///
    /// # Examples
    ///
    /// ```
    /// use cartesius::SeriesStyle;
    ///
    /// let auto = SeriesStyle::line(2);
    /// assert_eq!(auto, SeriesStyle::Line { width: 2, color: None });
    ///
    /// let blue = SeriesStyle::line(2).with_color([30, 136, 229]);
    /// assert_eq!(blue.color(), Some([30, 136, 229]));
    /// ```
    #[must_use]
    pub const fn line(width: u32) -> Self {
        Self::Line { width, color: None }
    }

    /// Creates a filled [`SeriesStyle::Scatter`] with the given pixel marker `radius` and
    /// automatic palette coloring (`filled: true`, `color: None`).
    ///
    /// Use [`SeriesStyle::scatter_outlined`] for hollow ring markers and chain
    /// [`SeriesStyle::with_color`] to set an explicit RGB color.
    ///
    /// # Examples
    ///
    /// ```
    /// use cartesius::SeriesStyle;
    ///
    /// let style = SeriesStyle::scatter(4).with_color([229, 57, 53]);
    /// assert_eq!(
    ///     style,
    ///     SeriesStyle::Scatter {
    ///         radius: 4,
    ///         filled: true,
    ///         color: Some([229, 57, 53]),
    ///     }
    /// );
    /// ```
    #[must_use]
    pub const fn scatter(radius: u32) -> Self {
        Self::Scatter {
            radius,
            filled: true,
            color: None,
        }
    }

    /// Creates an outlined (hollow) [`SeriesStyle::Scatter`] with the given pixel marker `radius`
    /// and automatic palette coloring (`filled: false`, `color: None`).
    ///
    /// # Examples
    ///
    /// ```
    /// use cartesius::SeriesStyle;
    ///
    /// let hollow = SeriesStyle::scatter_outlined(5);
    /// assert_eq!(
    ///     hollow,
    ///     SeriesStyle::Scatter {
    ///         radius: 5,
    ///         filled: false,
    ///         color: None,
    ///     }
    /// );
    /// ```
    #[must_use]
    pub const fn scatter_outlined(radius: u32) -> Self {
        Self::Scatter {
            radius,
            filled: false,
            color: None,
        }
    }

    /// Creates a [`SeriesStyle::Bars`] with automatic bar-width inference (`bar_width: None`) and
    /// automatic palette coloring (`color: None`).
    ///
    /// Use [`SeriesStyle::bars_with_width`] to specify an explicit bar width in X data units.
    ///
    /// # Examples
    ///
    /// ```
    /// use cartesius::SeriesStyle;
    ///
    /// let bars = SeriesStyle::bars().with_color([67, 160, 71]);
    /// assert_eq!(
    ///     bars,
    ///     SeriesStyle::Bars {
    ///         bar_width: None,
    ///         color: Some([67, 160, 71]),
    ///     }
    /// );
    /// ```
    #[must_use]
    pub const fn bars() -> Self {
        Self::Bars {
            bar_width: None,
            color: None,
        }
    }

    /// Creates a [`SeriesStyle::Bars`] with an explicit `bar_width` in X data units and automatic
    /// palette coloring (`color: None`).
    ///
    /// # Examples
    ///
    /// ```
    /// use cartesius::SeriesStyle;
    ///
    /// let bars = SeriesStyle::bars_with_width(0.8);
    /// assert_eq!(
    ///     bars,
    ///     SeriesStyle::Bars {
    ///         bar_width: Some(0.8),
    ///         color: None,
    ///     }
    /// );
    /// ```
    #[must_use]
    pub const fn bars_with_width(bar_width: f32) -> Self {
        Self::Bars {
            bar_width: Some(bar_width),
            color: None,
        }
    }

    /// Returns a copy of this style with an explicit RGB color (`[r, g, b]`) applied.
    ///
    /// Applies uniformly to [`SeriesStyle::Line`], [`SeriesStyle::Scatter`], and
    /// [`SeriesStyle::Bars`].
    ///
    /// # Examples
    ///
    /// ```
    /// use cartesius::SeriesStyle;
    ///
    /// let base = SeriesStyle::line(2);
    /// let red = base.with_color([229, 57, 53]);
    /// let blue = base.with_color([30, 136, 229]);
    /// assert_eq!(red.color(), Some([229, 57, 53]));
    /// assert_eq!(blue.color(), Some([30, 136, 229]));
    /// ```
    #[must_use]
    pub const fn with_color(self, rgb: [u8; 3]) -> Self {
        match self {
            Self::Line { width, .. } => Self::Line {
                width,
                color: Some(rgb),
            },
            Self::Scatter { radius, filled, .. } => Self::Scatter {
                radius,
                filled,
                color: Some(rgb),
            },
            Self::Bars { bar_width, .. } => Self::Bars {
                bar_width,
                color: Some(rgb),
            },
        }
    }

    /// Returns a copy of this style with its explicit color cleared (`color: None`) so the
    /// renderer selects a color automatically from the default series palette.
    ///
    /// # Examples
    ///
    /// ```
    /// use cartesius::SeriesStyle;
    ///
    /// let colored = SeriesStyle::scatter(3).with_color([0, 150, 136]);
    /// assert_eq!(colored.with_auto_color().color(), None);
    /// ```
    #[must_use]
    pub const fn with_auto_color(self) -> Self {
        match self {
            Self::Line { width, .. } => Self::Line { width, color: None },
            Self::Scatter { radius, filled, .. } => Self::Scatter {
                radius,
                filled,
                color: None,
            },
            Self::Bars { bar_width, .. } => Self::Bars {
                bar_width,
                color: None,
            },
        }
    }

    /// Returns the optional RGB color configured on this style (`None` means automatic palette
    /// coloring).
    #[must_use]
    pub const fn color(&self) -> Option<[u8; 3]> {
        match *self {
            Self::Line { color, .. } | Self::Scatter { color, .. } | Self::Bars { color, .. } => {
                color
            }
        }
    }

    /// Updates the RGB color configured on this style.
    pub(crate) fn set_color(&mut self, new_color: Option<[u8; 3]>) {
        match self {
            Self::Line { color, .. } | Self::Scatter { color, .. } | Self::Bars { color, .. } => {
                *color = new_color;
            }
        }
    }
}

/// A 2D data series with optional sliding-window capacity and Y-axis assignment.
///
/// Points are stored in a [`VecDeque`] so appending live streaming samples via
/// [`Series::push_point`] and evicting oldest points when `window_len` is reached runs in O(1)
/// amortized time. Use [`Series::on_secondary_y_axis`] to bind a series to the right Y axis of a
/// [`SingleChart`].
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    /// Legend label for the series (empty labels are omitted from the legend).
    pub label: String,
    points: VecDeque<PointData>,
    window_len: Option<NonZeroUsize>,
    /// Visual style used to render this series.
    pub style: SeriesStyle,
    y_axis: YAxis,
}

impl Series {
    /// Creates an empty 2D series on [`YAxis::Primary`] with no sliding-window cap.
    #[must_use]
    pub fn new(label: impl Into<String>, style: SeriesStyle) -> Self {
        Self {
            label: label.into(),
            points: VecDeque::new(),
            window_len: None,
            style,
            y_axis: YAxis::Primary,
        }
    }

    /// Builds a binned histogram [`Series`] (using [`SeriesStyle::Bars`]) from raw `f32` samples.
    ///
    /// Non-finite samples are ignored. Each bin is placed at its horizontal center with its height
    /// equal to the bin sample count and `bar_width` set to `0.9 * bin_width` for crisp visual
    /// separation. Returns an empty bar series if `bins == 0` or no finite samples exist.
    #[must_use]
    pub fn histogram(
        label: impl Into<String>,
        samples: &[f32],
        bins: usize,
        color: Option<[u8; 3]>,
    ) -> Self {
        if bins == 0 {
            return Self::new(
                label,
                SeriesStyle::Bars {
                    bar_width: None,
                    color,
                },
            );
        }

        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut finite_count = 0usize;
        for &v in samples {
            if v.is_finite() {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
                finite_count += 1;
            }
        }
        if finite_count == 0 {
            return Self::new(
                label,
                SeriesStyle::Bars {
                    bar_width: None,
                    color,
                },
            );
        }

        let (lo, hi) = if (max_v - min_v).abs() < f32::EPSILON {
            (min_v - 0.5, max_v + 0.5)
        } else {
            (min_v, max_v)
        };
        let bin_width = (hi - lo) / bins as f32;
        let mut counts = vec![0u32; bins];
        for &v in samples {
            if !v.is_finite() {
                continue;
            }
            let raw_idx = ((v - lo) / bin_width).floor() as isize;
            let idx = raw_idx.clamp(0, (bins - 1) as isize) as usize;
            counts[idx] = counts[idx].saturating_add(1);
        }

        let points = counts.into_iter().enumerate().map(|(i, c)| {
            let center = lo + (i as f32 + 0.5) * bin_width;
            PointData::new(center, c as f32)
        });

        Self::new(
            label,
            SeriesStyle::Bars {
                bar_width: Some(bin_width * 0.9),
                color,
            },
        )
        .with_points(points)
    }

    /// Populates the series with initial points, applying any configured window limit.
    #[must_use]
    pub fn with_points(mut self, points: impl IntoIterator<Item = impl Into<PointData>>) -> Self {
        self.set_points(points);
        self
    }

    /// Sets a sliding-window length (`0` disables the window) and trims excess older points.
    #[must_use]
    pub fn with_window(mut self, len: usize) -> Self {
        self.set_window_len(NonZeroUsize::new(len));
        self
    }

    /// Sets an explicit optional non-zero sliding-window length and trims excess older points.
    #[must_use]
    pub fn with_window_len(mut self, len: Option<NonZeroUsize>) -> Self {
        self.set_window_len(len);
        self
    }

    /// Overrides the series RGB color.
    #[must_use]
    pub fn with_color(mut self, r: u8, g: u8, b: u8) -> Self {
        self.style.set_color(Some([r, g, b]));
        self
    }

    /// Returns a read-only reference to the stored points.
    #[must_use]
    pub fn points(&self) -> &VecDeque<PointData> {
        &self.points
    }

    /// Returns the configured sliding-window length, if any.
    #[must_use]
    pub fn window_len(&self) -> Option<NonZeroUsize> {
        self.window_len
    }

    /// Updates the sliding-window length and immediately trims any excess older points.
    pub fn set_window_len(&mut self, len: Option<NonZeroUsize>) {
        self.window_len = len;
        self.trim_window();
    }

    /// Appends a single point and trims oldest points to uphold `window_len`.
    pub fn push_point(&mut self, point: impl Into<PointData>) {
        self.points.push_back(point.into());
        self.trim_window();
    }

    /// Replaces all points in the series and trims oldest points to uphold `window_len`.
    pub fn set_points(&mut self, points: impl IntoIterator<Item = impl Into<PointData>>) {
        self.points = points.into_iter().map(Into::into).collect();
        self.trim_window();
    }

    /// Binds this series to either [`YAxis::Primary`] (left) or [`YAxis::Secondary`] (right).
    #[must_use]
    pub fn with_y_axis(mut self, axis: YAxis) -> Self {
        self.y_axis = axis;
        self
    }

    /// Convenience builder binding this series to the secondary (right) Y axis.
    #[must_use]
    pub fn on_secondary_y_axis(self) -> Self {
        self.with_y_axis(YAxis::Secondary)
    }

    /// Returns which [`YAxis`] (left primary or right secondary) this series uses.
    #[must_use]
    pub fn y_axis(&self) -> YAxis {
        self.y_axis
    }

    /// Updates the [`YAxis`] assignment of this series in place.
    pub fn set_y_axis(&mut self, axis: YAxis) {
        self.y_axis = axis;
    }

    /// Drops oldest points from the front whenever `self.points.len()` exceeds `self.window_len`.
    fn trim_window(&mut self) {
        if let Some(limit) = self.window_len {
            let limit = limit.get();
            if self.points.len() > limit {
                self.points.drain(..self.points.len() - limit);
            }
        }
    }
}

/// A 3D data series with optional sliding-window capacity.
///
/// Mirrors [`Series`] for three-dimensional [`Point3D`] samples, supporting O(1) amortized live
/// streaming updates when `window_len` is set.
#[derive(Clone, Debug, PartialEq)]
pub struct Series3D {
    /// Legend label for the series (empty labels are omitted from the legend).
    pub label: String,
    points: VecDeque<Point3D>,
    window_len: Option<NonZeroUsize>,
    /// Visual style used to render this series.
    pub style: SeriesStyle,
}

impl Series3D {
    /// Creates an empty 3D series with no sliding-window cap.
    #[must_use]
    pub fn new(label: impl Into<String>, style: SeriesStyle) -> Self {
        Self {
            label: label.into(),
            points: VecDeque::new(),
            window_len: None,
            style,
        }
    }

    /// Populates the 3D series with initial points, applying any configured window limit.
    #[must_use]
    pub fn with_points(mut self, points: impl IntoIterator<Item = impl Into<Point3D>>) -> Self {
        self.set_points(points);
        self
    }

    /// Sets a sliding-window length (`0` disables the window) and trims excess older points.
    #[must_use]
    pub fn with_window(mut self, len: usize) -> Self {
        self.set_window_len(NonZeroUsize::new(len));
        self
    }

    /// Sets an explicit optional non-zero sliding-window length and trims excess older points.
    #[must_use]
    pub fn with_window_len(mut self, len: Option<NonZeroUsize>) -> Self {
        self.set_window_len(len);
        self
    }

    /// Overrides the series RGB color.
    #[must_use]
    pub fn with_color(mut self, r: u8, g: u8, b: u8) -> Self {
        self.style.set_color(Some([r, g, b]));
        self
    }

    /// Returns a read-only reference to the stored 3D points.
    #[must_use]
    pub fn points(&self) -> &VecDeque<Point3D> {
        &self.points
    }

    /// Returns the configured sliding-window length, if any.
    #[must_use]
    pub fn window_len(&self) -> Option<NonZeroUsize> {
        self.window_len
    }

    /// Updates the sliding-window length and immediately trims any excess older points.
    pub fn set_window_len(&mut self, len: Option<NonZeroUsize>) {
        self.window_len = len;
        self.trim_window();
    }

    /// Appends a single 3D point and trims oldest points to uphold `window_len`.
    pub fn push_point(&mut self, point: impl Into<Point3D>) {
        self.points.push_back(point.into());
        self.trim_window();
    }

    /// Replaces all 3D points in the series and trims oldest points to uphold `window_len`.
    pub fn set_points(&mut self, points: impl IntoIterator<Item = impl Into<Point3D>>) {
        self.points = points.into_iter().map(Into::into).collect();
        self.trim_window();
    }

    /// Drops oldest points from the front whenever `self.points.len()` exceeds `self.window_len`.
    fn trim_window(&mut self) {
        if let Some(limit) = self.window_len {
            let limit = limit.get();
            if self.points.len() > limit {
                self.points.drain(..self.points.len() - limit);
            }
        }
    }
}

/// Reusable grid and tick-density configuration shared by [`SingleChart`] and [`Chart3D`].
///
/// Build a shared preset once via [`GridConfig::default`] (or [`GridConfig::new`]) and fluent
/// `with_*` builders, then apply it to any 2D or 3D chart with [`SingleChart::with_grid_config`]
/// or [`Chart3D::with_grid_config`].
///
/// # Examples
///
/// ```
/// use cartesius::{Chart3D, GridConfig, SingleChart};
///
/// let cfg = GridConfig::default()
///     .with_minor_grid(false)
///     .with_x_labels(5)
///     .with_y_labels(6);
///
/// let c2 = SingleChart::new("CPU").with_grid_config(cfg);
/// let c3 = Chart3D::new("Thermal").with_grid_config(cfg).with_z_labels(4);
/// assert_eq!(c2.grid_config(), cfg);
/// assert_eq!(c3.grid_config(), cfg);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridConfig {
    /// Whether background grid lines (major and minor) are drawn (default `true`).
    pub enabled: bool,
    /// Whether intermediate (light) minor grid lines are drawn (default `true`).
    pub minor_grid: bool,
    /// Optional target maximum number of X-axis tick labels.
    pub x_labels: Option<usize>,
    /// Optional target maximum number of Y-axis tick labels.
    pub y_labels: Option<usize>,
}

impl Default for GridConfig {
    /// Returns [`GridConfig::new`] (major and minor grid enabled, backend default tick counts).
    fn default() -> Self {
        Self::new()
    }
}

impl GridConfig {
    /// Creates a default `GridConfig` with background grid and minor grid lines enabled and
    /// backend-default tick counts.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            enabled: true,
            minor_grid: true,
            x_labels: None,
            y_labels: None,
        }
    }

    /// Enables or disables background grid lines (both major and minor).
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Enables or disables minor (light) intermediate grid lines between major ticks.
    #[must_use]
    pub const fn with_minor_grid(mut self, enabled: bool) -> Self {
        self.minor_grid = enabled;
        self
    }

    /// Sets the target maximum number of X-axis tick labels.
    #[must_use]
    pub const fn with_x_labels(mut self, count: usize) -> Self {
        self.x_labels = Some(count);
        self
    }

    /// Sets the target maximum number of Y-axis tick labels.
    #[must_use]
    pub const fn with_y_labels(mut self, count: usize) -> Self {
        self.y_labels = Some(count);
        self
    }
}

/// Configuration and data for an interactive 2D Cartesian chart tile.
///
/// Supports linear and logarithmic X/Y axes, manual or error-bar-aware auto-scaled bounds,
/// vertical error bars (`PointData::with_y_err`), hover crosshairs with nearest-point tooltips,
/// synchronized X-axis groups (`with_linked_x_group`), and configurable axis label margins
/// (`with_y_label_area_size`, `with_x_label_area_size`).
#[derive(Clone, Debug, PartialEq)]
pub struct SingleChart {
    /// Optional caption drawn at the top of the chart.
    pub title: String,
    /// Data series rendered inside this chart.
    pub series: Vec<Series>,
    /// Optional X-axis description label.
    pub x_axis_label: Option<String>,
    /// Optional Y-axis description label.
    pub y_axis_label: Option<String>,
    log_x: bool,
    log_y: bool,
    log_x_key_points: Option<Vec<f32>>,
    log_y_key_points: Option<Vec<f32>>,
    x_min: Option<f32>,
    x_max: Option<f32>,
    y_min: Option<f32>,
    y_max: Option<f32>,
    linked_x_group: Option<String>,
    crosshair: bool,
    x_label_area_size: Option<u32>,
    y_label_area_size: Option<u32>,
    legend_position: LegendPosition,
    x_tick_format: TickFormat,
    y_tick_format: TickFormat,
    y2_tick_format: TickFormat,
    y2_axis_label: Option<String>,
    log_y2: bool,
    log_y2_key_points: Option<Vec<f32>>,
    y2_min: Option<f32>,
    y2_max: Option<f32>,
    y2_label_area_size: Option<u32>,
    grid: GridConfig,
    x_minor_lines: Option<usize>,
    y_minor_lines: Option<usize>,
    heatmap: Option<Box<Heatmap2D>>,
    colorbar_enabled: bool,
    colorbar: Colorbar,
}

impl Default for SingleChart {
    fn default() -> Self {
        Self {
            title: String::new(),
            series: Vec::new(),
            x_axis_label: None,
            y_axis_label: None,
            log_x: false,
            log_y: false,
            log_x_key_points: None,
            log_y_key_points: None,
            x_min: None,
            x_max: None,
            y_min: None,
            y_max: None,
            linked_x_group: None,
            crosshair: true,
            x_label_area_size: None,
            y_label_area_size: None,
            legend_position: LegendPosition::default(),
            x_tick_format: TickFormat::default(),
            y_tick_format: TickFormat::default(),
            y2_tick_format: TickFormat::default(),
            y2_axis_label: None,
            log_y2: false,
            log_y2_key_points: None,
            y2_min: None,
            y2_max: None,
            y2_label_area_size: None,
            grid: GridConfig::default(),
            x_minor_lines: None,
            y_minor_lines: None,
            heatmap: None,
            colorbar_enabled: true,
            colorbar: Colorbar::default(),
        }
    }
}

impl SingleChart {
    /// Creates a new empty 2D chart with the given title.
    #[must_use]
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            ..Default::default()
        }
    }

    /// Replaces the chart's series list.
    #[must_use]
    pub fn series(mut self, series: Vec<Series>) -> Self {
        self.series = series;
        self
    }

    /// Appends a single series to the chart.
    #[must_use]
    pub fn add_series(mut self, series: Series) -> Self {
        self.series.push(series);
        self
    }

    /// Sets the X-axis description label.
    #[must_use]
    pub fn x_label(mut self, label: impl Into<String>) -> Self {
        self.x_axis_label = Some(label.into());
        self
    }

    /// Sets the Y-axis description label.
    #[must_use]
    pub fn y_label(mut self, label: impl Into<String>) -> Self {
        self.y_axis_label = Some(label.into());
        self
    }

    /// Enables or disables logarithmic scaling for the X and Y axes.
    #[must_use]
    pub fn log_scale(mut self, x: bool, y: bool) -> Self {
        self.log_x = x;
        self.log_y = y;
        self
    }

    /// Sets custom tick key points for logarithmic axes.
    #[must_use]
    pub fn log_keys(mut self, x_keys: Option<Vec<f32>>, y_keys: Option<Vec<f32>>) -> Self {
        self.log_x_key_points = x_keys;
        self.log_y_key_points = y_keys;
        self
    }

    /// Sets a validated manual X-axis range `[min, max]`.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::InvalidAxisRange`] if bounds are non-finite or `min >= max`,
    /// or [`CartesiusError::InvalidLogAxisRange`] if `log_x` is enabled and `min <= 0.0`.
    pub fn try_with_x_range(mut self, min: f32, max: f32) -> Result<Self, CartesiusError> {
        validate_axis_range(min, max, self.log_x)?;
        self.x_min = Some(min);
        self.x_max = Some(max);
        Ok(self)
    }

    /// Sets a validated manual Y-axis range `[min, max]`.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::InvalidAxisRange`] if bounds are non-finite or `min >= max`,
    /// or [`CartesiusError::InvalidLogAxisRange`] if `log_y` is enabled and `min <= 0.0`.
    pub fn try_with_y_range(mut self, min: f32, max: f32) -> Result<Self, CartesiusError> {
        validate_axis_range(min, max, self.log_y)?;
        self.y_min = Some(min);
        self.y_max = Some(max);
        Ok(self)
    }

    /// Sets an optional lower bound for the X axis (upper bound remains auto-scaled unless also set).
    #[must_use]
    pub fn with_x_min(mut self, min: f32) -> Self {
        self.x_min = Some(min);
        self
    }

    /// Sets an optional upper bound for the X axis (lower bound remains auto-scaled unless also set).
    #[must_use]
    pub fn with_x_max(mut self, max: f32) -> Self {
        self.x_max = Some(max);
        self
    }

    /// Sets an optional lower bound for the Y axis (upper bound remains auto-scaled unless also set).
    #[must_use]
    pub fn with_y_min(mut self, min: f32) -> Self {
        self.y_min = Some(min);
        self
    }

    /// Sets an optional upper bound for the Y axis (lower bound remains auto-scaled unless also set).
    #[must_use]
    pub fn with_y_max(mut self, max: f32) -> Self {
        self.y_max = Some(max);
        self
    }

    /// Returns whether logarithmic scaling is enabled on the X axis.
    #[must_use]
    pub fn log_x(&self) -> bool {
        self.log_x
    }

    /// Returns whether logarithmic scaling is enabled on the Y axis.
    #[must_use]
    pub fn log_y(&self) -> bool {
        self.log_y
    }

    /// Returns the custom logarithmic key points for the X axis, if configured.
    #[must_use]
    pub fn log_x_key_points(&self) -> Option<&[f32]> {
        self.log_x_key_points.as_deref()
    }

    /// Returns the custom logarithmic key points for the Y axis, if configured.
    #[must_use]
    pub fn log_y_key_points(&self) -> Option<&[f32]> {
        self.log_y_key_points.as_deref()
    }

    /// Returns the manual lower X bound, if configured.
    #[must_use]
    pub fn x_min(&self) -> Option<f32> {
        self.x_min
    }

    /// Returns the manual upper X bound, if configured.
    #[must_use]
    pub fn x_max(&self) -> Option<f32> {
        self.x_max
    }

    /// Returns the manual lower Y bound, if configured.
    #[must_use]
    pub fn y_min(&self) -> Option<f32> {
        self.y_min
    }

    /// Returns the manual upper Y bound, if configured.
    #[must_use]
    pub fn y_max(&self) -> Option<f32> {
        self.y_max
    }

    /// Assigns this chart to a named X-axis synchronization group.
    ///
    /// All 2D charts sharing the same `group` name automatically synchronize X-axis panning,
    /// X-axis zooming, box-zooming, resets, and hover crosshairs.
    #[must_use]
    pub fn with_linked_x_group(mut self, group: impl Into<String>) -> Self {
        self.linked_x_group = Some(group.into());
        self
    }

    /// Returns the X-axis synchronization group name, if assigned.
    #[must_use]
    pub fn linked_x_group(&self) -> Option<&str> {
        self.linked_x_group.as_deref()
    }

    /// Enables or disables the interactive hover crosshair and nearest-point tooltip (enabled by default).
    #[must_use]
    pub fn with_crosshair(mut self, enabled: bool) -> Self {
        self.crosshair = enabled;
        self
    }

    /// Sets whether the interactive hover crosshair and tooltip are enabled.
    pub fn set_crosshair(&mut self, enabled: bool) {
        self.crosshair = enabled;
    }

    /// Returns whether the interactive hover crosshair and tooltip are enabled.
    #[must_use]
    pub fn crosshair(&self) -> bool {
        self.crosshair
    }

    /// Overrides the bottom margin (in pixels) reserved for the X-axis tick labels and description.
    ///
    /// When unset, defaults to `45` px if an X-axis label is present or `25` px otherwise.
    #[must_use]
    pub fn with_x_label_area_size(mut self, px: u32) -> Self {
        self.x_label_area_size = Some(px);
        self
    }

    /// Returns the custom bottom X-axis label area size in pixels, if configured.
    #[must_use]
    pub fn x_label_area_size(&self) -> Option<u32> {
        self.x_label_area_size
    }

    /// Overrides the left margin (in pixels) reserved for the Y-axis tick labels and rotated description.
    ///
    /// Increase this value when wide Y-axis tick values (e.g., scientific notation or negative
    /// multi-digit numbers) would otherwise overlap the rotated Y-axis label. When unset, defaults
    /// to `64` px if a Y-axis label is present or `35` px otherwise.
    #[must_use]
    pub fn with_y_label_area_size(mut self, px: u32) -> Self {
        self.y_label_area_size = Some(px);
        self
    }

    /// Returns the custom left Y-axis label area size in pixels, if configured.
    #[must_use]
    pub fn y_label_area_size(&self) -> Option<u32> {
        self.y_label_area_size
    }

    /// Sets the [`LegendPosition`] for this 2D chart (defaults to [`LegendPosition::UpperRight`]).
    #[must_use]
    pub fn with_legend_position(mut self, position: LegendPosition) -> Self {
        self.legend_position = position;
        self
    }

    /// Returns the configured [`LegendPosition`] for this 2D chart.
    #[must_use]
    pub fn legend_position(&self) -> LegendPosition {
        self.legend_position
    }

    /// Sets the [`TickFormat`] used for X-axis ticks and hover tooltips.
    #[must_use]
    pub fn with_x_tick_format(mut self, format: TickFormat) -> Self {
        self.x_tick_format = format;
        self
    }

    /// Sets the [`TickFormat`] used for the primary (left) Y-axis ticks and hover tooltips.
    #[must_use]
    pub fn with_y_tick_format(mut self, format: TickFormat) -> Self {
        self.y_tick_format = format;
        self
    }

    /// Sets the [`TickFormat`] used for the secondary (right) Y-axis ticks and hover tooltips.
    #[must_use]
    pub fn with_y2_tick_format(mut self, format: TickFormat) -> Self {
        self.y2_tick_format = format;
        self
    }

    /// Updates the X-axis [`TickFormat`] in place.
    pub fn set_x_tick_format(&mut self, format: TickFormat) {
        self.x_tick_format = format;
    }

    /// Updates the primary Y-axis [`TickFormat`] in place.
    pub fn set_y_tick_format(&mut self, format: TickFormat) {
        self.y_tick_format = format;
    }

    /// Updates the secondary Y-axis [`TickFormat`] in place.
    pub fn set_y2_tick_format(&mut self, format: TickFormat) {
        self.y2_tick_format = format;
    }

    /// Returns the active [`TickFormat`] for the X axis.
    #[must_use]
    pub fn x_tick_format(&self) -> &TickFormat {
        &self.x_tick_format
    }

    /// Returns the active [`TickFormat`] for the primary (left) Y axis.
    #[must_use]
    pub fn y_tick_format(&self) -> &TickFormat {
        &self.y_tick_format
    }

    /// Returns the active [`TickFormat`] for the secondary (right) Y axis.
    #[must_use]
    pub fn y2_tick_format(&self) -> &TickFormat {
        &self.y2_tick_format
    }

    /// Sets the description label rendered along the secondary (right) Y axis.
    #[must_use]
    pub fn y2_label(mut self, label: impl Into<String>) -> Self {
        self.y2_axis_label = Some(label.into());
        self
    }

    /// Updates or clears the secondary (right) Y-axis label in place.
    pub fn set_y2_label(&mut self, label: Option<String>) {
        self.y2_axis_label = label;
    }

    /// Returns the secondary (right) Y-axis description label, if configured.
    #[must_use]
    pub fn y2_axis_label(&self) -> Option<&str> {
        self.y2_axis_label.as_deref()
    }

    /// Enables or disables logarithmic scaling for the secondary (right) Y axis.
    #[must_use]
    pub fn with_log_y2(mut self, enabled: bool) -> Self {
        self.log_y2 = enabled;
        self
    }

    /// Returns whether logarithmic scaling is enabled on the secondary (right) Y axis.
    #[must_use]
    pub fn log_y2(&self) -> bool {
        self.log_y2
    }

    /// Sets custom tick key points for a logarithmic secondary (right) Y axis.
    #[must_use]
    pub fn with_log_y2_keys(mut self, keys: Option<Vec<f32>>) -> Self {
        self.log_y2_key_points = keys;
        self
    }

    /// Returns the custom logarithmic key points for the secondary Y axis, if configured.
    #[must_use]
    pub fn log_y2_key_points(&self) -> Option<&[f32]> {
        self.log_y2_key_points.as_deref()
    }

    /// Sets a validated manual secondary Y-axis range `[min, max]`.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::InvalidAxisRange`] if bounds are non-finite or `min >= max`,
    /// or [`CartesiusError::InvalidLogAxisRange`] if `log_y2` is enabled and `min <= 0.0`.
    pub fn try_with_y2_range(mut self, min: f32, max: f32) -> Result<Self, CartesiusError> {
        validate_axis_range(min, max, self.log_y2)?;
        self.y2_min = Some(min);
        self.y2_max = Some(max);
        Ok(self)
    }

    /// Sets an optional lower bound for the secondary (right) Y axis.
    #[must_use]
    pub fn with_y2_min(mut self, min: f32) -> Self {
        self.y2_min = Some(min);
        self
    }

    /// Sets an optional upper bound for the secondary (right) Y axis.
    #[must_use]
    pub fn with_y2_max(mut self, max: f32) -> Self {
        self.y2_max = Some(max);
        self
    }

    /// Returns the manual lower secondary Y bound, if configured.
    #[must_use]
    pub fn y2_min(&self) -> Option<f32> {
        self.y2_min
    }

    /// Returns the manual upper secondary Y bound, if configured.
    #[must_use]
    pub fn y2_max(&self) -> Option<f32> {
        self.y2_max
    }

    /// Overrides the right margin (in pixels) reserved for secondary Y-axis ticks and label.
    #[must_use]
    pub fn with_y2_label_area_size(mut self, px: u32) -> Self {
        self.y2_label_area_size = Some(px);
        self
    }

    /// Returns the custom right secondary Y-axis label area size in pixels, if configured.
    #[must_use]
    pub fn y2_label_area_size(&self) -> Option<u32> {
        self.y2_label_area_size
    }

    /// Applies a reusable [`GridConfig`] (grid visibility, minor grid toggle, and X/Y tick label
    /// counts) to this 2D chart.
    #[must_use]
    pub fn with_grid_config(mut self, config: GridConfig) -> Self {
        self.grid = config;
        self
    }

    /// Returns the active [`GridConfig`] for this 2D chart.
    #[must_use]
    pub fn grid_config(&self) -> GridConfig {
        self.grid
    }

    /// Enables or disables background grid lines (both major and minor) for this 2D chart.
    ///
    /// Defaults to `true`. Axis lines and tick labels remain visible when the grid is disabled.
    #[must_use]
    pub fn with_grid(mut self, enabled: bool) -> Self {
        self.grid.enabled = enabled;
        self
    }

    /// Returns whether background grid lines are enabled (default `true`).
    #[must_use]
    pub fn grid(&self) -> bool {
        self.grid.enabled
    }

    /// Enables or disables minor (light) intermediate grid lines between major ticks.
    ///
    /// Defaults to `true` for full visual backwards compatibility with `0.3.x`. Set to `false`
    /// to draw only major grid lines aligned with the primary tick labels.
    #[must_use]
    pub fn with_minor_grid(mut self, enabled: bool) -> Self {
        self.grid.minor_grid = enabled;
        self
    }

    /// Returns whether minor (light) grid lines are enabled (default `true`).
    #[must_use]
    pub fn minor_grid(&self) -> bool {
        self.grid.minor_grid
    }

    /// Sets the target maximum number of X-axis tick labels (and corresponding major grid lines).
    ///
    /// When unset (`None`), the backend default tick density is used.
    #[must_use]
    pub fn with_x_labels(mut self, count: usize) -> Self {
        self.grid.x_labels = Some(count);
        self
    }

    /// Returns the configured maximum number of X-axis tick labels, if overridden.
    #[must_use]
    pub fn x_labels(&self) -> Option<usize> {
        self.grid.x_labels
    }

    /// Sets the target maximum number of primary Y-axis tick labels (and corresponding major grid
    /// lines).
    ///
    /// When unset (`None`), the backend default tick density is used.
    #[must_use]
    pub fn with_y_labels(mut self, count: usize) -> Self {
        self.grid.y_labels = Some(count);
        self
    }

    /// Returns the configured maximum number of primary Y-axis tick labels, if overridden.
    #[must_use]
    pub fn y_labels(&self) -> Option<usize> {
        self.grid.y_labels
    }

    /// Sets the maximum number of minor (light) grid lines between two consecutive major X ticks.
    ///
    /// For example, `1` draws a single midpoint line between adjacent major X ticks, while `0`
    /// disables minor X lines. Only takes effect when both `grid` and `minor_grid` are enabled.
    #[must_use]
    pub fn with_x_minor_lines(mut self, max_lines: usize) -> Self {
        self.x_minor_lines = Some(max_lines);
        self
    }

    /// Returns the configured maximum number of minor X grid lines per major interval, if set.
    #[must_use]
    pub fn x_minor_lines(&self) -> Option<usize> {
        self.x_minor_lines
    }

    /// Sets the maximum number of minor (light) grid lines between two consecutive major Y ticks.
    ///
    /// For example, `1` draws a single midpoint line between adjacent major Y ticks, while `0`
    /// disables minor Y lines. Only takes effect when both `grid` and `minor_grid` are enabled.
    #[must_use]
    pub fn with_y_minor_lines(mut self, max_lines: usize) -> Self {
        self.y_minor_lines = Some(max_lines);
        self
    }

    /// Returns the configured maximum number of minor Y grid lines per major interval, if set.
    #[must_use]
    pub fn y_minor_lines(&self) -> Option<usize> {
        self.y_minor_lines
    }

    /// Convenience builder setting the maximum number of minor (light) grid lines per major
    /// interval for both the X and Y axes.
    #[must_use]
    pub fn with_minor_lines(mut self, max_lines: usize) -> Self {
        self.x_minor_lines = Some(max_lines);
        self.y_minor_lines = Some(max_lines);
        self
    }

    /// Returns `true` when this chart binds at least one series to [`YAxis::Secondary`] or
    /// defines secondary Y-axis options (label, bounds, log scale, margin, or tick format).
    #[must_use]
    pub fn has_secondary_y(&self) -> bool {
        self.series.iter().any(|s| s.y_axis() == YAxis::Secondary)
            || self.y2_axis_label.is_some()
            || self.y2_min.is_some()
            || self.y2_max.is_some()
            || self.y2_label_area_size.is_some()
            || self.log_y2
            || !self.y2_tick_format.is_auto()
    }

    /// Attaches a 2D scalar [`Heatmap2D`] backdrop to this chart.
    ///
    /// By default, attaching a heatmap automatically displays a vertical [`Colorbar`] on the right
    /// (disable it with [`Self::with_colorbar`]`(false)`). Any [`Series`] added to the chart are
    /// rendered crisp on top of the heatmap.
    #[must_use]
    pub fn with_heatmap(mut self, heatmap: Heatmap2D) -> Self {
        self.heatmap = Some(Box::new(heatmap));
        self
    }

    /// Replaces or clears the optional [`Heatmap2D`] attached to this chart.
    pub fn set_heatmap(&mut self, heatmap: Option<Heatmap2D>) {
        self.heatmap = heatmap.map(Box::new);
    }

    /// Returns a read-only reference to the attached [`Heatmap2D`], if present.
    #[must_use]
    pub fn heatmap(&self) -> Option<&Heatmap2D> {
        self.heatmap.as_deref()
    }

    /// Returns a mutable reference to the attached [`Heatmap2D`], if present.
    pub fn heatmap_mut(&mut self) -> Option<&mut Heatmap2D> {
        self.heatmap.as_deref_mut()
    }

    /// Enables or disables the vertical [`Colorbar`] when a [`Heatmap2D`] is attached
    /// (defaults to `true`).
    #[must_use]
    pub fn with_colorbar(mut self, enabled: bool) -> Self {
        self.colorbar_enabled = enabled;
        self
    }

    /// Updates whether the vertical [`Colorbar`] is shown when a [`Heatmap2D`] is present.
    pub fn set_colorbar(&mut self, enabled: bool) {
        self.colorbar_enabled = enabled;
    }

    /// Returns whether the [`Colorbar`] flag is enabled (default `true`).
    #[must_use]
    pub const fn colorbar_enabled(&self) -> bool {
        self.colorbar_enabled
    }

    /// Returns `true` if a non-empty [`Heatmap2D`] is attached and the colorbar is enabled.
    #[must_use]
    pub fn has_colorbar(&self) -> bool {
        self.colorbar_enabled && self.heatmap.as_ref().is_some_and(|hm| !hm.is_empty())
    }

    /// Applies a custom [`Colorbar`] configuration (label, tick formatter, tick count) and enables
    /// colorbar display.
    #[must_use]
    pub fn with_colorbar_config(mut self, colorbar: Colorbar) -> Self {
        self.colorbar = colorbar;
        self.colorbar_enabled = true;
        self
    }

    /// Returns a read-only reference to this chart's [`Colorbar`] configuration.
    #[must_use]
    pub const fn colorbar(&self) -> &Colorbar {
        &self.colorbar
    }

    /// Sets the rotated description label on this chart's [`Colorbar`] (e.g. `"Power (dB)"`).
    #[must_use]
    pub fn z_label(mut self, label: impl Into<String>) -> Self {
        self.colorbar.label = Some(label.into());
        self
    }

    /// Returns the colorbar's Z-axis description label, if configured.
    #[must_use]
    pub fn z_axis_label(&self) -> Option<&str> {
        self.colorbar.label.as_deref()
    }

    /// Sets the [`TickFormat`] used for both [`Colorbar`] ticks and `(x, y, z)` heatmap hover tooltips.
    #[must_use]
    pub fn with_z_tick_format(mut self, format: TickFormat) -> Self {
        self.colorbar.set_tick_format(format);
        self
    }

    /// Updates the scalar Z [`TickFormat`] in place.
    pub fn set_z_tick_format(&mut self, format: TickFormat) {
        self.colorbar.set_tick_format(format);
    }

    /// Returns the active scalar Z [`TickFormat`] used for the colorbar and heatmap hover tooltips.
    #[must_use]
    pub fn z_tick_format(&self) -> &TickFormat {
        self.colorbar.tick_format()
    }
}

/// Validates a manual `[min, max]` axis range for finiteness, ordering, and positivity on log axes.
fn validate_axis_range(min: f32, max: f32, is_log: bool) -> Result<(), CartesiusError> {
    if !min.is_finite() || !max.is_finite() || min >= max {
        return Err(if is_log {
            CartesiusError::InvalidLogAxisRange { min, max }
        } else {
            CartesiusError::InvalidAxisRange { min, max }
        });
    }
    if is_log && min <= 0.0 {
        return Err(CartesiusError::InvalidLogAxisRange { min, max });
    }
    Ok(())
}

/// A regular 2D height-field surface `z = f(x, y)` rendered as color-mapped, depth-sorted quads
/// inside a [`Chart3D`].
///
/// Use [`Surface3D::from_fn`] for analytical functions or [`Surface3D::try_from_grid`] for
/// precomputed row-major height matrices (`z[iy * nx + ix]`).
#[derive(Clone, Debug)]
pub struct Surface3D {
    /// Optional legend label (empty labels are omitted from the legend).
    pub label: String,
    x_coords: Vec<f32>,
    y_coords: Vec<f32>,
    z_values: Vec<f32>,
    colormap: ColorMap,
    z_min: Option<f32>,
    z_max: Option<f32>,
    wireframe: bool,
    alpha: f64,
    texture: Option<Arc<RawImage>>,
    surface_id: u64,
}

impl PartialEq for Surface3D {
    fn eq(&self, other: &Self) -> bool {
        self.label == other.label
            && self.x_coords == other.x_coords
            && self.y_coords == other.y_coords
            && self.z_values == other.z_values
            && self.colormap == other.colormap
            && self.z_min == other.z_min
            && self.z_max == other.z_max
            && self.wireframe == other.wireframe
            && self.alpha == other.alpha
            && self.texture == other.texture
    }
}

impl Surface3D {
    /// Samples an analytical function `z = f(x, y)` on a regular `nx × ny` grid spanning
    /// `x_range` and `y_range`.
    ///
    /// Grid dimensions `< 2` or non-finite ranges produce an empty surface (at least a 2×2 grid
    /// is required to form surface quads).
    #[must_use]
    pub fn from_fn(
        label: impl Into<String>,
        x_range: (f32, f32),
        y_range: (f32, f32),
        nx: usize,
        ny: usize,
        f: impl Fn(f32, f32) -> f32,
    ) -> Self {
        if nx < 2
            || ny < 2
            || !x_range.0.is_finite()
            || !x_range.1.is_finite()
            || !y_range.0.is_finite()
            || !y_range.1.is_finite()
        {
            return Self {
                label: label.into(),
                x_coords: Vec::new(),
                y_coords: Vec::new(),
                z_values: Vec::new(),
                colormap: ColorMap::default(),
                z_min: None,
                z_max: None,
                wireframe: true,
                alpha: 0.9,
                texture: None,
                surface_id: next_surface_id(),
            };
        }

        let x_coords: Vec<f32> = (0..nx)
            .map(|ix| x_range.0 + (x_range.1 - x_range.0) * (ix as f32 / (nx - 1) as f32))
            .collect();
        let y_coords: Vec<f32> = (0..ny)
            .map(|iy| y_range.0 + (y_range.1 - y_range.0) * (iy as f32 / (ny - 1) as f32))
            .collect();
        let mut z_values = Vec::with_capacity(nx * ny);
        for &y in &y_coords {
            for &x in &x_coords {
                z_values.push(f(x, y));
            }
        }

        Self {
            label: label.into(),
            x_coords,
            y_coords,
            z_values,
            colormap: ColorMap::default(),
            z_min: None,
            z_max: None,
            wireframe: true,
            alpha: 0.9,
            texture: None,
            surface_id: next_surface_id(),
        }
    }

    /// Creates a [`Surface3D`] from explicit `x_coords`, `y_coords`, and a row-major `z_values`
    /// matrix of length `x_coords.len() * y_coords.len()` (`z[iy * nx + ix]`).
    ///
    /// Returns `None` if either axis has fewer than 2 samples or `z_values.len()` does not match
    /// `x_coords.len() * y_coords.len()`.
    #[must_use]
    pub fn try_from_grid(
        label: impl Into<String>,
        x_coords: Vec<f32>,
        y_coords: Vec<f32>,
        z_values: Vec<f32>,
    ) -> Option<Self> {
        let nx = x_coords.len();
        let ny = y_coords.len();
        if nx < 2 || ny < 2 {
            return None;
        }
        let expected = nx.checked_mul(ny)?;
        if z_values.len() != expected {
            return None;
        }
        Some(Self {
            label: label.into(),
            x_coords,
            y_coords,
            z_values,
            colormap: ColorMap::default(),
            z_min: None,
            z_max: None,
            wireframe: true,
            alpha: 0.9,
            texture: None,
            surface_id: next_surface_id(),
        })
    }

    /// Sets the [`ColorMap`] used to color surface quads by normalized Z height.
    #[must_use]
    pub fn with_colormap(mut self, colormap: ColorMap) -> Self {
        self.colormap = colormap;
        self
    }

    /// Sets a validated manual scalar Z color range `[min, max]` used for colormap normalization
    /// and 3D [`Colorbar`] display.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::InvalidAxisRange`] if `min >= max` or either bound is non-finite.
    pub fn try_with_z_range(mut self, min: f32, max: f32) -> Result<Self, CartesiusError> {
        validate_axis_range(min, max, false)?;
        self.z_min = Some(min);
        self.z_max = Some(max);
        Ok(self)
    }

    /// Sets a manual scalar Z color range `[min, max]` when valid (`min < max` and finite).
    #[must_use]
    pub fn with_z_range(mut self, min: f32, max: f32) -> Self {
        if validate_axis_range(min, max, false).is_ok() {
            self.z_min = Some(min);
            self.z_max = Some(max);
        }
        self
    }

    /// Returns the explicit `(z_min, z_max)` color bounds if configured.
    #[must_use]
    pub const fn z_range(&self) -> Option<(f32, f32)> {
        match (self.z_min, self.z_max) {
            (Some(lo), Some(hi)) => Some((lo, hi)),
            _ => None,
        }
    }

    /// Resolves finite `(z_min, z_max)` color bounds from manual overrides or finite data extrema.
    #[must_use]
    pub fn resolved_z_range(&self) -> (f32, f32) {
        let mut auto_lo = f32::INFINITY;
        let mut auto_hi = f32::NEG_INFINITY;
        for &z in &self.z_values {
            if z.is_finite() {
                auto_lo = auto_lo.min(z);
                auto_hi = auto_hi.max(z);
            }
        }
        if !auto_lo.is_finite() || !auto_hi.is_finite() {
            (auto_lo, auto_hi) = (0.0, 1.0);
        }
        let mut lo = self.z_min.unwrap_or(auto_lo);
        let mut hi = self.z_max.unwrap_or(auto_hi);
        if !lo.is_finite() || !hi.is_finite() {
            return (0.0, 1.0);
        }
        if (hi - lo).abs() < f32::EPSILON {
            lo -= 0.5;
            hi += 0.5;
        } else if lo > hi {
            std::mem::swap(&mut lo, &mut hi);
        }
        (lo, hi)
    }

    /// Enables or disables subtle wireframe quad outlines (enabled by default).
    #[must_use]
    pub fn with_wireframe(mut self, enabled: bool) -> Self {
        self.wireframe = enabled;
        self
    }

    /// Sets the surface fill opacity clamped to `0.05..=1.0` (defaults to `0.9`).
    #[must_use]
    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = if alpha.is_finite() {
            alpha.clamp(0.05, 1.0)
        } else {
            0.9
        };
        self
    }

    /// Returns the X grid coordinates.
    #[must_use]
    pub fn x_coords(&self) -> &[f32] {
        &self.x_coords
    }

    /// Returns the Y grid coordinates.
    #[must_use]
    pub fn y_coords(&self) -> &[f32] {
        &self.y_coords
    }

    /// Returns the row-major Z height values (`z[iy * nx + ix]`).
    #[must_use]
    pub fn z_values(&self) -> &[f32] {
        &self.z_values
    }

    /// Returns the configured [`ColorMap`].
    #[must_use]
    pub fn colormap(&self) -> ColorMap {
        self.colormap
    }

    /// Returns whether wireframe quad outlines are enabled.
    #[must_use]
    pub fn wireframe(&self) -> bool {
        self.wireframe
    }

    /// Returns the fill opacity (`0.05..=1.0`).
    #[must_use]
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// Drapes an RGB8 [`RawImage`] texture across the surface grid (`u` along X, `v` along Y).
    ///
    /// Inside native `iced` windows, textured surfaces are rendered with hardware-accelerated
    /// `wgpu` texture mapping and a `Depth32Float` Z-buffer. Headless vector/raster and HTML
    /// exports fall back to per-quad texture sampling.
    #[must_use]
    pub fn with_texture(mut self, image: RawImage) -> Self {
        self.texture = Some(Arc::new(image));
        self
    }

    /// Drapes a shared [`Arc<RawImage>`] texture across the surface grid without cloning pixel
    /// data.
    #[must_use]
    pub fn with_shared_texture(mut self, image: Arc<RawImage>) -> Self {
        self.texture = Some(image);
        self
    }

    /// Returns the optional RGB8 image texture attached to this surface.
    #[must_use]
    pub fn texture(&self) -> Option<&Arc<RawImage>> {
        self.texture.as_ref()
    }

    /// Returns the monotonic geometry identifier used for ABA-safe GPU mesh caching.
    #[must_use]
    pub(crate) fn surface_id(&self) -> u64 {
        self.surface_id
    }
}

/// Configuration and data for an interactive 3D Cartesian chart tile.
///
/// Defaults to `pitch = 0.5 rad`, `yaw = 0.5 rad`, and `scale = 0.7`. Every `Chart3D` tile inside
/// a [`crate::MultiChart`] automatically supports local mouse rotation, screen-space panning,
/// world-space scroll zooming, and double-click reset.
#[derive(Clone, Debug, PartialEq)]
pub struct Chart3D {
    /// Optional caption drawn at the top of the 3D chart.
    pub title: String,
    /// 3D data series rendered inside this chart.
    pub series: Vec<Series3D>,
    /// Optional X-axis label.
    pub x_label: Option<String>,
    /// Optional Y-axis label.
    pub y_label: Option<String>,
    /// Optional Z-axis label.
    pub z_label: Option<String>,
    /// Camera pitch angle in radians.
    pub pitch: f64,
    /// Camera yaw angle in radians.
    pub yaw: f64,
    /// Projection scale factor (defaults to `0.7`).
    pub scale: f64,
    surfaces: Vec<Surface3D>,
    legend_position: LegendPosition,
    x_tick_format: TickFormat,
    y_tick_format: TickFormat,
    z_tick_format: TickFormat,
    grid: GridConfig,
    z_labels: Option<usize>,
    minor_lines: Option<usize>,
    colorbar_enabled: bool,
    colorbar: Colorbar,
}

impl Default for Chart3D {
    fn default() -> Self {
        Self {
            title: String::new(),
            series: Vec::new(),
            x_label: None,
            y_label: None,
            z_label: None,
            pitch: 0.5,
            yaw: 0.5,
            scale: 0.7,
            surfaces: Vec::new(),
            legend_position: LegendPosition::default(),
            x_tick_format: TickFormat::default(),
            y_tick_format: TickFormat::default(),
            z_tick_format: TickFormat::default(),
            grid: GridConfig::default(),
            z_labels: None,
            minor_lines: None,
            colorbar_enabled: false,
            colorbar: Colorbar::default(),
        }
    }
}

impl Chart3D {
    /// Creates a new empty 3D chart with default orientation (`pitch = 0.5`, `yaw = 0.5`, `scale = 0.7`).
    #[must_use]
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            ..Default::default()
        }
    }

    /// Returns `true` if at least one surface on this 3D chart carries an image texture.
    #[must_use]
    pub(crate) fn has_textured_surface(&self) -> bool {
        self.surfaces.iter().any(|s| s.texture().is_some())
    }

    /// Replaces the 3D chart's series list.
    #[must_use]
    pub fn series(mut self, series: Vec<Series3D>) -> Self {
        self.series = series;
        self
    }

    /// Appends a single 3D series to the chart.
    #[must_use]
    pub fn add_series(mut self, series: Series3D) -> Self {
        self.series.push(series);
        self
    }

    /// Replaces the 3D chart's surface list.
    #[must_use]
    pub fn with_surfaces(mut self, surfaces: Vec<Surface3D>) -> Self {
        self.surfaces = surfaces;
        self
    }

    /// Appends a 3D height-field [`Surface3D`] to the chart.
    #[must_use]
    pub fn add_surface(mut self, surface: Surface3D) -> Self {
        self.surfaces.push(surface);
        self
    }

    /// Returns a read-only slice of all [`Surface3D`] meshes attached to this 3D chart.
    #[must_use]
    pub fn surfaces(&self) -> &[Surface3D] {
        &self.surfaces
    }

    /// Returns a mutable reference to all [`Surface3D`] meshes attached to this 3D chart.
    pub fn surfaces_mut(&mut self) -> &mut Vec<Surface3D> {
        &mut self.surfaces
    }

    /// Sets the [`LegendPosition`] for this 3D chart (defaults to [`LegendPosition::UpperRight`]).
    #[must_use]
    pub fn with_legend_position(mut self, position: LegendPosition) -> Self {
        self.legend_position = position;
        self
    }

    /// Returns the configured [`LegendPosition`] for this 3D chart.
    #[must_use]
    pub fn legend_position(&self) -> LegendPosition {
        self.legend_position
    }

    /// Sets axis labels for the X, Y, and Z axes.
    #[must_use]
    pub fn labels(
        mut self,
        x: impl Into<String>,
        y: impl Into<String>,
        z: impl Into<String>,
    ) -> Self {
        self.x_label = Some(x.into());
        self.y_label = Some(y.into());
        self.z_label = Some(z.into());
        self
    }

    /// Sets the camera pitch and yaw angles in radians.
    #[must_use]
    pub fn view_orientation(mut self, pitch: f64, yaw: f64) -> Self {
        self.pitch = pitch;
        self.yaw = yaw;
        self
    }

    /// Sets the 3D projection scale factor (clamped to strictly positive values).
    #[must_use]
    pub fn with_scale(mut self, scale: f64) -> Self {
        self.scale = if scale.is_finite() && scale > 0.0 {
            scale
        } else {
            0.7
        };
        self
    }

    /// Sets the [`TickFormat`] used for 3D X-axis tick labels.
    #[must_use]
    pub fn with_x_tick_format(mut self, format: TickFormat) -> Self {
        self.x_tick_format = format;
        self
    }

    /// Sets the [`TickFormat`] used for 3D Y-axis tick labels.
    #[must_use]
    pub fn with_y_tick_format(mut self, format: TickFormat) -> Self {
        self.y_tick_format = format;
        self
    }

    /// Sets the [`TickFormat`] used for 3D Z-axis tick labels.
    #[must_use]
    pub fn with_z_tick_format(mut self, format: TickFormat) -> Self {
        self.z_tick_format = format;
        self
    }

    /// Updates the 3D X-axis [`TickFormat`] in place.
    pub fn set_x_tick_format(&mut self, format: TickFormat) {
        self.x_tick_format = format;
    }

    /// Updates the 3D Y-axis [`TickFormat`] in place.
    pub fn set_y_tick_format(&mut self, format: TickFormat) {
        self.y_tick_format = format;
    }

    /// Updates the 3D Z-axis [`TickFormat`] in place.
    pub fn set_z_tick_format(&mut self, format: TickFormat) {
        self.z_tick_format = format;
    }

    /// Returns the active [`TickFormat`] for the 3D X axis.
    #[must_use]
    pub fn x_tick_format(&self) -> &TickFormat {
        &self.x_tick_format
    }

    /// Returns the active [`TickFormat`] for the 3D Y axis.
    #[must_use]
    pub fn y_tick_format(&self) -> &TickFormat {
        &self.y_tick_format
    }

    /// Returns the active [`TickFormat`] for the 3D Z axis.
    #[must_use]
    pub fn z_tick_format(&self) -> &TickFormat {
        &self.z_tick_format
    }

    /// Applies a reusable [`GridConfig`] (grid visibility, minor grid toggle, and X/Y tick label
    /// counts) to this 3D chart.
    #[must_use]
    pub fn with_grid_config(mut self, config: GridConfig) -> Self {
        self.grid = config;
        self
    }

    /// Returns the active [`GridConfig`] for this 3D chart.
    #[must_use]
    pub fn grid_config(&self) -> GridConfig {
        self.grid
    }

    /// Enables or disables 3D background grid lines (both major and minor) on the coordinate cube.
    ///
    /// Defaults to `true`. Axis edges and tick labels remain visible when the grid is disabled.
    #[must_use]
    pub fn with_grid(mut self, enabled: bool) -> Self {
        self.grid.enabled = enabled;
        self
    }

    /// Returns whether 3D background grid lines are enabled (default `true`).
    #[must_use]
    pub fn grid(&self) -> bool {
        self.grid.enabled
    }

    /// Enables or disables minor (light) intermediate 3D grid lines between major ticks.
    ///
    /// Defaults to `true` for full visual backwards compatibility with `0.3.x`. Set to `false`
    /// to draw only major grid lines aligned with the primary tick labels.
    #[must_use]
    pub fn with_minor_grid(mut self, enabled: bool) -> Self {
        self.grid.minor_grid = enabled;
        self
    }

    /// Returns whether minor (light) 3D grid lines are enabled (default `true`).
    #[must_use]
    pub fn minor_grid(&self) -> bool {
        self.grid.minor_grid
    }

    /// Sets the target maximum number of 3D X-axis tick labels.
    ///
    /// When unset (`None`), the renderer's default tick density heuristic is used.
    #[must_use]
    pub fn with_x_labels(mut self, count: usize) -> Self {
        self.grid.x_labels = Some(count);
        self
    }

    /// Returns the configured maximum number of 3D X-axis tick labels, if overridden.
    #[must_use]
    pub fn x_labels(&self) -> Option<usize> {
        self.grid.x_labels
    }

    /// Sets the target maximum number of 3D Y-axis tick labels.
    ///
    /// When unset (`None`), the renderer's default tick density heuristic is used.
    #[must_use]
    pub fn with_y_labels(mut self, count: usize) -> Self {
        self.grid.y_labels = Some(count);
        self
    }

    /// Returns the configured maximum number of 3D Y-axis tick labels, if overridden.
    #[must_use]
    pub fn y_labels(&self) -> Option<usize> {
        self.grid.y_labels
    }

    /// Sets the target maximum number of 3D Z-axis tick labels.
    ///
    /// When unset (`None`), the renderer's default tick density heuristic is used.
    #[must_use]
    pub fn with_z_labels(mut self, count: usize) -> Self {
        self.z_labels = Some(count);
        self
    }

    /// Returns the configured maximum number of 3D Z-axis tick labels, if overridden.
    #[must_use]
    pub fn z_labels(&self) -> Option<usize> {
        self.z_labels
    }

    /// Sets the maximum number of minor (light) 3D grid lines between consecutive major ticks
    /// across all three axes.
    ///
    /// When unset (`None`), defaults to `3` when `grid` and `minor_grid` are enabled.
    #[must_use]
    pub fn with_minor_lines(mut self, max_lines: usize) -> Self {
        self.minor_lines = Some(max_lines);
        self
    }

    /// Returns the configured maximum number of minor 3D grid lines per major interval, if set.
    #[must_use]
    pub fn minor_lines(&self) -> Option<usize> {
        self.minor_lines
    }

    /// Enables or disables a vertical [`Colorbar`] on the right side of this 3D chart showing the
    /// active [`Surface3D`] colormap and scalar Z scale (defaults to `false`).
    ///
    /// When enabled without an explicit [`Self::with_colorbar_label`], the colorbar reuses
    /// [`Self::z_label`] (if set) and [`Self::z_tick_format`].
    #[must_use]
    pub fn with_colorbar(mut self, enabled: bool) -> Self {
        self.colorbar_enabled = enabled;
        self
    }

    /// Updates whether the 3D [`Colorbar`] is displayed.
    pub fn set_colorbar(&mut self, enabled: bool) {
        self.colorbar_enabled = enabled;
    }

    /// Returns whether the 3D [`Colorbar`] flag is enabled (default `false`).
    #[must_use]
    pub const fn colorbar_enabled(&self) -> bool {
        self.colorbar_enabled
    }

    /// Enables the 3D [`Colorbar`] with a dedicated rotated description `label`.
    #[must_use]
    pub fn with_colorbar_label(mut self, label: impl Into<String>) -> Self {
        self.colorbar.label = Some(label.into());
        self.colorbar_enabled = true;
        self
    }

    /// Applies a custom [`Colorbar`] configuration and enables the 3D colorbar.
    #[must_use]
    pub fn with_colorbar_config(mut self, colorbar: Colorbar) -> Self {
        self.colorbar = colorbar;
        self.colorbar_enabled = true;
        self
    }

    /// Returns a read-only reference to this 3D chart's [`Colorbar`] configuration.
    #[must_use]
    pub const fn colorbar(&self) -> &Colorbar {
        &self.colorbar
    }

    /// Returns `true` if the 3D colorbar is enabled and at least one colormapped [`Surface3D`] is present.
    #[must_use]
    pub fn has_colorbar(&self) -> bool {
        self.colorbar_surface_spec().is_some()
    }

    /// Resolves the `(ColorMap, (z_min, z_max))` represented by this 3D chart's colorbar, if active.
    #[must_use]
    pub(crate) fn colorbar_surface_spec(&self) -> Option<(ColorMap, (f32, f32))> {
        if !self.colorbar_enabled {
            return None;
        }
        let mut iter = self.surfaces.iter().filter(|s| {
            s.texture().is_none()
                && s.x_coords().len() >= 2
                && s.y_coords().len() >= 2
                && s.z_values().len() >= s.x_coords().len() * s.y_coords().len()
        });
        let first = iter.next()?;
        let cmap = first.colormap();
        let (mut z_lo, mut z_hi) = first.resolved_z_range();
        for s in iter {
            if s.colormap() == cmap {
                let (lo, hi) = s.resolved_z_range();
                z_lo = z_lo.min(lo);
                z_hi = z_hi.max(hi);
            }
        }
        Some((cmap, (z_lo, z_hi)))
    }

    /// Returns the effective rotated description label for this 3D chart's colorbar (preferring
    /// `colorbar.label` and falling back to `z_label`).
    #[must_use]
    pub(crate) fn effective_colorbar_label(&self) -> Option<&str> {
        self.colorbar
            .label
            .as_deref()
            .or(self.z_label.as_deref())
            .filter(|s| !s.is_empty())
    }

    /// Returns the effective [`TickFormat`] for this 3D chart's colorbar (preferring an explicit
    /// `colorbar.tick_format` and falling back to `z_tick_format`).
    #[must_use]
    pub(crate) fn effective_colorbar_tick_format(&self) -> &TickFormat {
        if !self.colorbar.tick_format().is_auto() {
            self.colorbar.tick_format()
        } else {
            &self.z_tick_format
        }
    }
}

/// A single tile inside a [`crate::MultiChart`] grid.
#[derive(Clone, Debug, PartialEq)]
pub enum GridItem {
    /// A 2D Cartesian chart.
    Chart(SingleChart),
    /// A 3D Cartesian chart.
    Chart3D(Chart3D),
    /// A raw RGB8 image.
    Image(RawImage),
}

impl From<SingleChart> for GridItem {
    fn from(c: SingleChart) -> Self {
        Self::Chart(c)
    }
}

impl From<Chart3D> for GridItem {
    fn from(c: Chart3D) -> Self {
        Self::Chart3D(c)
    }
}

impl From<RawImage> for GridItem {
    fn from(img: RawImage) -> Self {
        Self::Image(img)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_rgb_len_prevents_u32_and_usize_overflow() {
        assert_eq!(expected_rgb_len(40_000, 40_000), Some(4_800_000_000));
        assert_eq!(expected_rgb_len(u32::MAX, u32::MAX), None);
    }

    #[test]
    fn raw_image_try_new_validates_dimensions_and_length() {
        assert_eq!(
            RawImage::try_new("empty", 0, 10, vec![]),
            Err(CartesiusError::InvalidImageDimensions {
                width: 0,
                height: 10
            })
        );
        assert_eq!(
            RawImage::try_new("short", 2, 2, vec![0; 10]),
            Err(CartesiusError::InvalidImageBuffer {
                width: 2,
                height: 2,
                expected: 12,
                actual: 10
            })
        );

        let mut img = RawImage::try_new("ok", 2, 2, vec![255; 12]).expect("valid image");
        assert_eq!(img.width(), 2);
        assert_eq!(img.height(), 2);
        assert_eq!(img.pixels().len(), 12);
        assert!(img.set_pixels(vec![0; 11]).is_err());
        assert!(img.set_pixels(vec![1; 12]).is_ok());
    }

    #[test]
    fn series_sliding_window_trims_excess_on_push_and_replace() {
        let mut s = Series::new(
            "s",
            SeriesStyle::Line {
                width: 2,
                color: None,
            },
        )
        .with_points((0..10).map(|i| (i as f32, i as f32)))
        .with_window(3);

        assert_eq!(s.points().len(), 3);
        assert_eq!(s.points()[0].x, 7.0);
        assert_eq!(s.points()[2].x, 9.0);

        s.push_point((10.0, 10.0));
        assert_eq!(s.points().len(), 3);
        assert_eq!(s.points()[0].x, 8.0);

        s.set_points((0..20).map(|i| (i as f32, i as f32)));
        assert_eq!(s.points().len(), 3);
        assert_eq!(s.points()[0].x, 17.0);
    }

    #[test]
    fn series3d_supports_windowing_and_color() {
        let mut s = Series3D::new(
            "helix",
            SeriesStyle::Scatter {
                radius: 4,
                filled: true,
                color: None,
            },
        )
        .with_color(10, 20, 30)
        .with_window(2);

        assert_eq!(s.style.color(), Some([10, 20, 30]));
        s.set_points((0..5).map(|i| (i as f32, 0.0, 0.0)));
        assert_eq!(s.points().len(), 2);
        assert_eq!(s.points()[0].x, 3.0);
    }

    #[test]
    fn chart3d_default_has_non_zero_scale() {
        let c = Chart3D::default();
        assert!((c.pitch - 0.5).abs() < f64::EPSILON);
        assert!((c.yaw - 0.5).abs() < f64::EPSILON);
        assert!((c.scale - 0.7).abs() < f64::EPSILON);
    }

    #[test]
    fn single_chart_validates_manual_ranges() {
        assert!(SingleChart::new("bad").try_with_x_range(5.0, 5.0).is_err());
        assert!(SingleChart::new("bad").try_with_x_range(10.0, 1.0).is_err());
        assert!(
            SingleChart::new("bad_log")
                .log_scale(true, false)
                .try_with_x_range(0.0, 10.0)
                .is_err()
        );
        assert!(
            SingleChart::new("good_log")
                .log_scale(true, false)
                .try_with_x_range(0.1, 10.0)
                .is_ok()
        );
    }

    #[test]
    fn colormap_sample_clamps_bounds_and_handles_nan() {
        assert_eq!(ColorMap::Viridis.sample(0.0), [68, 1, 84]);
        assert_eq!(ColorMap::Viridis.sample(-1.0), [68, 1, 84]);
        assert_eq!(ColorMap::Viridis.sample(f32::NAN), [68, 1, 84]);
        assert_eq!(ColorMap::Viridis.sample(1.0), [253, 231, 37]);
        assert_eq!(ColorMap::Viridis.sample(2.0), [253, 231, 37]);
        assert_eq!(ColorMap::Grayscale.sample(0.5), [135, 135, 135]);
    }

    #[test]
    fn series_histogram_bins_samples_and_handles_edge_cases() {
        let empty = Series::histogram("empty", &[], 5, None);
        assert!(empty.points().is_empty());

        let zero_bins = Series::histogram("zero", &[1.0, 2.0], 0, None);
        assert!(zero_bins.points().is_empty());

        let constant = Series::histogram("const", &[3.0, 3.0, 3.0], 4, Some([10, 20, 30]));
        assert_eq!(constant.points().len(), 4);
        let total_const: f32 = constant.points().iter().map(|p| p.y).sum();
        assert!((total_const - 3.0).abs() < 1e-5);

        let hist = Series::histogram(
            "samples",
            &[0.0, 0.2, 0.9, 1.5, 2.0, f32::NAN, f32::INFINITY],
            2,
            None,
        );
        assert_eq!(hist.points().len(), 2);
        assert!((hist.points()[0].y - 3.0).abs() < 1e-5);
        assert!((hist.points()[1].y - 2.0).abs() < 1e-5);
        assert!(matches!(
            hist.style,
            SeriesStyle::Bars {
                bar_width: Some(w),
                color: None
            } if (w - 0.9).abs() < 1e-5
        ));
    }

    #[test]
    fn surface3d_constructors_validate_grid_and_builders() {
        let s = Surface3D::from_fn("fn", (-1.0, 1.0), (0.0, 2.0), 4, 3, |x, y| x + y)
            .with_colormap(ColorMap::Plasma)
            .with_wireframe(false)
            .with_alpha(0.6);
        assert_eq!(s.x_coords().len(), 4);
        assert_eq!(s.y_coords().len(), 3);
        assert_eq!(s.z_values().len(), 12);
        assert_eq!(s.colormap(), ColorMap::Plasma);
        assert!(!s.wireframe());
        assert!((s.alpha() - 0.6).abs() < 1e-9);

        let invalid_tiny = Surface3D::from_fn("tiny", (0.0, 1.0), (0.0, 1.0), 1, 5, |x, _| x);
        assert!(invalid_tiny.z_values().is_empty());

        assert!(Surface3D::try_from_grid("bad", vec![0.0, 1.0], vec![0.0, 1.0], vec![1.0]).is_none());
        let ok = Surface3D::try_from_grid(
            "ok",
            vec![0.0, 1.0],
            vec![0.0, 1.0],
            vec![1.0, 2.0, 3.0, 4.0],
        )
        .expect("valid 2x2 grid");
        assert_eq!(ok.z_values(), &[1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn legend_position_defaults_and_overrides_work() {
        let c2 = SingleChart::new("2D");
        assert_eq!(c2.legend_position(), LegendPosition::UpperRight);
        assert_eq!(
            c2.with_legend_position(LegendPosition::Hidden)
                .legend_position(),
            LegendPosition::Hidden
        );

        let c3 = Chart3D::new("3D");
        assert_eq!(c3.legend_position(), LegendPosition::UpperRight);
        assert_eq!(
            c3.with_legend_position(LegendPosition::LowerLeft)
                .legend_position(),
            LegendPosition::LowerLeft
        );
    }

    #[test]
    fn tick_format_variants_and_zero_normalization_work() {
        // Negative zero normalization
        assert_eq!(TickFormat::Auto.format(-0.0), "0");
        assert_eq!(TickFormat::fixed(2).format(-0.0001), "0.00");
        assert_eq!(TickFormat::scientific(1).format(-0.0), "0.0e0");
        assert_eq!(TickFormat::percent(1).format(-0.00001), "0.0%");

        // Fixed, scientific, unit, percent, SI
        assert_eq!(TickFormat::fixed(2).format(3.5), "3.50");
        assert_eq!(TickFormat::scientific(2).format(0.00125), "1.25e-3");
        assert_eq!(TickFormat::unit(" °C").format(21.5), "21.5 °C");
        assert_eq!(TickFormat::unit_fixed(2, " mm").format(4.2), "4.20 mm");
        assert_eq!(TickFormat::percent(1).format(0.125), "12.5%");
        assert_eq!(TickFormat::si(1, "Hz").format(2400.0), "2.4 kHz");
        assert_eq!(TickFormat::si(2, "F").format(0.000_004_7), "4.70 µF");
        assert_eq!(TickFormat::si(1, "V").format(0.0), "0.0 V");

        // Time formats (elapsed & 64-bit UTC Unix offset including leap day)
        assert_eq!(TickFormat::minutes_seconds().format(125.0), "02:05");
        assert_eq!(TickFormat::minutes_seconds().format(-5.0), "-00:05");
        assert_eq!(TickFormat::hours_minutes_seconds().format(3661.0), "01:01:01");
        // 2024-02-29T12:34:56Z = 1_709_210_096 s (leap year)
        let utc = TickFormat::unix_offset(1_709_210_000, true);
        assert_eq!(utc.format(96.0), "2024-02-29 12:34:56");
        let utc_time_only = TickFormat::unix_offset(1_709_210_000, false);
        assert_eq!(utc_time_only.format(96.0), "12:34:56");

        // Error-bar deltas for Time / Custom stay in seconds / adaptive numbers
        assert_eq!(utc.format_delta(2.5), "2.5 s");
        let custom = TickFormat::custom(|v| format!("[{v:.0}]"));
        assert_eq!(custom.format(7.2), "[7]");
        assert_eq!(custom.format_delta(0.25), "0.25");

        // Clone / Debug / PartialEq support on TickFormat::Custom
        let cloned = custom.clone();
        assert_eq!(custom, cloned);
        assert!(format!("{custom:?}").contains("Custom"));
    }

    #[test]
    fn secondary_y_and_3d_tick_format_builders_behave_consistently() {
        let s_primary = Series::new("P", SeriesStyle::Line { width: 2, color: None });
        assert_eq!(s_primary.y_axis(), YAxis::Primary);

        let s_sec = Series::new("S", SeriesStyle::Line { width: 2, color: None }).on_secondary_y_axis();
        assert_eq!(s_sec.y_axis(), YAxis::Secondary);

        let plain = SingleChart::new("Plain");
        assert!(!plain.has_secondary_y());

        let dual = SingleChart::new("Dual")
            .add_series(s_sec)
            .y2_label("Phase")
            .with_log_y2(false)
            .try_with_y2_range(-180.0, 180.0)
            .expect("valid y2 range")
            .with_y2_tick_format(TickFormat::unit_fixed(0, "°"))
            .with_y2_label_area_size(72);

        assert!(dual.has_secondary_y());
        assert_eq!(dual.y2_axis_label(), Some("Phase"));
        assert_eq!(dual.y2_min(), Some(-180.0));
        assert_eq!(dual.y2_max(), Some(180.0));
        assert_eq!(dual.y2_label_area_size(), Some(72));
        assert_eq!(dual.y2_tick_format().format(-90.0), "-90°");

        assert!(
            SingleChart::new("LogY2")
                .with_log_y2(true)
                .try_with_y2_range(-1.0, 10.0)
                .is_err()
        );

        let c3 = Chart3D::new("3D")
            .with_x_tick_format(TickFormat::unit(" mm"))
            .with_y_tick_format(TickFormat::fixed(2))
            .with_z_tick_format(TickFormat::scientific(1));
        assert_eq!(c3.x_tick_format().format(5.0), "5 mm");
        assert_eq!(c3.y_tick_format().format(1.5), "1.50");
        assert_eq!(c3.z_tick_format().format(1000.0), "1.0e3");
    }

    #[test]
    fn single_chart_grid_and_label_count_defaults_and_builders() {
        let default_chart = SingleChart::new("Default");
        assert!(default_chart.grid());
        assert!(default_chart.minor_grid());
        assert_eq!(default_chart.x_labels(), None);
        assert_eq!(default_chart.y_labels(), None);
        assert_eq!(default_chart.x_minor_lines(), None);
        assert_eq!(default_chart.y_minor_lines(), None);

        let custom_chart = SingleChart::new("Custom")
            .with_grid(false)
            .with_minor_grid(false)
            .with_x_labels(5)
            .with_y_labels(4)
            .with_x_minor_lines(2)
            .with_y_minor_lines(1);
        assert!(!custom_chart.grid());
        assert!(!custom_chart.minor_grid());
        assert_eq!(custom_chart.x_labels(), Some(5));
        assert_eq!(custom_chart.y_labels(), Some(4));
        assert_eq!(custom_chart.x_minor_lines(), Some(2));
        assert_eq!(custom_chart.y_minor_lines(), Some(1));

        let both_minor = SingleChart::new("Both").with_minor_lines(3);
        assert_eq!(both_minor.x_minor_lines(), Some(3));
        assert_eq!(both_minor.y_minor_lines(), Some(3));

        let default_3d = Chart3D::new("Default 3D");
        assert!(default_3d.grid());
        assert!(default_3d.minor_grid());
        assert_eq!(default_3d.x_labels(), None);
        assert_eq!(default_3d.y_labels(), None);
        assert_eq!(default_3d.z_labels(), None);
        assert_eq!(default_3d.minor_lines(), None);

        let custom_3d = Chart3D::new("Custom 3D")
            .with_grid(false)
            .with_minor_grid(false)
            .with_x_labels(4)
            .with_y_labels(5)
            .with_z_labels(3)
            .with_minor_lines(1);
        assert!(!custom_3d.grid());
        assert!(!custom_3d.minor_grid());
        assert_eq!(custom_3d.x_labels(), Some(4));
        assert_eq!(custom_3d.y_labels(), Some(5));
        assert_eq!(custom_3d.z_labels(), Some(3));
        assert_eq!(custom_3d.minor_lines(), Some(1));

        let shared = GridConfig::default()
            .with_enabled(true)
            .with_minor_grid(false)
            .with_x_labels(6)
            .with_y_labels(5);
        let composed_2d = SingleChart::new("Composed 2D").with_grid_config(shared);
        let composed_3d = Chart3D::new("Composed 3D")
            .with_grid_config(shared)
            .with_z_labels(4);
        assert_eq!(composed_2d.grid_config(), shared);
        assert_eq!(composed_3d.grid_config(), shared);
        assert!(!composed_2d.minor_grid());
        assert_eq!(composed_2d.x_labels(), Some(6));
        assert_eq!(composed_3d.y_labels(), Some(5));
        assert_eq!(composed_3d.z_labels(), Some(4));
    }

    #[test]
    fn series_style_constructors_and_color_helpers_work_across_variants() {
        let line = SeriesStyle::line(2);
        assert_eq!(line, SeriesStyle::Line { width: 2, color: None });
        assert_eq!(line.color(), None);

        let colored_line = line.with_color([30, 136, 229]);
        assert_eq!(colored_line.color(), Some([30, 136, 229]));
        assert_eq!(colored_line.with_auto_color(), line);

        let scatter = SeriesStyle::scatter(4).with_color([229, 57, 53]);
        assert_eq!(
            scatter,
            SeriesStyle::Scatter {
                radius: 4,
                filled: true,
                color: Some([229, 57, 53]),
            }
        );
        assert_eq!(scatter.with_auto_color(), SeriesStyle::scatter(4));

        let hollow = SeriesStyle::scatter_outlined(5);
        assert_eq!(
            hollow,
            SeriesStyle::Scatter {
                radius: 5,
                filled: false,
                color: None,
            }
        );

        let bars = SeriesStyle::bars().with_color([67, 160, 71]);
        assert_eq!(
            bars,
            SeriesStyle::Bars {
                bar_width: None,
                color: Some([67, 160, 71]),
            }
        );
        assert_eq!(bars.with_auto_color(), SeriesStyle::bars());

        let fixed_bars = SeriesStyle::bars_with_width(0.5);
        assert_eq!(
            fixed_bars,
            SeriesStyle::Bars {
                bar_width: Some(0.5),
                color: None,
            }
        );
    }

    #[test]
    fn surface3d_texture_builders_and_raw_image_sampling_work() {
        // 2x2 image: top-left red, top-right green, bottom-left blue, bottom-right white
        let pixels = vec![
            255, 0, 0, 0, 255, 0, // row 0
            0, 0, 255, 255, 255, 255, // row 1
        ];
        let img = RawImage::try_new("Checker", 2, 2, pixels).expect("valid 2x2 image");
        assert_eq!(img.sample_rgb(0.0, 0.0), [255, 0, 0]);
        assert_eq!(img.sample_rgb(1.0, 0.0), [0, 255, 0]);
        assert_eq!(img.sample_rgb(0.0, 1.0), [0, 0, 255]);
        assert_eq!(img.sample_rgb(1.0, 1.0), [255, 255, 255]);
        assert_eq!(img.sample_rgb(-0.5, 2.0), [0, 0, 255]);
        assert_eq!(img.sample_rgb(f32::NAN, f32::INFINITY), [255, 0, 0]);

        let s1 = Surface3D::from_fn("Tex", (0.0, 1.0), (0.0, 1.0), 4, 4, |x, y| x + y)
            .with_texture(img.clone());
        assert_eq!(s1.texture().map(|t| (t.width(), t.height())), Some((2, 2)));

        let shared = Arc::new(img);
        let s2 = Surface3D::from_fn("Shared", (0.0, 1.0), (0.0, 1.0), 4, 4, |x, y| x - y)
            .with_shared_texture(Arc::clone(&shared));
        assert!(s2.texture().is_some());

        let chart = Chart3D::new("3D").add_surface(s2);
        assert!(chart.has_textured_surface());
        assert!(!Chart3D::new("Plain").has_textured_surface());
    }

    #[test]
    fn raw_image_display_options_and_try_replace_work() {
        let mut img = RawImage::try_new("Buffer", 2, 2, vec![10; 12])
            .expect("valid 2x2 image");
        assert_eq!(img.fit(), ImageFit::Contain);
        assert_eq!(img.padding(), 6);
        assert!(!img.box_select());

        img = img
            .with_fit(ImageFit::Fill)
            .with_padding(0)
            .with_box_select(true);
        assert_eq!(img.fit(), ImageFit::Fill);
        assert_eq!(img.padding(), 0);
        assert!(img.box_select());

        // Atomic resize to 4x3 preserves title and display options
        img.try_replace(4, 3, vec![42; 4 * 3 * 3])
            .expect("valid 4x3 replacement");
        assert_eq!(img.title, "Buffer");
        assert_eq!(img.width(), 4);
        assert_eq!(img.height(), 3);
        assert_eq!(img.pixels().len(), 36);
        assert_eq!(img.fit(), ImageFit::Fill);
        assert_eq!(img.padding(), 0);
        assert!(img.box_select());

        // Invalid dimensions or buffer lengths leave existing image intact
        assert_eq!(
            img.try_replace(0, 3, Vec::new()),
            Err(CartesiusError::InvalidImageDimensions {
                width: 0,
                height: 3,
            })
        );
        assert_eq!(
            img.try_replace(3, 3, vec![0; 10]),
            Err(CartesiusError::InvalidImageBuffer {
                width: 3,
                height: 3,
                expected: 27,
                actual: 10,
            })
        );
        assert_eq!(img.width(), 4);
        assert_eq!(img.height(), 3);
        assert_eq!(img.pixels().len(), 36);
    }

    #[test]
    fn raw_image_rgba_zero_copy_constructors_and_conversions_work() {
        assert_eq!(expected_rgba_len(4, 3), Some(48));
        assert_eq!(expected_rgba_len(u32::MAX, u32::MAX), None);

        let raw = Bytes::from(vec![
            255, 0, 0, 255, 0, 255, 0, 200, // row 0
            0, 0, 255, 128, 10, 20, 30, 255, // row 1
        ]);
        let ptr = raw.as_ptr();
        let mut img = RawImage::try_new_rgba("RGBA 2x2", 2, 2, raw)
            .expect("valid 2x2 RGBA8")
            .with_fit(ImageFit::Cover)
            .with_padding(2)
            .with_box_select(true);

        assert!(img.is_rgba());
        assert_eq!(img.width(), 2);
        assert_eq!(img.height(), 2);
        assert_eq!(img.pixels().len(), 16);
        // Zero-copy pointer identity on rgba_bytes and to_rgba_bytes
        assert_eq!(img.rgba_bytes().map(|b| b.as_ptr()), Some(ptr));
        assert_eq!(img.to_rgba_bytes().as_ptr(), ptr);
        // Sampling and RGB conversion ignore alpha cleanly
        assert_eq!(img.sample_rgb(0.0, 0.0), [255, 0, 0]);
        assert_eq!(img.sample_rgb(1.0, 0.0), [0, 255, 0]);
        assert_eq!(img.sample_rgb(0.0, 1.0), [0, 0, 255]);
        assert_eq!(img.sample_rgb(1.0, 1.0), [10, 20, 30]);
        assert_eq!(
            img.to_rgb_bytes().as_ref(),
            &[255, 0, 0, 0, 255, 0, 0, 0, 255, 10, 20, 30]
        );

        // Same-size set_rgba_pixels & atomic resize try_replace_rgba
        let next = Bytes::from([7, 8, 9, 255].repeat(4));
        img.set_rgba_pixels(next).expect("set_rgba_pixels");
        assert_eq!(img.sample_rgb(0.5, 0.5), [7, 8, 9]);

        let resized = Bytes::from([100, 110, 120, 255].repeat(6));
        let resized_ptr = resized.as_ptr();
        img.try_replace_rgba(3, 2, resized)
            .expect("try_replace_rgba");
        assert_eq!(img.width(), 3);
        assert_eq!(img.height(), 2);
        assert_eq!(img.fit(), ImageFit::Cover);
        assert_eq!(img.padding(), 2);
        assert!(img.box_select());
        assert_eq!(img.rgba_bytes().map(|b| b.as_ptr()), Some(resized_ptr));

        // Validation errors preserve existing buffer
        assert_eq!(
            img.try_replace_rgba(0, 2, Bytes::new()),
            Err(CartesiusError::InvalidImageDimensions {
                width: 0,
                height: 2,
            })
        );
        assert_eq!(
            img.try_replace_rgba(3, 2, Bytes::from(vec![0; 18])),
            Err(CartesiusError::InvalidImageBuffer {
                width: 3,
                height: 2,
                expected: 24,
                actual: 18,
            })
        );
        assert_eq!(img.width(), 3);
        assert_eq!(img.height(), 2);
    }

    #[test]
    fn raw_image_and_surface3d_monotonic_ids_prevent_aba_while_preserving_equality() {
        let mut img1 = RawImage::try_new("A", 2, 2, vec![1; 12]).expect("img1");
        let img2 = RawImage::try_new("A", 2, 2, vec![1; 12]).expect("img2");
        assert_eq!(img1, img2);
        assert_ne!(img1.content_id(), img2.content_id());

        let id_before = img1.content_id();
        let cloned = img1.clone();
        assert_eq!(cloned.content_id(), id_before);

        img1.set_pixels(vec![2; 12]).expect("set_pixels");
        let id_after_set = img1.content_id();
        assert!(id_after_set > id_before);

        img1.try_replace_rgba(2, 2, Bytes::from([3, 4, 5, 255].repeat(4)))
            .expect("try_replace_rgba");
        assert!(img1.content_id() > id_after_set);

        let s1 = Surface3D::from_fn("S", (0.0, 1.0), (0.0, 1.0), 3, 3, |x, y| x + y);
        let s2 = Surface3D::from_fn("S", (0.0, 1.0), (0.0, 1.0), 3, 3, |x, y| x + y);
        assert_eq!(s1, s2);
        assert_ne!(s1.surface_id(), s2.surface_id());
        assert_eq!(s1.clone().surface_id(), s1.surface_id());
    }

    #[test]
    fn heatmap2d_sampling_push_column_flip_y_and_colormaps_work() {
        // Diverging Coolwarm midpoint is neutral light gray, and Inferno/Cividis endpoints clamp cleanly
        assert_eq!(ColorMap::Coolwarm.sample(0.5), [221, 221, 221]);
        assert_eq!(ColorMap::Inferno.sample(0.0), [0, 0, 4]);
        assert_eq!(ColorMap::Cividis.sample(1.0), [253, 234, 69]);

        // Validation errors on try_from_grid
        assert!(matches!(
            Heatmap2D::try_from_grid((0.0, 1.0), (0.0, 1.0), 0, 2, vec![]),
            Err(CartesiusError::InvalidGridData { nx: 0, ny: 2, .. })
        ));
        assert!(matches!(
            Heatmap2D::try_from_grid((2.0, 1.0), (0.0, 1.0), 2, 2, vec![0.0; 4]),
            Err(CartesiusError::InvalidAxisRange { .. })
        ));
        assert!(matches!(
            Heatmap2D::try_from_grid((0.0, 1.0), (0.0, 1.0), 2, 2, vec![1.0, 2.0, 3.0]),
            Err(CartesiusError::InvalidGridData {
                expected: 4,
                actual: 3,
                ..
            })
        ));

        // 2x2 discrete vs bilinear sampling + flip_y + push_column
        let hm = Heatmap2D::try_from_grid(
            (0.0, 2.0),
            (0.0, 2.0),
            2,
            2,
            vec![
                10.0, 20.0, // iy = 0 (bottom)
                30.0, 40.0, // iy = 1 (top)
            ],
        )
        .expect("valid 2x2 heatmap");
        assert_eq!(hm.resolved_z_range(), (10.0, 40.0));
        assert_eq!(hm.sample_value(0.25, 0.25), Some(10.0));
        assert_eq!(hm.sample_value(1.75, 1.75), Some(40.0));
        assert_eq!(hm.sample_value(-0.1, 1.0), None);

        // Bilinear center of 4 cells (1.0, 1.0) equals exact average 25.0
        let hm_interp = hm.clone().with_interpolate(true);
        let mid = hm_interp.sample_value(1.0, 1.0).expect("mid sample");
        assert!((mid - 25.0).abs() < 1e-4, "expected 25.0, got {mid}");

        // flip_y swaps bottom and top rows
        let flipped = hm.clone().flip_y();
        assert_eq!(flipped.sample_value(0.25, 0.25), Some(30.0));
        assert_eq!(flipped.sample_value(0.25, 1.75), Some(10.0));

        // push_column shifts left and appends new right column while bumping heatmap_id
        let mut streaming = hm;
        let id0 = streaming.heatmap_id();
        streaming
            .push_column(&[50.0, 60.0], (1.0, 3.0))
            .expect("push_column");
        assert!(streaming.heatmap_id() > id0);
        assert_eq!(streaming.x_range(), (1.0, 3.0));
        assert_eq!(streaming.z_values(), &[20.0, 50.0, 40.0, 60.0]);

        // SingleChart & Chart3D colorbar flags
        let chart = SingleChart::new("HM")
            .with_heatmap(streaming)
            .z_label("Power")
            .with_z_tick_format(TickFormat::unit_fixed(0, " dB"));
        assert!(chart.has_colorbar());
        assert_eq!(chart.z_axis_label(), Some("Power"));
        assert!(!chart.clone().with_colorbar(false).has_colorbar());

        let c3 = Chart3D::new("3D")
            .add_surface(
                Surface3D::from_fn("S", (-1.0, 1.0), (-1.0, 1.0), 4, 4, |x, y| x - y)
                    .with_colormap(ColorMap::Coolwarm)
                    .with_z_range(-2.0, 2.0),
            )
            .labels("X", "Y", "Potential")
            .with_colorbar(true);
        assert!(c3.has_colorbar());
        assert_eq!(c3.colorbar_surface_spec(), Some((ColorMap::Coolwarm, (-2.0, 2.0))));
        assert_eq!(c3.effective_colorbar_label(), Some("Potential"));
    }
}
