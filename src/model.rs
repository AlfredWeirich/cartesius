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

#[inline]
fn next_image_content_id() -> u64 {
    NEXT_IMAGE_CONTENT_ID.fetch_add(1, Ordering::Relaxed)
}

#[inline]
fn next_surface_id() -> u64 {
    NEXT_SURFACE_ID.fetch_add(1, Ordering::Relaxed)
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

/// Perceptual and scientific color maps for scalar height fields such as [`Surface3D`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorMap {
    /// Perceptually uniform dark-purple → teal → yellow palette (default).
    #[default]
    Viridis,
    /// Perceptually uniform indigo → magenta → bright-yellow palette.
    Plasma,
    /// High-contrast blue → cyan → green → yellow → red scientific palette.
    Turbo,
    /// Monochrome dark → bright luminance ramp.
    Grayscale,
}

impl ColorMap {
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
        let stops: &[[u8; 3]] = match self {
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
            Self::Turbo => &[
                [48, 18, 59],
                [40, 188, 235],
                [164, 252, 60],
                [251, 126, 33],
                [122, 4, 3],
            ],
            Self::Grayscale => &[[20, 20, 20], [135, 135, 135], [245, 245, 245]],
        };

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
}
