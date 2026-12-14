//! Core data structures for 2D charts, 3D charts, and raw RGB8 images.
//!
//! Types in this module follow a fluent builder pattern (`with_*`, `add_series`, `x_label`,
//! `y_label`) for ergonomic construction while enforcing invariants at the boundary (e.g.,
//! validated RGB8 buffer lengths in [`RawImage::try_new`], validated axis bounds in
//! [`SingleChart::try_with_x_range`], and bounded sliding windows in [`Series`] / [`Series3D`]).

use std::collections::VecDeque;
use std::num::NonZeroUsize;

use crate::error::CartesiusError;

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

/// A validated raw RGB8 image buffer displayed inside a [`crate::MultiChart`] tile.
///
/// The buffer is guaranteed to contain exactly `width * height * 3` bytes (tightly packed
/// `R, G, B` triples in row-major order) with non-zero dimensions. When placed into a
/// [`crate::MultiChart`], `cartesius` converts it once into a zero-copy `bytes::Bytes` RGBA8 GPU
/// texture handle so redraws require no CPU re-encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawImage {
    /// Optional caption drawn above the image.
    pub title: String,
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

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
            pixels,
        })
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

    /// Returns the underlying RGB8 pixel slice.
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Replaces the RGB8 pixel buffer after validating its byte length.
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
        self.pixels = new_pixels;
        Ok(())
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

/// Visual representation of a 2D or 3D data series.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
}

impl SeriesStyle {
    /// Returns the optional RGB color configured on this style.
    #[must_use]
    pub(crate) fn color(&self) -> Option<[u8; 3]> {
        match *self {
            Self::Line { color, .. } | Self::Scatter { color, .. } => color,
        }
    }

    /// Updates the RGB color configured on this style.
    pub(crate) fn set_color(&mut self, new_color: Option<[u8; 3]>) {
        match self {
            Self::Line { color, .. } | Self::Scatter { color, .. } => *color = new_color,
        }
    }
}

/// A 2D data series with optional sliding-window capacity.
///
/// Points are stored in a [`VecDeque`] so appending live streaming samples via
/// [`Series::push_point`] and evicting oldest points when `window_len` is reached runs in O(1)
/// amortized time.
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    /// Legend label for the series (empty labels are omitted from the legend).
    pub label: String,
    points: VecDeque<PointData>,
    window_len: Option<NonZeroUsize>,
    /// Visual style used to render this series.
    pub style: SeriesStyle,
}

impl Series {
    /// Creates an empty 2D series with no sliding-window cap.
    #[must_use]
    pub fn new(label: impl Into<String>, style: SeriesStyle) -> Self {
        Self {
            label: label.into(),
            points: VecDeque::new(),
            window_len: None,
            style,
        }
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
}
