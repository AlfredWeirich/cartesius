//! Configurable visual themes (light/dark/custom) for `cartesius` charts and image tiles.

use plotters::prelude::{Color, RGBAColor, RGBColor};

/// Visual color theme applied to 2D charts, 3D charts, and image tiles.
///
/// Use [`ChartTheme::light`] or [`ChartTheme::dark`] for built-in presets, or construct a custom
/// theme by setting RGB color triples and alpha opacities directly.
///
/// # Examples
///
/// ```
/// use cartesius::{ChartTheme, MultiChart};
///
/// let grid = MultiChart::default().with_theme(ChartTheme::dark());
/// assert_eq!(grid.theme(), ChartTheme::dark());
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChartTheme {
    /// Optional RGB background fill for each tile (`None` leaves the parent background).
    pub background: Option<[u8; 3]>,
    /// Primary text and axis color (captions, axis labels, tick labels).
    pub foreground: [u8; 3],
    /// Grid line RGB color.
    pub grid: [u8; 3],
    /// Opacity (`0.0..=1.0`) applied to grid lines.
    pub grid_alpha: f64,
    /// Legend box background RGB color.
    pub legend_background: [u8; 3],
    /// Opacity (`0.0..=1.0`) applied to the legend box background.
    pub legend_background_alpha: f64,
    /// Legend box border RGB color.
    pub legend_border: [u8; 3],
    /// Opacity (`0.0..=1.0`) applied to the legend box border.
    pub legend_border_alpha: f64,
}

impl Default for ChartTheme {
    fn default() -> Self {
        Self::light()
    }
}

impl ChartTheme {
    /// Default light theme with visible neutral grid lines and dark typography.
    #[must_use]
    pub const fn light() -> Self {
        Self {
            background: None,
            foreground: [30, 30, 30],
            grid: [0, 0, 0],
            grid_alpha: 0.14,
            legend_background: [255, 255, 255],
            legend_background_alpha: 0.9,
            legend_border: [0, 0, 0],
            legend_border_alpha: 0.5,
        }
    }

    /// Dark theme with deep slate tile background and light typography/grid lines.
    #[must_use]
    pub const fn dark() -> Self {
        Self {
            background: Some([24, 26, 32]),
            foreground: [230, 234, 240],
            grid: [255, 255, 255],
            grid_alpha: 0.18,
            legend_background: [36, 40, 48],
            legend_background_alpha: 0.92,
            legend_border: [200, 205, 215],
            legend_border_alpha: 0.5,
        }
    }

    /// Converts the optional background color into a `plotters` [`RGBColor`].
    pub(crate) fn background_rgb(&self) -> Option<RGBColor> {
        self.background.map(|[r, g, b]| RGBColor(r, g, b))
    }

    /// Converts the foreground text/axis color into a `plotters` [`RGBColor`].
    pub(crate) fn foreground_rgb(&self) -> RGBColor {
        let [r, g, b] = self.foreground;
        RGBColor(r, g, b)
    }

    /// Converts the grid color and clamped alpha into a `plotters` [`RGBAColor`].
    pub(crate) fn grid_rgba(&self) -> RGBAColor {
        let [r, g, b] = self.grid;
        RGBColor(r, g, b).mix(self.grid_alpha.clamp(0.0, 1.0))
    }

    /// Converts the legend background color and clamped alpha into a `plotters` [`RGBAColor`].
    pub(crate) fn legend_bg_rgba(&self) -> RGBAColor {
        let [r, g, b] = self.legend_background;
        RGBColor(r, g, b).mix(self.legend_background_alpha.clamp(0.0, 1.0))
    }

    /// Converts the legend border color and clamped alpha into a `plotters` [`RGBAColor`].
    pub(crate) fn legend_border_rgba(&self) -> RGBAColor {
        let [r, g, b] = self.legend_border;
        RGBColor(r, g, b).mix(self.legend_border_alpha.clamp(0.0, 1.0))
    }
}
