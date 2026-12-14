//! Scientific 2D error-bar showcase demonstrating vertical uncertainty bars (`PointData::with_y_err`)
//! across linear, semi-logarithmic, scatter, and line series.
//!
//! Displays a 2×2 interactive grid:
//! - **Radioactive Decay (Linear):** Measured counts with `±σ` error bars, a highlighted
//!   high-uncertainty outlier at `t = 25 min`, and an exponential decay reference curve.
//! - **Radioactive Decay (Semi-Log Y):** The same measurements on a logarithmic Y axis,
//!   demonstrating log-safe auto-scaling and viewport/domain clipping when `y - y_err <= 0`.
//! - **Fit Residuals:** `Measured − Model` residuals with `±σ` bars synchronized via
//!   `.with_linked_x_group("decay")`.
//! - **Calibration Curve (Line + Error Bars):** Demonstrates error bars rendered cleanly
//!   underneath a `SeriesStyle::Line` series.
//!
//! Hover any measurement to inspect its formatted `y ± σ` uncertainty in the tooltip, or zoom/pan
//! to verify clean viewport clipping of stems and caps.
//!
//! Run with:
//! ```bash
//! cargo run --example error_bars
//! ```

use cartesius::{ChartTheme, GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
use iced::{
    Element, Length,
    widget::{Column, Row, button, container, text},
};

/// Launches the interactive 2D error-bar showcase window.
fn main() -> iced::Result {
    iced::application(ErrorBarApp::new, ErrorBarApp::update, ErrorBarApp::view)
        .title("Cartesius – Vertical Error Bars (±σ)")
        .antialiasing(true)
        .run()
}

/// Application state holding the 2×2 error-bar [`MultiChart`] grid and toolbar toggles.
struct ErrorBarApp {
    multi_chart: MultiChart,
    dark_mode: bool,
    crosshair_enabled: bool,
}

/// UI messages emitted by the toolbar buttons.
#[derive(Debug, Clone, Copy)]
enum Message {
    /// Toggles between [`ChartTheme::light`] and [`ChartTheme::dark`].
    ToggleTheme,
    /// Toggles hover crosshairs and `y ± σ` tooltips across all 2D tiles.
    ToggleCrosshair,
    /// Resets pan and zoom on all tiles back to their auto-scaled bounds.
    ResetAll,
}

impl ErrorBarApp {
    /// Constructs the 2×2 scientific error-bar dashboard.
    fn new() -> Self {
        let multi_chart = MultiChart::new(vec![
            GridItem::from(make_decay_chart(false)),
            GridItem::from(make_decay_chart(true)),
            GridItem::from(make_residuals_chart()),
            GridItem::from(make_calibration_line_chart()),
        ])
        .with_theme(ChartTheme::light());

        Self {
            multi_chart,
            dark_mode: false,
            crosshair_enabled: true,
        }
    }

    /// Handles toolbar button presses.
    fn update(&mut self, message: Message) {
        match message {
            Message::ToggleTheme => {
                self.dark_mode = !self.dark_mode;
                let theme = if self.dark_mode {
                    ChartTheme::dark()
                } else {
                    ChartTheme::light()
                };
                self.multi_chart.set_theme(theme);
            }
            Message::ToggleCrosshair => {
                self.crosshair_enabled = !self.crosshair_enabled;
                self.multi_chart.set_all_crosshair(self.crosshair_enabled);
            }
            Message::ResetAll => {
                self.multi_chart.reset_all_2d_views();
            }
        }
    }

    /// Renders the toolbar above the 2×2 error-bar grid.
    fn view(&self) -> Element<'_, Message> {
        let theme_label = if self.dark_mode {
            "Switch to Light Theme"
        } else {
            "Switch to Dark Theme"
        };
        let crosshair_label = if self.crosshair_enabled {
            "Crosshair: ON"
        } else {
            "Crosshair: OFF"
        };

        let toolbar = Row::new()
            .spacing(12)
            .align_y(iced::Alignment::Center)
            .push(button(text(theme_label)).on_press(Message::ToggleTheme))
            .push(button(text(crosshair_label)).on_press(Message::ToggleCrosshair))
            .push(button(text("Reset All Views")).on_press(Message::ResetAll))
            .push(text(
                "Hover for y ± σ tooltip | Drag: Pan | Cmd/Ctrl+Drag: Box Zoom | Scroll: Zoom | Double-click: Reset",
            ));

        let content = Column::new()
            .spacing(10)
            .width(Length::Fill)
            .height(Length::Fill)
            .push(toolbar)
            .push(self.multi_chart.to_element());

        container(content)
            .padding(10)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }
}

/// Deterministic synthetic radioactive decay measurements `(t_min, measured_counts, sigma)`.
///
/// Follows `N(t) = 500 * exp(-t / 14)` with deterministic noise, a high-uncertainty outlier at
/// `t = 25 min`, and a low-count tail point where `y - sigma <= 0` to exercise log-Y clipping.
fn decay_measurements() -> Vec<(f32, f32, f32)> {
    const OFFSETS: [f32; 13] = [
        11.0, -16.0, 9.0, -7.0, 14.0, 82.0, -10.0, 8.0, -6.0, 5.0, -4.0, 2.5, -1.5,
    ];

    (0..13)
        .map(|i| {
            let t = i as f32 * 5.0;
            let model = decay_model(t);
            if i == 5 {
                // Highlighted outlier at t = 25 min with elevated measurement uncertainty.
                (t, model + OFFSETS[i], 75.0)
            } else if i == 12 {
                // Low-count point at t = 60 min where y - sigma < 0 on a semi-log plot.
                let y = (model + OFFSETS[i]).max(4.5);
                (t, y, 7.0)
            } else {
                let y = (model + OFFSETS[i]).max(2.0);
                let sigma = y.sqrt().max(4.0) * 1.4;
                (t, y, sigma)
            }
        })
        .collect()
}

/// Reference exponential decay curve `N(t) = 500 * exp(-t / 14)`.
fn decay_model(t: f32) -> f32 {
    500.0 * (-t / 14.0).exp()
}

/// Builds either the linear or semi-log Y radioactive decay chart with `±σ` error bars.
fn make_decay_chart(log_y: bool) -> SingleChart {
    let fit_series = Series::new(
        "Exponential Fit",
        SeriesStyle::Line {
            width: 2,
            color: Some([30, 136, 229]),
        },
    )
    .with_points((0..=120).map(|i| {
        let t = i as f32 * 0.5;
        PointData::new(t, decay_model(t))
    }));

    let measured_series = Series::new(
        "Measured Counts (±1σ)",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: Some([95, 105, 120]),
        },
    )
    .with_points(decay_measurements().into_iter().map(|(t, counts, sigma)| {
        let is_outlier = sigma > 50.0;
        PointData::new(t, counts)
            .with_y_err(sigma)
            .with_radius(if is_outlier { 5 } else { 3 })
            .with_color(
                if is_outlier { 235 } else { 95 },
                if is_outlier { 125 } else { 105 },
                if is_outlier { 20 } else { 120 },
            )
    }));

    let title = if log_y {
        "Radioactive Decay (Semi-Log Y)"
    } else {
        "Radioactive Decay (Linear)"
    };

    SingleChart::new(title)
        .add_series(fit_series)
        .add_series(measured_series)
        .x_label("Time (min)")
        .y_label("Counts / min")
        .log_scale(false, log_y)
        .with_y_label_area_size(80)
        .with_linked_x_group("decay")
        
}

/// Builds the `Measured − Fit` residuals chart synchronized with the decay charts' X axis.
fn make_residuals_chart() -> SingleChart {
    let zero_line = Series::new(
        "Zero Baseline",
        SeriesStyle::Line {
            width: 1,
            color: Some([140, 140, 140]),
        },
    )
    .with_points([(0.0, 0.0), (60.0, 0.0)]);

    let residuals = Series::new(
        "Residuals (±1σ)",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: Some([46, 125, 50]),
        },
    )
    .with_points(decay_measurements().into_iter().map(|(t, counts, sigma)| {
        let residual = counts - decay_model(t);
        let is_outlier = sigma > 50.0;
        let pt = PointData::new(t, residual).with_y_err(sigma);
        if is_outlier {
            pt.with_radius(5).with_color(235, 125, 20)
        } else {
            pt
        }
    }));

    SingleChart::new("Fit Residuals (Linked X)")
        .add_series(zero_line)
        .add_series(residuals)
        .x_label("Time (min)")
        .y_label("Residual Counts")
        .with_linked_x_group("decay")
}

/// Builds a connected line series with per-point vertical error bars.
fn make_calibration_line_chart() -> SingleChart {
    let calibration_points = [
        (0.0_f32, 0.12_f32, 0.08_f32),
        (1.0, 1.05, 0.11),
        (2.0, 2.18, 0.14),
        (3.0, 3.02, 0.18),
        (4.0, 4.15, 0.22),
        (5.0, 4.94, 0.28),
        (6.0, 6.10, 0.34),
        (7.0, 6.88, 0.42),
        (8.0, 7.95, 0.48),
    ];

    let line_with_bars = Series::new(
        "Mean Response (±1σ)",
        SeriesStyle::Line {
            width: 2,
            color: Some([156, 39, 176]),
        },
    )
    .with_points(
        calibration_points
            .into_iter()
            .map(|(x, y, err)| PointData::new(x, y).with_y_err(err)),
    );

    SingleChart::new("Sensor Calibration (Line + Error Bars)")
        .add_series(line_with_bars)
        .x_label("Reference Input (V)")
        .y_label("Measured Output (V)")
}
