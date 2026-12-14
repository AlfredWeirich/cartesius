//! Interactive 2D data inspection example showcasing hover crosshairs, nearest-point tooltips,
//! box zoom, and synchronized X-axis groups (`linked_x_group`).
//!
//! Displays a 2×2 grid:
//! - Three signal charts (`Voltage & Samples`, `Derivative dV/dt`, and `Envelope & Power`) linked
//!   together via `.with_linked_x_group("signal")`: panning, X-zooming, box-zooming, resetting,
//!   and hovering any of them synchronizes the X axis and vertical crosshair across all three.
//! - One independent log-log chart (`Frequency Response (Log-Log)`) showing that hover tooltips,
//!   panning, cursor-centered zooming, and box zoom also work seamlessly on logarithmic axes.
//!
//! Controls:
//! - **Hover:** Live crosshair, nearest-point snap marker, and coordinate tooltip (0 chart redraws)
//! - **Left-click + drag:** Pan viewport
//! - **`Cmd`/`Ctrl` + left-click + drag:** Box zoom onto selected rectangle
//! - **Scroll wheel:** Cursor-centered zoom (`Shift` = X axis only, `Alt` = Y axis only)
//! - **Double-click (left button):** Reset tile (and linked X group) back to initial bounds
//!
//! Run with:
//! ```bash
//! cargo run --example inspect_2d
//! ```

use std::f32::consts::TAU;

use cartesius::{ChartTheme, GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
use iced::{
    Element, Length,
    widget::{Column, Row, button, container, text},
};

/// Launches the interactive 2D data inspection showcase application.
fn main() -> iced::Result {
    iced::application(InspectApp::new, InspectApp::update, InspectApp::view)
        .title("Interactive 2D Data Inspection")
        .antialiasing(true)
        .run()
}

/// Application state holding the 2×2 [`MultiChart`] grid and toolbar toggle flags.
struct InspectApp {
    multi_chart: MultiChart,
    dark_mode: bool,
    crosshair_enabled: bool,
}

/// UI messages emitted by the top toolbar controls.
#[derive(Debug, Clone, Copy)]
enum Message {
    /// Toggles between [`ChartTheme::light`] and [`ChartTheme::dark`].
    ToggleTheme,
    /// Toggles hover crosshairs and nearest-point tooltips across all 2D charts.
    ToggleCrosshair,
    /// Resets pan and zoom on all 2D charts in the grid.
    ResetAll,
}

impl InspectApp {
    /// Builds three X-linked signal charts and one independent log-log Bode magnitude chart.
    fn new() -> Self {
        let multi_chart = MultiChart::new(vec![
            GridItem::from(make_voltage_chart()),
            GridItem::from(make_derivative_chart()),
            GridItem::from(make_power_chart()),
            GridItem::from(make_log_response_chart()),
        ])
        .with_x_space(16)
        .with_y_space(16);

        Self {
            multi_chart,
            dark_mode: false,
            crosshair_enabled: true,
        }
    }

    /// Processes toolbar actions (theme switch, crosshair toggle, and full view reset).
    fn update(&mut self, message: Message) {
        match message {
            Message::ToggleTheme => {
                self.dark_mode = !self.dark_mode;
                self.multi_chart.set_theme(if self.dark_mode {
                    ChartTheme::dark()
                } else {
                    ChartTheme::light()
                });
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

    /// Renders the control bar above the 2×2 interactive [`MultiChart`] grid.
    fn view(&self) -> Element<'_, Message> {
        let controls = Row::new()
            .spacing(10)
            .push(
                text("Hover: crosshair & snap | Drag: pan | Cmd/Ctrl+Drag: box zoom | Scroll: zoom (Shift=X, Alt=Y) | Double-click: reset")
                    .size(14),
            )
            .push(
                button(if self.crosshair_enabled {
                    "Crosshair: On"
                } else {
                    "Crosshair: Off"
                })
                .on_press(Message::ToggleCrosshair),
            )
            .push(
                button(if self.dark_mode {
                    "Light Theme"
                } else {
                    "Dark Theme"
                })
                .on_press(Message::ToggleTheme),
            )
            .push(button("Reset All").on_press(Message::ResetAll));

        let content = Column::new()
            .push(controls)
            .push(
                container(self.multi_chart.to_element())
                    .width(Length::Fill)
                    .height(Length::Fill),
            )
            .padding(10)
            .spacing(10);

        container(content)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }
}

impl Default for InspectApp {
    fn default() -> Self {
        Self::new()
    }
}

/// Evaluates the damped test signal `exp(-0.12 * t) * sin(t)` at time `t`.
fn damped_signal(t: f32) -> f32 {
    (-0.12 * t).exp() * t.sin()
}

/// Evaluates the analytical derivative `d/dt [exp(-0.12 * t) * sin(t)]` at time `t`.
fn damped_signal_derivative(t: f32) -> f32 {
    (-0.12 * t).exp() * (t.cos() - 0.12 * t.sin())
}

/// Builds tile 0: damped voltage waveform plus sparse measured scatter points (linked X `"signal"`).
fn make_voltage_chart() -> SingleChart {
    let curve = Series::new(
        "Voltage V(t)",
        SeriesStyle::Line {
            width: 2,
            color: Some([33, 150, 243]),
        },
    )
    .with_points((0..=300).map(|i| {
        let t = i as f32 / 300.0 * 2.0 * TAU;
        PointData::new(t, damped_signal(t))
    }));

    let samples = Series::new(
        "Samples",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: Some([244, 67, 54]),
        },
    )
    .with_points((0..=30).map(|i| {
        let t = i as f32 / 30.0 * 2.0 * TAU;
        let offset = ((i as f32 * 1.7).sin()) * 0.04;
        PointData::new(t, damped_signal(t) + offset)
    }));

    SingleChart::new("Voltage & Samples (Linked X)")
        .series(vec![curve, samples])
        .x_label("Time (s)")
        .y_label("Voltage (V)")
        .with_linked_x_group("signal")
}

/// Builds tile 1: analytical time derivative of the test signal (linked X `"signal"`).
fn make_derivative_chart() -> SingleChart {
    let deriv = Series::new(
        "dV/dt",
        SeriesStyle::Line {
            width: 2,
            color: Some([76, 175, 80]),
        },
    )
    .with_points((0..=300).map(|i| {
        let t = i as f32 / 300.0 * 2.0 * TAU;
        PointData::new(t, damped_signal_derivative(t))
    }));

    SingleChart::new("Derivative dV/dt (Linked X)")
        .add_series(deriv)
        .x_label("Time (s)")
        .y_label("V/s")
        .with_linked_x_group("signal")
}

/// Builds tile 2: instantaneous power `V(t)^2` and exponential decay envelope (linked X `"signal"`).
fn make_power_chart() -> SingleChart {
    let power = Series::new(
        "Power V²(t)",
        SeriesStyle::Line {
            width: 2,
            color: Some([255, 152, 0]),
        },
    )
    .with_points((0..=300).map(|i| {
        let t = i as f32 / 300.0 * 2.0 * TAU;
        let v = damped_signal(t);
        PointData::new(t, v * v)
    }));

    let envelope = Series::new(
        "Envelope exp(-0.24t)",
        SeriesStyle::Line {
            width: 2,
            color: Some([156, 39, 176]),
        },
    )
    .with_points((0..=300).map(|i| {
        let t = i as f32 / 300.0 * 2.0 * TAU;
        PointData::new(t, (-0.24 * t).exp())
    }));

    SingleChart::new("Instantaneous Power & Envelope (Linked X)")
        .series(vec![power, envelope])
        .x_label("Time (s)")
        .y_label("Power (W)")
        .with_linked_x_group("signal")
}

/// Builds tile 3: independent second-order low-pass magnitude response on log-log axes.
fn make_log_response_chart() -> SingleChart {
    let fc = 100.0_f32;
    let q = 2.0_f32;

    let response = Series::new(
        "|H(f)|",
        SeriesStyle::Line {
            width: 2,
            color: Some([0, 188, 212]),
        },
    )
    .with_points((0..=240).map(|i| {
        // Log-spaced frequencies from 1 Hz to 10 kHz
        let exp = 4.0 * (i as f32 / 240.0);
        let freq = 10_f32.powf(exp);
        let ratio = freq / fc;
        let real = 1.0 - ratio * ratio;
        let imag = ratio / q;
        let mag = 1.0 / (real * real + imag * imag).sqrt();
        PointData::new(freq, mag)
    }));

    SingleChart::new("Frequency Response (Independent Log-Log)")
        .add_series(response)
        .log_scale(true, true)
        .x_label("Frequency (Hz)")
        .y_label("Gain |H(f)|")
}
