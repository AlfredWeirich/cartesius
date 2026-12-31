//! Interactive real-time oscilloscope and scrolling 2D waterfall spectrogram (`v0.3.11`).
//!
//! Demonstrates:
//! - Zero-allocation live column streaming via [`Heatmap2D::push_column`] rendered at ~30 FPS on
//!   the synchronous `wgpu` 2D heatmap shader (zero texture reallocation, zero blank-frame flicker).
//! - Synchronized X-axis pan, wheel-zoom, `Cmd`/`Ctrl`+drag box-zoom, and vertical hover crosshairs
//!   between the top time-domain oscilloscope waveform and the bottom spectrogram via
//!   [`SingleChart::with_linked_x_group`].
//! - Live interactive controls for pausing acquisition, cycling scientific [`ColorMap`]s,
//!   toggling discrete vs. bilinear cell interpolation, overlaying real-time Marching-Squares
//!   iso-contours, switching Light/Dark themes, and exporting an interactive HTML5 snapshot.
//!
//! Run with:
//! ```bash
//! cargo run --example live_spectrogram
//! ```

use std::f32::consts::TAU;

use cartesius::{
    ChartTheme, ColorMap, GridItem, Heatmap2D, LegendPosition, MultiChart, PointData, Series,
    SeriesStyle, SingleChart, TickFormat,
};
use iced::time;
use iced::widget::{Column, Row, Space, button, container, text};
use iced::{Alignment, Color, Element, Length};

/// Number of STFT time frames retained in the scrolling waterfall (`56` coarse frames so toggling
/// `Filter: Discrete` vs. `Filter: Bilinear` shows a dramatic visual difference even at `1×` zoom).
const SPEC_COLS: usize = 56;
/// Number of vertical FFT frequency bins (`0..=1200 Hz`, `Δf ≈ 42.9 Hz` per bin).
const SPEC_BINS: usize = 28;
/// Time step per STFT frame column in seconds (`56 * 0.05 s = 2.8 s` visible window).
const DT_SEC: f32 = 0.05;
/// Maximum displayed frequency in Hz.
const MAX_FREQ_HZ: f32 = 1_200.0;
/// Number of waveform samples per spectrogram column (`10 * 56 = 560` oscilloscope points).
const WAVE_SUBSAMPLES: usize = 10;

/// Ordered colormaps available via the toolbar palette button.
const PALETTES: [(ColorMap, &str); 6] = [
    (ColorMap::Inferno, "Inferno"),
    (ColorMap::Viridis, "Viridis"),
    (ColorMap::Turbo, "Turbo"),
    (ColorMap::Plasma, "Plasma"),
    (ColorMap::Cividis, "Cividis"),
    (ColorMap::Coolwarm, "Coolwarm"),
];

fn main() -> iced::Result {
    iced::application(
        LiveSpectrogramApp::new,
        LiveSpectrogramApp::update,
        LiveSpectrogramApp::view,
    )
    .title("Cartesius v0.3.11 — Live Linked Oscilloscope & Waterfall Spectrogram")
    .subscription(LiveSpectrogramApp::subscription)
    .antialiasing(true)
    .run()
}

/// Toolbar and timer messages handled by [`LiveSpectrogramApp`].
#[derive(Debug, Clone, Copy)]
enum Message {
    /// Periodic ~30 FPS acquisition tick.
    Tick,
    /// Freezes or resumes live signal streaming so the user can box-zoom and inspect peaks.
    TogglePause,
    /// Cycles through [`PALETTES`].
    NextColormap,
    /// Toggles smooth bilinear interpolation vs. discrete STFT bins.
    ToggleInterpolate,
    /// Toggles live Marching-Squares `-20 dB` / `-10 dB` iso-contours on the spectrogram.
    ToggleContours,
    /// Toggles between [`ChartTheme::dark`] and [`ChartTheme::light`].
    ToggleTheme,
    /// Resets interactive 2D pan/zoom on both linked charts.
    ResetZoom,
    /// Exports the current snapshot to a standalone interactive HTML5 file and opens the browser.
    OpenHtmlReport,
}

/// Application state owning the 2×1 [`MultiChart`] instrument view.
struct LiveSpectrogramApp {
    grid: MultiChart,
    step: u64,
    paused: bool,
    palette_idx: usize,
    interpolate: bool,
    contours: bool,
    dark_theme: bool,
    col_buffer: Vec<f32>,
    status: String,
}

impl LiveSpectrogramApp {
    fn new() -> Self {
        let mut wave_points = Vec::with_capacity(SPEC_COLS * WAVE_SUBSAMPLES);
        let mut z_grid = vec![-55.0_f32; SPEC_COLS * SPEC_BINS];
        let mut col_buf = vec![0.0_f32; SPEC_BINS];

        for col in 0..SPEC_COLS {
            let t_col = col as f32 * DT_SEC;
            synthesize_spectrum_column(t_col, &mut col_buf);
            for iy in 0..SPEC_BINS {
                z_grid[iy * SPEC_COLS + col] = col_buf[iy];
            }
            for sub in 0..WAVE_SUBSAMPLES {
                let t = t_col + (sub as f32 / WAVE_SUBSAMPLES as f32) * DT_SEC;
                wave_points.push(PointData::new(t, synthesize_waveform(t)));
            }
        }

        let t_end = SPEC_COLS as f32 * DT_SEC;
        let scope_series = Series::new(
            "Sensor Signal s(t)",
            SeriesStyle::line(2).with_color([79, 195, 247]),
        )
        .with_window(SPEC_COLS * WAVE_SUBSAMPLES)
        .with_points(wave_points);

        let scope_chart = SingleChart::new("Time-Domain Oscilloscope (Linked X)")
            .add_series(scope_series)
            .try_with_y_range(-2.2, 2.2)
            .expect("valid y range")
            .y_label("Amplitude")
            .with_x_tick_format(TickFormat::unit_fixed(2, " s"))
            .with_y_tick_format(TickFormat::unit_fixed(1, " V"))
            .with_legend_position(LegendPosition::UpperRight)
            .with_linked_x_group("scope");

        let heatmap = Heatmap2D::try_from_grid(
            (0.0, t_end),
            (0.0, MAX_FREQ_HZ),
            SPEC_COLS,
            SPEC_BINS,
            z_grid,
        )
        .expect("valid initial spectrogram grid")
        .with_label("Waterfall PSD")
        .with_colormap(PALETTES[0].0)
        .with_z_range(-55.0, 0.0)
        .with_interpolate(true);

        let spec_chart = SingleChart::new("Scrolling Waterfall Spectrogram (Linked X)")
            .with_heatmap(heatmap)
            .x_label("Elapsed Time")
            .y_label("Frequency")
            .z_label("Power")
            .with_x_tick_format(TickFormat::unit_fixed(2, " s"))
            .with_y_tick_format(TickFormat::si(1, "Hz"))
            .with_z_tick_format(TickFormat::unit_fixed(0, " dB"))
            .with_linked_x_group("scope");

        let grid = MultiChart::new(vec![
            GridItem::from(scope_chart),
            GridItem::from(spec_chart),
        ])
        .with_grid(2, 1)
        .with_y_space(10)
        .with_theme(ChartTheme::dark());

        Self {
            grid,
            step: SPEC_COLS as u64,
            paused: false,
            palette_idx: 0,
            interpolate: true,
            contours: false,
            dark_theme: true,
            col_buffer: col_buf,
            status: "Hover for (t, f, dB) • Cmd/Ctrl+Drag to linked-box-zoom • Double-click to reset"
                .to_owned(),
        }
    }

    fn subscription(&self) -> iced::Subscription<Message> {
        if self.paused {
            iced::Subscription::none()
        } else {
            time::every(time::Duration::from_millis(45)).map(|_| Message::Tick)
        }
    }

    fn update(&mut self, message: Message) {
        match message {
            Message::Tick => {
                let col_idx = self.step;
                self.step = self.step.saturating_add(1);
                let t_col = col_idx as f32 * DT_SEC;
                let t_end = (col_idx + 1) as f32 * DT_SEC;
                let t_start = (t_end - SPEC_COLS as f32 * DT_SEC).max(0.0);

                for sub in 0..WAVE_SUBSAMPLES {
                    let t = t_col + (sub as f32 / WAVE_SUBSAMPLES as f32) * DT_SEC;
                    let _ = self
                        .grid
                        .push_to_series(0, 0, PointData::new(t, synthesize_waveform(t)));
                }

                synthesize_spectrum_column(t_col, &mut self.col_buffer);
                let col_slice = &self.col_buffer;
                let _ = self.grid.update_chart(1, |chart| {
                    if let Some(hm) = chart.heatmap_mut() {
                        let _ = hm.push_column(col_slice, (t_start, t_end));
                    }
                });
            }
            Message::TogglePause => {
                self.paused = !self.paused;
                self.status = if self.paused {
                    "Paused — Cmd/Ctrl+Drag on either chart to inspect synchronized X window"
                        .to_owned()
                } else {
                    "Streaming live at ~30 FPS".to_owned()
                };
            }
            Message::NextColormap => {
                self.palette_idx = (self.palette_idx + 1) % PALETTES.len();
                let (cmap, name) = PALETTES[self.palette_idx];
                let _ = self.grid.update_chart(1, |chart| {
                    if let Some(hm) = chart.heatmap_mut() {
                        hm.set_colormap(cmap);
                    }
                });
                self.status = format!("Switched colormap to {name}");
            }
            Message::ToggleInterpolate => {
                self.interpolate = !self.interpolate;
                let interp = self.interpolate;
                let _ = self.grid.update_chart(1, |chart| {
                    if let Some(hm) = chart.heatmap_mut() {
                        hm.set_interpolate(interp);
                    }
                });
                self.status = if interp {
                    "Filter: Bilinear (smooth 16-bit scalar interpolation + per-pixel ColorMap)"
                        .to_owned()
                } else {
                    "Filter: Discrete (raw rectangular STFT time-frequency bins)".to_owned()
                };
            }
            Message::ToggleContours => {
                self.contours = !self.contours;
                let levels = if self.contours { 4 } else { 0 };
                let _ = self.grid.update_chart(1, |chart| {
                    if let Some(hm) = chart.heatmap_mut() {
                        hm.set_contours(levels);
                    }
                });
                self.status = if self.contours {
                    "Overlaying 4 real-time Marching-Squares dB contours".to_owned()
                } else {
                    "Contours hidden".to_owned()
                };
            }
            Message::ToggleTheme => {
                self.dark_theme = !self.dark_theme;
                self.grid.set_theme(if self.dark_theme {
                    ChartTheme::dark()
                } else {
                    ChartTheme::light()
                });
                self.status = if self.dark_theme {
                    "Switched to Dark theme".to_owned()
                } else {
                    "Switched to Light theme".to_owned()
                };
            }
            Message::ResetZoom => {
                self.grid.reset_all_2d_views();
                self.status = "Reset 2D pan & zoom".to_owned();
            }
            Message::OpenHtmlReport => match self.grid.show_in_browser("Live Spectrogram Snapshot")
            {
                Ok(path) => {
                    self.status = format!("Opened HTML snapshot: {}", path.display());
                }
                Err(err) => {
                    self.status = format!("HTML export failed: {err}");
                }
            },
        }
    }

    fn view(&self) -> Element<'_, Message> {
        let (_, palette_name) = PALETTES[self.palette_idx];
        let fg = if self.dark_theme {
            Color::from_rgb8(220, 226, 236)
        } else {
            Color::from_rgb8(30, 34, 42)
        };
        let bg = if self.dark_theme {
            Color::from_rgb8(18, 20, 25)
        } else {
            Color::from_rgb8(244, 246, 250)
        };

        let toolbar = Row::new()
            .spacing(8)
            .align_y(Alignment::Center)
            .push(
                button(text(if self.paused { "▶ Resume" } else { "⏸ Pause" }).size(13))
                    .on_press(Message::TogglePause),
            )
            .push(
                button(text(format!("Palette: {palette_name}")).size(13))
                    .on_press(Message::NextColormap),
            )
            .push(
                button(
                    text(if self.interpolate {
                        "Filter: Bilinear"
                    } else {
                        "Filter: Discrete"
                    })
                    .size(13),
                )
                .on_press(Message::ToggleInterpolate),
            )
            .push(
                button(
                    text(if self.contours {
                        "Contours: On"
                    } else {
                        "Contours: Off"
                    })
                    .size(13),
                )
                .on_press(Message::ToggleContours),
            )
            .push(
                button(
                    text(if self.dark_theme {
                        "Theme: Dark"
                    } else {
                        "Theme: Light"
                    })
                    .size(13),
                )
                .on_press(Message::ToggleTheme),
            )
            .push(button(text("Reset Zoom").size(13)).on_press(Message::ResetZoom))
            .push(button(text("Export HTML").size(13)).on_press(Message::OpenHtmlReport))
            .push(Space::new().width(Length::Fill))
            .push(text(&self.status).size(12).color(fg));

        let content = Column::new()
            .spacing(8)
            .width(Length::Fill)
            .height(Length::Fill)
            .push(toolbar)
            .push(self.grid.to_element());

        container(content)
            .padding(10)
            .width(Length::Fill)
            .height(Length::Fill)
            .style(move |_| container::Style {
                background: Some(iced::Background::Color(bg)),
                ..Default::default()
            })
            .into()
    }
}

/// Instantaneous FM carrier + periodic up-chirp burst parameters at time `t` (seconds).
fn signal_components(t: f32) -> (f32, f32, f32) {
    // Slow sinusoidal FM carrier oscillating between 220 Hz and 460 Hz
    let f_carrier = 340.0 + 120.0 * (t * 1.7).sin();
    // Periodic sonar up-chirp burst repeating every 1.4 s
    let phase_in_cycle = t.rem_euclid(1.4);
    let burst_env = (-0.5 * ((phase_in_cycle - 0.55) / 0.14).powi(2)).exp();
    let f_burst = 520.0 + 620.0 * (phase_in_cycle / 1.0).clamp(0.0, 1.0);
    (f_carrier, f_burst, burst_env)
}

/// Synthesizes a representative time-domain oscilloscope waveform `s(t)` in Volts.
fn synthesize_waveform(t: f32) -> f32 {
    let (_, _, burst_env) = signal_components(t);
    // Integrated FM phase: ∫(340 + 120 sin(1.7 u)) du = 340 t - (120 / 1.7) cos(1.7 t)
    // Scaled down in visual carrier frequency so envelope & modulation structure stay legible at 160 Hz sampling
    let carrier = 0.85 * (TAU * (8.5 * t - 1.8 * (t * 1.7).cos())).sin();
    let harmonic = 0.25 * (TAU * 17.0 * t).cos();
    let burst = 0.95 * burst_env * (TAU * 26.0 * t).sin();
    let noise = 0.08 * ((t * 313.7).sin() + (t * 571.3).cos());
    carrier + harmonic + burst + noise
}

/// Populates `out_db` (`SPEC_BINS` bins spanning `0..=MAX_FREQ_HZ`) with the synthetic STFT power
/// spectrum in dB at time `t`.
fn synthesize_spectrum_column(t: f32, out_db: &mut [f32]) {
    let (f_carrier, f_burst, burst_env) = signal_components(t);
    let n = out_db.len();
    for (iy, slot) in out_db.iter_mut().enumerate() {
        let f = ((iy as f32 + 0.5) / n as f32) * MAX_FREQ_HZ;
        // Narrowband spectral lines (~15-19 Hz width inside 42.9 Hz FFT bins) so raw STFT bins
        // show distinct stepped blocks in Discrete mode and smooth ridges in Bilinear mode.
        let p_carrier = (-0.5 * ((f - f_carrier) / 15.0).powi(2)).exp();
        let p_harm2 = 0.28 * (-0.5 * ((f - 2.0 * f_carrier) / 18.0).powi(2)).exp();
        let p_burst = 0.95 * burst_env * (-0.5 * ((f - f_burst) / 19.0).powi(2)).exp();
        let noise_floor =
            0.0012 + 0.0010 * ((t * 83.1 + f * 0.073).sin() * (t * 37.9 - f * 0.031).cos()).abs();
        let power = (p_carrier + p_harm2 + p_burst + noise_floor).clamp(1e-6, 1.0);
        *slot = (10.0 * power.log10()).clamp(-55.0, 0.0);
    }
}
