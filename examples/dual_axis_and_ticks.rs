//! Showcase of secondary right-hand Y axes (`YAxis::Secondary`) and custom 2D/3D axis tick
//! formatters (`TickFormat`, `TimeFormat`).
//!
//! Demonstrates:
//! - Dual-Y reactor time-series plot with `HH:MM:SS` X ticks, `°C` error-bar series on the primary
//!   left Y axis, and SI-formatted pressure (`Pa` / `kPa`) on the secondary right Y axis.
//! - Dual-Y Bode frequency-response plot with logarithmic X ticks (`Hz`/`kHz`), gain in `dB` on
//!   the left Y1 axis, and phase in `°` on the right Y2 axis.
//! - 3D thermal plate surface (`Surface3D`) with unit-formatted X (`mm`), Y (`mm`), and Z (`K`)
//!   outer axis ticks.
//!
//! Run with:
//! ```bash
//! cargo run --example dual_axis_and_ticks
//! ```

use cartesius::{
    Chart3D, ColorMap, GridItem, LegendPosition, MultiChart, PointData, Series, SeriesStyle,
    SingleChart, Surface3D, TickFormat, run_static,
};

/// Builds a 3-tile showcase combining dual-Y 2D charts and custom 2D/3D tick formatters.
fn main() -> iced::Result {
    // 1. Dual-Y time-series: Temperature (°C, left Y1) + Pressure (SI Pa/kPa, right Y2)
    let mut temp_series = Series::new(
        "Temperature (±1σ)",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: Some([229, 57, 53]),
        },
    );
    let mut press_series = Series::new(
        "Pressure",
        SeriesStyle::Line {
            width: 2,
            color: Some([30, 136, 229]),
        },
    )
    .on_secondary_y_axis();

    for step in 0..=18 {
        let t_sec = step as f32 * 300.0; // 0 .. 90 min (01:30:00)
        let frac = t_sec / 5400.0;
        let temp_c = 22.0 + 68.0 * (1.0 - (-3.2 * frac).exp());
        let sigma_c = 1.2 + 0.8 * (step as f32 * 0.5).sin().abs();
        temp_series.push_point(PointData::new(t_sec, temp_c).with_y_err(sigma_c));

        let pressure_pa = 101_325.0 + 45_000.0 * (frac * std::f32::consts::PI).sin();
        press_series.push_point(PointData::new(t_sec, pressure_pa));
    }

    let reactor_chart = SingleChart::new("1. Reactor Run (Dual-Y & HH:MM:SS)")
        .series(vec![temp_series, press_series])
        .x_label("Elapsed Time")
        .y_label("Temperature")
        .y2_label("Chamber Pressure")
        .with_x_tick_format(TickFormat::hours_minutes_seconds())
        .with_y_tick_format(TickFormat::unit_fixed(1, " °C"))
        .with_y2_tick_format(TickFormat::si(1, "Pa"))
        .with_legend_position(LegendPosition::LowerRight);

    // 2. Dual-Y Bode plot: log-X SI frequency (Hz -> MHz), Gain (dB, left Y1), Phase (°, right Y2)
    let mut gain_series = Series::new(
        "Gain |H(f)|",
        SeriesStyle::Line {
            width: 2,
            color: Some([0, 150, 136]),
        },
    );
    let mut phase_series = Series::new(
        "Phase ∠H(f)",
        SeriesStyle::Line {
            width: 2,
            color: Some([142, 36, 170]),
        },
    )
    .on_secondary_y_axis();

    let fc = 1_000.0_f32; // 1 kHz cutoff frequency
    for i in 0..=60 {
        let exp = 1.0 + 4.0 * (i as f32 / 60.0); // 10 Hz .. 100 kHz
        let f_hz = 10_f32.powf(exp);
        let ratio = f_hz / fc;
        let gain_db = -10.0 * (1.0 + ratio * ratio).log10();
        let phase_deg = -ratio.atan().to_degrees();
        gain_series.push_point(PointData::new(f_hz, gain_db));
        phase_series.push_point(PointData::new(f_hz, phase_deg));
    }

    let bode_chart = SingleChart::new("2. Low-Pass Bode (Log-X SI & Dual-Y)")
        .series(vec![gain_series, phase_series])
        .log_scale(true, false)
        .x_label("Frequency")
        .y_label("Magnitude")
        .y2_label("Phase Shift")
        .with_x_tick_format(TickFormat::si(0, "Hz"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_y2_tick_format(TickFormat::unit_fixed(0, "°"))
        .with_legend_position(LegendPosition::LowerLeft);

    // 3. 3D Thermal Surface with custom unit formatters on X, Y, Z axes
    let plate_surface = Surface3D::from_fn(
        "Chip Hotspot (T)",
        (-10.0, 10.0),
        (-10.0, 10.0),
        26,
        26,
        |x, y| {
            let r2 = x * x + y * y;
            300.0 + 75.0 * (-r2 / 28.0).exp()
        },
    )
    .with_colormap(ColorMap::Plasma)
    .with_wireframe(true)
    .with_alpha(0.92);

    let thermal_3d = Chart3D::new("3. 3D Thermal Profile (Formatted Ticks)")
        .with_surfaces(vec![plate_surface])
        .labels("X", "Y", "Temperature")
        .view_orientation(0.55, 0.72)
        .with_x_tick_format(TickFormat::unit_fixed(0, " mm"))
        .with_y_tick_format(TickFormat::unit_fixed(0, " mm"))
        .with_z_tick_format(TickFormat::unit_fixed(0, " K"))
        .with_legend_position(LegendPosition::UpperLeft);

    let grid = MultiChart::new(vec![
        GridItem::from(reactor_chart),
        GridItem::from(bode_chart),
        GridItem::from(thermal_3d),
    ])
    .with_columns(2);

    run_static("Dual Y-Axis & Custom Tick Formatters", grid)
}
