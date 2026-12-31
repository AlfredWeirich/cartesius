//! Multi-domain scientific 2D heatmap & 2D/3D colorbar showcase (`v0.3.11`).
//!
//! Demonstrates:
//! 1. **Signal Processing (`ColorMap::Inferno`):** Time–frequency STFT power spectrogram (`dB`) of
//!    a swept chirp + harmonic burst with an overlaid fundamental ridge curve `f₀(t)`.
//! 2. **Electrodynamics (`ColorMap::Coolwarm`):** Asymmetric 2D electrostatic dipole potential
//!    `V(x, y)` with symmetric zero-centered diverging colorbar, Marching-Squares equipotential
//!    iso-contours, and overlaid `+q` / `-q` point-charge markers.
//! 3. **Metrology / Data Science (discrete `Heatmap2D`):** Crisp un-interpolated `6 × 6` reactor
//!    sensor cross-correlation matrix `r ∈ [-1, +1]` with categorical `TickFormat::custom` labels
//!    (also reflected in live `(x, y, z)` hover tooltips).
//! 4. **Optics (`Chart3D` + `Surface3D` + 3D `Colorbar`, `ColorMap::Cividis`):** Colorblind-safe
//!    3D Laguerre–Gauss (`LG₀₁` optical vortex donut mode) irradiance profile with a vertical 3D
//!    colorbar.
//!
//! Run with:
//! ```bash
//! cargo run --example heatmap_science
//! ```

use cartesius::{
    Chart3D, ColorMap, ExportFormat, GridItem, Heatmap2D, LegendPosition, MultiChart, PointData,
    Series, SeriesStyle, SingleChart, Surface3D, TickFormat, run_static,
};

/// Channel names for the 6x6 reactor sensor correlation matrix.
const SENSOR_CHANNELS: [&str; 6] = ["Temp", "Press", "Flow", "pH", "O2", "Yield"];

/// Instantaneous fundamental chirp frequency `f0(t)` in Hz over `t ∈ [0.0, 2.0]` seconds.
fn chirp_f0(t: f32) -> f32 {
    220.0 + 360.0 * t * t
}

/// Builds the time-frequency spectrogram tile (`ColorMap::Inferno`) with overlaid ridge `f0(t)`.
fn build_spectrogram_chart() -> SingleChart {
    let heatmap = Heatmap2D::from_fn((0.0, 2.0), (0.0, 3_600.0), 160, 110, |t, f| {
        let f0 = chirp_f0(t);
        // Fundamental chirp ridge + 2nd harmonic + broadband transient pulse at t = 1.15 s
        let bw = 75.0;
        let fund = (-0.5 * ((f - f0) / bw).powi(2)).exp();
        let harm2 = 0.28 * (-0.5 * ((f - 2.0 * f0) / (bw * 1.25)).powi(2)).exp();
        let pulse =
            0.35 * (-0.5 * ((t - 1.15) / 0.028).powi(2)).exp() * (-f / 2_800.0).exp();
        // Deterministic pseudo-random noise floor around -52 dB
        let ripple = ((t * 97.3 + f * 0.041).sin() * (t * 41.7 - f * 0.019).cos()).abs();
        let power = (fund + harm2 + pulse + 0.0025 + 0.002 * ripple).clamp(1e-6, 1.0);
        (10.0 * power.log10()).clamp(-55.0, 0.0)
    })
    .with_label("STFT Power")
    .with_colormap(ColorMap::Inferno)
    .with_z_range(-55.0, 0.0)
    .with_interpolate(true);

    let ridge_points = (0..=80).map(|i| {
        let t = 2.0 * (i as f32 / 80.0);
        PointData::new(t, chirp_f0(t))
    });
    let ridge_series = Series::new(
        "Tracked Ridge f₀(t)",
        SeriesStyle::line(2).with_color([80, 225, 255]),
    )
    .with_points(ridge_points);

    SingleChart::new("1. Chirp Spectrogram & Ridge (Inferno)")
        .with_heatmap(heatmap)
        .add_series(ridge_series)
        .x_label("Time")
        .y_label("Frequency")
        .z_label("PSD")
        .with_x_tick_format(TickFormat::unit_fixed(2, " s"))
        .with_y_tick_format(TickFormat::si(1, "Hz"))
        .with_z_tick_format(TickFormat::unit_fixed(0, " dB"))
        .with_legend_position(LegendPosition::UpperLeft)
}

/// Builds the 2D electrostatic dipole potential tile (`ColorMap::Coolwarm`) with Marching-Squares
/// equipotential contour lines and overlaid charge markers.
fn build_dipole_potential_chart() -> SingleChart {
    let pos_charge = (-1.05_f32, -0.20_f32);
    let neg_charge = (1.05_f32, 0.25_f32);
    let softening_sq = 0.34_f32 * 0.34_f32;

    let potential = Heatmap2D::from_fn((-3.0, 3.0), (-2.4, 2.4), 110, 90, |x, y| {
        let r_pos = ((x - pos_charge.0).powi(2) + (y - pos_charge.1).powi(2) + softening_sq).sqrt();
        let r_neg = ((x - neg_charge.0).powi(2) + (y - neg_charge.1).powi(2) + softening_sq).sqrt();
        1.15 / r_pos - 1.0 / r_neg
    })
    .with_label("Potential V(x, y)")
    .with_colormap(ColorMap::Coolwarm)
    .with_z_range(-2.6, 2.6)
    .with_interpolate(true)
    .with_contour_levels(vec![
        -2.0, -1.4, -0.9, -0.5, -0.2, 0.0, 0.2, 0.5, 0.9, 1.4, 2.0,
    ])
    .with_contour_color([25, 28, 34])
    .with_contour_alpha(0.52);

    let charges = Series::new(
        "Point Charges (+1.15q / -q)",
        SeriesStyle::scatter_outlined(6).with_color([20, 20, 20]),
    )
    .with_points([
        PointData::new(pos_charge.0, pos_charge.1),
        PointData::new(neg_charge.0, neg_charge.1),
    ]);

    SingleChart::new("2. Dipole Potential & Equipotentials (Coolwarm)")
        .with_heatmap(potential)
        .add_series(charges)
        .with_grid(false)
        .x_label("X Position")
        .y_label("Y Position")
        .z_label("Potential")
        .with_x_tick_format(TickFormat::unit_fixed(1, " mm"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " mm"))
        .with_z_tick_format(TickFormat::unit_fixed(1, " V"))
        .with_legend_position(LegendPosition::LowerLeft)
}

/// Builds a discrete `6 × 6` sensor cross-correlation matrix (`interpolate = false`) with
/// categorical axis tick labels.
fn build_correlation_matrix_chart() -> SingleChart {
    // Symmetric correlation matrix (top-to-bottom row 0 = Temp .. row 5 = Yield), flipped to +Y up.
    let matrix_top_down: Vec<f32> = vec![
        1.00, 0.78, -0.34, -0.52, -0.61, 0.84, // Temp
        0.78, 1.00, -0.18, -0.41, -0.48, 0.69, // Press
        -0.34, -0.18, 1.00, 0.29, 0.55, 0.12, // Flow
        -0.52, -0.41, 0.29, 1.00, 0.44, -0.63, // pH
        -0.61, -0.48, 0.55, 0.44, 1.00, -0.39, // O2
        0.84, 0.69, 0.12, -0.63, -0.39, 1.00, // Yield
    ];

    // Span [-0.5, 5.5] so integer indices 0..=5 sit at the exact centers of the 6 discrete cells.
    let corr_heatmap = Heatmap2D::try_from_grid((-0.5, 5.5), (-0.5, 5.5), 6, 6, matrix_top_down)
        .expect("valid 6x6 correlation matrix")
        .flip_y()
        .with_label("Pearson r")
        .with_colormap(ColorMap::Coolwarm)
        .with_z_range(-1.0, 1.0)
        .with_interpolate(false);

    let x_cat_fmt = TickFormat::custom(|v| {
        let idx = v.round() as isize;
        if (0..6).contains(&idx) && (v - idx as f32).abs() < 0.45 {
            SENSOR_CHANNELS[idx as usize].to_owned()
        } else {
            String::new()
        }
    });
    let y_cat_fmt = TickFormat::custom(|v| {
        // After `flip_y()`, y = 5 is top row ("Temp") and y = 0 is bottom row ("Yield").
        let idx = v.round() as isize;
        if (0..6).contains(&idx) && (v - idx as f32).abs() < 0.45 {
            SENSOR_CHANNELS[(5 - idx) as usize].to_owned()
        } else {
            String::new()
        }
    });

    SingleChart::new("3. Sensor Correlation Matrix (Discrete Cells)")
        .with_heatmap(corr_heatmap)
        .with_grid(false)
        .with_x_labels(7)
        .with_y_labels(7)
        .x_label("Sensor Channel")
        .y_label("Sensor Channel")
        .z_label("Correlation r")
        .with_x_tick_format(x_cat_fmt)
        .with_y_tick_format(y_cat_fmt)
        .with_z_tick_format(TickFormat::fixed(2))
}

/// Builds a 3D Laguerre–Gauss `LG₀₁` donut laser beam irradiance surface with a 3D colorbar.
fn build_laser_mode_3d_chart() -> Chart3D {
    let w0 = 1.35_f32;
    let i0 = 120.0_f32; // Peak scale factor (mW/mm²)
    let beam_surface = Surface3D::from_fn(
        "LG₀₁ Donut Mode",
        (-2.8, 2.8),
        (-2.8, 2.8),
        44,
        44,
        move |x, y| {
            let r2 = x * x + y * y;
            let u = 2.0 * r2 / (w0 * w0);
            i0 * u * (-u).exp()
        },
    )
    .with_colormap(ColorMap::Cividis)
    .with_wireframe(true)
    .with_alpha(0.94);

    Chart3D::new("4. 3D Optical Vortex Mode & Colorbar (Cividis)")
        .add_surface(beam_surface)
        .labels("X", "Y", "Irradiance")
        .view_orientation(0.56, 0.68)
        .with_x_tick_format(TickFormat::unit_fixed(1, " mm"))
        .with_y_tick_format(TickFormat::unit_fixed(1, " mm"))
        .with_z_tick_format(TickFormat::unit_fixed(0, " mW/mm²"))
        .with_colorbar(true)
        .with_legend_position(LegendPosition::UpperLeft)
}

fn main() -> iced::Result {
    let grid = MultiChart::new(vec![
        GridItem::from(build_spectrogram_chart()),
        GridItem::from(build_dipole_potential_chart()),
        GridItem::from(build_correlation_matrix_chart()),
        GridItem::from(build_laser_mode_3d_chart()),
    ])
    .with_grid(2, 2);

    let out_dir = std::env::temp_dir();
    let svg_path = out_dir.join("cartesius_heatmap_science.svg");
    let png_path = out_dir.join("cartesius_heatmap_science.png");

    if let Err(err) = grid.export(&svg_path, 1360, 920, ExportFormat::Svg) {
        eprintln!("SVG export failed: {err}");
    } else {
        println!("Exported scientific heatmap SVG: {}", svg_path.display());
    }

    if let Err(err) = grid.export(&png_path, 1360, 920, ExportFormat::Png) {
        eprintln!("PNG export failed: {err}");
    } else {
        println!("Exported scientific heatmap PNG: {}", png_path.display());
    }

    run_static("Cartesius v0.3.11 — Scientific 2D Heatmaps & Colorbars", grid)
}
