//! Showcase of manual grid layouts, histograms, bar charts with error bars, legend positioning,
//! 3D surface plots, and direct SVG/PNG/animated-GIF export.
//!
//! Run with:
//! ```bash
//! cargo run --example surface_and_bars
//! ```

use cartesius::{
    Chart3D, ColorMap, ExportFormat, GridItem, LegendPosition, MultiChart, Point3D, PointData,
    Series, Series3D, SeriesStyle, SingleChart, Surface3D, run_static,
};

/// Generates deterministic pseudo-normal samples via Box-Muller-like deterministic sum.
fn deterministic_samples(count: usize) -> Vec<f32> {
    (0..count)
        .map(|i| {
            // Sum 6 bounded harmonics for a smooth bell-shaped distribution around 0.0
            let t = i as f32 * 0.37;
            let s = (t).sin()
                + 0.7 * (t * 1.618).cos()
                + 0.5 * (t * std::f32::consts::E).sin()
                + 0.35 * (t * std::f32::consts::PI).cos()
                + 0.25 * (t * 4.669).sin()
                + 0.15 * (t * 5.85).cos();
            s * 0.65
        })
        .collect()
}

/// Builds a 2x2 showcase grid, exports SVG/PNG/AnimatedGif files, and opens the interactive viewer.
fn main() -> iced::Result {
    // 1. Histogram of simulated measurements + reference line with UpperLeft legend
    let samples = deterministic_samples(240);
    let hist_series = Series::histogram("Counts (240 samples)", &samples, 15, Some([30, 136, 229]));

    let hist_chart = SingleChart::new("Sample Histogram")
        .series(vec![hist_series])
        .x_label("Value")
        .y_label("Frequency")
        .with_legend_position(LegendPosition::UpperLeft);

    // 2. Bar chart with explicit bar width and vertical error bars + LowerRight legend
    let mut bar_series = Series::new(
        "Detector Efficiency (±σ)",
        SeriesStyle::Bars {
            bar_width: Some(0.55),
            color: Some([0, 150, 136]),
        },
    );
    for (idx, (val, err)) in [(42.0_f32, 3.5_f32), (68.0, 4.2), (89.5, 5.1), (74.0, 4.0), (55.0, 3.2)]
        .into_iter()
        .enumerate()
    {
        bar_series.push_point(PointData::new((idx + 1) as f32, val).with_y_err(err));
    }

    let bar_chart = SingleChart::new("Bar Chart with Error Bars")
        .series(vec![bar_series])
        .x_label("Channel")
        .y_label("Efficiency (%)")
        .with_legend_position(LegendPosition::LowerRight);

    // 3. 3D sinc-like wave surface (Viridis colormap + wireframe) with overlaid 3D peak markers
    let sinc_surface = Surface3D::from_fn(
        "Damped Radial Wave",
        (-4.5, 4.5),
        (-4.5, 4.5),
        50,
        50,
        |x, y| {
            let r = (x * x + y * y).sqrt();
            if r < 1e-4 {
                1.0
            } else {
                (r * 1.4).sin() / (r * 1.4) * (-0.08 * r).exp()
            }
        },
    )
    .with_colormap(ColorMap::Viridis)
    .with_wireframe(true)
    .with_alpha(0.92);

    let peak_markers = Series3D::new(
        "Peak Markers",
        SeriesStyle::Scatter {
            radius: 5,
            filled: true,
            color: Some([255, 87, 34]),
        },
    )
    .with_points([Point3D::new(0.0, 0.0, 1.0)]);

    let surface_wave = Chart3D::new("3D Surface")
        .with_surfaces(vec![sinc_surface])
        .series(vec![peak_markers])
        .labels("X", "Y", "Amplitude")
        .view_orientation(0.55, 0.72)
        .with_legend_position(LegendPosition::UpperRight);

    // 4. 3D hyperbolic paraboloid (Turbo colormap) with hidden legend
    let saddle_surface = Surface3D::from_fn(
        "Saddle z = (x² - y²) / 4",
        (-2.0, 2.0),
        (-3.0, 3.0),
        30,
        30,
        |x, y| (x * x - y * y) * 0.25,
    )
    .with_colormap(ColorMap::Turbo)
    .with_wireframe(true)
    .with_alpha(0.9);

    let surface_saddle = Chart3D::new("3D Saddle Surface (Legend Hidden)")
        .with_surfaces(vec![saddle_surface])
        .labels("X", "Y", "Z")
        .view_orientation(0.5, 0.65)
        .with_legend_position(LegendPosition::Hidden);

    // Arrange explicitly in a 2x2 grid (equivalent to `.with_columns(2)`)
    let grid = MultiChart::new(vec![
        GridItem::from(hist_chart),
        GridItem::from(bar_chart),
        GridItem::from(surface_wave),
        GridItem::from(surface_saddle),
    ])
    .with_grid(2, 2);

    // Export static SVG/PNG and a turntable animated GIF to the system temp directory
    let out_dir = std::env::temp_dir();
    let svg_path = out_dir.join("cartesius_surface_bars.svg");
    let png_path = out_dir.join("cartesius_surface_bars.png");
    let gif_path = out_dir.join("cartesius_surface_bars.gif");

    if let Err(err) = grid.export(&svg_path, 1280, 900, ExportFormat::Svg) {
        eprintln!("SVG export failed: {err}");
    } else {
        println!("Exported SVG: {}", svg_path.display());
    }

    if let Err(err) = grid.export(&png_path, 1280, 900, ExportFormat::Png) {
        eprintln!("PNG export failed: {err}");
    } else {
        println!("Exported PNG: {}", png_path.display());
    }

    if let Err(err) = grid.export(
        &gif_path,
        960,
        700,
        ExportFormat::AnimatedGif {
            frames: 360,
            frame_delay_ms: 250,
        },
    ) {
        eprintln!("GIF export failed: {err}");
    } else {
        println!("Exported animated GIF: {}", gif_path.display());
    }

    run_static("3D Surface, Histogram & Bar Showcase", grid)
}
