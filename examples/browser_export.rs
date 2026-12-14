//! Non-blocking browser export example (`MultiChart::show_in_browser` / `save_html`).
//!
//! Renders a 2×2 dashboard (linked linear & semi-log 2D charts with `±1σ` error bars, an
//! interactive 3D helix, and a raw RGB8 interference image) into a single self-contained HTML5
//! file and opens it in the system default web browser **without blocking `main()`**.
//!
//! Run with:
//! ```bash
//! cargo run --example browser_export
//! ```

use std::io;

use cartesius::{
    Chart3D, ChartTheme, GridItem, MultiChart, Point3D, PointData, RawImage, Series, Series3D,
    SeriesStyle, SingleChart, expected_rgb_len,
};

/// Builds a 2×2 multi-modal dashboard, launches it non-blockingly in the default browser, and
/// continues executing `main()` immediately.
fn main() -> io::Result<()> {
    let grid = MultiChart::new(vec![
        GridItem::from(make_decay_2d(false)),
        GridItem::from(make_decay_2d(true)),
        GridItem::from(make_helix_3d()),
        GridItem::from(make_interference_image(160, 120)),
    ])
    .with_theme(ChartTheme::dark());

    println!("[1/3] Exporting self-contained HTML/SVG dashboard and launching browser...");
    let path = grid.show_in_browser("Cartesius – Interactive Browser Dashboard")?;

    println!("[2/3] Browser launched non-blockingly: {}", path.display());
    println!("[3/3] main() continues immediately without waiting for any GUI window to close!");
    Ok(())
}

/// Builds a 2D decay chart (linear or semi-log Y) with `±1σ` error bars and synchronized X axis.
fn make_decay_2d(log_y: bool) -> SingleChart {
    let model = |t: f32| 420.0 * (-t / 15.0).exp() + 12.0;
    let offsets = [9.0_f32, -14.0, 11.0, -6.0, 8.0, 65.0, -9.0, 6.0, -5.0, 4.0, -3.0];

    let fit = Series::new(
        "Decay Fit",
        SeriesStyle::Line {
            width: 2,
            color: Some([66, 165, 245]),
        },
    )
    .with_points((0..=100).map(|i| {
        let t = i as f32 * 0.5;
        PointData::new(t, model(t))
    }));

    let samples = Series::new(
        "Counts (±1σ)",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: Some([180, 190, 205]),
        },
    )
    .with_points((0..offsets.len()).map(|i| {
        let t = i as f32 * 5.0;
        let is_outlier = i == 5;
        let y = (model(t) + offsets[i]).max(3.0);
        let sigma = if is_outlier { 58.0 } else { y.sqrt() * 1.4 };
        PointData::new(t, y)
            .with_y_err(sigma)
            .with_radius(if is_outlier { 5 } else { 3 })
            .with_color(
                if is_outlier { 255 } else { 180 },
                if is_outlier { 152 } else { 190 },
                if is_outlier { 0 } else { 205 },
            )
    }));

    SingleChart::new(if log_y {
        "Decay (Semi-Log Y, Linked X)"
    } else {
        "Decay (Linear, Linked X)"
    })
    .add_series(fit)
    .add_series(samples)
    .x_label("Time (min)")
    .y_label("Counts")
    .with_y_label_area_size(70)
    .log_scale(false, log_y)
    .with_linked_x_group("decay")
}

/// Builds an interactive 3D damped helix chart (rotatable/zoomable directly in the browser).
fn make_helix_3d() -> Chart3D {
    let pts: Vec<Point3D> = (0..90)
        .map(|i| {
            let t = i as f32 * 0.18;
            let r = (-t * 0.04).exp();
            let c = ((i * 3) % 255) as u8;
            Point3D::new(r * t.cos(), r * t.sin(), t).with_color(255 - c, 140, c)
        })
        .collect();

    let scatter = Series3D::new(
        "Helix Samples",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: None,
        },
    )
    .with_points(pts.iter().copied());

    let line = Series3D::new(
        "Trajectory",
        SeriesStyle::Line {
            width: 1,
            color: Some([120, 180, 255]),
        },
    )
    .with_points(pts);

    Chart3D::new("Interactive 3D Helix (Drag & Wheel)")
        .add_series(line)
        .add_series(scatter)
        .labels("X", "Y", "Z")
}

/// Generates a synthetic RGB8 radial wave-interference pattern.
fn make_interference_image(width: u32, height: u32) -> RawImage {
    let len = expected_rgb_len(width, height).unwrap_or(0);
    let mut pixels = Vec::with_capacity(len);
    for y in 0..height {
        let ny = (y as f32 / height as f32) * 2.0 - 1.0;
        for x in 0..width {
            let nx = (x as f32 / width as f32) * 2.0 - 1.0;
            let d1 = ((nx + 0.35).hypot(ny)).mul_add(18.0, 0.0).cos();
            let d2 = ((nx - 0.35).hypot(ny)).mul_add(18.0, 0.0).cos();
            let v = (0.5 + 0.25 * (d1 + d2)).clamp(0.0, 1.0);
            pixels.push((v * 70.0 + 20.0) as u8);
            pixels.push((v * 185.0 + 30.0) as u8);
            pixels.push((v * 235.0 + 20.0) as u8);
        }
    }
    RawImage::try_new("2D Wave Interference (RGB8)", width, height, pixels)
        .expect("valid interference image dimensions")
}
