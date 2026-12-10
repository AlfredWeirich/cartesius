//! Mixed 2D, 3D, and GPU image grid example launched via [`cartesius::run_static`].
//!
//! Combines a 2D sine wave, an interactive depth-sorted 3D helix scatter plot (rotate with
//! left-drag, pan with right/middle/`Shift`+left-drag, zoom with scroll wheel, reset with
//! double-click), and a raw RGB8 gradient image in one grid.
//!
//! Run with:
//! ```bash
//! cargo run --example scatter_3d
//! ```

use cartesius::{
    Chart3D, GridItem, MultiChart, Point3D, PointData, RawImage, Series, Series3D, SeriesStyle,
    SingleChart, expected_rgb_len, run_static,
};

/// Builds a 2D chart, a 3D scatter helix, and an RGB8 gradient image and runs the static viewer.
fn main() -> iced::Result {
    // 1. 2D line chart (sine wave)
    let mut sine_series = Series::new(
        "Sine Wave",
        SeriesStyle::Line {
            width: 2,
            color: Some([0, 100, 255]),
        },
    );
    for i in 0..100 {
        let x = i as f32 / 10.0;
        sine_series.push_point(PointData::new(x, x.sin()));
    }

    let chart_2d = SingleChart::new("2D Line Chart")
        .series(vec![sine_series])
        .x_label("Time (s)")
        .y_label("Amplitude");

    // 2. Interactive 3D scatter plot (rising helix with height-mapped red channel)
    let mut spiral_series = Series3D::new(
        "3D Helix",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: None,
        },
    );

    for i in 0..100 {
        let t = i as f32 / 5.0;
        let x = t.cos();
        let y = t.sin();
        let z = t;
        let r = (z * 10.0).min(255.0) as u8;
        spiral_series.push_point(Point3D::new(x, y, z).with_color(r, 50, 200));
    }

    let chart_3d = Chart3D::new("3D Scatter Helix")
        .series(vec![spiral_series])
        .view_orientation(0.6, 0.7)
        .labels("X", "Y", "Height");

    // 3. Raw RGB8 gradient image (rendered on the GPU via iced::widget::image)
    let width = 100;
    let height = 100;
    let mut pixels = Vec::with_capacity(expected_rgb_len(width, height).unwrap_or(0));
    for y in 0..height {
        for x in 0..width {
            pixels.push((x * 255 / width) as u8);
            pixels.push((y * 255 / height) as u8);
            pixels.push(100);
        }
    }
    let raw_image =
        RawImage::try_new("Gradient Test", width, height, pixels).expect("valid gradient buffer");

    // 4. Combine all three items into a MultiChart and open the window
    let multi_chart = MultiChart::new(vec![
        GridItem::from(chart_2d),
        GridItem::from(chart_3d),
        GridItem::from(raw_image),
    ]);

    run_static("MultiChart Demo", multi_chart)
}
