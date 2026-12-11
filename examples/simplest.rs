//! Static multi-chart showcase using [`cartesius::run_static`].
//!
//! Displays a 6-tile grid featuring a log-log cubic smoothing spline chart, two trigonometric
//! charts, a GPU-rendered RGB8 gradient image, polynomial curves, and a per-point colored bubble
//! scatter plot with a manually clipped X-axis range.
//!
//! Run with:
//! ```bash
//! cargo run --example simplest
//! ```

use std::f32::consts::TAU;

use cartesius::{
    GridItem, MultiChart, PointData, RawImage, Series, SeriesStyle, SingleChart, expected_rgb_len,
};
use spline_approx::CubicSmoothingSpline;

/// Builds six sample tiles and opens them in a standalone static `iced` window.
fn main() -> iced::Result {
    let bubble_points = (0..100).map(|i| {
        let angle = i as f32 / 100.0 * TAU * 4.0;
        let radius = (i as f32 / 100.0).sqrt() * 10.0;
        let x = angle.cos() * radius;
        let y = angle.sin() * radius;
        let point_radius = (x.abs() as u32) + 2;

        PointData::new(x, y)
            .with_color(
                ((i * 23) % 256) as u8,
                ((i * 47) % 256) as u8,
                ((i * 91) % 256) as u8,
            )
            .with_radius(point_radius)
    });

    let bubble_series = Series::new(
        "Bubbles",
        SeriesStyle::Scatter {
            radius: 5,
            filled: true,
            color: None,
        },
    )
    .with_points(bubble_points);

    let scatter_chart = SingleChart::new("Scatter Demo")
        .series(vec![bubble_series])
        .try_with_x_range(0.0, 5.0)
        .expect("valid x range");

    let items: Vec<GridItem> = vec![
        sample_spline_chart(1.0).into(),
        sample_trig_chart("Trig f=1.0", 1.0).into(),
        sample_trig_chart("Trig f=3.0", 3.0).into(),
        sample_gradient_image().into(),
        sample_poly_chart("Polynoms").into(),
        scatter_chart.into(),
    ];

    let multi_chart = MultiChart::new(items).with_x_space(20).with_y_space(20);
    cartesius::run_static("Simple Iced Static Demo", multi_chart)
}

/// Creates a 2D chart showing `|sin(x)| + 2` and `|cos(x)| + 2` over `freq` periods.
fn sample_trig_chart(title: &str, freq: f32) -> SingleChart {
    let mk = |label: &str, f: fn(f32) -> f32| -> Series {
        let points = (100..=400).map(|i| {
            let x = i as f32 / 400.0 * TAU * freq;
            let y = f(x).abs() + 2.0;
            PointData::new(x, y)
        });

        Series::new(
            label,
            SeriesStyle::Line {
                width: 2,
                color: None,
            },
        )
        .with_window(401)
        .with_points(points)
    };

    SingleChart::new(title).series(vec![mk("sin", f32::sin), mk("cos", f32::cos)])
}

/// Creates a 2D chart comparing quadratic (`x^2 + 5`) and cubic (`x^3 + 5`) curves.
fn sample_poly_chart(title: &str) -> SingleChart {
    let s1 = Series::new(
        "x^2+5",
        SeriesStyle::Line {
            width: 2,
            color: None,
        },
    )
    .with_window(301)
    .with_points((100..=400).map(|i| {
        let x = i as f32 / 100.0;
        PointData::new(x, x * x + 5.0)
    }));

    let s2 = Series::new(
        "x^3+5",
        SeriesStyle::Line {
            width: 2,
            color: None,
        },
    )
    .with_window(301)
    .with_points((100..=400).map(|i| {
        let x = i as f32 / 100.0;
        PointData::new(x, x * x * x + 5.0)
    }));

    SingleChart::new(title).series(vec![s1, s2])
}

/// Generates a 200×150 RGB8 red-green gradient [`RawImage`].
fn sample_gradient_image() -> RawImage {
    let width = 200;
    let height = 150;
    let mut pixels = Vec::with_capacity(expected_rgb_len(width, height).unwrap_or(0));

    for y in 0..height {
        for x in 0..width {
            let r = (x as f32 / width as f32 * 255.0) as u8;
            let g = (y as f32 / height as f32 * 255.0) as u8;
            pixels.extend_from_slice(&[r, g, 128]);
        }
    }

    RawImage::try_new("Test Gradient", width, height, pixels).expect("valid gradient buffer")
}

/// Builds a log-log chart combining raw sample markers with a cubic smoothing spline curve.
fn sample_spline_chart(smooth: f32) -> SingleChart {
    let raw_x: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.5, 7.0, 8.0, 9.0];
    let raw_y: Vec<f32> = vec![2.3, 3.5, 3.3, 1.2, 4.5, 6.2, 1.1, 5.6, 7.2, 1.5];

    let raw_points = raw_x.iter().zip(raw_y.iter()).enumerate().map(|(idx, (x, y))| {
        let step = idx + 1;
        let red = (step.saturating_mul(25)).min(255) as u8;
        PointData::new(*x, *y)
            .with_color(red, 100, 255)
            .with_radius(5 + step as u32)
    });

    let raw_series = Series::new(
        "raw points",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: None,
        },
    )
    .with_points(raw_points);

    let xi: Vec<f32> = linspace_f32(1.0, 9.0, 160);
    let yi = CubicSmoothingSpline::new(&raw_x, &raw_y)
        .with_smooth(smooth.clamp(0.0, 1.0))
        .build()
        .and_then(|s| s.approximate(&xi))
        .expect("spline approximation succeeds for sample data");

    let smoothed = Series::new(
        "spline",
        SeriesStyle::Line {
            width: 3,
            color: Some([0, 254, 255]),
        },
    )
    .with_points(xi.iter().zip(yi.iter()).map(|(&xx, &yy)| PointData::new(xx, yy)));

    SingleChart::new(format!("Spline demo (smooth={smooth:.2})"))
        .series(vec![raw_series, smoothed])
        .log_scale(true, true)
        .log_keys(Some(vec![0.1, 1.0, 3.0, 6.0, 9.0]), None)
        .x_label("X")
        .y_label("Y")
}

/// Returns `n` evenly spaced `f32` values spanning `[start, end]` inclusive.
fn linspace_f32(start: f32, end: f32, n: usize) -> Vec<f32> {
    if n <= 1 {
        return vec![start];
    }
    let step = (end - start) / (n as f32 - 1.0);
    (0..n).map(|i| start + step * (i as f32)).collect()
}
