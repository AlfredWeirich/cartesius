//! Hybrid live dashboard example combining 2D charts and GPU-rendered raw RGB8 images.
//!
//! Demonstrates per-tile caching in an `iced` application: a dynamic random-walk line chart and
//! a live noise image update every 100 ms while a static gradient image and a static trigonometric
//! chart remain cached without redrawing.
//!
//! Run with:
//! ```bash
//! cargo run --example hybrid
//! ```

use std::f32::consts::TAU;

use cartesius::{
    GridItem, MultiChart, PointData, RawImage, Series, SeriesStyle, SingleChart, expected_rgb_len,
};
use iced::time;
use iced::widget::container;
use iced::{Element, Length};
use rand::RngExt;

/// Launches the hybrid charts-and-images live demo window.
fn main() -> iced::Result {
    let items = vec![
        GridItem::Chart(make_random_walk("Dynamic Walk", 0.0)),
        GridItem::Image(make_gradient_image(200, 200)),
        GridItem::Image(make_noise_image(100, 100)),
        GridItem::Chart(sample_trig_chart("Static Trig", 2.0)),
    ];

    let app = HybridApp::new(MultiChart::new(items));

    iced::application(
        "Charts & Images Hybrid",
        HybridApp::update,
        HybridApp::view,
    )
    .subscription(|_| {
        time::every(time::Duration::from_millis(100)).map(|_| HybridMessage::Tick)
    })
    .antialiasing(true)
    .run_with(|| (app, iced::Task::none()))
}

/// Application state owning the [`MultiChart`] grid.
struct HybridApp {
    multi_chart: MultiChart,
}

impl HybridApp {
    /// Creates a new application state wrapping the provided [`MultiChart`].
    fn new(multi_chart: MultiChart) -> Self {
        Self { multi_chart }
    }

    /// Handles periodic timer ticks by pushing a new random-walk point and refreshing the noise tile.
    fn update(&mut self, message: HybridMessage) {
        match message {
            HybridMessage::Tick => {
                // Read the last random-walk sample via the read-only getter without invalidating caches.
                let (last_x, last_y) = self
                    .multi_chart
                    .chart(0)
                    .and_then(|chart| chart.series.first())
                    .and_then(|series| series.points().back())
                    .map(|p| (p.x, p.y))
                    .unwrap_or((0.0, 0.0));

                let mut rng = rand::rng();
                let next_point = PointData::new(last_x + 1.0, last_y + rng.random_range(-2.0..2.0));
                let _ = self.multi_chart.push_to_series(0, 0, next_point);

                // Upload a fresh RGB8 noise frame to image tile #2.
                let noise_pixels = make_noise_pixels(100, 100);
                let _ = self.multi_chart.set_image_data(2, noise_pixels);
            }
        }
    }

    /// Renders the [`MultiChart`] grid filling the application window.
    fn view(&self) -> Element<'_, HybridMessage> {
        container(self.multi_chart.to_element())
            .padding(10)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }
}

/// Messages processed by [`HybridApp`].
#[derive(Debug, Clone, Copy)]
enum HybridMessage {
    /// Periodic 100 ms update tick.
    Tick,
}

/// Generates a grayscale RGB8 random noise pixel buffer of size `w × h`.
fn make_noise_pixels(w: u32, h: u32) -> Vec<u8> {
    let mut rng = rand::rng();
    let len = expected_rgb_len(w, h).unwrap_or(0);
    let mut pixels = Vec::with_capacity(len);
    for _ in 0..(w as usize * h as usize) {
        let val = rng.random::<u8>();
        pixels.extend_from_slice(&[val, val, val]);
    }
    pixels
}

/// Constructs a titled [`RawImage`] initialized with random grayscale noise.
fn make_noise_image(w: u32, h: u32) -> RawImage {
    let pixels = make_noise_pixels(w, h);
    RawImage::try_new("Dynamic Noise", w, h, pixels).expect("valid noise image buffer")
}

/// Constructs a static red-to-blue RGB8 gradient [`RawImage`] of size `w × h`.
fn make_gradient_image(w: u32, h: u32) -> RawImage {
    let len = expected_rgb_len(w, h).unwrap_or(0);
    let mut pixels = Vec::with_capacity(len);
    for y in 0..h {
        for x in 0..w {
            let r = (x as f32 / w as f32 * 255.0) as u8;
            let b = (y as f32 / h as f32 * 255.0) as u8;
            pixels.extend_from_slice(&[r, 0, b]);
        }
    }
    RawImage::try_new("Static Gradient", w, h, pixels).expect("valid gradient image buffer")
}

/// Creates a 200-point sliding-window random-walk line chart starting at `start_y`.
fn make_random_walk(title: &str, start_y: f32) -> SingleChart {
    let mut rng = rand::rng();
    let mut y = start_y;
    let points = (0..200).map(|i| {
        y += rng.random_range(-1.0..1.0);
        PointData::new(i as f32, y)
    });

    let series = Series::new(
        "Walk",
        SeriesStyle::Line {
            width: 2,
            color: None,
        },
    )
    .with_window(200)
    .with_points(points);

    SingleChart::new(title).series(vec![series])
}

/// Creates a static 2D chart displaying `sin(x)` and `cos(x)` over `freq` full periods.
fn sample_trig_chart(title: &str, freq: f32) -> SingleChart {
    let mk = |label: &str, f: fn(f32) -> f32| -> Series {
        let points = (0..=400).map(|i| {
            let x = i as f32 / 400.0 * TAU * freq;
            PointData::new(x, f(x))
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
