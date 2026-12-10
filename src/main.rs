use iced::time;
use iced::widget::container;
use iced::{Element, Length};

use std::collections::VecDeque;
use std::f32::consts::TAU;

// Import everything including PointData
use tiny_plot_lib::{GridItem, MultiChart, PointData, RawImage, Series, SeriesStyle, SingleChart};

// Ensure rand is in dependencies
use rand::Rng;

fn main() -> iced::Result {
    // Build initial grid
    let mut items = Vec::new();

    // Item 0 (Chart): Random Walk (Dynamic)
    items.push(GridItem::Chart(make_random_walk("Dynamic Walk", 0.0)));

    // Item 1 (Image): Static Gradient
    items.push(GridItem::Image(make_gradient_image(200, 200)));

    // Item 2 (Image): Dynamic Noise (will update every tick)
    items.push(GridItem::Image(make_noise_image(100, 100)));

    // Item 3 (Chart): Trig (Static)
    items.push(GridItem::Chart(sample_trig_chart("Static Trig", 2.0)));

    let simple_app = SimpleIcedApp::new(MultiChart::new(items));

    iced::application(
        "Charts & Images Hybrid",
        SimpleIcedApp::update,
        SimpleIcedApp::view,
    )
    .subscription(|_x| {
        // Subscription emits a Tick every 100ms
        time::every(time::Duration::from_millis(100)).map(|_x| MultiChartsMessage::Tick)
    })
    .antialiasing(true)
    .run_with(|| (simple_app, iced::Task::none()))
}

// ===== App =====

struct SimpleIcedApp {
    multi_chart: MultiChart,
    tick_count: usize,
}

impl SimpleIcedApp {
    fn new(m_chart: MultiChart) -> Self {
        Self {
            multi_chart: m_chart,
            tick_count: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum MultiChartsMessage {
    Tick,
}

impl SimpleIcedApp {
    fn update(&mut self, message: MultiChartsMessage) {
        match message {
            MultiChartsMessage::Tick => {
                self.tick_count += 1;

                // 1. UPDATE CHART (Index 0) - Manual Random Walk Logic

                // Step A: Retrieve the last point's coordinates safely
                let (last_x, last_y) = if let Some(chart) = self.multi_chart.chart_mut(0) {
                    if let Some(series) = chart.series.first() {
                        series
                            .points
                            .back()
                            .map(|p| (p.x, p.y))
                            .unwrap_or((0.0, 0.0))
                    } else {
                        (0.0, 0.0)
                    }
                } else {
                    (0.0, 0.0)
                };

                // Step B: Calculate new point
                let mut rng = rand::rng();
                let nx = last_x + 1.0;
                let ny = last_y + rng.random_range(-2.0..2.0); // The jitter logic

                // Step C: Push to library
                self.multi_chart
                    .push_to_series(0, 0, PointData::new(nx, ny));

                // 2. UPDATE IMAGE (Index 2)
                let new_noise = make_noise_image(100, 100);
                // Note: Method name changed from update_image_pixels -> set_image_data
                self.multi_chart.set_image_data(2, new_noise.pixels);
            }
        }
    }

    fn view(&self) -> Element<'_, MultiChartsMessage> {
        let charts_el = self.multi_chart.to_element();
        container(charts_el)
            .padding(10)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }
}

// ===== Sample data generators =====

fn make_noise_image(w: u32, h: u32) -> RawImage {
    let mut rng = rand::rng();
    // RGB (3 bytes)
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..(w * h) {
        let val = rng.random::<u8>();
        pixels.extend_from_slice(&[val, val, val]);
    }
    // FIX: Use constructor
    RawImage::new("Dynamic Noise", w, h, pixels)
}

fn make_gradient_image(w: u32, h: u32) -> RawImage {
    // RGB (3 bytes)
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = (x as f32 / w as f32 * 255.0) as u8;
            let g = 0;
            let b = (y as f32 / h as f32 * 255.0) as u8;
            pixels.extend_from_slice(&[r, g, b]);
        }
    }
    // FIX: Use constructor
    RawImage::new("Static Gradient", w, h, pixels)
}

fn make_random_walk(title: &str, start_y: f32) -> SingleChart {
    let mut rng = rand::rng();
    let mut y = start_y;
    let points = (0..200)
        .map(|i| {
            y += rng.random_range(-1.0..1.0);
            // Fix: Use PointData::new instead of (i, y) tuple
            PointData::new(i as f32, y)
        })
        .collect::<VecDeque<_>>();

    let series = Series {
        label: "Walk".into(),
        points,
        window_len: 200,
        style: SeriesStyle::Line {
            width: 2,
            color: None,
        },
    };

    // FIX: Use constructor and builder pattern
    SingleChart::new(title).series(vec![series])
}

fn sample_trig_chart(title: &str, freq: f32) -> SingleChart {
    let mk = |label: &str, f: fn(f32) -> f32| -> Series {
        let points = (0..=400)
            .map(|i| {
                let x = i as f32 / 400.0 * TAU * freq;
                // Fix: Use PointData::new instead of (x, y) tuple
                PointData::new(x, f(x))
            })
            .collect::<VecDeque<_>>();

        Series {
            label: label.into(),
            points,
            window_len: 401,
            style: SeriesStyle::Line {
                width: 2,
                color: None,
            },
        }
    };

    // FIX: Use constructor and builder pattern
    SingleChart::new(title).series(vec![mk("sin", f32::sin), mk("cos", f32::cos)])
}
