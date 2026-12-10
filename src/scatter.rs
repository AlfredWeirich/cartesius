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
    let mut items = Vec::new();

    // 0. Random Walk (Line Chart)
    items.push(GridItem::Chart(make_random_walk("Dynamic Walk", 0.0)));

    // 1. Static Gradient (Image)
    items.push(GridItem::Image(make_gradient_image(200, 200)));

    // 2. Dynamic Noise (Image)
    items.push(GridItem::Image(make_noise_image(100, 100)));

    // 3. Static Trig (Line Chart)
    items.push(GridItem::Chart(sample_trig_chart("Static Trig", 2.0)));

    // 4. Bubble Chart (Color + Radius per point)
    items.push(GridItem::Chart(make_bubble_chart("Bubble Scatter")));

    let simple_app = SimpleIcedApp::new(MultiChart::new(items));

    iced::application(
        "Charts & Images Hybrid",
        SimpleIcedApp::update,
        SimpleIcedApp::view,
    )
    .subscription(|_x| {
        // Tick every 100ms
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

                // 1. UPDATE WALK (Index 0)
                // Since the library is now "pure", we calculate the next point here.

                // A: Get the last point's coordinates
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

                // B: Calculate new point
                let mut rng = rand::rng();
                let nx = last_x + 1.0;
                let ny = last_y + rng.random_range(-2.0..2.0);

                // C: Push to library
                self.multi_chart
                    .push_to_series(0, 0, PointData::new(nx, ny));

                // 2. UPDATE NOISE (Index 2)
                let new_noise = make_noise_image(100, 100);
                // Method renamed to set_image_data in improved lib
                self.multi_chart.set_image_data(2, new_noise.pixels);

                // 3. UPDATE BUBBLES (Index 4)
                let new_bubbles = generate_random_bubble_points(40);
                self.multi_chart.set_series_data(4, 0, new_bubbles);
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

// ===== Generators =====

fn make_bubble_chart(title: &str) -> SingleChart {
    let points = generate_random_bubble_points(40).into();

    let series = Series {
        label: "Bubbles".into(),
        points,
        window_len: 0,
        style: SeriesStyle::Scatter {
            radius: 5,
            filled: true,
            color: None,
        },
    };

    SingleChart::new(title).series(vec![series])
}

fn generate_random_bubble_points(n: usize) -> Vec<PointData> {
    let mut rng = rand::rng();
    (0..n)
        .map(|_| {
            let x = rng.random_range(0.0..100.0);
            let y = rng.random_range(0.0..100.0);
            let r = rng.random_range(50..255);
            let g = rng.random_range(50..255);
            let b = rng.random_range(50..255);
            let size = rng.random_range(2..12);

            PointData::new(x, y).with_color(r, g, b).with_radius(size)
        })
        .collect()
}

fn make_noise_image(w: u32, h: u32) -> RawImage {
    let mut rng = rand::rng();
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..(w * h) {
        let val = rng.random::<u8>();
        pixels.extend_from_slice(&[val, val, val]);
    }
    RawImage::new("Dynamic Noise", w, h, pixels)
}

fn make_gradient_image(w: u32, h: u32) -> RawImage {
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = (x as f32 / w as f32 * 255.0) as u8;
            let g = 0;
            let b = (y as f32 / h as f32 * 255.0) as u8;
            pixels.extend_from_slice(&[r, g, b]);
        }
    }
    RawImage::new("Static Gradient", w, h, pixels)
}

fn make_random_walk(title: &str, start_y: f32) -> SingleChart {
    let mut rng = rand::rng();
    let mut y = start_y;
    let points = (0..200)
        .map(|i| {
            y += rng.random_range(-1.0..1.0);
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

    SingleChart::new(title).series(vec![series])
}

fn sample_trig_chart(title: &str, freq: f32) -> SingleChart {
    let mk = |label: &str, f: fn(f32) -> f32| -> Series {
        let points = (0..=400)
            .map(|i| {
                let x = i as f32 / 400.0 * TAU * freq;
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

    SingleChart::new(title).series(vec![mk("sin", f32::sin), mk("cos", f32::cos)])
}
