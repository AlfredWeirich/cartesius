use std::collections::VecDeque;
use std::f32::consts::TAU;

// 1. Updated imports: Added PointData
use tiny_plot_lib::{GridItem, MultiChart, PointData, RawImage, Series, SeriesStyle, SingleChart};

// Assuming this crate still exists in your project
use tiny_spline_approx::CubicSmoothingSpline;

fn main() -> iced::Result {
    println!("Before charts");

    // Note: run_static must exist in tiny_plot_lib
    let _ = tiny_plot_lib::run_static(
        "Simple Iced static Demo",
        MultiChart::new({
            let mut items: Vec<GridItem> = Vec::with_capacity(6);

            // 1. Spline Chart
            items.push(sample_spline_chart(1.0).into());

            // 2. Trig Chart 1
            items.push(sample_trig_chart("Trig f=1.0", 1.0).into());

            // 3. Trig Chart 2
            items.push(sample_trig_chart("Trig f=3.0", 3.0).into());

            // 4. Raw Image (Gradient)
            items.push(sample_gradient_image().into());

            // 5. Polynomials
            items.push(sample_poly_chart("Polynoms").into());

            // 6. scatter
            let series = Series {
                label: "Bubbles".into(),
                points: VecDeque::from(
                    (0..100)
                        .map(|i| {
                            let angle = i as f32 / 100.0 * TAU * 4.0;
                            let radius = (i as f32 / 100.0).sqrt() * 10.0;
                            let x = angle.cos() * radius;
                            let y = angle.sin() * radius;
                            let color = [
                                ((i * 23) % 256) as u8,
                                ((i * 47) % 256) as u8,
                                ((i * 91) % 256) as u8,
                            ];
                            let point_radius = (x as i32 + 2).abs();

                            // Fix: Create PointData with color and radius
                            PointData {
                                x,
                                y,
                                color: Some(color),
                                radius: Some(point_radius),
                            }
                        })
                        .collect::<Vec<PointData>>(),
                ),
                window_len: 0,
                style: SeriesStyle::Scatter {
                    radius: 5, // Fallback radius if point doesn't specify one
                    filled: true,
                    color: None,
                },
            };

            items.push(GridItem::Chart(
                SingleChart::new("Scatter Demo")
                    .series(vec![series])
                    .with_x_range(0.0, 5.0),
            ));
            items
        })
        .with_x_space(20)
        .with_y_space(20),
    );
    println!("After charts");
    Ok(())
}

fn sample_trig_chart(title: &str, freq: f32) -> SingleChart {
    let mk = |label: &str, f: fn(f32) -> f32| -> Series {
        let points = (100..=400)
            .map(|i| {
                let x = i as f32 / 400.0 * TAU * freq;
                let y = f(x).abs() + 2.0;
                // Fix: Convert (f32, f32) -> PointData
                PointData::new(x, y)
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

fn sample_poly_chart(title: &str) -> SingleChart {
    let s1 = {
        let points = (100..=400)
            .map(|i| {
                let x = i as f32 / 100.0;
                // Fix: Convert -> PointData
                PointData::new(x, x * x + 5.0)
            })
            .collect::<VecDeque<_>>();

        Series {
            label: "x^2".into(),
            points,
            window_len: 301,
            style: SeriesStyle::Line {
                width: 2,
                color: None,
            },
        }
    };

    let s2 = {
        let points = (100..=400)
            .map(|i| {
                let x = i as f32 / 100.0;
                // Fix: Convert -> PointData
                PointData::new(x, x * x * x + 5.0)
            })
            .collect::<VecDeque<_>>();

        Series {
            label: "x^3".into(),
            points,
            window_len: 301,
            style: SeriesStyle::Line {
                width: 2,
                color: None,
            },
        }
    };
    SingleChart::new(title).series(vec![s1, s2])
}

fn sample_gradient_image() -> RawImage {
    let width = 200;
    let height = 150;
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);

    for y in 0..height {
        for x in 0..width {
            let r = (x as f32 / width as f32 * 255.0) as u8;
            let g = (y as f32 / height as f32 * 255.0) as u8;
            let b = 128;
            pixels.extend_from_slice(&[r, g, b]);
        }
    }

    RawImage {
        title: "Test Gradient".into(),
        width,
        height,
        pixels,
    }
}

fn sample_spline_chart(smooth: f32) -> SingleChart {
    let raw_x: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.5, 7.0, 8.0, 9.0];
    let raw_y: Vec<f32> = vec![2.3, 3.5, 3.3, 1.2, 4.5, 6.2, 1.1, 5.6, 7.2, 1.5];
    let mut i = 0;
    let raw_points = raw_x
        .iter()
        .zip(raw_y.iter())
        // Fix: Convert tuple -> PointData
        .map(|(x, y)| {
            i += 1;
            PointData {
                x: *x,
                y: *y,
                color: Some([25 * i, 100, 255]),
                radius: Some(5 + i as i32),
            }
        })
        .collect::<VecDeque<_>>();

    let raw_series = Series {
        label: "raw points".into(),
        points: raw_points.clone(),
        window_len: 0,
        style: SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: None,
        },
    };

    let xi: Vec<f32> = linspace_f32(1.0, 9.0, 160);
    let yi = CubicSmoothingSpline::new(&raw_x, &raw_y)
        .with_smooth(smooth.clamp(0.0, 1.0))
        .build()
        .and_then(|s| s.approximate(&xi))
        .unwrap();

    let smooth_pts: VecDeque<PointData> = xi
        .iter()
        .zip(yi.iter())
        // Fix: Convert tuple -> PointData
        .map(|(xx, yy)| PointData::new(*xx, *yy))
        .collect();

    let smoothed = Series {
        label: "spline".into(),
        points: smooth_pts,
        window_len: 0,
        style: SeriesStyle::Line {
            width: 3,
            color: Some([0, 254, 255]),
        },
    };

    SingleChart::new(format!("Spline demo (smooth={:.2})", smooth))
        .series(vec![raw_series, smoothed])
        .log_scale(true, true)
        .log_keys(Some(vec![0.1, 1.0, 3.0, 6.0, 9.0]), None)
        .x_label("X")
        .y_label("Y")
}

fn linspace_f32(start: f32, end: f32, n: usize) -> Vec<f32> {
    if n <= 1 {
        return vec![start];
    }
    let step = (end - start) / (n as f32 - 1.0);
    (0..n).map(|i| start + step * (i as f32)).collect()
}
