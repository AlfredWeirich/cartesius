// 1. Updated imports: Added PointData
use tiny_plot_lib::Chart3D;
use tiny_plot_lib::Point3D;
use tiny_plot_lib::Series3D;
use tiny_plot_lib::run_static;
use tiny_plot_lib::{GridItem, MultiChart, PointData, RawImage, Series, SeriesStyle, SingleChart};

fn main() -> iced::Result {
    // ---------------------------------------------------------
    // 1. Create a standard 2D Line Chart (Sine Wave)
    // ---------------------------------------------------------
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

    // ---------------------------------------------------------
    // 2. Create a 3D Scatter Plot (Helix/Spiral)
    // ---------------------------------------------------------
    let mut spiral_series = Series3D::new(
        "3D Helix",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: None, // Will auto-pick color if None
        },
    );

    for i in 0..100 {
        let t = i as f32 / 5.0;
        let x = t.cos();
        let y = t.sin();
        let z = t; // Rising up

        // Optional: color varies with height (Z)
        let r = (z * 10.0).min(255.0) as u8;
        let point = Point3D::new(x, y, z).with_color(r, 50, 200);

        spiral_series.push_point(point);
    }

    let chart_3d = Chart3D::new("3D Scatter Helix")
        .series(vec![spiral_series])
        .view_orientation(0.6, 0.7) // Pitch, Yaw
        .labels("X", "Y", "Height");

    // ---------------------------------------------------------
    // 3. Create a Dummy Image (Gradient)
    // ---------------------------------------------------------
    let width = 100;
    let height = 100;
    let mut pixels = Vec::with_capacity((width * height * 3) as usize);
    for y in 0..height {
        for x in 0..width {
            pixels.push((x * 255 / width) as u8); // R
            pixels.push((y * 255 / height) as u8); // G
            pixels.push(100); // B
        }
    }
    let raw_image = RawImage::new("Gradient Test", width, height, pixels);

    // ---------------------------------------------------------
    // 4. Combine into MultiChart and Run
    // ---------------------------------------------------------
    let multi_chart = MultiChart::new(vec![
        GridItem::from(chart_2d),
        GridItem::from(chart_3d), // The new 3D Chart
        GridItem::from(raw_image),
    ]);

    run_static("MultiChart Demo", multi_chart)
}
