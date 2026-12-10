use cartesius::{
    Chart3D, GridItem, MultiChart, Point3D, PointData, RawImage, Series, Series3D, SeriesStyle,
    SingleChart, expected_rgb_len, run_static,
};

fn main() -> iced::Result {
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

    let multi_chart = MultiChart::new(vec![
        GridItem::from(chart_2d),
        GridItem::from(chart_3d),
        GridItem::from(raw_image),
    ]);

    run_static("MultiChart Demo", multi_chart)
}
