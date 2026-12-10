use cartesius::{Chart3D, ChartTheme, GridItem, MultiChart, Point3D, Series3D, SeriesStyle};
use iced::{
    Element, Length,
    widget::{Column, Row, button, container, text},
};

fn main() -> iced::Result {
    iced::application("Interactive 3D Charts (Per-Tile)", App::update, App::view)
        .antialiasing(true)
        .run()
}

struct App {
    multi_chart: MultiChart,
    dark_mode: bool,
}

#[derive(Debug, Clone, Copy)]
enum Message {
    ToggleTheme,
    ResetViews,
}

impl App {
    fn new() -> Self {
        let mut helix = Series3D::new(
            "Helix",
            SeriesStyle::Scatter {
                radius: 4,
                filled: true,
                color: None,
            },
        );
        let mut wave = Series3D::new(
            "Lissajous",
            SeriesStyle::Line {
                width: 2,
                color: Some([255, 140, 0]),
            },
        );

        for i in 0..120 {
            let t = i as f32 / 5.0;
            helix.push_point(Point3D::new(t.cos(), t.sin(), t).with_color(
                (t * 10.0).min(255.0) as u8,
                100,
                220,
            ));
            wave.push_point(Point3D::new((t * 0.5).sin(), (t * 0.75).cos(), t * 0.25));
        }

        let left_3d = Chart3D::new("Helix (Drag to Rotate / Wheel to Zoom)")
            .series(vec![helix])
            .view_orientation(0.5, 0.5)
            .labels("X", "Y", "Z");

        let right_3d = Chart3D::new("3D Curve (Independent Tile)")
            .series(vec![wave])
            .view_orientation(0.4, 1.1)
            .labels("X", "Y", "Z");

        Self {
            multi_chart: MultiChart::new(vec![GridItem::from(left_3d), GridItem::from(right_3d)]),
            dark_mode: false,
        }
    }

    fn update(&mut self, message: Message) {
        match message {
            Message::ToggleTheme => {
                self.dark_mode = !self.dark_mode;
                self.multi_chart.set_theme(if self.dark_mode {
                    ChartTheme::dark()
                } else {
                    ChartTheme::light()
                });
            }
            Message::ResetViews => {
                let _ = self.multi_chart.reset_3d_view(0);
                let _ = self.multi_chart.reset_3d_view(1);
            }
        }
    }

    fn view(&self) -> Element<'_, Message> {
        let controls = Row::new()
            .spacing(12)
            .push(text("Drag any 3D chart to rotate it independently; scroll to zoom.").size(16))
            .push(
                button(if self.dark_mode {
                    "Light Theme"
                } else {
                    "Dark Theme"
                })
                .on_press(Message::ToggleTheme),
            )
            .push(button("Reset Views").on_press(Message::ResetViews));

        let content = Column::new()
            .push(controls)
            .push(
                container(self.multi_chart.to_element())
                    .width(Length::Fill)
                    .height(Length::Fill),
            )
            .padding(10)
            .spacing(10);

        container(content)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}
