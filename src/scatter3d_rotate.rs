use iced::advanced::subscription;
use iced::{
    Element, Event, Length, Point, Subscription, event, mouse,
    widget::{Column, container, text},
};
use tiny_plot_lib::Chart3D;
use tiny_plot_lib::Point3D;
use tiny_plot_lib::Series3D;
use tiny_plot_lib::run_static;
use tiny_plot_lib::{GridItem, MultiChart, PointData, RawImage, Series, SeriesStyle, SingleChart};

// Assuming your library code is in a module named `my_charts`
// mod my_charts;
// use my_charts::*;
// Or if it is in the same file, just use the structs directly.

pub fn main() -> iced::Result {
    iced::application("Interactive 3D Chart", App::update, App::view)
        .subscription(App::subscription)
        .antialiasing(true)
        .run()
}

struct App {
    multi_chart: MultiChart,
    // State for mouse interaction
    is_dragging: bool,
    last_mouse_pos: Point,
}

#[derive(Debug, Clone)]
enum Message {
    EventOccurred(Event),
}

impl App {
    fn new() -> Self {
        // --- 1. Setup Data (Same as before) ---
        let mut spiral = Series3D::new(
            "Helix",
            SeriesStyle::Scatter {
                radius: 4,
                filled: true,
                color: None,
            },
        );

        for i in 0..100 {
            let t = i as f32 / 5.0;
            spiral.push_point(Point3D::new(t.cos(), t.sin(), t).with_color(
                (t * 10.0) as u8,
                100,
                200,
            ));
        }

        let chart_3d = Chart3D::new("Drag to Rotate")
            .series(vec![spiral])
            .view_orientation(0.5, 0.5)
            .labels("X", "Y", "Z");

        // Combine
        let multi_chart = MultiChart::new(vec![GridItem::from(chart_3d)]);

        Self {
            multi_chart,
            is_dragging: false,
            last_mouse_pos: Point::ORIGIN,
        }
    }

    fn update(&mut self, message: Message) {
        match message {
            Message::EventOccurred(event) => {
                match event {
                    // 1. Detect Mouse Press
                    Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)) => {
                        self.is_dragging = true;
                    }
                    // 2. Detect Mouse Release
                    Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)) => {
                        self.is_dragging = false;
                    }
                    // 3. Detect Mouse Move
                    Event::Mouse(mouse::Event::CursorMoved { position }) => {
                        if self.is_dragging {
                            // Calculate delta movement
                            let delta_x = position.x - self.last_mouse_pos.x;
                            let delta_y = position.y - self.last_mouse_pos.y;

                            // Sensitivity factor (pixels to radians)
                            let sensitivity = 0.01;

                            // Update the chart using the helper we added,
                            // or access items directly: self.multi_chart.items[0]...
                            // Note: Mouse X maps to Yaw (rotation around Y axis)
                            //       Mouse Y maps to Pitch (rotation around X axis)
                            self.multi_chart.rotate_all_3d(
                                -(delta_x as f64) * sensitivity,
                                (delta_y as f64) * sensitivity,
                            );
                        }
                        // Update last known position
                        self.last_mouse_pos = position;
                    }
                    _ => {}
                }
            }
        }
    }

    fn view(&self) -> Element<'_, Message> {
        let content = Column::new()
            .push(text("Click and Drag to Rotate").size(20))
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

    fn subscription(&self) -> Subscription<Message> {
        // Subscribe to global events (mouse, keyboard, etc.)
        event::listen().map(Message::EventOccurred)
    }
}

// Implement Default to initialize the App
impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}
