use cartesius::{Chart3D, GridItem, MultiChart, Point3D, Series3D, SeriesStyle};
use iced::{
    Element, Event, Length, Point, Subscription, event, mouse,
    widget::{Column, container, text},
};

fn main() -> iced::Result {
    iced::application("Interactive 3D Chart", App::update, App::view)
        .subscription(App::subscription)
        .antialiasing(true)
        .run()
}

struct App {
    multi_chart: MultiChart,
    is_dragging: bool,
    last_mouse_pos: Point,
}

#[derive(Debug, Clone)]
enum Message {
    EventOccurred(Event),
}

impl App {
    fn new() -> Self {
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
                (t * 10.0).min(255.0) as u8,
                100,
                200,
            ));
        }

        let chart_3d = Chart3D::new("Drag to Rotate")
            .series(vec![spiral])
            .view_orientation(0.5, 0.5)
            .labels("X", "Y", "Z");

        Self {
            multi_chart: MultiChart::new(vec![GridItem::from(chart_3d)]),
            is_dragging: false,
            last_mouse_pos: Point::ORIGIN,
        }
    }

    fn update(&mut self, message: Message) {
        match message {
            Message::EventOccurred(Event::Mouse(mouse::Event::ButtonPressed(
                mouse::Button::Left,
            ))) => {
                self.is_dragging = true;
            }
            Message::EventOccurred(Event::Mouse(mouse::Event::ButtonReleased(
                mouse::Button::Left,
            ))) => {
                self.is_dragging = false;
            }
            Message::EventOccurred(Event::Mouse(mouse::Event::CursorMoved { position })) => {
                if self.is_dragging {
                    let delta_x = position.x - self.last_mouse_pos.x;
                    let delta_y = position.y - self.last_mouse_pos.y;
                    let sensitivity = 0.01;

                    self.multi_chart.rotate_all_3d(
                        -(f64::from(delta_x)) * sensitivity,
                        f64::from(delta_y) * sensitivity,
                    );
                }
                self.last_mouse_pos = position;
            }
            Message::EventOccurred(_) => {}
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
        event::listen().map(Message::EventOccurred)
    }
}

impl Default for App {
    fn default() -> Self {
        Self::new()
    }
}
