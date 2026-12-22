//! Interactive `RawImage` example demonstrating box-select zoom, cursor-centered scroll zoom,
//! hover coordinate readouts, right-click view reset, and dynamic buffer resizing via
//! [`MultiChart::to_element_with_image_events`] and [`MultiChart::replace_image_data`].
//!
//! Run with:
//! ```bash
//! cargo run --example interactive_image
//! ```

use cartesius::{
    ChartTheme, GridItem, ImageEvent, ImageFit, ImageMouseButton, MultiChart, RawImage,
};
use iced::widget::{Column, container, text};
use iced::{Color, Element, Length};

const INITIAL_WIDTH: u32 = 480;
const INITIAL_HEIGHT: u32 = 320;
const MAX_ITER: u32 = 128;

fn main() -> iced::Result {
    iced::application(
        InteractiveImageApp::new,
        InteractiveImageApp::update,
        InteractiveImageApp::view,
    )
    .title("Cartesius — Interactive RawImage (Box-Select / Scroll Zoom / Right-Click Reset)")
    .run()
}

#[derive(Debug, Clone)]
enum Message {
    Image(ImageEvent),
}

struct InteractiveImageApp {
    grid: MultiChart,
    width: u32,
    height: u32,
    x_range: (f64, f64),
    y_range: (f64, f64),
    status: String,
}

impl InteractiveImageApp {
    fn new() -> Self {
        let x_range = (-2.2, 0.8);
        let y_range = (-1.1, 1.1);
        let pixels = render_mandelbrot(INITIAL_WIDTH, INITIAL_HEIGHT, x_range, y_range);
        let image = RawImage::try_new("", INITIAL_WIDTH, INITIAL_HEIGHT, pixels)
            .expect("valid initial RGB8 buffer")
            .with_fit(ImageFit::Contain)
            .with_padding(0)
            .with_box_select(true);

        let grid = MultiChart::new(vec![GridItem::from(image)]).with_theme(ChartTheme::dark());

        Self {
            grid,
            width: INITIAL_WIDTH,
            height: INITIAL_HEIGHT,
            x_range,
            y_range,
            status: "Drag to box-zoom | Scroll to zoom | Right-click to reset".to_owned(),
        }
    }

    fn rerender(&mut self) {
        let pixels = render_mandelbrot(self.width, self.height, self.x_range, self.y_range);
        let _ = self
            .grid
            .replace_image_data(0, self.width, self.height, pixels);
    }

    fn uv_to_complex(&self, (u, v): (f32, f32)) -> (f64, f64) {
        let re = self.x_range.0 + f64::from(u) * (self.x_range.1 - self.x_range.0);
        let im = self.y_range.0 + f64::from(v) * (self.y_range.1 - self.y_range.0);
        (re, im)
    }

    fn update(&mut self, message: Message) {
        match message {
            Message::Image(event) => match event {
                ImageEvent::BoxSelect {
                    start_uv, end_uv, ..
                } => {
                    let (x0, y0) = self.uv_to_complex(start_uv);
                    let (x1, y1) = self.uv_to_complex(end_uv);
                    if (x1 - x0).abs() > 1e-12 && (y1 - y0).abs() > 1e-12 {
                        self.x_range = (x0, x1);
                        self.y_range = (y0, y1);
                        self.rerender();
                        self.status = format!(
                            "Box-zoomed to Re=[{:.5}, {:.5}], Im=[{:.5}, {:.5}]",
                            x0, x1, y0, y1
                        );
                    }
                }
                ImageEvent::Scroll { delta_y, uv, .. } => {
                    let factor = if delta_y > 0.0 { 0.8 } else { 1.25 };
                    let (cx, cy) = self.uv_to_complex(uv);
                    let new_w = (self.x_range.1 - self.x_range.0) * factor;
                    let new_h = (self.y_range.1 - self.y_range.0) * factor;
                    self.x_range = (cx - f64::from(uv.0) * new_w, cx + f64::from(1.0 - uv.0) * new_w);
                    self.y_range = (cy - f64::from(uv.1) * new_h, cy + f64::from(1.0 - uv.1) * new_h);
                    self.rerender();
                }
                ImageEvent::Click {
                    button: ImageMouseButton::Right,
                    ..
                } => {
                    self.x_range = (-2.2, 0.8);
                    self.y_range = (-1.1, 1.1);
                    self.rerender();
                    self.status = "Reset view".to_owned();
                }
                ImageEvent::Click {
                    button: ImageMouseButton::Left | ImageMouseButton::Middle,
                    pixel,
                    uv,
                    ..
                } => {
                    let (re, im) = self.uv_to_complex(uv);
                    self.status = format!(
                        "Clicked pixel ({:.1}, {:.1}) -> c = {:.5} + {:.5}i",
                        pixel.0, pixel.1, re, im
                    );
                }
                ImageEvent::Hover { pixel, uv, .. } => {
                    let (re, im) = self.uv_to_complex(uv);
                    self.status = format!(
                        "Cursor ({:.0}, {:.0}) | uv=({:.3}, {:.3}) | c = {:.5} + {:.5}i | {}x{}",
                        pixel.0, pixel.1, uv.0, uv.1, re, im, self.width, self.height
                    );
                }
                ImageEvent::HoverLeft { .. } => {
                    self.status = "Drag to box-zoom | Scroll to zoom | Right-click to reset".to_owned();
                }
                ImageEvent::ViewportResized { width, height, .. } => {
                    let next_w = width.clamp(120, 960);
                    let next_h = height.clamp(80, 720);
                    if (next_w, next_h) != (self.width, self.height) {
                        self.width = next_w;
                        self.height = next_h;
                        self.rerender();
                    }
                }
            },
        }
    }

    fn view(&self) -> Element<'_, Message> {
        let image_grid = self.grid.to_element_with_image_events(Message::Image);
        let footer = container(text(&self.status).size(13).color(Color::from_rgb8(210, 215, 225)))
            .padding([6, 10])
            .width(Length::Fill);

        Column::new()
            .push(
                container(image_grid)
                    .width(Length::Fill)
                    .height(Length::Fill),
            )
            .push(footer)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }
}

fn render_mandelbrot(
    width: u32,
    height: u32,
    x_range: (f64, f64),
    y_range: (f64, f64),
) -> Vec<u8> {
    let mut pixels = vec![0u8; width as usize * height as usize * 3];
    let dx = (x_range.1 - x_range.0) / f64::from(width.max(1));
    let dy = (y_range.1 - y_range.0) / f64::from(height.max(1));

    for py in 0..height {
        let ci = y_range.0 + (f64::from(py) + 0.5) * dy;
        for px in 0..width {
            let cr = x_range.0 + (f64::from(px) + 0.5) * dx;
            let mut zr = 0.0_f64;
            let mut zi = 0.0_f64;
            let mut iter = 0_u32;
            while iter < MAX_ITER && zr * zr + zi * zi <= 4.0 {
                let next_zr = zr * zr - zi * zi + cr;
                zi = 2.0 * zr * zi + ci;
                zr = next_zr;
                iter += 1;
            }
            let idx = (py as usize * width as usize + px as usize) * 3;
            if iter == MAX_ITER {
                pixels[idx..idx + 3].copy_from_slice(&[10, 12, 18]);
            } else {
                let t = f64::from(iter) / f64::from(MAX_ITER);
                let r = (9.0 * (1.0 - t) * t * t * t * 255.0).clamp(0.0, 255.0) as u8;
                let g = (15.0 * (1.0 - t) * (1.0 - t) * t * t * 255.0).clamp(0.0, 255.0) as u8;
                let b = (8.5 * (1.0 - t) * (1.0 - t) * (1.0 - t) * t * 255.0).clamp(0.0, 255.0) as u8;
                pixels[idx..idx + 3].copy_from_slice(&[r, g, b]);
            }
        }
    }
    pixels
}
