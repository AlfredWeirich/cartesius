# cartesius

A lightweight, cache-friendly **multi-chart grid widget** for Rust built on top of
[`iced`](https://github.com/iced-rs/iced) and [`plotters-iced`](https://github.com/plotters-rs/plotters-iced).

`cartesius` arranges 2D charts, 3D charts, and raw RGB8 images in an automatic near-square grid that embeds directly into any `iced` view.

---

## Highlights

- **Heterogeneous grid (`GridItem`)** – combine 2D line/scatter plots (`SingleChart`), 3D plots (`Chart3D`), and raw RGB8 buffers (`RawImage`) in one `MultiChart`.
- **Logarithmic & manual axes** – supports linear and logarithmic X/Y scaling with safe multiplicative padding, custom log tick key points, and validated axis bounds.
- **Sliding-window series** – both `Series` (2D) and `Series3D` (3D) support bounded `VecDeque` windows for live streaming data.
- **Cache-aware mutations** – encapsulated state with read-only getters (`chart`, `chart3d`, `image`) and cache-invalidating mutators returning typed `Result<_, CartesiusError>`.
- **Zero-boilerplate standalone viewer** – `run_static(title, multi_chart)` launches a window in a single call.

---

## Installation

Add `cartesius` and `iced` to your `Cargo.toml` (targets **Rust 1.85 / Edition 2024**):

```toml
[dependencies]
cartesius = "0.2.2"
iced = { version = "0.13.1", features = ["canvas"] }
```

---

## Quick Start

### Static window

```rust
use cartesius::{GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart, run_static};

fn main() -> iced::Result {
    let points = (0..=200).map(|i| {
        let x = i as f32 * 0.05;
        PointData::new(x, x.sin())
    });

    let series = Series::new(
        "sin(x)",
        SeriesStyle::Line {
            width: 2,
            color: Some([0, 120, 255]),
        },
    )
    .with_points(points);

    let chart = SingleChart::new("Sine Wave")
        .add_series(series)
        .x_label("x")
        .y_label("sin(x)");

    let grid = MultiChart::new(vec![GridItem::from(chart)]);
    run_static("Cartesius Demo", grid)
}
```

### Embedding & live updates in an `iced` app

```rust
use cartesius::{CartesiusError, MultiChart, PointData};
use iced::widget::container;
use iced::{Element, Length};

fn push_sample(grid: &mut MultiChart, x: f32, y: f32) -> Result<(), CartesiusError> {
    // Automatically invalidates the internal canvas cache
    grid.push_to_series(0, 0, PointData::new(x, y))
}

fn view_grid<'a, Message: 'a>(grid: &'a MultiChart) -> Element<'a, Message> {
    container(grid.to_element())
        .padding(10)
        .width(Length::Fill)
        .height(Length::Fill)
        .into()
}
```

---

## Running the Examples

All demos live under `examples/` and can be run directly with Cargo:

```bash
cargo run --example simplest
cargo run --example hybrid
cargo run --example scatter
cargo run --example scatter_3d
cargo run --example scatter3d_rotate
```

---

## API Overview

| Type | Purpose |
| :--- | :--- |
| `PointData` / `Point3D` | 2D / 3D sample coordinates with optional per-point RGB color and pixel radius. |
| `SeriesStyle` | `Line { width, color }` or `Scatter { radius, filled, color }`. |
| `Series` / `Series3D` | Labeled 2D / 3D data series with optional sliding-window cap (`with_window`). |
| `SingleChart` | 2D Cartesian chart with title, axis labels, linear/log axes, and manual or auto-scaled bounds. |
| `Chart3D` | 3D Cartesian chart with camera `pitch`, `yaw`, and `scale` (defaults to `0.5`, `0.5`, `0.7`). |
| `RawImage` | Validated RGB8 image buffer constructed via `RawImage::try_new`. |
| `GridItem` | Sum type wrapping `SingleChart`, `Chart3D`, or `RawImage`. |
| `MultiChart` | Auto-layout grid widget with read-only getters (`chart`, `chart3d`, `image`), closure mutators (`update_chart`, `update_chart3d`, `update_image`), series/image update helpers, and `rotate_all_3d`. |
| `CartesiusError` | Typed error enum returned by fallible constructors and mutators. |

---

## License

Dual-licensed under either:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
