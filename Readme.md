# cartesius

![3D Surface](https://raw.githubusercontent.com/AlfredWeirich/cartesius/master/assets/3D_Surface.gif)

![3D Texture](https://raw.githubusercontent.com/AlfredWeirich/cartesius/master/assets/3D_Texture.png)

![Heatmap](https://raw.githubusercontent.com/AlfredWeirich/cartesius/master/assets/Heatmap.png)

A powerful, cache-friendly **multi-chart grid widget** for Rust built on top of
[`iced`](https://github.com/iced-rs/iced) (`0.14`) and [`plotters-iced2`](https://crates.io/crates/plotters-iced2).

`cartesius` arranges interactive 2D charts, interactive depth-sorted 3D charts, and GPU-accelerated RGB8 images
in an automatic near-square grid that embeds directly into any `iced` view. The charts can be updated with new data - either on a timed basis or via program control - to display live data.

---

## Highlights

- **Per-tile caching** – every tile in a `MultiChart` owns its own `iced::widget::canvas::Cache` (or reusable GPU texture slot for images), so live updates to one series never force static sibling tiles to redraw.
- **Flicker-free GPU-accelerated interactive images** – `GridItem::Image` (`RawImage`) renders via a synchronous `wgpu` 2D textured-quad shader (`iced::widget::shader`) that uploads zero-copy `bytes::Bytes` RGBA8 frames directly before drawing and reuses the existing `wgpu::Texture` in-place via `queue.write_texture` (zero blank-frame flicker even for >2 MB / 4K animations, no `image` codec dependency required); supports both RGB8 (`try_new`, `try_replace`) and true zero-copy RGBA8 (`try_new_rgba`, `try_replace_rgba`, `MultiChart::replace_image_rgba_data`), configurable `ImageFit` & padding, and optional interactive pointer/box-select/scroll/viewport-resize events via `MultiChart::to_element_with_image_events`.
- **Scientific 2D heatmaps, iso-contours & 2D/3D colorbars** – attach a `Heatmap2D` (`from_fn`, `try_from_grid`, or zero-allocation `push_column` for live scrolling waterfall spectrograms) to any `SingleChart` with discrete or bilinear GPU `wgpu` rendering, linear or logarithmic (`with_log_z`) color scaling, Marching-Squares iso-contour lines (`with_contours`, `with_contour_levels`), overlaid 2D series, `(x, y, z)` hover tooltips, and a shared vertical `Colorbar` (available on both `SingleChart` and `Chart3D::with_colorbar(true)`).
- **Interactive depth-sorted 3D charts & GPU-textured surfaces** – back-to-front painter's sorting for 3D scatter plots, 3D lines, and Z-colormapped height-field meshes (`Surface3D` with `ColorMap::{Viridis, Plasma, Inferno, Cividis, Coolwarm, Turbo, Grayscale}` and optional 3D `Colorbar`), plus hardware-accelerated `wgpu` image texture draping (`Surface3D::with_texture(RawImage)`) with a `Depth32Float` Z-buffer and built-in per-tile mouse drag rotation and scroll-wheel zoom.
- **Bar charts & histograms** – `SeriesStyle::Bars { bar_width, color }` and `Series::histogram(...)` with auto-inferred bar widths, linear `0.0` baseline anchoring, and optional `±σ` vertical error bars.
- **Manual grid layout & legend positioning** – override the near-square grid via `MultiChart::with_columns(cols)` / `with_grid(rows, cols)` and place or hide legends per chart with `LegendPosition::{UpperLeft, UpperRight, LowerLeft, LowerRight, Hidden}`.
- **Secondary right Y-axis & custom tick formatters** – assign any 2D series to the right Y axis via `Series::on_secondary_y_axis()` (with independent linear/log scaling and bounds) and format 2D (`X`, `Y`, `Y2`) and 3D (`X`, `Y`, `Z`) ticks & tooltips via `TickFormat` (`Fixed`, `Scientific`, `Unit`, `Si`, `Percent`, `Time`, `Custom`).
- **Configurable 2D & 3D grid & tick density (`GridConfig`)** – compose a reusable `GridConfig` (`with_enabled`, `with_minor_grid`, `with_x_labels`, `with_y_labels`) and apply it via `with_grid_config(...)` on both `SingleChart` and `Chart3D`, or override per chart (`with_minor_lines(n)`, `with_x_minor_lines(n)`, `with_y_minor_lines(n)`, `with_z_labels(n)`).
- **Direct SVG, PNG & GIF export** – `MultiChart::export(path, width, height, ExportFormat)` renders the full grid headlessly to `Svg`, `Png`, static `Gif`, or turntable `AnimatedGif`.
- **Light & dark themes** – configurable `ChartTheme` (`ChartTheme::light()`, `ChartTheme::dark()`, or custom RGB palettes) across 2D charts, 3D charts, and image tiles.
- **Vertical error bars (`±σ`)** – `PointData::with_y_err(err)` renders viewport-clipped vertical uncertainty bars with end caps underneath both `Scatter` and `Line` series, includes them in linear and log-safe auto-scaling, and shows `y ± err` in the 2D hover tooltip.
- **Logarithmic & manual axes** – supports linear and logarithmic X/Y scaling with safe multiplicative padding, custom log tick key points, and validated axis bounds.
- **Sliding-window series** – both `Series` (2D) and `Series3D` (3D) support bounded `VecDeque` windows for live streaming data.
- **Cache-aware typed API** – read-only getters (`chart`, `chart3d`, `image`) and cache-invalidating mutators returning `Result<_, CartesiusError>`.
- **Non-blocking browser export** – `MultiChart::show_in_browser`, `save_html`, and `to_html` export a single self-contained HTML5/SVG file (with 2D hover crosshairs, `y ± σ` tooltips, linked-X sync, interactive 3D `<canvas>` rotation/zoom, and lossless Base64 `RawImage` rendering) with zero CDN/network dependencies and without blocking `main()`.
- **Non-modal native multi-windows** – `cartesius::run_session` runs an `iced::daemon` on the main thread while your computation runs concurrently on a worker thread, opening multiple independent native `iced` plot windows and streaming live updates via `SessionHandle`.

---

## Installation

Add `cartesius` to your `Cargo.toml` (targets **Rust 1.88 / Edition 2024**):

```toml
[dependencies]
cartesius = "0.3"
iced = { version = "0.14", features = ["canvas", "image-without-codecs"] }
```

If your application uses timers or subscriptions (such as `iced::time::every`), enable `iced`'s `"tokio"` feature as well:

```toml
iced = { version = "0.14", features = ["canvas", "image-without-codecs", "tokio"] }
```

### Crate Dependencies Reference

`cartesius` itself depends on the following crates (from this repository's `Cargo.toml`):

```toml
[dependencies]
bytes = "1"
iced = { version = "0.14", features = ["canvas", "image-without-codecs"] }
plotters = "0.3.7"
plotters-iced2 = "0.14"
thiserror = "2.0"
tracing = "0.1"

[dev-dependencies]
iced = { version = "0.14", features = ["canvas", "image-without-codecs", "tokio"] }
rand = "0.10"
spline-approx = "0.3"
```

---

## Quick Start

### Static window (with built-in 3D mouse interaction)

```rust
use cartesius::{
    ChartTheme, GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart, run_static,
};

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

    let grid = MultiChart::new(vec![GridItem::from(chart)]).with_theme(ChartTheme::light());
    run_static("Cartesius Demo", grid)
}
```

### Embedding & live updates in an `iced` app

```rust
use cartesius::{CartesiusError, MultiChart, PointData};
use iced::widget::container;
use iced::{Element, Length};

fn push_sample(grid: &mut MultiChart, x: f32, y: f32) -> Result<(), CartesiusError> {
    // Invalidates only tile 0's canvas cache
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

## Interactive 2D View

Every `SingleChart` tile is **interactive out of the box** — including inside `run_static` and on logarithmic axes — using a dedicated lightweight overlay layer so hover movement never forces Plotters to redraw the cached chart:

- **Hover crosshair & nearest-point tooltip:** Hover inside any 2D chart tile to display a crosshair, snap to the nearest visible data point with a high-contrast marker ring, and read formatted `(x, y)` values (including `± y_err` when error bars are attached) and series labels in an auto-positioned tooltip (toggleable via `SingleChart::with_crosshair(bool)` or `MultiChart::set_all_crosshair(bool)`).
- **Vertical error bars (`PointData::with_y_err`):** Attach a positive symmetric uncertainty `y ± err` to any `PointData` sample. Error bars are drawn underneath both `Scatter` and `Line` series without duplicate legend entries, respect per-point colors, clip cleanly to the zoomed/panned viewport (and log-Y positive domain), and are accounted for in auto-scaled Y bounds.
- **Pan / move (left-, right-, or middle-click + drag):** Drag inside any 2D chart tile to pan the viewport (`Grab` / `Grabbing` cursor). Logarithmic axes pan smoothly in log10 space without ever crossing zero.
- **Box zoom (`Cmd`/`Ctrl` + left-click + drag):** Sweep a selection rectangle (`Crosshair` cursor) to zoom directly onto that region.
- **Cursor-centered scroll-wheel zoom:** Scroll to zoom both axes (`0.1×..=100.0×`) around the data point under the cursor. Hold **`Shift`** while scrolling to zoom only the X axis, or **`Alt`** (`Option`) to zoom only the Y axis.
- **Synchronized X axes (`with_linked_x_group`):** Assign multiple 2D charts to the same named group (e.g. `.with_linked_x_group("signal")`) to keep X-axis panning, X-axis zooming, box-zooming, resets, and vertical hover crosshairs synchronized across the entire group while leaving each tile's Y axis independent.
- **Double-click reset:** Double-click (left button) any 2D chart tile to return to its initial/auto-scaled bounds.
- **Per-tile isolation & API:** Programmatic helpers `MultiChart::pan_2d`, `MultiChart::zoom_2d`, `MultiChart::effective_2d_pan`, `MultiChart::effective_2d_zoom`, `MultiChart::reset_2d_view`, `MultiChart::reset_all_2d_views`, and `MultiChart::set_all_crosshair` are also available.

---

## Interactive 3D View

Every `Chart3D` tile is **interactive out of the box** — including inside `run_static` — with no boilerplate event subscriptions required:

- **Mouse rotation (left-click + drag):** Drag inside any 3D chart tile to rotate that tile independently (`yaw` wraps smoothly across `[0, 2π)` and `pitch` is clamped to prevent flipping upside down). The cursor automatically switches between `Grab` and `Grabbing`.
- **Pan / move in 3D space (right-click, middle-click, or `Shift` + left-click + drag):** Drag to shift the visible 3D coordinate window in the current camera's screen plane (`Move` cursor), so data moves directly with the cursor even when deeply zoomed in.
- **Scroll-wheel zoom:** Scroll over a 3D chart tile to zoom in or out (`0.25×..=20.0×`) in 3D world space — the coordinate cube stays cleanly framed while out-of-bounds scatter points and 3D lines are clipped against the 3D volume.
- **Double-click reset:** Double-click (left button) any 3D chart tile to reset its rotation, zoom, and pan offset back to the initial view.
- **Per-tile isolation:** Rotating, panning, or zooming one 3D chart invalidates only that tile's cache; sibling 2D charts, 3D charts, and images stay cached.
- **Depth-sorted markers:** 3D scatter points are sorted back-to-front along the camera view direction so nearer points always render in front of farther ones.
- **Programmatic camera control:** Combine mouse interaction with `MultiChart::rotate_3d(idx, delta_yaw, delta_pitch)`, `MultiChart::rotate_all_3d(...)`, `MultiChart::pan_3d(idx, dx, dy, dz)`, `MultiChart::effective_3d_camera(idx)`, `MultiChart::effective_3d_pan(idx)`, and `MultiChart::reset_3d_view(idx)`.

```rust
use cartesius::{Chart3D, GridItem, MultiChart, Point3D, Series3D, SeriesStyle, run_static};

fn main() -> iced::Result {
    let mut helix = Series3D::new(
        "3D Helix",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: None,
        },
    );

    for i in 0..100 {
        let t = i as f32 / 5.0;
        helix.push_point(Point3D::new(t.cos(), t.sin(), t));
    }

    let chart_3d = Chart3D::new("Drag to Rotate / Scroll to Zoom")
        .add_series(helix)
        .view_orientation(0.5, 0.5)
        .labels("X", "Y", "Z");

    run_static("Interactive 3D", MultiChart::new(vec![GridItem::from(chart_3d)]))
}
```

---

## Non-Modal Windows & Browser Export

### 1. Open in Browser (Non-Blocking from any `fn main()`)

Export any `MultiChart` (2D charts, interactive 3D charts, and `RawImage` tiles) into a single standalone `.html` file (zero external CDN dependencies) and launch it in the system default web browser without blocking your program:

```rust
use cartesius::{GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};

fn main() -> std::io::Result<()> {
    let series = Series::new(
        "Counts (±1σ)",
        SeriesStyle::Scatter {
            radius: 3,
            filled: true,
            color: None,
        },
    )
    .with_points([
        PointData::new(0.0, 100.0).with_y_err(10.0),
        PointData::new(5.0, 55.0).with_y_err(7.5),
    ]);

    let grid = MultiChart::new(vec![GridItem::from(
        SingleChart::new("Decay Report")
            .add_series(series)
            .x_label("Time (min)")
            .y_label("Counts")
            .with_y_label_area_size(70),
    )]);

    // Opens the default browser in the background and returns immediately:
    let html_path = grid.show_in_browser("Decay Report")?;
    println!("Opened interactive report at {}, continuing main()...", html_path.display());

    // Or save directly to a chosen path / generate an HTML string:
    // grid.save_html("Decay Report", "report.html")?;
    // let html: String = grid.to_html("Decay Report");
    Ok(())
}
```

### 2. Non-Modal Native `iced` Multi-Windows (`run_session`)

On macOS and cross-platform `winit` targets, native GUI event loops must run on the OS main thread. `cartesius::run_session` runs a silent `iced::daemon` on the main thread and executes your computation on a worker thread so `session.show(...)` opens native `iced` windows **without blocking** and supports live updates via `session.update(...)`:

```rust
use cartesius::{GridItem, MultiChart, PointData, SingleChart, run_session};

fn main() -> iced::Result {
    run_session(|session| {
        let win1 = session
            .show(
                "Window 1 (Non-Modal)",
                MultiChart::new(vec![GridItem::from(SingleChart::new("Live Fit"))]),
            )
            .expect("session active");

        // Continues immediately and can open additional windows side-by-side:
        let _win2 = session
            .show(
                "Window 2 (Side-by-Side)",
                MultiChart::new(vec![GridItem::from(SingleChart::new("Residuals"))]),
            )
            .expect("session active");

        // Push live mutations to an open window from the worker thread:
        let _ = session.update(win1, |grid| {
            let _ = grid.push_to_series(0, 0, PointData::new(1.0, 42.0));
        });
    })
}
```

### 3. Bar Charts, Histograms, 3D Surfaces & Direct Export

Arrange charts in an explicit grid (`with_columns` / `with_grid`), bin histograms automatically, position legends per chart, attach colormapped `Surface3D` meshes, and export directly to SVG, PNG, or animated GIF:

```rust
use cartesius::{
    Chart3D, ColorMap, ExportFormat, GridItem, LegendPosition, MultiChart,
    Series, SingleChart, Surface3D,
};

fn main() -> std::io::Result<()> {
    let hist = Series::histogram("Samples", &[0.1, 0.2, 0.25, 0.6, 0.8, 0.85], 4, None);
    let chart_2d = SingleChart::new("Histogram")
        .add_series(hist)
        .with_legend_position(LegendPosition::UpperLeft);

    let surface = Surface3D::from_fn("Wave", (-3.0, 3.0), (-3.0, 3.0), 24, 24, |x, y| {
        (x * x + y * y).sqrt().cos()
    })
    .with_colormap(ColorMap::Viridis);

    let chart_3d = Chart3D::new("3D Surface")
        .with_surfaces(vec![surface])
        .with_legend_position(LegendPosition::Hidden);

    let grid = MultiChart::new(vec![GridItem::from(chart_2d), GridItem::from(chart_3d)])
        .with_columns(2);

    grid.export("report.svg", 1200, 600, ExportFormat::Svg)?;
    grid.export("report.png", 1200, 600, ExportFormat::Png)?;
    grid.export(
        "turntable.gif",
        800,
        500,
        ExportFormat::AnimatedGif { frames: 24, frame_delay_ms: 80 },
    )?;
    Ok(())
}
```

### 4. Secondary Y-Axis & Custom Tick Formatters (2D & 3D)

Plot two independent vertical scales in one `SingleChart` via `Series::on_secondary_y_axis()`, and format tick labels and hover tooltips consistently across native `iced`, SVG/PNG/GIF, and HTML browser exports via `TickFormat`:

```rust
use cartesius::{
    Chart3D, GridItem, MultiChart, Series, SeriesStyle, SingleChart, Surface3D, TickFormat,
    run_static,
};

fn main() -> iced::Result {
    let temp = Series::new("Temp", SeriesStyle::Line { width: 2, color: Some([229, 57, 53]) })
        .with_points([(0.0, 21.5), (600.0, 48.0), (1200.0, 62.5)]);
    let pressure = Series::new("Pressure", SeriesStyle::Line { width: 2, color: Some([30, 136, 229]) })
        .on_secondary_y_axis()
        .with_points([(0.0, 101_300.0), (600.0, 125_000.0), (1200.0, 118_000.0)]);

    let dual = SingleChart::new("Reactor Run")
        .series(vec![temp, pressure])
        .x_label("Elapsed")
        .y_label("Temp")
        .y2_label("Pressure")
        .with_x_tick_format(TickFormat::minutes_seconds())
        .with_y_tick_format(TickFormat::unit_fixed(1, " °C"))
        .with_y2_tick_format(TickFormat::si(1, "Pa"));

    let thermal_3d = Chart3D::new("3D Profile")
        .add_surface(Surface3D::from_fn("T", (-5.0, 5.0), (-5.0, 5.0), 16, 16, |x, y| 300.0 + x * x + y * y))
        .labels("X", "Y", "T")
        .with_x_tick_format(TickFormat::unit_fixed(0, " mm"))
        .with_z_tick_format(TickFormat::unit_fixed(0, " K"));

    run_static(
        "Dual Y & Custom Ticks",
        MultiChart::new(vec![GridItem::from(dual), GridItem::from(thermal_3d)]).with_columns(2),
    )
}
```

### 5. Reusable Grid & Tick Density (`GridConfig`)

Define a shared `GridConfig` preset once and apply it across any number of 2D (`SingleChart`) and 3D (`Chart3D`) tiles via `with_grid_config(...)`, while still allowing axis-specific overrides (`with_x_minor_lines`, `with_y_minor_lines`, `with_z_labels`, `with_minor_lines`, or `with_grid(false)`):

```rust
use cartesius::{
    Chart3D, GridConfig, GridItem, MultiChart, Series, SeriesStyle, SingleChart, Surface3D,
    run_static,
};

fn main() -> iced::Result {
    // Shared dashboard grid preset: major grid lines only, ~5 X ticks, ~6 Y ticks.
    // Note: `x_labels` / `y_labels` / `z_labels` are upper bounds (plotters picks nice
    // 1/2/5 × 10^k steps up to that count, e.g. `6` on 0..100 yields 0, 20, 40, 60, 80, 100).
    let dashboard_grid = GridConfig::default()
        .with_minor_grid(false)
        .with_x_labels(5)
        .with_y_labels(6);

    let cpu = SingleChart::new("CPU Usage (%)")
        .add_series(
            Series::new("CPU", SeriesStyle::Line { width: 2, color: Some([30, 136, 229]) })
                .with_points([(0.0, 15.0), (30.0, 62.0), (60.0, 48.0)]),
        )
        .with_grid_config(dashboard_grid);

    // Override per-chart: re-enable 1 horizontal midpoint line between major Y ticks
    let mem = SingleChart::new("Memory (%)")
        .add_series(
            Series::new("RAM", SeriesStyle::Line { width: 2, color: Some([67, 160, 71]) })
                .with_points([(0.0, 40.0), (30.0, 55.0), (60.0, 52.0)]),
        )
        .with_grid_config(dashboard_grid)
        .with_minor_grid(true)
        .with_x_minor_lines(0)
        .with_y_minor_lines(1);

    // Reuse the same GridConfig on a 3D chart and add Z-specific tick density
    let thermal = Chart3D::new("Thermal Map")
        .add_surface(Surface3D::from_fn("T", (0.0, 10.0), (0.0, 10.0), 12, 12, |x, y| {
            35.0 + 0.3 * x * y
        }))
        .with_grid_config(dashboard_grid)
        .with_z_labels(4);

    run_static(
        "GridConfig Demo",
        MultiChart::new(vec![GridItem::from(cpu), GridItem::from(mem), GridItem::from(thermal)])
            .with_columns(3),
    )
}
```

### 6. Concise & Reusable `SeriesStyle` Presets

`SeriesStyle` is `Copy` and works across both 2D (`Series`) and 3D (`Series3D`). Use the `const fn` constructors (`line`, `scatter`, `scatter_outlined`, `bars`, `bars_with_width`) and `.with_color([r, g, b])` / `.with_auto_color()` to keep series definitions concise and reusable:

```rust
use cartesius::{Series, Series3D, SeriesStyle};

let base_line = SeriesStyle::line(2);
let cpu = Series::new("CPU", base_line.with_color([30, 136, 229]));
let ram = Series::new("RAM", base_line.with_color([67, 160, 71]));

let markers = Series3D::new("Samples", SeriesStyle::scatter(4));
let hollow = Series::new("Reference", SeriesStyle::scatter_outlined(4));
let hist = Series::new("Bins", SeriesStyle::bars_with_width(0.8).with_color([251, 140, 0]));
```

### 7. Interactive `RawImage` Tiles & Dynamic Resizing

Configure `RawImage` tiles with `with_fit(ImageFit::Contain | Fill | Cover | ScaleDown)`, `with_padding(0)`, and `with_box_select(true)`, then render the grid with `MultiChart::to_element_with_image_events(...)` to receive exact source-pixel and normalized UV `(0.0..=1.0)` coordinates for clicks, rectangular box selections, scroll-wheel zoom, hover tracking, and viewport resizes — and update or resize the backing RGB8/RGBA8 buffer atomically via `MultiChart::replace_image_data(...)` / `replace_image_rgba_data(...)` with flicker-free synchronous GPU texture reuse:

```rust
use cartesius::{GridItem, ImageEvent, ImageFit, MultiChart, RawImage};
use iced::Element;

#[derive(Clone, Debug)]
enum Message {
    Image(ImageEvent),
}

fn build_interactive_image(width: u32, height: u32, rgb: Vec<u8>) -> MultiChart {
    let img = RawImage::try_new("", width, height, rgb)
        .expect("valid RGB8 buffer")
        .with_fit(ImageFit::Contain)
        .with_padding(0)
        .with_box_select(true);
    MultiChart::new(vec![GridItem::from(img)])
}

fn view(grid: &MultiChart) -> Element<'_, Message> {
    grid.to_element_with_image_events(Message::Image)
}
```

---

## Running the Examples

All demos live under `examples/` and can be run directly with Cargo:

```bash
cargo run --example heatmap_science
cargo run --example live_spectrogram
cargo run --example interactive_image
cargo run --example textured_surface
cargo run --example dual_axis_and_ticks
cargo run --example surface_and_bars
cargo run --example browser_export
cargo run --example nonmodal_session
cargo run --example error_bars
cargo run --example inspect_2d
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
| `ChartTheme` | Color theme (`light()`, `dark()`, or custom) for backgrounds, axes, grids, and legends. |
| `GridConfig` | Reusable grid & tick-density configuration (`enabled`, `minor_grid`, `x_labels`, `y_labels`) composable into both `SingleChart` and `Chart3D` via `with_grid_config(...)`. |
| `PointData` / `Point3D` | 2D / 3D sample coordinates with optional per-point RGB color, pixel radius, and (for 2D) symmetric vertical uncertainty (`y_err`). |
| `SeriesStyle` | `Line { width, color }`, `Scatter { radius, filled, color }`, or `Bars { bar_width, color }` with ergonomic `const fn` constructors (`line`, `scatter`, `scatter_outlined`, `bars`, `bars_with_width`) and `.with_color(...)` / `.with_auto_color()` / `.color()`. |
| `YAxis` | Binds a 2D `Series` to the left `Primary` (default) or right `Secondary` Y axis (`on_secondary_y_axis()`). |
| `TickFormat` / `TimeFormat` | Configurable 2D (`X`, `Y`, `Y2`) and 3D (`X`, `Y`, `Z`) tick & tooltip formatter (`Auto`, `Fixed`, `Scientific`, `Unit`, `Si`, `Percent`, `Time`, `Custom`). |
| `Series` / `Series3D` | Labeled 2D / 3D data series with optional sliding-window cap (`with_window`), Y-axis selector, and `Series::histogram(...)` binning helper. |
| `LegendPosition` | Per-chart legend placement (`UpperLeft`, `UpperRight`, `LowerLeft`, `LowerRight`, `Hidden`). |
| `SingleChart` | 2D Cartesian chart with title, axis labels (rotated −90° left Y and +90° right Y2), configurable margins, grid & tick-density controls (`with_grid`, `with_minor_grid`, `with_minor_lines`, `with_x_minor_lines`, `with_y_minor_lines`, `with_x_labels`, `with_y_labels`), linear/log primary & secondary Y axes, custom tick formatters, legend position, linked X-axis groups, and manual or auto-scaled bounds. |
| `Heatmap2D` / `Colorbar` | 2D scalar field (`from_fn`, `try_from_grid`, `flip_y`, `push_column`) with discrete/bilinear `wgpu` rendering, `log_z`, Marching-Squares contours (`with_contours`, `with_contour_levels`), `(x, y, z)` tooltips, and vertical 2D/3D `Colorbar` (`z_label`, `with_z_tick_format`, `Chart3D::with_colorbar`). |
| `Surface3D` / `ColorMap` | 3D height-field surface mesh (`from_fn`, `try_from_grid`, `with_z_range`, wireframe, alpha) with built-in colormaps (`Viridis`, `Plasma`, `Inferno`, `Cividis`, `Coolwarm`, `Turbo`, `Grayscale`) or GPU-accelerated `wgpu` image texture draping (`with_texture`, `with_shared_texture`). |
| `Chart3D` | Interactive 3D Cartesian chart with camera `pitch`, `yaw`, `scale` (defaults to `0.5`, `0.5`, `0.7`), depth-sorted markers and `Surface3D` meshes, grid & tick-density controls (`with_grid`, `with_minor_grid`, `with_minor_lines`, `with_x_labels`, `with_y_labels`, `with_z_labels`), per-axis `TickFormat`, legend position, and local mouse drag/zoom. |
| `RawImage` / `ImageFit` | Validated RGB8 or zero-copy RGBA8 (`bytes::Bytes`) image buffer (`try_new`, `try_new_rgba`, `set_pixels`, `set_rgba_pixels`, `try_replace`, `try_replace_rgba`) with configurable scaling (`ImageFit::{Contain, Fill, Cover, ScaleDown}`), padding (`with_padding`), and optional left-drag box selection (`with_box_select`), rendered as a GPU texture. |
| `ImageEvent` / `ImageMouseButton` | Typed pointer and viewport events (`Click`, `BoxSelect`, `Scroll`, `Hover`, `HoverLeft`, `ViewportResized`) with exact pixel & UV coordinates emitted via `MultiChart::to_element_with_image_events`. |
| `GridItem` | Sum type wrapping `SingleChart`, `Chart3D`, or `RawImage`. |
| `ExportFormat` | Unified export format selector (`Svg`, `Png`, `Gif`, `AnimatedGif { frames, frame_delay_ms }`). |
| `MultiChart` | Auto- or manually-sized (`with_columns`, `with_grid`) grid widget with per-tile caches, theme support, getters/mutators (`replace_image_data`, `update_image`, …), `to_element` / `to_element_with_image_events`, 2D/3D camera helpers, HTML/browser export (`to_html`, `save_html`, `show_in_browser`), and vector/raster export (`export`). |
| `run_static` | Blocking standalone single-window `iced` launcher (with built-in 2D/3D mouse interaction). |
| `run_session` / `SessionHandle` | Non-modal multi-window `iced` session runner allowing worker threads to open, update, and close native plot windows concurrently (`SessionWindowId`, `SessionClosedError`). |
| `CartesiusError` | Typed error enum returned by fallible constructors and mutators. |

---

## License

Dual-licensed under either:

- [MIT License](LICENSE-MIT)
- [Apache License, Version 2.0](LICENSE-APACHE)

at your option.
