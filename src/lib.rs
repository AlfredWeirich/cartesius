//! A cache-friendly scientific 2D/3D multi-chart grid library for Rust built on top
//! of [`iced`](https://github.com/iced-rs/iced) (`0.14`), [`plotters`](https://github.com/plotters-rs/plotters),
//! and [`plotters-iced2`](https://crates.io/crates/plotters-iced2).
//!
//! `cartesius` arranges interactive 2D charts, interactive depth-sorted 3D charts, and
//! GPU-accelerated raw RGB8 images into an automatic near-square grid ([`MultiChart`]) that:
//!
//! - embeds directly into any `iced` view ([`MultiChart::to_element`]),
//! - launches in a blocking standalone window ([`run_static`]),
//! - opens **multiple non-modal native `iced` windows** concurrently from a worker thread
//!   ([`run_session`] + [`SessionHandle`]), or
//! - opens **non-blockingly in the system web browser** as a single self-contained interactive
//!   HTML/SVG document ([`MultiChart::show_in_browser`], [`MultiChart::save_html`],
//!   [`MultiChart::to_html`]).
//!
//! # Key Features
//!
//! - **Per-tile caching:** Every tile owns its own `iced::widget::canvas::Cache` (or GPU texture
//!   handle for [`RawImage`] tiles). Updating a single live series via [`MultiChart::push_to_series`]
//!   or [`MultiChart::update_chart`] invalidates only that tile and never forces static sibling
//!   tiles to redraw.
//! - **Interactive 2D charts ([`SingleChart`]):**
//!   - Linear and logarithmic X/Y axes (`SingleChart::log_scale`) with safe multiplicative padding.
//!   - **Vertical error bars (`±σ`):** Attach symmetric uncertainties with [`PointData::with_y_err`].
//!     Error bars are rendered underneath both [`SeriesStyle::Scatter`] and [`SeriesStyle::Line`]
//!     series, respect per-point colors, clip cleanly to zoomed/panned viewports and log-Y domains,
//!     and expand auto-scaled Y bounds automatically.
//!   - **Hover crosshair & nearest-point tooltip:** Hovering draws a crosshair, snaps to the nearest
//!     visible point, and displays formatted `(x, y)` coordinates (including `± y_err` when present)
//!     in an overlay layer that never invalidates the underlying chart cache.
//!   - **Pan, zoom & box zoom:** Left/right/middle-drag to pan, scroll wheel for cursor-centered
//!     zoom (`Shift` = X only, `Alt` = Y only), `Cmd`/`Ctrl` + left-drag to box-zoom, and
//!     double-click to reset.
//!   - **Synchronized X-axis groups:** Link multiple 2D tiles with [`SingleChart::with_linked_x_group`]
//!     so X-panning, X-zooming, box-zooming, resets, and vertical hover crosshairs stay aligned.
//!   - **Bar charts & histograms:** Render discrete bars via [`SeriesStyle::Bars`] or bin raw
//!     samples automatically with [`Series::histogram`].
//!   - **Legend positioning:** Place or hide legends per chart with [`SingleChart::with_legend_position`]
//!     and [`LegendPosition`] (`UpperLeft`, `UpperRight`, `LowerLeft`, `LowerRight`, `Hidden`).
//!   - **Secondary right Y axis:** Bind any series to the right Y axis with
//!     [`Series::on_secondary_y_axis`] ([`YAxis::Secondary`]) with independent linear/logarithmic
//!     scaling, manual or auto bounds, right margin tuning (`with_y2_label_area_size`), rotated
//!     right axis label (`y2_label`), and unified legend & hover tooltips.
//!   - **Custom tick formatters ([`TickFormat`]):** Format 2D (`X`, `Y`, `Y2`) and 3D (`X`, `Y`, `Z`)
//!     ticks and tooltips with fixed decimals, scientific notation, unit suffixes, SI prefixes,
//!     percentages, elapsed/UTC timestamps ([`TimeFormat`]), or custom closures.
//!   - **2D scalar heatmaps, contours & colorbars ([`Heatmap2D`], [`Colorbar`]):** Render
//!     regular 2D scalar fields (`Heatmap2D::from_fn`, `Heatmap2D::try_from_grid`, or streaming
//!     waterfall columns via `Heatmap2D::push_column`) via a synchronous `wgpu` 2D shader with
//!     crisp discrete cells or smooth bilinear interpolation, linear/logarithmic Z scaling,
//!     Marching-Squares iso-contour lines (`with_contours`, `with_contour_levels`), overlaid 2D
//!     series, `(x, y, z)` hover tooltips, and a vertical numerical [`Colorbar`].
//!   - **Rotated Y-axis labels & configurable margins:** Y-axis and colorbar descriptions are
//!     rendered rotated directly on the `iced` canvas, and label margins can be tuned per chart
//!     with [`SingleChart::with_y_label_area_size`], [`SingleChart::with_y2_label_area_size`], and
//!     [`SingleChart::with_x_label_area_size`].
//! - **Interactive 3D charts ([`Chart3D`]):** Back-to-front painter-sorted 3D scatter plots,
//!   3D polylines, and Z-colormapped height-field meshes ([`Surface3D`] with [`ColorMap`]
//!   `Viridis`, `Plasma`, `Inferno`, `Cividis`, `Coolwarm`, `Turbo`, `Grayscale` and optional 3D
//!   [`Colorbar`] via [`Chart3D::with_colorbar`]) with built-in per-tile mouse interaction (left-drag
//!   to rotate, right/middle/`Shift`+left-drag to pan in camera screen space, scroll wheel to zoom
//!   with 3D box clipping, double-click to reset), per-axis [`TickFormat`], configurable
//!   [`LegendPosition`], and programmatic camera controls on [`MultiChart`].
//! - **Manual grid layout & direct image/vector export:** Override automatic near-square grid sizing
//!   with [`MultiChart::with_columns`] or [`MultiChart::with_grid`], and export any grid directly to
//!   SVG, PNG, static GIF, or turntable-animated GIF via [`MultiChart::export`] and [`ExportFormat`].
//! - **GPU-accelerated interactive images ([`RawImage`]):** Supports validated RGB8 buffers
//!   ([`RawImage::try_new`], [`RawImage::try_replace`], [`expected_rgb_len`]) and true zero-copy
//!   `bytes::Bytes` RGBA8 buffers ([`RawImage::try_new_rgba`], [`RawImage::try_replace_rgba`],
//!   [`expected_rgba_len`]), configurable [`ImageFit`] and padding, and optional interactive
//!   pointer / box-select / viewport-resize events via
//!   [`MultiChart::to_element_with_image_events`] and [`ImageEvent`].
//! - **Light & dark themes ([`ChartTheme`]):** Built-in [`ChartTheme::light`] and [`ChartTheme::dark`]
//!   palettes or custom RGB styling across all tile types.
//!
//! # Architecture Overview
//!
//! Internally, the crate separates pure data/math from rendering and widget orchestration:
//!
//! - **Data model (`model`):** Public builders and containers ([`SingleChart`], [`Chart3D`],
//!   [`Series`], [`Series3D`], [`PointData`], [`Point3D`], [`RawImage`], [`GridItem`]).
//! - **Layout & bounds (`layout`):** Auto-grid sizing, linear/logarithmic axis padding,
//!   error-bar-aware bounds resolution, 2D/3D polyline clipping, and nearest-point snapping.
//! - **Rendering (`render_2d`, `render_3d`, `overlay_2d`):** Plotters-backed 2D/3D chart drawing,
//!   clipped vertical error bars, and the lightweight `iced` canvas hover/box-zoom overlay.
//! - **Widget, runner & export (`multi_chart`, `runner`, `session`, `html`, `export`):** [`MultiChart`]
//!   per-tile cache management, manual or auto-layout grids, reactive 2D/3D canvas interaction
//!   overlays, the [`run_static`] standalone window helper, the [`run_session`] non-modal
//!   multi-window runner, self-contained HTML/SVG browser export, and SVG/PNG/GIF file export.
//!
//! # Examples
//!
//! ## 1. 2D Chart with Error Bars and Custom Y-Margin
//!
//! ```
//! use cartesius::{ChartTheme, GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
//!
//! let measurements = Series::new(
//!     "Measured (±1σ)",
//!     SeriesStyle::Scatter {
//!         radius: 3,
//!         filled: true,
//!         color: Some([30, 136, 229]),
//!     },
//! )
//! .with_points([
//!     PointData::new(0.0, 100.0).with_y_err(10.0),
//!     PointData::new(1.0, 62.0).with_y_err(8.0),
//!     PointData::new(2.0, 35.0).with_y_err(6.0),
//! ]);
//!
//! let chart = SingleChart::new("Decay Curve")
//!     .add_series(measurements)
//!     .x_label("Time (min)")
//!     .y_label("Counts / min")
//!     .with_y_label_area_size(72);
//!
//! let grid = MultiChart::new(vec![GridItem::from(chart)]).with_theme(ChartTheme::light());
//! assert_eq!(grid.len(), 1);
//! ```
//!
//! ## 2. Live Updates in an `iced` Application
//!
//! ```
//! use cartesius::{CartesiusError, GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
//!
//! fn append_sample(grid: &mut MultiChart, x: f32, y: f32) -> Result<(), CartesiusError> {
//!     // Invalidates only tile 0's canvas cache; sibling tiles remain cached.
//!     grid.push_to_series(0, 0, PointData::new(x, y))
//! }
//!
//! let series = Series::new(
//!     "signal",
//!     SeriesStyle::Line {
//!         width: 2,
//!         color: None,
//!     },
//! )
//! .with_window(200);
//!
//! let mut grid = MultiChart::new(vec![GridItem::from(
//!     SingleChart::new("Live Signal").add_series(series),
//! )]);
//! append_sample(&mut grid, 0.0, 1.0).expect("tile 0 and series 0 exist");
//! assert_eq!(grid.tile_cache_generation(0), Some(1));
//! ```
//!
//! ## 3. Standalone Interactive 3D Window
//!
//! ```no_run
//! use cartesius::{Chart3D, GridItem, MultiChart, Point3D, Series3D, SeriesStyle, run_static};
//!
//! fn main() -> iced::Result {
//!     let mut helix = Series3D::new(
//!         "3D Helix",
//!         SeriesStyle::Scatter {
//!             radius: 4,
//!             filled: true,
//!             color: None,
//!         },
//!     );
//!     for i in 0..100 {
//!         let t = i as f32 * 0.2;
//!         helix.push_point(Point3D::new(t.cos(), t.sin(), t));
//!     }
//!
//!     let chart = Chart3D::new("Interactive 3D Helix")
//!         .add_series(helix)
//!         .labels("X", "Y", "Z");
//!
//!     run_static("Cartesius 3D", MultiChart::new(vec![GridItem::from(chart)]))
//! }
//! ```
//!
//! ## 4. Non-Blocking Interactive Browser Export
//!
//! ```no_run
//! use cartesius::{GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
//!
//! fn main() -> std::io::Result<()> {
//!     let series = Series::new(
//!         "Measured (±1σ)",
//!         SeriesStyle::Scatter {
//!             radius: 3,
//!             filled: true,
//!             color: Some([30, 136, 229]),
//!         },
//!     )
//!     .with_points([
//!         PointData::new(0.0, 100.0).with_y_err(10.0),
//!         PointData::new(1.0, 62.0).with_y_err(8.0),
//!     ]);
//!
//!     let grid = MultiChart::new(vec![GridItem::from(
//!         SingleChart::new("Decay Report").add_series(series),
//!     )]);
//!
//!     // Opens a self-contained interactive HTML5/SVG report in the default browser without blocking:
//!     let _path = grid.show_in_browser("Decay Report")?;
//!     Ok(())
//! }
//! ```
//!
//! ## 5. Non-Modal Multi-Window Native Session
//!
//! ```no_run
//! use cartesius::{GridItem, MultiChart, PointData, SingleChart, run_session};
//!
//! fn main() -> iced::Result {
//!     run_session(|session| {
//!         let win = session
//!             .show(
//!                 "Live Fit",
//!                 MultiChart::new(vec![GridItem::from(SingleChart::new("Live Fit"))]),
//!             )
//!             .expect("session active");
//!
//!         let _ = session.update(win, |grid| {
//!             let _ = grid.push_to_series(0, 0, PointData::new(1.0, 42.0));
//!         });
//!     })
//! }
//! ```
//!
//! ## Runnable Repository Examples
//!
//! All 15 runnable demos live in the repository's `examples/` directory and can be launched via Cargo:
//!
//! | Command | Highlights |
//! | :--- | :--- |
//! | `cargo run --example heatmap_science` | 2×2 scientific 2D heatmap & 2D/3D colorbar showcase: STFT chirp spectrogram + overlaid ridge (`Inferno`), dipole potential + Marching-Squares equipotential contours (`Coolwarm`), discrete `6 × 6` correlation matrix, and 3D `LG₀₁` laser mode (`Cividis`). |
//! | `cargo run --example live_spectrogram` | ~30 FPS live linked time-domain oscilloscope and scrolling 2D waterfall spectrogram ([`Heatmap2D::push_column`]) with live palette, filter, contour, theme, and HTML snapshot controls. |
//! | `cargo run --example interactive_image` | Interactive [`RawImage`] viewport via [`MultiChart::to_element_with_image_events`] & [`MultiChart::replace_image_data`]: box-select zoom, scroll zoom, right-click reset, hover coordinates, and dynamic buffer resizing. |
//! | `cargo run --example textured_surface` | Hardware-accelerated `wgpu` image texture draping (`Surface3D::with_texture`) onto an interactive 3D wave mesh. |
//! | `cargo run --example simplest` | 6-tile static grid via [`run_static`]: log-log smoothing spline, trig curves, RGB8 gradient image, polynomials, and per-point bubble scatter. |
//! | `cargo run --example hybrid` | Live `iced` dashboard demonstrating per-tile caching (100 ms random-walk & noise image alongside cached static tiles). |
//! | `cargo run --example scatter` | Live 2D bubble scatter, random walk, and grayscale noise image updating at 100 ms with cached static siblings. |
//! | `cargo run --example scatter_3d` | Mixed 2D sine wave, interactive depth-sorted 3D helix scatter plot, and RGB8 gradient image via [`run_static`]. |
//! | `cargo run --example scatter3d_rotate` | Side-by-side interactive 3D helix scatter and 3D Lissajous curve with independent per-tile rotate/pan/zoom and theme switching. |
//! | `cargo run --example error_bars` | 2×2 scientific error-bar showcase (`±σ`) across linear, semi-log Y, scatter, line, and linked-X residual charts. |
//! | `cargo run --example inspect_2d` | Interactive 2D inspection with hover crosshairs, nearest-point tooltips, box zoom, synchronized X-axis groups, and log-log axes. |
//! | `cargo run --example browser_export` | Non-blocking self-contained HTML5/SVG dashboard export via [`MultiChart::show_in_browser`] (2D linked charts, 3D helix, RGB8 image). |
//! | `cargo run --example nonmodal_session` | Multiple independent non-modal native `iced` plot windows opened and streamed live from a worker thread via [`run_session`]. |
//! | `cargo run --example surface_and_bars` | 2×2 manual grid showcasing [`Series::histogram`], [`SeriesStyle::Bars`] with error bars, [`LegendPosition`], Z-colormapped [`Surface3D`] meshes, and [`MultiChart::export`] to SVG/PNG/animated GIF. |
//! | `cargo run --example dual_axis_and_ticks` | Dual-Y reactor & Bode plots (`YAxis::Secondary`) paired with SI, unit, and `HH:MM:SS` [`TickFormat`] axes across 2D and 3D charts. |

#![warn(missing_docs)]

// --- Internal modules -------------------------------------------------------

/// Typed error enum returned by fallible constructors and mutators.
mod error;
/// Unified vector/raster file export (`Svg`, `Png`, `Gif`, `AnimatedGif`).
mod export;
/// Self-contained interactive HTML/SVG export and non-blocking browser launcher.
mod html;
/// Grid sizing, linear/log bounds calculation, clipping, and nearest-point snapping.
mod layout;
/// Public 2D/3D chart, series, point, and raw image data structures.
mod model;
/// Per-tile cached grid widget and interactive 2D/3D canvas overlays.
mod multi_chart;
/// Lightweight 2D hover crosshair, snap marker, tooltip, and box-zoom overlay renderer.
mod overlay_2d;
/// 2D Cartesian chart and clipped vertical error-bar renderer.
mod render_2d;
/// Depth-sorted 3D Cartesian chart renderer.
mod render_3d;
/// Convenience helper for displaying a static `MultiChart` in a standalone `iced` window.
mod runner;
/// Non-modal multi-window `iced` plot session (`iced::daemon` + bounded worker bridge).
mod session;
/// Hardware-accelerated `wgpu` 3D textured surface shader for `iced 0.14`.
mod shader_3d;
/// Synchronous, flicker-free `wgpu` 2D `Heatmap2D` shader for `iced 0.14`.
mod shader_heatmap;
/// Synchronous, flicker-free `wgpu` 2D `RawImage` shader for `iced 0.14`.
mod shader_image;
/// Configurable light, dark, and custom RGB color themes.
mod theme;

// --- Public API re-exports --------------------------------------------------

// Typed error enum for invalid bounds, image dimensions, or out-of-range tile/series indices.
pub use error::CartesiusError;

// Output file format for `MultiChart::export`.
pub use export::ExportFormat;

// Core 2D/3D chart, series, point, heatmap, surface, colorbar, legend, tick-formatting, and raw RGB8/RGBA8 image data types.
pub use model::{
    Chart3D, ColorMap, Colorbar, GridConfig, GridItem, Heatmap2D, ImageFit, LegendPosition,
    Point3D, PointData, RawImage, Series, Series3D, SeriesStyle, SingleChart, Surface3D,
    TickFormat, TimeFormat, YAxis, expected_rgb_len, expected_rgba_len,
};

// Auto-layout multi-tile grid widget with per-tile caching and interactive 2D/3D/image views.
pub use multi_chart::{ImageEvent, ImageMouseButton, MultiChart};

// Standalone `iced` window launcher for displaying a static (yet mouse-interactive) `MultiChart`.
pub use runner::run_static;

// Non-modal multi-window `iced` session runner, worker handle, window ID, and closed-session error.
pub use session::{SessionClosedError, SessionHandle, SessionWindowId, run_session};

// Color palette configuration for backgrounds, axes, gridlines, and legends.
pub use theme::ChartTheme;
