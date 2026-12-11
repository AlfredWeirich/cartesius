//! A lightweight, cache-friendly multi-chart grid widget built on top of `iced` and `plotters-iced`.
//!
//! `cartesius` supports interactive 2D line and scatter/bubble charts (including logarithmic
//! scales, hover crosshair with nearest-point tooltips, box zoom, and linked X-axis groups),
//! interactive depth-sorted 3D line and scatter charts (per-tile mouse drag to rotate, pan, and
//! wheel zoom), GPU-accelerated raw RGB8 images, and configurable light/dark [`ChartTheme`] styling.
//!
//! Each tile owns its own canvas cache (or GPU texture handle for images), so updating a single
//! live series never forces unrelated static tiles to redraw.
//!
//! # Quick Example
//!
//! ```
//! use cartesius::{ChartTheme, GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
//!
//! let mut series = Series::new(
//!     "sin(x)",
//!     SeriesStyle::Line {
//!         width: 2,
//!         color: Some([0, 120, 255]),
//!     },
//! )
//! .with_window(200);
//!
//! for i in 0..50 {
//!     let x = i as f32 * 0.1;
//!     series.push_point(PointData::new(x, x.sin()));
//! }
//!
//! let chart = SingleChart::new("Sine Wave")
//!     .add_series(series)
//!     .x_label("x")
//!     .y_label("sin(x)");
//!
//! let grid = MultiChart::new(vec![GridItem::from(chart)]).with_theme(ChartTheme::light());
//! assert_eq!(grid.len(), 1);
//! ```

#![warn(missing_docs)]

mod error;
mod layout;
mod model;
mod multi_chart;
mod overlay_2d;
mod render_2d;
mod render_3d;
mod runner;
mod theme;

pub use error::CartesiusError;
pub use model::{
    Chart3D, GridItem, Point3D, PointData, RawImage, Series, Series3D, SeriesStyle, SingleChart,
    expected_rgb_len,
};
pub use multi_chart::MultiChart;
pub use runner::run_static;
pub use theme::ChartTheme;
