//! A lightweight, cache-friendly multi-chart grid widget built on top of `iced` and `plotters-iced`.
//!
//! `cartesius` supports 2D line and scatter/bubble charts (including logarithmic scales),
//! 3D line and scatter charts, and raw RGB8 images arranged automatically in a near-square grid.
//!
//! # Quick Example
//!
//! ```
//! use cartesius::{GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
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
//! let grid = MultiChart::new(vec![GridItem::from(chart)]);
//! assert_eq!(grid.len(), 1);
//! ```

#![warn(missing_docs)]

mod error;
mod layout;
mod model;
mod multi_chart;
mod render_2d;
mod render_3d;
mod render_image;
mod runner;

pub use error::CartesiusError;
pub use model::{
    Chart3D, GridItem, Point3D, PointData, RawImage, Series, Series3D, SeriesStyle, SingleChart,
    expected_rgb_len,
};
pub use multi_chart::MultiChart;
pub use runner::run_static;
