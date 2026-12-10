//! Multi-chart grid widget with internal canvas caching and safe mutations.

use std::cell::Cell;
use std::f64::consts::{FRAC_PI_2, TAU};
use std::fmt;

use iced::widget::canvas::Cache;
use iced::{Element, Length};
use plotters::coord::Shift;
use plotters::prelude::*;
use plotters_iced::{Chart, ChartWidget, DrawingArea};

use crate::error::CartesiusError;
use crate::layout::calculate_grid;
use crate::model::{Chart3D, GridItem, Point3D, PointData, RawImage, SingleChart};
use crate::render_2d::draw_single_chart;
use crate::render_3d::draw_single_chart_3d;
use crate::render_image::draw_grid_image;

const MIN_ROOT_PX: u32 = 50;
const MIN_TILE_PX: u32 = 60;
const MAX_PITCH: f64 = FRAC_PI_2 - 0.05;

/// A grid container of 2D charts, 3D charts, and raw images backed by an `iced` canvas cache.
pub struct MultiChart {
    cache: Cache,
    items: Vec<GridItem>,
    redraw_count: Cell<usize>,
    space_x: u32,
    space_y: u32,
}

impl Default for MultiChart {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl fmt::Debug for MultiChart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiChart")
            .field("items", &self.items)
            .field("redraw_count", &self.redraw_count.get())
            .field("space_x", &self.space_x)
            .field("space_y", &self.space_y)
            .finish_non_exhaustive()
    }
}

impl MultiChart {
    /// Creates a new `MultiChart` grid with the provided items and default 15 px tile spacing.
    #[must_use]
    pub fn new(items: Vec<GridItem>) -> Self {
        Self {
            cache: Cache::default(),
            items,
            redraw_count: Cell::new(0),
            space_x: 15,
            space_y: 15,
        }
    }

    /// Sets the horizontal spacing (in pixels) between tiles.
    #[must_use]
    pub fn with_x_space(mut self, space: u32) -> Self {
        self.space_x = space;
        self
    }

    /// Sets the vertical spacing (in pixels) between tiles.
    #[must_use]
    pub fn with_y_space(mut self, space: u32) -> Self {
        self.space_y = space;
        self
    }

    /// Returns a read-only slice of all grid items.
    #[must_use]
    pub fn items(&self) -> &[GridItem] {
        &self.items
    }

    /// Returns the number of items in the grid.
    #[must_use]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Returns `true` if the grid contains no items.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Returns the number of actual canvas redraws performed so far.
    #[must_use]
    pub fn redraw_count(&self) -> usize {
        self.redraw_count.get()
    }

    /// Returns a read-only reference to a 2D chart at `idx`, if present and of kind `Chart`.
    #[must_use]
    pub fn chart(&self, idx: usize) -> Option<&SingleChart> {
        match self.items.get(idx) {
            Some(GridItem::Chart(c)) => Some(c),
            _ => None,
        }
    }

    /// Returns a read-only reference to a 3D chart at `idx`, if present and of kind `Chart3D`.
    #[must_use]
    pub fn chart3d(&self, idx: usize) -> Option<&Chart3D> {
        match self.items.get(idx) {
            Some(GridItem::Chart3D(c)) => Some(c),
            _ => None,
        }
    }

    /// Returns a read-only reference to a raw image at `idx`, if present and of kind `Image`.
    #[must_use]
    pub fn image(&self, idx: usize) -> Option<&RawImage> {
        match self.items.get(idx) {
            Some(GridItem::Image(img)) => Some(img),
            _ => None,
        }
    }

    /// Appends a new item to the grid and invalidates the render cache.
    pub fn push_item(&mut self, item: impl Into<GridItem>) {
        self.items.push(item.into());
        self.cache.clear();
    }

    /// Removes and returns the item at `idx`, invalidating the render cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] if `idx >= self.len()`.
    pub fn remove_item(&mut self, idx: usize) -> Result<GridItem, CartesiusError> {
        let len = self.items.len();
        if idx >= len {
            return Err(CartesiusError::IndexOutOfBounds { idx, len });
        }
        let removed = self.items.remove(idx);
        self.cache.clear();
        Ok(removed)
    }

    /// Mutates a 2D chart via a closure and automatically invalidates the render cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] or [`CartesiusError::WrongItemKind`].
    pub fn update_chart<R>(
        &mut self,
        idx: usize,
        f: impl FnOnce(&mut SingleChart) -> R,
    ) -> Result<R, CartesiusError> {
        let len = self.items.len();
        let chart = match self.items.get_mut(idx) {
            Some(GridItem::Chart(c)) => c,
            Some(_) => {
                return Err(CartesiusError::WrongItemKind {
                    idx,
                    expected: "Chart",
                });
            }
            None => return Err(CartesiusError::IndexOutOfBounds { idx, len }),
        };
        let result = f(chart);
        self.cache.clear();
        Ok(result)
    }

    /// Mutates a 3D chart via a closure and automatically invalidates the render cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] or [`CartesiusError::WrongItemKind`].
    pub fn update_chart3d<R>(
        &mut self,
        idx: usize,
        f: impl FnOnce(&mut Chart3D) -> R,
    ) -> Result<R, CartesiusError> {
        let len = self.items.len();
        let chart = match self.items.get_mut(idx) {
            Some(GridItem::Chart3D(c)) => c,
            Some(_) => {
                return Err(CartesiusError::WrongItemKind {
                    idx,
                    expected: "Chart3D",
                });
            }
            None => return Err(CartesiusError::IndexOutOfBounds { idx, len }),
        };
        let result = f(chart);
        self.cache.clear();
        Ok(result)
    }

    /// Mutates a raw image via a closure and automatically invalidates the render cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] or [`CartesiusError::WrongItemKind`].
    pub fn update_image<R>(
        &mut self,
        idx: usize,
        f: impl FnOnce(&mut RawImage) -> R,
    ) -> Result<R, CartesiusError> {
        let len = self.items.len();
        let img = match self.items.get_mut(idx) {
            Some(GridItem::Image(img)) => img,
            Some(_) => {
                return Err(CartesiusError::WrongItemKind {
                    idx,
                    expected: "Image",
                });
            }
            None => return Err(CartesiusError::IndexOutOfBounds { idx, len }),
        };
        let result = f(img);
        self.cache.clear();
        Ok(result)
    }

    /// Appends a point to a specific series inside a 2D chart and clears the render cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`], [`CartesiusError::WrongItemKind`],
    /// or [`CartesiusError::SeriesNotFound`].
    pub fn push_to_series(
        &mut self,
        chart_idx: usize,
        series_idx: usize,
        point: impl Into<PointData>,
    ) -> Result<(), CartesiusError> {
        let len = self.items.len();
        let chart = match self.items.get_mut(chart_idx) {
            Some(GridItem::Chart(c)) => c,
            Some(_) => {
                return Err(CartesiusError::WrongItemKind {
                    idx: chart_idx,
                    expected: "Chart",
                });
            }
            None => return Err(CartesiusError::IndexOutOfBounds { idx: chart_idx, len }),
        };
        let series_len = chart.series.len();
        let series = chart
            .series
            .get_mut(series_idx)
            .ok_or(CartesiusError::SeriesNotFound {
                chart_idx,
                series_idx,
                len: series_len,
            })?;
        series.push_point(point);
        self.cache.clear();
        Ok(())
    }

    /// Appends a point to a specific series inside a 3D chart and clears the render cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`], [`CartesiusError::WrongItemKind`],
    /// or [`CartesiusError::SeriesNotFound`].
    pub fn push_to_series_3d(
        &mut self,
        chart_idx: usize,
        series_idx: usize,
        point: impl Into<Point3D>,
    ) -> Result<(), CartesiusError> {
        let len = self.items.len();
        let chart = match self.items.get_mut(chart_idx) {
            Some(GridItem::Chart3D(c)) => c,
            Some(_) => {
                return Err(CartesiusError::WrongItemKind {
                    idx: chart_idx,
                    expected: "Chart3D",
                });
            }
            None => return Err(CartesiusError::IndexOutOfBounds { idx: chart_idx, len }),
        };
        let series_len = chart.series.len();
        let series = chart
            .series
            .get_mut(series_idx)
            .ok_or(CartesiusError::SeriesNotFound {
                chart_idx,
                series_idx,
                len: series_len,
            })?;
        series.push_point(point);
        self.cache.clear();
        Ok(())
    }

    /// Replaces all points of a 2D series (respecting its sliding window) and clears the cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`], [`CartesiusError::WrongItemKind`],
    /// or [`CartesiusError::SeriesNotFound`].
    pub fn set_series_data(
        &mut self,
        chart_idx: usize,
        series_idx: usize,
        data: impl IntoIterator<Item = impl Into<PointData>>,
    ) -> Result<(), CartesiusError> {
        let len = self.items.len();
        let chart = match self.items.get_mut(chart_idx) {
            Some(GridItem::Chart(c)) => c,
            Some(_) => {
                return Err(CartesiusError::WrongItemKind {
                    idx: chart_idx,
                    expected: "Chart",
                });
            }
            None => return Err(CartesiusError::IndexOutOfBounds { idx: chart_idx, len }),
        };
        let series_len = chart.series.len();
        let series = chart
            .series
            .get_mut(series_idx)
            .ok_or(CartesiusError::SeriesNotFound {
                chart_idx,
                series_idx,
                len: series_len,
            })?;
        series.set_points(data);
        self.cache.clear();
        Ok(())
    }

    /// Replaces all points of a 3D series (respecting its sliding window) and clears the cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`], [`CartesiusError::WrongItemKind`],
    /// or [`CartesiusError::SeriesNotFound`].
    pub fn set_series_data_3d(
        &mut self,
        chart_idx: usize,
        series_idx: usize,
        data: impl IntoIterator<Item = impl Into<Point3D>>,
    ) -> Result<(), CartesiusError> {
        let len = self.items.len();
        let chart = match self.items.get_mut(chart_idx) {
            Some(GridItem::Chart3D(c)) => c,
            Some(_) => {
                return Err(CartesiusError::WrongItemKind {
                    idx: chart_idx,
                    expected: "Chart3D",
                });
            }
            None => return Err(CartesiusError::IndexOutOfBounds { idx: chart_idx, len }),
        };
        let series_len = chart.series.len();
        let series = chart
            .series
            .get_mut(series_idx)
            .ok_or(CartesiusError::SeriesNotFound {
                chart_idx,
                series_idx,
                len: series_len,
            })?;
        series.set_points(data);
        self.cache.clear();
        Ok(())
    }

    /// Replaces the RGB8 pixel buffer of an image item and clears the render cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`], [`CartesiusError::WrongItemKind`],
    /// [`CartesiusError::InvalidImageDimensions`], or [`CartesiusError::InvalidImageBuffer`].
    pub fn set_image_data(
        &mut self,
        idx: usize,
        new_pixels: Vec<u8>,
    ) -> Result<(), CartesiusError> {
        let len = self.items.len();
        let img = match self.items.get_mut(idx) {
            Some(GridItem::Image(img)) => img,
            Some(_) => {
                return Err(CartesiusError::WrongItemKind {
                    idx,
                    expected: "Image",
                });
            }
            None => return Err(CartesiusError::IndexOutOfBounds { idx, len }),
        };
        img.set_pixels(new_pixels)?;
        self.cache.clear();
        Ok(())
    }

    /// Rotates all 3D charts by `(delta_yaw, delta_pitch)` in radians and clears the cache if any changed.
    ///
    /// Pitch is clamped to prevent camera flipping and yaw is normalized into `[0, 2π)`.
    pub fn rotate_all_3d(&mut self, delta_yaw: f64, delta_pitch: f64) {
        if !delta_yaw.is_finite() || !delta_pitch.is_finite() {
            return;
        }
        let mut changed = false;
        for item in &mut self.items {
            if let GridItem::Chart3D(chart) = item {
                chart.yaw = (chart.yaw + delta_yaw).rem_euclid(TAU);
                chart.pitch = (chart.pitch + delta_pitch).clamp(-MAX_PITCH, MAX_PITCH);
                changed = true;
            }
        }
        if changed {
            self.cache.clear();
        }
    }

    /// Clears the canvas cache to force a redraw on the next frame.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Wraps this `MultiChart` into an `iced` [`Element`] filling its parent container.
    #[must_use]
    pub fn to_element<'a, Message>(&'a self) -> Element<'a, Message>
    where
        Message: 'a,
    {
        ChartWidget::new(self)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }
}

impl<Message> Chart<Message> for MultiChart {
    type State = ();

    fn build_chart<DB: DrawingBackend>(&self, _state: &Self::State, _builder: ChartBuilder<DB>) {}

    fn draw<R, F>(&self, renderer: &R, size: iced::Size, f: F) -> iced::widget::canvas::Geometry
    where
        R: plotters_iced::Renderer,
        F: Fn(&mut iced::widget::canvas::Frame),
    {
        plotters_iced::Renderer::draw_cache(renderer, &self.cache, size, f)
    }

    fn draw_chart<DB: DrawingBackend>(&self, _state: &Self::State, root: DrawingArea<DB, Shift>) {
        self.redraw_count
            .set(self.redraw_count.get().saturating_add(1));

        let (w, h) = root.dim_in_pixel();
        if w < MIN_ROOT_PX || h < MIN_ROOT_PX {
            return;
        }

        let n = self.items.len();
        if n == 0 {
            return;
        }

        let (rows, cols) = calculate_grid(n);
        let tiles = root.split_evenly((rows, cols));
        let dx_half = self.space_x / 2;
        let dx_rem = self.space_x - dx_half;
        let dy_half = self.space_y / 2;
        let dy_rem = self.space_y - dy_half;

        for (i, area) in tiles.iter().take(n).enumerate() {
            let padded = area.margin(dy_half, dy_rem, dx_half, dx_rem);
            let (tw, th) = padded.dim_in_pixel();
            if tw < MIN_TILE_PX || th < MIN_TILE_PX {
                tracing::debug!(
                    tile_index = i,
                    width = tw,
                    height = th,
                    "skipping chart tile smaller than minimum renderable size"
                );
                continue;
            }
            match &self.items[i] {
                GridItem::Chart(chart) => draw_single_chart(chart, &padded),
                GridItem::Chart3D(chart) => draw_single_chart_3d(chart, &padded),
                GridItem::Image(img) => draw_grid_image(img, &padded),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Series, Series3D, SeriesStyle};

    #[test]
    fn mutators_return_typed_errors_and_preserve_getters() {
        let chart = SingleChart::new("2D").add_series(Series::new(
            "s0",
            SeriesStyle::Line {
                width: 2,
                color: None,
            },
        ));
        let chart3d = Chart3D::new("3D").add_series(Series3D::new(
            "s3d",
            SeriesStyle::Scatter {
                radius: 3,
                filled: true,
                color: None,
            },
        ));
        let img = RawImage::try_new("img", 2, 2, vec![128; 12]).expect("valid image");

        let mut mc = MultiChart::new(vec![chart.into(), chart3d.into(), img.into()]);
        assert_eq!(mc.len(), 3);
        assert!(mc.chart(0).is_some());
        assert!(mc.chart3d(1).is_some());
        assert!(mc.image(2).is_some());
        assert!(mc.chart(2).is_none());

        // Typed errors
        assert_eq!(
            mc.push_to_series(99, 0, (1.0, 2.0)),
            Err(CartesiusError::IndexOutOfBounds { idx: 99, len: 3 })
        );
        assert_eq!(
            mc.push_to_series(2, 0, (1.0, 2.0)),
            Err(CartesiusError::WrongItemKind {
                idx: 2,
                expected: "Chart"
            })
        );
        assert_eq!(
            mc.push_to_series(0, 5, (1.0, 2.0)),
            Err(CartesiusError::SeriesNotFound {
                chart_idx: 0,
                series_idx: 5,
                len: 1
            })
        );
        assert!(mc.set_image_data(2, vec![0; 5]).is_err());

        // Valid mutations
        assert!(mc.push_to_series(0, 0, (1.0, 2.0)).is_ok());
        assert!(mc.push_to_series_3d(1, 0, (1.0, 2.0, 3.0)).is_ok());
        assert!(mc.set_image_data(2, vec![42; 12]).is_ok());
        assert!(mc.update_chart(0, |c| c.title = "Updated".into()).is_ok());
        assert_eq!(mc.chart(0).expect("chart 0").title, "Updated");
    }

    #[test]
    fn rotate_all_3d_clamps_pitch_and_wraps_yaw() {
        let mut mc = MultiChart::new(vec![Chart3D::new("3D").into()]);
        mc.rotate_all_3d(10.0 * TAU + 1.0, 100.0);
        let c = mc.chart3d(0).expect("chart3d");
        assert!(c.pitch <= MAX_PITCH + f64::EPSILON);
        assert!(c.yaw >= 0.0 && c.yaw < TAU);

        // Non-finite deltas are ignored
        let before = (c.yaw, c.pitch);
        mc.rotate_all_3d(f64::NAN, f64::INFINITY);
        let after = mc.chart3d(0).expect("chart3d");
        assert_eq!((after.yaw, after.pitch), before);
    }

    #[test]
    fn headless_draw_chart_never_panics_on_edge_cases() {
        let log_chart = SingleChart::new("Log")
            .add_series(
                Series::new(
                    "valid+invalid",
                    SeriesStyle::Line {
                        width: 2,
                        color: None,
                    },
                )
                .with_points([
                    PointData::new(-1.0, -1.0),
                    PointData::new(f32::NAN, 1.0),
                    PointData::new(0.01, 0.01),
                    PointData::new(100.0, 100.0),
                ]),
            )
            .add_series(
                Series::new(
                    "",
                    SeriesStyle::Scatter {
                        radius: 4,
                        filled: false,
                        color: None,
                    },
                )
                .with_points([PointData::new(1.0, 1.0), PointData::new(f32::NAN, 2.0)]),
            )
            .log_scale(true, true);

        let chart_3d = Chart3D::default().add_series(
            Series3D::new(
                "3d-line",
                SeriesStyle::Line {
                    width: 2,
                    color: None,
                },
            )
            .with_points([
                Point3D::new(0.0, 0.0, 0.0),
                Point3D::new(f32::NAN, 1.0, 1.0),
                Point3D::new(1.0, 2.0, 3.0),
                Point3D::new(2.0, 3.0, 4.0),
            ]),
        );

        let small_img = RawImage::try_new("Small", 16, 16, vec![200; 16 * 16 * 3]).expect("valid");
        let mc = MultiChart::new(vec![log_chart.into(), chart_3d.into(), small_img.into()]);

        // Render into a standard 640x480 in-memory bitmap
        let mut buf = vec![0u8; 640 * 480 * 3];
        {
            let root = BitMapBackend::with_buffer(&mut buf, (640, 480)).into_drawing_area();
            <MultiChart as Chart<()>>::draw_chart(&mc, &(), root);
        }
        assert_eq!(mc.redraw_count(), 1);

        // Render into tiny 40x40 and 80x80 buffers (triggers root and per-tile size guards)
        let mut tiny = vec![0u8; 40 * 40 * 3];
        {
            let root = BitMapBackend::with_buffer(&mut tiny, (40, 40)).into_drawing_area();
            <MultiChart as Chart<()>>::draw_chart(&mc, &(), root);
        }
        let mut small = vec![0u8; 80 * 80 * 3];
        {
            let root = BitMapBackend::with_buffer(&mut small, (80, 80)).into_drawing_area();
            <MultiChart as Chart<()>>::draw_chart(&mc, &(), root);
        }
        assert_eq!(mc.redraw_count(), 3);
    }
}
