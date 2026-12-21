//! Multi-chart grid widget with per-tile canvas caching, GPU-accelerated image tiles,
//! configurable themes, and local interactive 2D/3D mouse controls.
//!
//! # Tile Layering Architecture
//!
//! - **2D chart tiles ([`GridItem::Chart`]):** Rendered as a `Stack` with a cached
//!   `plotters-iced2` `ChartWidget` (`Tile2DView`, which also draws the −90° rotated Y-axis label
//!   into the tile cache) underneath a lightweight `Tile2DOverlay` canvas program that handles
//!   hover crosshairs, nearest-point tooltips, pan, zoom, box zoom, and linked-X synchronization
//!   without invalidating the chart cache on hover.
//! - **3D chart tiles ([`GridItem::Chart3D`]):** Rendered as a `Stack` with a cached `Tile3DView`
//!   underneath a transparent `Tile3DOverlay` canvas program that captures mouse rotation,
//!   screen-space panning, world-space scroll zooming, and double-click resets and requests
//!   immediate reactive redraws in `iced 0.14`.
//! - **Image tiles ([`GridItem::Image`]):** Uploaded once as zero-copy `bytes::Bytes` RGBA8 GPU
//!   texture handles and displayed via `iced::widget::image`.

use std::cell::Cell;
use std::f64::consts::{FRAC_PI_2, TAU};
use std::fmt;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::time::{Duration, Instant};

use bytes::{BufMut, Bytes, BytesMut};
#[cfg(test)]
use iced::event::Status;
use iced::keyboard;
use iced::mouse::{self, Cursor, Interaction, ScrollDelta};
use iced::widget::canvas::{self, Action, Cache, Event, Frame, Geometry};
use iced::widget::{Column, Row, Space, Stack, container, image as iced_image, shader, text};
use iced::{Alignment, Background, Color, ContentFit, Element, Length, Point, Rectangle};
use plotters::coord::Shift;
use plotters::coord::ranged3d::ProjectionMatrixBuilder;
use plotters::prelude::*;
use plotters_iced2::{Chart, ChartWidget, DrawingArea};

use crate::error::CartesiusError;
use crate::export::{ExportFormat, ExportTileInput, export_multi_chart};
use crate::html::{HtmlTileInput, open_html_in_browser, render_multi_chart_html, write_html_file};
use crate::layout::{
    View2DTransform, apply_box_zoom_2d, calculate_grid, resolve_2d_bounds_with_view,
    screen_frac_to_data, sync_x_view_from_range,
};
use crate::model::{Chart3D, GridItem, Point3D, PointData, RawImage, SingleChart};
use crate::overlay_2d::{Hover2D, draw_2d_overlay};
use crate::render_2d::{draw_single_chart, plot_margins_2d};
use crate::render_3d::{
    Camera3DView, MARGIN_3D_BOTTOM, MARGIN_3D_LEFT, MARGIN_3D_RIGHT, MARGIN_3D_TOP,
    draw_single_chart_3d_with_options, safe_projection_scale,
};
use crate::shader_3d::{PlotArea3DCell, TexturedSurface3DProgram};
use crate::theme::ChartTheme;

/// Minimum tile width/height in pixels below which chart rendering is skipped to avoid degenerate layouts.
const MIN_TILE_PX: u32 = 60;
/// Minimum interactive 2D zoom factor (`0.1×` zoomed out).
const MIN_2D_ZOOM: f64 = 0.1;
/// Maximum interactive 2D zoom factor (`100×` zoomed in).
const MAX_2D_ZOOM: f64 = 100.0;
/// Maximum normalized 2D pan offset in fractions of the base axis span.
const MAX_2D_PAN: f64 = 50.0;
/// Minimum box-zoom selection width and height in pixels required to trigger a zoom.
const MIN_BOX_ZOOM_PX: f32 = 8.0;
/// Maximum 3D camera pitch magnitude in radians (just below `π/2` to prevent gimbal flip).
const MAX_PITCH: f64 = FRAC_PI_2 - 0.05;
/// Minimum interactive 3D world-space zoom factor (`0.25×`).
const MIN_3D_ZOOM: f64 = 0.25;
/// Maximum interactive 3D world-space zoom factor (`20×`).
const MAX_3D_ZOOM: f64 = 20.0;
/// Maximum normalized 3D pan offset per axis in fractions of the base axis span.
const MAX_3D_PAN: f64 = 10.0;
/// Radians of 3D camera rotation per pixel dragged.
const DRAG_SENSITIVITY: f64 = 0.01;
/// Maximum elapsed time between two left-clicks to be recognized as a double-click reset.
const DOUBLE_CLICK_MAX_INTERVAL: Duration = Duration::from_millis(350);
/// Maximum squared cursor distance (in pixels²) between two clicks of a double-click (`6 px` radius).
const DOUBLE_CLICK_MAX_DIST_SQ: f32 = 36.0;

/// Converts a validated RGB8 slice into a tightly packed RGBA8 [`Bytes`] buffer (alpha = 255)
/// suitable for zero-copy GPU texture handles in `iced`.
pub(crate) fn rgb8_to_rgba8_bytes(rgb: &[u8]) -> Bytes {
    let pixel_count = rgb.len() / 3;
    let mut out = BytesMut::with_capacity(pixel_count * 4);
    for chunk in rgb.as_chunks::<3>().0 {
        out.put_u8(chunk[0]);
        out.put_u8(chunk[1]);
        out.put_u8(chunk[2]);
        out.put_u8(255);
    }
    out.freeze()
}

/// Builds an `iced` RGBA8 GPU texture handle from a [`RawImage`].
fn build_image_handle(img: &RawImage) -> iced_image::Handle {
    let rgba = rgb8_to_rgba8_bytes(img.pixels());
    iced_image::Handle::from_rgba(img.width(), img.height(), rgba)
}

/// Per-tile interactive camera delta accumulated from mouse drag, scroll zoom, and panning.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Interactive3DDelta {
    delta_pitch: f64,
    delta_yaw: f64,
    scale_factor: f64,
    pan: (f64, f64, f64),
}

impl Default for Interactive3DDelta {
    fn default() -> Self {
        Self {
            delta_pitch: 0.0,
            delta_yaw: 0.0,
            scale_factor: 1.0,
            pan: (0.0, 0.0, 0.0),
        }
    }
}

/// Internal per-tile state owning its [`GridItem`], isolated canvas [`Cache`],
/// optional GPU image handle, and local 2D/3D interaction transforms.
struct GridTile {
    item: GridItem,
    cache: Cache,
    redraw_count: Cell<usize>,
    cache_generation: Cell<u64>,
    image_handle: Option<iced_image::Handle>,
    view_2d: Cell<View2DTransform>,
    hover_2d: Cell<Option<Hover2D>>,
    camera_delta: Cell<Interactive3DDelta>,
    plot_area_3d: PlotArea3DCell,
}

impl fmt::Debug for GridTile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GridTile")
            .field("item", &self.item)
            .field("redraw_count", &self.redraw_count.get())
            .field("cache_generation", &self.cache_generation.get())
            .field("view_2d", &self.view_2d.get())
            .field("hover_2d", &self.hover_2d.get())
            .field("camera_delta", &self.camera_delta.get())
            .finish_non_exhaustive()
    }
}

impl GridTile {
    /// Wraps a [`GridItem`] in a new tile with a fresh canvas cache and optional GPU image handle.
    fn new(item: GridItem) -> Self {
        let image_handle = match &item {
            GridItem::Image(img) => Some(build_image_handle(img)),
            GridItem::Chart(_) | GridItem::Chart3D(_) => None,
        };
        Self {
            item,
            cache: Cache::default(),
            redraw_count: Cell::new(0),
            cache_generation: Cell::new(0),
            image_handle,
            view_2d: Cell::new(View2DTransform::default()),
            hover_2d: Cell::new(None),
            camera_delta: Cell::new(Interactive3DDelta::default()),
            plot_area_3d: Rc::new(Cell::new(None)),
        }
    }

    /// Clears this tile's canvas cache and increments `cache_generation` so the next frame redraws.
    fn invalidate(&self) {
        self.cache.clear();
        self.cache_generation
            .set(self.cache_generation.get().saturating_add(1));
    }

    /// Rebuilds the RGBA8 GPU texture handle from the current [`RawImage`] pixels, if applicable.
    fn refresh_image_handle(&mut self) {
        if let GridItem::Image(img) = &self.item {
            self.image_handle = Some(build_image_handle(img));
        }
    }

    /// Returns the combined `(pitch, yaw, effective_scale)` for a 3D tile, or `None` for other tiles.
    fn effective_3d_camera(&self) -> Option<(f64, f64, f64)> {
        let cam = self.effective_3d_render_camera()?;
        Some((cam.pitch, cam.yaw, cam.base_scale * cam.zoom))
    }

    /// Returns the active normalized 3D pan offset `(pan_x, pan_y, pan_z)` for a 3D tile.
    fn effective_3d_pan(&self) -> Option<(f64, f64, f64)> {
        self.effective_3d_render_camera().map(|cam| cam.pan)
    }

    /// Builds the clamped [`Camera3DView`] by merging the base [`Chart3D`] orientation with local
    /// interactive mouse deltas.
    fn effective_3d_render_camera(&self) -> Option<Camera3DView> {
        let GridItem::Chart3D(chart) = &self.item else {
            return None;
        };
        let delta = self.camera_delta.get();
        let pitch = (chart.pitch + delta.delta_pitch).clamp(-MAX_PITCH, MAX_PITCH);
        let yaw = (chart.yaw + delta.delta_yaw).rem_euclid(TAU);
        let zoom = delta.scale_factor.clamp(MIN_3D_ZOOM, MAX_3D_ZOOM);
        let pan = (
            delta.pan.0.clamp(-MAX_3D_PAN, MAX_3D_PAN),
            delta.pan.1.clamp(-MAX_3D_PAN, MAX_3D_PAN),
            delta.pan.2.clamp(-MAX_3D_PAN, MAX_3D_PAN),
        );
        Some(Camera3DView {
            pitch,
            yaw,
            base_scale: chart.scale,
            zoom,
            pan,
        })
    }

    /// Applies an incremental `(delta_yaw, delta_pitch)` rotation in radians and invalidates the cache.
    fn apply_local_3d_rotation(&self, delta_yaw: f64, delta_pitch: f64) {
        if !delta_yaw.is_finite() || !delta_pitch.is_finite() {
            return;
        }
        let GridItem::Chart3D(chart) = &self.item else {
            return;
        };
        let mut delta = self.camera_delta.get();
        let next_pitch = (chart.pitch + delta.delta_pitch + delta_pitch).clamp(-MAX_PITCH, MAX_PITCH);
        delta.delta_pitch = next_pitch - chart.pitch;
        delta.delta_yaw = (delta.delta_yaw + delta_yaw).rem_euclid(TAU);
        self.camera_delta.set(delta);
        self.invalidate();
    }

    /// Multiplies the 3D tile's world-space zoom by `factor` (clamped to `[MIN_3D_ZOOM, MAX_3D_ZOOM]`).
    fn apply_local_3d_zoom(&self, factor: f64) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        if !matches!(self.item, GridItem::Chart3D(_)) {
            return;
        }
        let mut delta = self.camera_delta.get();
        delta.scale_factor = (delta.scale_factor * factor).clamp(MIN_3D_ZOOM, MAX_3D_ZOOM);
        self.camera_delta.set(delta);
        self.invalidate();
    }

    /// Pans the visible 3D volume along the current camera's screen plane so data follows the cursor.
    fn apply_local_3d_screen_pan(&self, dx_px: f64, dy_px: f64, bounds: Rectangle) {
        if !dx_px.is_finite() || !dy_px.is_finite() {
            return;
        }
        let Some(cam) = self.effective_3d_render_camera() else {
            return;
        };

        let title_h = match &self.item {
            GridItem::Chart3D(c) if !c.title.is_empty() => 24.0,
            _ => 0.0,
        };
        let plot_w =
            (f64::from(bounds.width) - f64::from(MARGIN_3D_LEFT + MARGIN_3D_RIGHT)).max(40.0);
        let plot_h =
            (f64::from(bounds.height) - title_h - f64::from(MARGIN_3D_TOP + MARGIN_3D_BOTTOM))
                .max(40.0);
        let safe_scale = safe_projection_scale(cam.base_scale, plot_w as u32, plot_h as u32);
        let cube_px = plot_w.min(plot_h) * 0.8 * safe_scale;

        // Dragging content right/down shifts the visible window left/up in camera space.
        let step_x = (-dx_px / cube_px) / cam.zoom;
        let step_y = (-dy_px / cube_px) / cam.zoom;

        let mut pb = ProjectionMatrixBuilder::new();
        pb.yaw = cam.yaw;
        pb.pitch = cam.pitch;
        pb.scale = 1.0;
        let m = pb.into_matrix();
        let mat = m.as_ref();

        // Rows 0 and 1 of the orthogonal rotation matrix map screen +X/+Y back to normalized 3D axes.
        let dpx = step_x * mat[0][0] + step_y * mat[1][0];
        let dpy = step_x * mat[0][1] + step_y * mat[1][1];
        let dpz = step_x * mat[0][2] + step_y * mat[1][2];

        self.apply_local_3d_pan(dpx, dpy, dpz);
    }

    /// Shifts a 3D tile's normalized pan offset by `(dx, dy, dz)` and invalidates its cache.
    fn apply_local_3d_pan(&self, dx: f64, dy: f64, dz: f64) {
        if !dx.is_finite() || !dy.is_finite() || !dz.is_finite() {
            return;
        }
        if !matches!(self.item, GridItem::Chart3D(_)) {
            return;
        }
        let mut delta = self.camera_delta.get();
        delta.pan = (
            (delta.pan.0 + dx).clamp(-MAX_3D_PAN, MAX_3D_PAN),
            (delta.pan.1 + dy).clamp(-MAX_3D_PAN, MAX_3D_PAN),
            (delta.pan.2 + dz).clamp(-MAX_3D_PAN, MAX_3D_PAN),
        );
        self.camera_delta.set(delta);
        self.invalidate();
    }

    /// Resets any interactive 3D rotation, zoom, and pan deltas back to their initial state.
    fn reset_3d_interaction(&self) {
        self.camera_delta.set(Interactive3DDelta::default());
        self.invalidate();
    }

    /// Returns the active normalized 2D pan offset `(pan_x, pan_y)` for a 2D chart tile.
    fn effective_2d_pan(&self) -> Option<(f64, f64)> {
        if !matches!(self.item, GridItem::Chart(_)) {
            return None;
        }
        let v = self.view_2d.get();
        Some((v.pan_x, v.pan_y))
    }

    /// Returns the active 2D zoom factors `(zoom_x, zoom_y)` for a 2D chart tile.
    fn effective_2d_zoom(&self) -> Option<(f64, f64)> {
        if !matches!(self.item, GridItem::Chart(_)) {
            return None;
        }
        let v = self.view_2d.get();
        Some((v.zoom_x, v.zoom_y))
    }

    /// Computes the `(plot_x0, plot_y0, plot_w, plot_h)` rectangle for a 2D chart tile inside `bounds`.
    fn plot_rect_2d(&self, bounds: Rectangle) -> Option<(f32, f32, f32, f32)> {
        let GridItem::Chart(chart) = &self.item else {
            return None;
        };
        let margins = plot_margins_2d(chart);
        let plot_x0 = bounds.x + margins.left as f32;
        let plot_y0 = bounds.y + margins.top as f32;
        let plot_w = (bounds.width - margins.left as f32 - margins.right as f32).max(1.0);
        let plot_h = (bounds.height - margins.top as f32 - margins.bottom as f32).max(1.0);
        Some((plot_x0, plot_y0, plot_w, plot_h))
    }

    /// Applies a screen-pixel drag `(dx_px, dy_px)` to a 2D chart tile so data follows the cursor.
    fn apply_local_2d_screen_pan(&self, dx_px: f64, dy_px: f64, bounds: Rectangle) {
        if !dx_px.is_finite() || !dy_px.is_finite() {
            return;
        }
        let Some((_, _, plot_w, plot_h)) = self.plot_rect_2d(bounds) else {
            return;
        };
        let v = self.view_2d.get();
        // Dragging right (+dx) moves the window left (-pan_x); dragging up (-dy) moves the window down (-pan_y).
        let dpx = (-dx_px / f64::from(plot_w)) / v.zoom_x;
        let dpy = (dy_px / f64::from(plot_h)) / v.zoom_y;
        self.apply_local_2d_pan(dpx, dpy);
    }

    /// Shifts a 2D chart's normalized pan offset by `(dx, dy)` and invalidates its cache.
    fn apply_local_2d_pan(&self, dx: f64, dy: f64) {
        if !dx.is_finite() || !dy.is_finite() || !matches!(self.item, GridItem::Chart(_)) {
            return;
        }
        let mut v = self.view_2d.get();
        v.pan_x = (v.pan_x + dx).clamp(-MAX_2D_PAN, MAX_2D_PAN);
        v.pan_y = (v.pan_y + dy).clamp(-MAX_2D_PAN, MAX_2D_PAN);
        self.view_2d.set(v);
        self.invalidate();
    }

    /// Zooms a 2D chart by `(factor_x, factor_y)` around the normalized anchor `(fx, fy) ∈ [0, 1]²`,
    /// where `fx = 0` is left, `fx = 1` is right, `fy = 0` is bottom, and `fy = 1` is top.
    fn apply_local_2d_zoom_at(&self, factor_x: f64, factor_y: f64, fx: f64, fy: f64) {
        if !factor_x.is_finite()
            || !factor_y.is_finite()
            || factor_x <= 0.0
            || factor_y <= 0.0
            || !matches!(self.item, GridItem::Chart(_))
        {
            return;
        }
        let mut v = self.view_2d.get();
        let new_zx = (v.zoom_x * factor_x).clamp(MIN_2D_ZOOM, MAX_2D_ZOOM);
        let new_zy = (v.zoom_y * factor_y).clamp(MIN_2D_ZOOM, MAX_2D_ZOOM);

        // Keep the data coordinate under (fx, fy) stationary across the zoom change.
        let fx = fx.clamp(0.0, 1.0);
        let fy = fy.clamp(0.0, 1.0);
        v.pan_x = (v.pan_x + (fx - 0.5) * (1.0 / v.zoom_x - 1.0 / new_zx))
            .clamp(-MAX_2D_PAN, MAX_2D_PAN);
        v.pan_y = (v.pan_y + (fy - 0.5) * (1.0 / v.zoom_y - 1.0 / new_zy))
            .clamp(-MAX_2D_PAN, MAX_2D_PAN);
        v.zoom_x = new_zx;
        v.zoom_y = new_zy;

        self.view_2d.set(v);
        self.invalidate();
    }

    /// Resets any interactive 2D pan and zoom offsets back to the default view.
    fn reset_2d_interaction(&self) {
        self.view_2d.set(View2DTransform::default());
        self.invalidate();
    }

    /// Applies a 2D box-zoom defined by two tile-local corners `(start_local, end_local)` inside
    /// `bounds`, returning `true` if the rectangle met the minimum pixel threshold.
    fn apply_local_2d_box_zoom(
        &self,
        start_local: Point,
        end_local: Point,
        bounds: Rectangle,
    ) -> bool {
        let Some((plot_x0, plot_y0, plot_w, plot_h)) = self.local_plot_rect_2d(bounds) else {
            return false;
        };
        let dx = (end_local.x - start_local.x).abs();
        let dy = (end_local.y - start_local.y).abs();
        if dx < MIN_BOX_ZOOM_PX || dy < MIN_BOX_ZOOM_PX {
            return false;
        }

        let fx0 = f64::from((start_local.x - plot_x0) / plot_w).clamp(0.0, 1.0);
        let fx1 = f64::from((end_local.x - plot_x0) / plot_w).clamp(0.0, 1.0);
        let fy0 = f64::from(1.0 - (start_local.y - plot_y0) / plot_h).clamp(0.0, 1.0);
        let fy1 = f64::from(1.0 - (end_local.y - plot_y0) / plot_h).clamp(0.0, 1.0);

        if (fx1 - fx0).abs() < 1e-4 || (fy1 - fy0).abs() < 1e-4 {
            return false;
        }

        let next = apply_box_zoom_2d(
            self.view_2d.get(),
            (fx0, fx1),
            (fy0, fy1),
            MIN_2D_ZOOM,
            MAX_2D_ZOOM,
            MAX_2D_PAN,
        );
        self.view_2d.set(next);
        self.invalidate();
        true
    }

    /// Computes the `(plot_x0, plot_y0, plot_w, plot_h)` rectangle in tile-local coordinates
    /// (`(0, 0)` at the tile's top-left corner).
    fn local_plot_rect_2d(&self, bounds: Rectangle) -> Option<(f32, f32, f32, f32)> {
        let GridItem::Chart(chart) = &self.item else {
            return None;
        };
        let margins = plot_margins_2d(chart);
        let plot_x0 = margins.left as f32;
        let plot_y0 = margins.top as f32;
        let plot_w = (bounds.width - margins.left as f32 - margins.right as f32).max(1.0);
        let plot_h = (bounds.height - margins.top as f32 - margins.bottom as f32).max(1.0);
        Some((plot_x0, plot_y0, plot_w, plot_h))
    }
}

/// Synchronizes the visible X-axis data range of all sibling 2D tiles sharing the same
/// `linked_x_group` as `tiles[source_idx]`, leaving each tile's Y-axis transform independent.
fn sync_linked_x_tiles(tiles: &[GridTile], source_idx: usize) {
    let Some(source_tile) = tiles.get(source_idx) else {
        return;
    };
    let GridItem::Chart(source_chart) = &source_tile.item else {
        return;
    };
    let Some(group) = source_chart.linked_x_group() else {
        return;
    };

    let (vis_x, _) = resolve_2d_bounds_with_view(source_chart, source_tile.view_2d.get());

    for (idx, tile) in tiles.iter().enumerate() {
        if idx == source_idx {
            continue;
        }
        let GridItem::Chart(target_chart) = &tile.item else {
            continue;
        };
        if target_chart.linked_x_group() != Some(group) {
            continue;
        }

        let next = sync_x_view_from_range(
            target_chart,
            tile.view_2d.get(),
            vis_x,
            MIN_2D_ZOOM,
            MAX_2D_ZOOM,
            MAX_2D_PAN,
        );
        tile.view_2d.set(next);
        tile.invalidate();
    }
}

/// Propagates or clears the synchronized hover X crosshair coordinate across all sibling 2D tiles
/// sharing `tiles[source_idx]`'s `linked_x_group`, without invalidating any chart canvas cache.
fn sync_linked_x_hover(tiles: &[GridTile], source_idx: usize, data_x: Option<f32>) {
    let Some(source_tile) = tiles.get(source_idx) else {
        return;
    };
    let GridItem::Chart(source_chart) = &source_tile.item else {
        return;
    };
    let Some(group) = source_chart.linked_x_group() else {
        return;
    };

    let linked_hover = data_x.map(|x| Hover2D::LinkedX { data_x: x });
    for (idx, tile) in tiles.iter().enumerate() {
        if idx == source_idx {
            continue;
        }
        let GridItem::Chart(target_chart) = &tile.item else {
            continue;
        };
        if target_chart.linked_x_group() == Some(group) {
            tile.hover_2d.set(linked_hover);
        }
    }
}

/// Pure cached `plotters-iced2` [`Chart`] adapter for rendering a single 2D chart tile.
///
/// Interactive mouse events and overlays (crosshair, nearest-point tooltip, box zoom) are handled
/// by [`Tile2DOverlay`] layered above this widget so hover movement never invalidates the chart cache.
struct Tile2DView<'a> {
    tile: &'a GridTile,
    theme: ChartTheme,
}

impl<Message> Chart<Message> for Tile2DView<'_> {
    type State = ();

    fn build_chart<DB: DrawingBackend>(&self, _state: &Self::State, _builder: ChartBuilder<DB>) {}

    fn draw<R, F>(&self, renderer: &R, size: iced::Size, f: F) -> iced::widget::canvas::Geometry
    where
        R: plotters_iced2::Renderer,
        F: Fn(&mut iced::widget::canvas::Frame),
    {
        plotters_iced2::Renderer::draw_cache(renderer, &self.tile.cache, size, |frame| {
            f(frame);
            if size.width >= MIN_TILE_PX as f32
                && size.height >= MIN_TILE_PX as f32
                && let GridItem::Chart(chart) = &self.tile.item
            {
                let margins = plot_margins_2d(chart);
                let plot_y0 = margins.top as f32;
                let plot_h = (size.height - plot_y0 - margins.bottom as f32).max(0.0);
                let center_y = plot_y0 + plot_h * 0.5;
                let [fr, fg, fb] = self.theme.foreground;

                if let Some(y_lab) = &chart.y_axis_label
                    && !y_lab.is_empty()
                {
                    frame.with_save(|frame| {
                        frame.translate(iced::Vector::new(11.0, center_y));
                        frame.rotate(-std::f32::consts::FRAC_PI_2);
                        frame.fill_text(canvas::Text {
                            content: y_lab.clone(),
                            position: Point::ORIGIN,
                            color: Color::from_rgb8(fr, fg, fb),
                            size: iced::Pixels(15.0),
                            align_x: iced::widget::text::Alignment::Center,
                            align_y: iced::alignment::Vertical::Center,
                            ..canvas::Text::default()
                        });
                    });
                }

                if chart.has_secondary_y()
                    && let Some(y2_lab) = chart.y2_axis_label()
                    && !y2_lab.is_empty()
                {
                    frame.with_save(|frame| {
                        frame.translate(iced::Vector::new(size.width - 11.0, center_y));
                        frame.rotate(std::f32::consts::FRAC_PI_2);
                        frame.fill_text(canvas::Text {
                            content: y2_lab.to_owned(),
                            position: Point::ORIGIN,
                            color: Color::from_rgb8(fr, fg, fb),
                            size: iced::Pixels(15.0),
                            align_x: iced::widget::text::Alignment::Center,
                            align_y: iced::alignment::Vertical::Center,
                            ..canvas::Text::default()
                        });
                    });
                }
            }
        })
    }

    fn draw_chart<DB: DrawingBackend>(&self, _state: &Self::State, root: DrawingArea<DB, Shift>) {
        self.tile
            .redraw_count
            .set(self.tile.redraw_count.get().saturating_add(1));

        let (w, h) = root.dim_in_pixel();
        if w < MIN_TILE_PX || h < MIN_TILE_PX {
            tracing::debug!(
                width = w,
                height = h,
                "skipping 2D chart tile smaller than minimum renderable size"
            );
            return;
        }

        if let GridItem::Chart(chart) = &self.tile.item {
            draw_single_chart(chart, self.tile.view_2d.get(), &root, &self.theme);
        }
    }
}

/// Active mouse drag gesture inside a 2D chart overlay.
#[derive(Clone, Copy, Debug, PartialEq)]
enum DragMode2D {
    /// Dragging pans the 2D viewport.
    Pan,
    /// `Cmd`/`Ctrl` + left-click drag sweeps a selection rectangle to box-zoom into.
    BoxZoom {
        /// Starting corner in tile-local pixel coordinates.
        start: Point,
        /// Current cursor corner in tile-local pixel coordinates.
        current: Point,
    },
}

/// Widget-local mouse and keyboard modifier state tracked by `iced` for a 2D overlay tile.
#[derive(Default)]
struct Tile2DOverlayState {
    drag_mode: Option<DragMode2D>,
    last_cursor: Option<Point>,
    modifiers: keyboard::Modifiers,
    last_left_click: Option<(Instant, Point)>,
    was_local_hovered: bool,
}

/// Lightweight `iced::widget::canvas::Program` layered over [`Tile2DView`] to handle 2D pan,
/// cursor-centered zoom, box zoom, linked-X synchronization, hover crosshairs, and tooltips
/// without forcing Plotters redraws on hover.
struct Tile2DOverlay<'a> {
    tiles: &'a [GridTile],
    tile_idx: usize,
    theme: ChartTheme,
}

impl Tile2DOverlay<'_> {
    /// Returns the tile owned by this overlay.
    fn tile(&self) -> &GridTile {
        &self.tiles[self.tile_idx]
    }
}

impl<Message> canvas::Program<Message> for Tile2DOverlay<'_> {
    type State = Tile2DOverlayState;

    fn update(
        &self,
        state: &mut Self::State,
        event: &Event,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Option<Action<Message>> {
        let tile = self.tile();

        match event {
            Event::Keyboard(keyboard::Event::ModifiersChanged(modifiers)) => {
                state.modifiers = *modifiers;
            }
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left))
                if cursor.is_over(bounds) =>
            {
                let pos = cursor.position();
                if state.modifiers.command()
                    && let Some(local) = cursor.position_in(bounds)
                {
                    state.last_left_click = None;
                    state.drag_mode = Some(DragMode2D::BoxZoom {
                        start: local,
                        current: local,
                    });
                    state.last_cursor = pos;
                    return Some(Action::request_redraw().and_capture());
                }

                if let Some(click_pos) = pos {
                    let now = Instant::now();
                    let is_double_click = state.last_left_click.is_some_and(|(prev_t, prev_p)| {
                        let dx = click_pos.x - prev_p.x;
                        let dy = click_pos.y - prev_p.y;
                        now.duration_since(prev_t) <= DOUBLE_CLICK_MAX_INTERVAL
                            && (dx * dx + dy * dy) <= DOUBLE_CLICK_MAX_DIST_SQ
                    });
                    if is_double_click {
                        state.last_left_click = None;
                        state.drag_mode = None;
                        state.last_cursor = None;
                        tile.reset_2d_interaction();
                        sync_linked_x_tiles(self.tiles, self.tile_idx);
                        return Some(Action::request_redraw().and_capture());
                    }
                    state.last_left_click = Some((now, click_pos));
                }

                state.drag_mode = Some(DragMode2D::Pan);
                state.last_cursor = pos;
                return Some(Action::request_redraw().and_capture());
            }
            Event::Mouse(mouse::Event::ButtonPressed(
                mouse::Button::Right | mouse::Button::Middle,
            )) if cursor.is_over(bounds) => {
                state.drag_mode = Some(DragMode2D::Pan);
                state.last_cursor = cursor.position();
                return Some(Action::request_redraw().and_capture());
            }
            Event::Mouse(mouse::Event::ButtonReleased(
                mouse::Button::Left | mouse::Button::Right | mouse::Button::Middle,
            )) => {
                if let Some(mode) = state.drag_mode.take() {
                    state.last_cursor = None;
                    if let DragMode2D::BoxZoom { start, current } = mode
                        && tile.apply_local_2d_box_zoom(start, current, bounds)
                    {
                        sync_linked_x_tiles(self.tiles, self.tile_idx);
                    }
                    return Some(Action::request_redraw().and_capture());
                }
            }
            Event::Mouse(mouse::Event::CursorLeft) => {
                if state.was_local_hovered {
                    state.was_local_hovered = false;
                    tile.hover_2d.set(None);
                    sync_linked_x_hover(self.tiles, self.tile_idx, None);
                    return Some(Action::request_redraw().and_capture());
                }
            }
            Event::Mouse(mouse::Event::CursorMoved { position }) => {
                let position = *position;
                if let Some(mode) = &mut state.drag_mode {
                    match mode {
                        DragMode2D::Pan => {
                            if let Some(last) = state.last_cursor {
                                let dx = f64::from(position.x - last.x);
                                let dy = f64::from(position.y - last.y);
                                tile.apply_local_2d_screen_pan(dx, dy, bounds);
                                sync_linked_x_tiles(self.tiles, self.tile_idx);
                            }
                            state.last_cursor = Some(position);
                            return Some(Action::request_redraw().and_capture());
                        }
                        DragMode2D::BoxZoom { current, .. } => {
                            *current = Point::new(position.x - bounds.x, position.y - bounds.y);
                            state.last_cursor = Some(position);
                            return Some(Action::request_redraw().and_capture());
                        }
                    }
                }

                if let Some(local) = cursor.position_in(bounds) {
                    state.was_local_hovered = true;
                    tile.hover_2d.set(Some(Hover2D::Local {
                        x: local.x,
                        y: local.y,
                    }));

                    if let (GridItem::Chart(chart), Some((plot_x0, plot_y0, plot_w, plot_h))) =
                        (&tile.item, tile.local_plot_rect_2d(bounds))
                    {
                        let inside_plot = local.x >= plot_x0
                            && local.x <= plot_x0 + plot_w
                            && local.y >= plot_y0
                            && local.y <= plot_y0 + plot_h;
                        let linked_x = if inside_plot && chart.crosshair() {
                            let (x_range, _) =
                                resolve_2d_bounds_with_view(chart, tile.view_2d.get());
                            let fx = f64::from((local.x - plot_x0) / plot_w);
                            Some(screen_frac_to_data(fx, x_range, chart.log_x()))
                        } else {
                            None
                        };
                        sync_linked_x_hover(self.tiles, self.tile_idx, linked_x);
                        if chart.crosshair() {
                            return Some(Action::request_redraw().and_capture());
                        }
                    }
                } else if state.was_local_hovered {
                    state.was_local_hovered = false;
                    tile.hover_2d.set(None);
                    sync_linked_x_hover(self.tiles, self.tile_idx, None);
                    return Some(Action::request_redraw().and_capture());
                }
            }
            Event::Mouse(mouse::Event::WheelScrolled { delta }) if cursor.is_over(bounds) => {
                let scroll_y = match *delta {
                    ScrollDelta::Lines { y, .. } => f64::from(y),
                    ScrollDelta::Pixels { y, .. } => f64::from(y) / 30.0,
                };
                let factor = (1.0 + scroll_y * 0.1).clamp(0.5, 1.5);
                let (factor_x, factor_y) = if state.modifiers.shift() {
                    (factor, 1.0)
                } else if state.modifiers.alt() {
                    (1.0, factor)
                } else {
                    (factor, factor)
                };

                let (fx, fy) = match (cursor.position(), tile.plot_rect_2d(bounds)) {
                    (Some(pos), Some((plot_x0, plot_y0, plot_w, plot_h))) => {
                        let fx = f64::from((pos.x - plot_x0) / plot_w).clamp(0.0, 1.0);
                        let fy = f64::from(1.0 - (pos.y - plot_y0) / plot_h).clamp(0.0, 1.0);
                        (fx, fy)
                    }
                    _ => (0.5, 0.5),
                };

                tile.apply_local_2d_zoom_at(factor_x, factor_y, fx, fy);
                if (factor_x - 1.0).abs() > f64::EPSILON {
                    sync_linked_x_tiles(self.tiles, self.tile_idx);
                }
                return Some(Action::request_redraw().and_capture());
            }
            _ => {}
        }

        None
    }

    fn draw(
        &self,
        state: &Self::State,
        renderer: &iced::Renderer,
        _theme: &iced::Theme,
        bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        let tile = self.tile();
        let GridItem::Chart(chart) = &tile.item else {
            return Vec::new();
        };
        let Some(plot_rect) = tile.local_plot_rect_2d(bounds) else {
            return Vec::new();
        };
        let box_zoom = match state.drag_mode {
            Some(DragMode2D::BoxZoom { start, current }) => Some((start, current)),
            _ => None,
        };
        let hover = tile.hover_2d.get();
        if box_zoom.is_none() && (hover.is_none() || !chart.crosshair()) {
            return Vec::new();
        }

        let mut frame = Frame::new(renderer, bounds.size());
        draw_2d_overlay(
            &mut frame,
            chart,
            tile.view_2d.get(),
            plot_rect,
            hover,
            box_zoom,
            &self.theme,
        );
        vec![frame.into_geometry()]
    }

    fn mouse_interaction(
        &self,
        state: &Self::State,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Interaction {
        match state.drag_mode {
            Some(DragMode2D::Pan) => Interaction::Grabbing,
            Some(DragMode2D::BoxZoom { .. }) => Interaction::Crosshair,
            None if cursor.is_over(bounds) => {
                if state.modifiers.command() {
                    Interaction::Crosshair
                } else {
                    Interaction::Grab
                }
            }
            None => Interaction::Idle,
        }
    }
}

/// Active mouse drag gesture inside a 3D chart tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DragMode {
    /// Left-click drag rotates camera yaw and pitch.
    Rotate,
    /// Right-click, middle-click, or `Shift`+left-click drag pans in camera screen space.
    Pan,
}

/// Widget-local mouse and keyboard modifier state tracked by `iced` for a 3D tile.
#[derive(Default)]
struct Tile3DInteractionState {
    drag_mode: Option<DragMode>,
    last_cursor: Option<Point>,
    modifiers: keyboard::Modifiers,
    last_left_click: Option<(Instant, Point)>,
}

/// `plotters-iced2` [`Chart`] adapter for rendering a cached 3D chart tile.
///
/// Interactive mouse/keyboard camera control is handled by [`Tile3DOverlay`] layered above this
/// widget so events are captured and trigger immediate redraws under `iced 0.14`'s reactive model.
struct Tile3DView<'a> {
    tile: &'a GridTile,
    theme: ChartTheme,
}

impl<Message> Chart<Message> for Tile3DView<'_> {
    type State = ();

    fn build_chart<DB: DrawingBackend>(&self, _state: &Self::State, _builder: ChartBuilder<DB>) {}

    fn draw<R, F>(&self, renderer: &R, size: iced::Size, f: F) -> iced::widget::canvas::Geometry
    where
        R: plotters_iced2::Renderer,
        F: Fn(&mut iced::widget::canvas::Frame),
    {
        plotters_iced2::Renderer::draw_cache(renderer, &self.tile.cache, size, f)
    }

    fn draw_chart<DB: DrawingBackend>(&self, _state: &Self::State, root: DrawingArea<DB, Shift>) {
        self.tile
            .redraw_count
            .set(self.tile.redraw_count.get().saturating_add(1));

        let (w, h) = root.dim_in_pixel();
        if w < MIN_TILE_PX || h < MIN_TILE_PX {
            tracing::debug!(
                width = w,
                height = h,
                "skipping 3D chart tile smaller than minimum renderable size"
            );
            return;
        }

        if let (GridItem::Chart3D(chart), Some(camera)) =
            (&self.tile.item, self.tile.effective_3d_render_camera())
        {
            let range = draw_single_chart_3d_with_options(
                chart,
                camera,
                &root,
                &self.theme,
                chart.has_textured_surface(),
            );
            self.tile
                .plot_area_3d
                .set(range.map(|(rx, ry)| ((rx.start, rx.end), (ry.start, ry.end))));
        }
    }
}

/// Transparent `iced::widget::canvas::Program` layered over [`Tile3DView`] to handle local 3D
/// rotation, pan, zoom, and double-click reset with reactive redraw requests.
struct Tile3DOverlay<'a> {
    tile: &'a GridTile,
}

impl<Message> canvas::Program<Message> for Tile3DOverlay<'_> {
    type State = Tile3DInteractionState;

    fn update(
        &self,
        state: &mut Self::State,
        event: &Event,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Option<Action<Message>> {
        match event {
            Event::Keyboard(keyboard::Event::ModifiersChanged(modifiers)) => {
                state.modifiers = *modifiers;
            }
            Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left))
                if cursor.is_over(bounds) =>
            {
                let pos = cursor.position();
                if !state.modifiers.shift()
                    && let Some(click_pos) = pos
                {
                    let now = Instant::now();
                    let is_double_click = state.last_left_click.is_some_and(|(prev_t, prev_p)| {
                        let dx = click_pos.x - prev_p.x;
                        let dy = click_pos.y - prev_p.y;
                        now.duration_since(prev_t) <= DOUBLE_CLICK_MAX_INTERVAL
                            && (dx * dx + dy * dy) <= DOUBLE_CLICK_MAX_DIST_SQ
                    });
                    if is_double_click {
                        state.last_left_click = None;
                        state.drag_mode = None;
                        state.last_cursor = None;
                        self.tile.reset_3d_interaction();
                        return Some(Action::request_redraw().and_capture());
                    }
                    state.last_left_click = Some((now, click_pos));
                } else {
                    state.last_left_click = None;
                }

                state.drag_mode = Some(if state.modifiers.shift() {
                    DragMode::Pan
                } else {
                    DragMode::Rotate
                });
                state.last_cursor = pos;
                return Some(Action::request_redraw().and_capture());
            }
            Event::Mouse(mouse::Event::ButtonPressed(
                mouse::Button::Right | mouse::Button::Middle,
            )) if cursor.is_over(bounds) => {
                state.drag_mode = Some(DragMode::Pan);
                state.last_cursor = cursor.position();
                return Some(Action::request_redraw().and_capture());
            }
            Event::Mouse(mouse::Event::ButtonReleased(
                mouse::Button::Left | mouse::Button::Right | mouse::Button::Middle,
            )) => {
                if state.drag_mode.is_some() {
                    state.drag_mode = None;
                    state.last_cursor = None;
                    return Some(Action::request_redraw().and_capture());
                }
            }
            Event::Mouse(mouse::Event::CursorMoved { position }) => {
                let position = *position;
                if let Some(mode) = state.drag_mode {
                    if let Some(last) = state.last_cursor {
                        let dx = f64::from(position.x - last.x);
                        let dy = f64::from(position.y - last.y);
                        match mode {
                            DragMode::Rotate => {
                                self.tile.apply_local_3d_rotation(
                                    -dx * DRAG_SENSITIVITY,
                                    dy * DRAG_SENSITIVITY,
                                );
                            }
                            DragMode::Pan => {
                                self.tile.apply_local_3d_screen_pan(dx, dy, bounds);
                            }
                        }
                    }
                    state.last_cursor = Some(position);
                    return Some(Action::request_redraw().and_capture());
                }
            }
            Event::Mouse(mouse::Event::WheelScrolled { delta }) if cursor.is_over(bounds) => {
                let scroll_y = match *delta {
                    ScrollDelta::Lines { y, .. } => f64::from(y),
                    ScrollDelta::Pixels { y, .. } => f64::from(y) / 30.0,
                };
                let factor = (1.0 + scroll_y * 0.1).clamp(0.5, 1.5);
                self.tile.apply_local_3d_zoom(factor);
                return Some(Action::request_redraw().and_capture());
            }
            _ => {}
        }

        None
    }

    fn draw(
        &self,
        _state: &Self::State,
        _renderer: &iced::Renderer,
        _theme: &iced::Theme,
        _bounds: Rectangle,
        _cursor: Cursor,
    ) -> Vec<Geometry> {
        Vec::new()
    }

    fn mouse_interaction(
        &self,
        state: &Self::State,
        bounds: Rectangle,
        cursor: Cursor,
    ) -> Interaction {
        match state.drag_mode {
            Some(DragMode::Rotate) => Interaction::Grabbing,
            Some(DragMode::Pan) => Interaction::Move,
            None if cursor.is_over(bounds) => {
                if state.modifiers.shift() {
                    Interaction::Move
                } else {
                    Interaction::Grab
                }
            }
            None => Interaction::Idle,
        }
    }
}

/// Grid layout strategy controlling how tiles are arranged into rows and columns.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum GridLayout {
    /// Automatically compute near-square `(rows, cols)` dimensions via `calculate_grid`.
    #[default]
    Auto,
    /// Fixed number of columns with rows computed automatically (`div_ceil`).
    Columns(NonZeroUsize),
    /// Fixed `(rows, cols)` grid, expanding `rows` if more items are present so no tile is dropped.
    Fixed {
        rows: NonZeroUsize,
        cols: NonZeroUsize,
    },
}

impl GridLayout {
    /// Resolves `(rows, cols)` dimensions for `item_count` tiles.
    #[must_use]
    pub(crate) fn resolve(self, item_count: usize) -> (usize, usize) {
        match self {
            Self::Auto => calculate_grid(item_count),
            Self::Columns(cols) => {
                let c = cols.get();
                let r = item_count.div_ceil(c).max(1);
                (r, c)
            }
            Self::Fixed { rows, cols } => {
                let c = cols.get();
                let r = rows.get().max(item_count.div_ceil(c));
                (r, c)
            }
        }
    }
}

/// Thread-safe data snapshot of a [`MultiChart`] without GPU handles or `RefCell`-backed canvas
/// caches, used to transfer chart definitions cleanly from worker threads to the UI thread in
/// [`crate::run_session`].
#[derive(Clone, Debug)]
pub(crate) struct MultiChartSpec {
    pub items: Vec<GridItem>,
    pub space_x: u32,
    pub space_y: u32,
    pub theme: ChartTheme,
    pub grid_layout: GridLayout,
}

/// A grid container of 2D charts, interactive 3D charts, and GPU-rendered RGB8 images.
///
/// Each tile maintains its own [`iced::widget::canvas::Cache`] (or GPU texture handle for images),
/// so mutating one tile never forces unrelated static tiles to redraw.
///
/// # Examples
///
/// ```
/// use cartesius::{Chart3D, ChartTheme, GridItem, MultiChart, SingleChart};
///
/// let mut grid = MultiChart::new(vec![
///     GridItem::from(SingleChart::new("2D")),
///     GridItem::from(Chart3D::new("3D")),
/// ])
/// .with_theme(ChartTheme::dark());
///
/// grid.update_chart(0, |c| c.title = "Updated 2D".into()).expect("tile 0 is a 2D chart");
/// grid.pan_3d(1, 0.2, 0.0, 0.0).expect("tile 1 is a 3D chart");
/// assert_eq!(grid.effective_3d_pan(1), Some((0.2, 0.0, 0.0)));
/// ```
pub struct MultiChart {
    tiles: Vec<GridTile>,
    space_x: u32,
    space_y: u32,
    theme: ChartTheme,
    grid_layout: GridLayout,
}

impl Default for MultiChart {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl fmt::Debug for MultiChart {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiChart")
            .field("tiles", &self.tiles)
            .field("space_x", &self.space_x)
            .field("space_y", &self.space_y)
            .field("theme", &self.theme)
            .field("grid_layout", &self.grid_layout)
            .finish()
    }
}

impl MultiChart {
    /// Creates a new `MultiChart` grid with per-tile caches, 15 px spacing, and [`ChartTheme::light`].
    #[must_use]
    pub fn new(items: Vec<GridItem>) -> Self {
        Self {
            tiles: items.into_iter().map(GridTile::new).collect(),
            space_x: 15,
            space_y: 15,
            theme: ChartTheme::default(),
            grid_layout: GridLayout::default(),
        }
    }

    /// Sets a fixed number of columns for the grid layout (rows are computed automatically).
    ///
    /// Passing `0` restores the automatic near-square grid layout.
    #[must_use]
    pub fn with_columns(mut self, cols: usize) -> Self {
        self.grid_layout = match NonZeroUsize::new(cols) {
            Some(c) => GridLayout::Columns(c),
            None => GridLayout::Auto,
        };
        self
    }

    /// Sets an explicit `(rows, cols)` grid layout.
    ///
    /// If `rows * cols < self.len()`, `rows` automatically grows so all tiles remain visible.
    /// Passing `0` for either `rows` or `cols` restores the automatic near-square grid layout.
    #[must_use]
    pub fn with_grid(mut self, rows: usize, cols: usize) -> Self {
        self.grid_layout = match (NonZeroUsize::new(rows), NonZeroUsize::new(cols)) {
            (Some(r), Some(c)) => GridLayout::Fixed { rows: r, cols: c },
            _ => GridLayout::Auto,
        };
        self
    }

    /// Returns the resolved `(rows, cols)` grid dimensions for the current tile count and layout.
    #[must_use]
    pub fn grid_dimensions(&self) -> (usize, usize) {
        self.grid_layout.resolve(self.tiles.len())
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

    /// Configures the [`ChartTheme`] used for all tiles in the grid.
    #[must_use]
    pub fn with_theme(mut self, theme: ChartTheme) -> Self {
        self.theme = theme;
        self
    }

    /// Updates the active [`ChartTheme`] and invalidates all tile caches.
    pub fn set_theme(&mut self, theme: ChartTheme) {
        self.theme = theme;
        self.clear_cache();
    }

    /// Returns the currently active [`ChartTheme`].
    #[must_use]
    pub fn theme(&self) -> ChartTheme {
        self.theme
    }

    /// Returns a read-only iterator over all grid items.
    pub fn items(&self) -> impl Iterator<Item = &GridItem> {
        self.tiles.iter().map(|t| &t.item)
    }

    /// Returns a read-only reference to the grid item at `idx`.
    #[must_use]
    pub fn item(&self, idx: usize) -> Option<&GridItem> {
        self.tiles.get(idx).map(|t| &t.item)
    }

    /// Returns the number of items in the grid.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tiles.len()
    }

    /// Returns `true` if the grid contains no items.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tiles.is_empty()
    }

    /// Returns the sum of canvas redraws performed across all tiles.
    #[must_use]
    pub fn redraw_count(&self) -> usize {
        self.tiles.iter().map(|t| t.redraw_count.get()).sum()
    }

    /// Returns the number of canvas redraws performed for tile `idx`.
    #[must_use]
    pub fn tile_redraw_count(&self, idx: usize) -> Option<usize> {
        self.tiles.get(idx).map(|t| t.redraw_count.get())
    }

    /// Returns the monotonic cache invalidation generation counter for tile `idx`.
    #[must_use]
    pub fn tile_cache_generation(&self, idx: usize) -> Option<u64> {
        self.tiles.get(idx).map(|t| t.cache_generation.get())
    }

    /// Returns a read-only reference to a 2D chart at `idx`, if present and of kind `Chart`.
    #[must_use]
    pub fn chart(&self, idx: usize) -> Option<&SingleChart> {
        match self.tiles.get(idx).map(|t| &t.item) {
            Some(GridItem::Chart(c)) => Some(c),
            _ => None,
        }
    }

    /// Returns the active normalized 2D pan offset `(pan_x, pan_y)` for the 2D chart tile at `idx`.
    #[must_use]
    pub fn effective_2d_pan(&self, idx: usize) -> Option<(f64, f64)> {
        self.tiles.get(idx).and_then(GridTile::effective_2d_pan)
    }

    /// Returns the active 2D zoom factors `(zoom_x, zoom_y)` for the 2D chart tile at `idx`.
    #[must_use]
    pub fn effective_2d_zoom(&self, idx: usize) -> Option<(f64, f64)> {
        self.tiles.get(idx).and_then(GridTile::effective_2d_zoom)
    }

    /// Returns a read-only reference to a 3D chart at `idx`, if present and of kind `Chart3D`.
    #[must_use]
    pub fn chart3d(&self, idx: usize) -> Option<&Chart3D> {
        match self.tiles.get(idx).map(|t| &t.item) {
            Some(GridItem::Chart3D(c)) => Some(c),
            _ => None,
        }
    }

    /// Returns the effective `(pitch, yaw, scale)` of a 3D chart tile, including any local mouse interaction.
    #[must_use]
    pub fn effective_3d_camera(&self, idx: usize) -> Option<(f64, f64, f64)> {
        self.tiles.get(idx).and_then(GridTile::effective_3d_camera)
    }

    /// Returns the current normalized 3D pan offset `(pan_x, pan_y, pan_z)` (in fractions of base axis spans).
    #[must_use]
    pub fn effective_3d_pan(&self, idx: usize) -> Option<(f64, f64, f64)> {
        self.tiles.get(idx).and_then(GridTile::effective_3d_pan)
    }

    /// Returns a read-only reference to a raw image at `idx`, if present and of kind `Image`.
    #[must_use]
    pub fn image(&self, idx: usize) -> Option<&RawImage> {
        match self.tiles.get(idx).map(|t| &t.item) {
            Some(GridItem::Image(img)) => Some(img),
            _ => None,
        }
    }

    /// Appends a new item to the grid.
    pub fn push_item(&mut self, item: impl Into<GridItem>) {
        self.tiles.push(GridTile::new(item.into()));
    }

    /// Removes and returns the item at `idx`.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] if `idx >= self.len()`.
    pub fn remove_item(&mut self, idx: usize) -> Result<GridItem, CartesiusError> {
        let len = self.tiles.len();
        if idx >= len {
            return Err(CartesiusError::IndexOutOfBounds { idx, len });
        }
        Ok(self.tiles.remove(idx).item)
    }

    /// Mutates a 2D chart via a closure and invalidates only that tile's cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] or [`CartesiusError::WrongItemKind`].
    pub fn update_chart<R>(
        &mut self,
        idx: usize,
        f: impl FnOnce(&mut SingleChart) -> R,
    ) -> Result<R, CartesiusError> {
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get_mut(idx)
            .ok_or(CartesiusError::IndexOutOfBounds { idx, len })?;
        let GridItem::Chart(chart) = &mut tile.item else {
            return Err(CartesiusError::WrongItemKind {
                idx,
                expected: "Chart",
            });
        };
        let result = f(chart);
        tile.invalidate();
        Ok(result)
    }

    /// Mutates a 3D chart via a closure and invalidates only that tile's cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] or [`CartesiusError::WrongItemKind`].
    pub fn update_chart3d<R>(
        &mut self,
        idx: usize,
        f: impl FnOnce(&mut Chart3D) -> R,
    ) -> Result<R, CartesiusError> {
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get_mut(idx)
            .ok_or(CartesiusError::IndexOutOfBounds { idx, len })?;
        let GridItem::Chart3D(chart) = &mut tile.item else {
            return Err(CartesiusError::WrongItemKind {
                idx,
                expected: "Chart3D",
            });
        };
        let result = f(chart);
        tile.invalidate();
        Ok(result)
    }

    /// Mutates a raw image via a closure and rebuilds only that tile's GPU texture handle.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] or [`CartesiusError::WrongItemKind`].
    pub fn update_image<R>(
        &mut self,
        idx: usize,
        f: impl FnOnce(&mut RawImage) -> R,
    ) -> Result<R, CartesiusError> {
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get_mut(idx)
            .ok_or(CartesiusError::IndexOutOfBounds { idx, len })?;
        let GridItem::Image(img) = &mut tile.item else {
            return Err(CartesiusError::WrongItemKind {
                idx,
                expected: "Image",
            });
        };
        let result = f(img);
        tile.refresh_image_handle();
        tile.invalidate();
        Ok(result)
    }

    /// Appends a point to a specific series inside a 2D chart and invalidates only that tile's cache.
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
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get_mut(chart_idx)
            .ok_or(CartesiusError::IndexOutOfBounds {
                idx: chart_idx,
                len,
            })?;
        let GridItem::Chart(chart) = &mut tile.item else {
            return Err(CartesiusError::WrongItemKind {
                idx: chart_idx,
                expected: "Chart",
            });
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
        tile.invalidate();
        Ok(())
    }

    /// Appends a point to a specific series inside a 3D chart and invalidates only that tile's cache.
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
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get_mut(chart_idx)
            .ok_or(CartesiusError::IndexOutOfBounds {
                idx: chart_idx,
                len,
            })?;
        let GridItem::Chart3D(chart) = &mut tile.item else {
            return Err(CartesiusError::WrongItemKind {
                idx: chart_idx,
                expected: "Chart3D",
            });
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
        tile.invalidate();
        Ok(())
    }

    /// Replaces all points of a 2D series (respecting its sliding window) and invalidates only that tile.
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
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get_mut(chart_idx)
            .ok_or(CartesiusError::IndexOutOfBounds {
                idx: chart_idx,
                len,
            })?;
        let GridItem::Chart(chart) = &mut tile.item else {
            return Err(CartesiusError::WrongItemKind {
                idx: chart_idx,
                expected: "Chart",
            });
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
        tile.invalidate();
        Ok(())
    }

    /// Replaces all points of a 3D series (respecting its sliding window) and invalidates only that tile.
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
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get_mut(chart_idx)
            .ok_or(CartesiusError::IndexOutOfBounds {
                idx: chart_idx,
                len,
            })?;
        let GridItem::Chart3D(chart) = &mut tile.item else {
            return Err(CartesiusError::WrongItemKind {
                idx: chart_idx,
                expected: "Chart3D",
            });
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
        tile.invalidate();
        Ok(())
    }

    /// Replaces the RGB8 pixel buffer of an image tile and uploads a fresh GPU texture handle.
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
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get_mut(idx)
            .ok_or(CartesiusError::IndexOutOfBounds { idx, len })?;
        let GridItem::Image(img) = &mut tile.item else {
            return Err(CartesiusError::WrongItemKind {
                idx,
                expected: "Image",
            });
        };
        img.set_pixels(new_pixels)?;
        tile.refresh_image_handle();
        tile.invalidate();
        Ok(())
    }

    /// Shifts the visible 2D viewport of tile `idx` by normalized fractions `(delta_x, delta_y)`
    /// of its base axis spans and invalidates only that tile's cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] or [`CartesiusError::WrongItemKind`].
    pub fn pan_2d(
        &mut self,
        idx: usize,
        delta_x: f64,
        delta_y: f64,
    ) -> Result<(), CartesiusError> {
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get(idx)
            .ok_or(CartesiusError::IndexOutOfBounds { idx, len })?;
        if !matches!(tile.item, GridItem::Chart(_)) {
            return Err(CartesiusError::WrongItemKind {
                idx,
                expected: "Chart",
            });
        }
        tile.apply_local_2d_pan(delta_x, delta_y);
        if delta_x.abs() > f64::EPSILON {
            sync_linked_x_tiles(&self.tiles, idx);
        }
        Ok(())
    }

    /// Zooms the 2D chart tile at `idx` around its center by `(factor_x, factor_y)`, invalidating
    /// only affected tile caches (including sibling tiles in the same `linked_x_group` when X changes).
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] or [`CartesiusError::WrongItemKind`].
    pub fn zoom_2d(
        &mut self,
        idx: usize,
        factor_x: f64,
        factor_y: f64,
    ) -> Result<(), CartesiusError> {
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get(idx)
            .ok_or(CartesiusError::IndexOutOfBounds { idx, len })?;
        if !matches!(tile.item, GridItem::Chart(_)) {
            return Err(CartesiusError::WrongItemKind {
                idx,
                expected: "Chart",
            });
        }
        tile.apply_local_2d_zoom_at(factor_x, factor_y, 0.5, 0.5);
        if (factor_x - 1.0).abs() > f64::EPSILON {
            sync_linked_x_tiles(&self.tiles, idx);
        }
        Ok(())
    }

    /// Resets any local mouse pan/zoom offset on the 2D chart tile at `idx` (and synchronizes
    /// X axes of sibling tiles in the same `linked_x_group`).
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] or [`CartesiusError::WrongItemKind`].
    pub fn reset_2d_view(&mut self, idx: usize) -> Result<(), CartesiusError> {
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get(idx)
            .ok_or(CartesiusError::IndexOutOfBounds { idx, len })?;
        if !matches!(tile.item, GridItem::Chart(_)) {
            return Err(CartesiusError::WrongItemKind {
                idx,
                expected: "Chart",
            });
        }
        tile.reset_2d_interaction();
        sync_linked_x_tiles(&self.tiles, idx);
        Ok(())
    }

    /// Resets interactive pan and zoom offsets on all 2D chart tiles in the grid.
    pub fn reset_all_2d_views(&mut self) {
        for tile in &self.tiles {
            if matches!(tile.item, GridItem::Chart(_)) {
                tile.reset_2d_interaction();
            }
        }
    }

    /// Enables or disables the interactive hover crosshair and tooltip on all 2D chart tiles.
    pub fn set_all_crosshair(&mut self, enabled: bool) {
        for tile in &mut self.tiles {
            if let GridItem::Chart(chart) = &mut tile.item {
                chart.set_crosshair(enabled);
                if !enabled {
                    tile.hover_2d.set(None);
                }
            }
        }
    }

    /// Shifts the visible 3D volume of tile `idx` by normalized fractions `(delta_x, delta_y, delta_z)`
    /// of its base axis spans and invalidates only that tile's cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] or [`CartesiusError::WrongItemKind`].
    pub fn pan_3d(
        &mut self,
        idx: usize,
        delta_x: f64,
        delta_y: f64,
        delta_z: f64,
    ) -> Result<(), CartesiusError> {
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get(idx)
            .ok_or(CartesiusError::IndexOutOfBounds { idx, len })?;
        if !matches!(tile.item, GridItem::Chart3D(_)) {
            return Err(CartesiusError::WrongItemKind {
                idx,
                expected: "Chart3D",
            });
        }
        tile.apply_local_3d_pan(delta_x, delta_y, delta_z);
        Ok(())
    }

    /// Rotates a specific 3D chart tile by `(delta_yaw, delta_pitch)` in radians and invalidates only its cache.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] or [`CartesiusError::WrongItemKind`].
    pub fn rotate_3d(
        &mut self,
        idx: usize,
        delta_yaw: f64,
        delta_pitch: f64,
    ) -> Result<(), CartesiusError> {
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get_mut(idx)
            .ok_or(CartesiusError::IndexOutOfBounds { idx, len })?;
        let GridItem::Chart3D(chart) = &mut tile.item else {
            return Err(CartesiusError::WrongItemKind {
                idx,
                expected: "Chart3D",
            });
        };
        if !delta_yaw.is_finite() || !delta_pitch.is_finite() {
            return Ok(());
        }
        chart.yaw = (chart.yaw + delta_yaw).rem_euclid(TAU);
        chart.pitch = (chart.pitch + delta_pitch).clamp(-MAX_PITCH, MAX_PITCH);
        tile.invalidate();
        Ok(())
    }

    /// Rotates all 3D charts by `(delta_yaw, delta_pitch)` in radians and invalidates only 3D tile caches.
    ///
    /// Pitch is clamped to prevent camera flipping and yaw is normalized into `[0, 2π)`.
    pub fn rotate_all_3d(&mut self, delta_yaw: f64, delta_pitch: f64) {
        if !delta_yaw.is_finite() || !delta_pitch.is_finite() {
            return;
        }
        for tile in &mut self.tiles {
            if let GridItem::Chart3D(chart) = &mut tile.item {
                chart.yaw = (chart.yaw + delta_yaw).rem_euclid(TAU);
                chart.pitch = (chart.pitch + delta_pitch).clamp(-MAX_PITCH, MAX_PITCH);
                tile.invalidate();
            }
        }
    }

    /// Resets any local mouse drag/zoom offset on the 3D chart tile at `idx`.
    ///
    /// # Errors
    ///
    /// Returns [`CartesiusError::IndexOutOfBounds`] or [`CartesiusError::WrongItemKind`].
    pub fn reset_3d_view(&mut self, idx: usize) -> Result<(), CartesiusError> {
        let len = self.tiles.len();
        let tile = self
            .tiles
            .get(idx)
            .ok_or(CartesiusError::IndexOutOfBounds { idx, len })?;
        if !matches!(tile.item, GridItem::Chart3D(_)) {
            return Err(CartesiusError::WrongItemKind {
                idx,
                expected: "Chart3D",
            });
        }
        tile.reset_3d_interaction();
        Ok(())
    }

    /// Clears all tile caches to force a full redraw on the next frame.
    pub fn clear_cache(&mut self) {
        for tile in &self.tiles {
            tile.invalidate();
        }
    }

    /// Builds a native `iced` grid [`Element`] with per-tile chart widgets and GPU-accelerated images.
    #[must_use]
    pub fn to_element<'a, Message>(&'a self) -> Element<'a, Message>
    where
        Message: 'a,
    {
        let n = self.tiles.len();
        if n == 0 {
            return Space::new().width(Length::Fill).height(Length::Fill).into();
        }

        let (rows, cols) = self.grid_dimensions();
        let mut grid = Column::new()
            .spacing(self.space_y as f32)
            .width(Length::Fill)
            .height(Length::Fill);

        for r in 0..rows {
            let mut row = Row::new()
                .spacing(self.space_x as f32)
                .width(Length::Fill)
                .height(Length::Fill);

            for c in 0..cols {
                let idx = r * cols + c;
                if self.tiles.get(idx).is_some() {
                    row = row.push(self.tile_element(idx));
                } else {
                    row = row.push(Space::new().width(Length::Fill).height(Length::Fill));
                }
            }
            grid = grid.push(row);
        }

        grid.into()
    }

    /// Converts this [`MultiChart`] into a pure-data [`MultiChartSpec`] suitable for cross-thread
    /// transfer without carrying `RefCell`-backed canvas caches across threads.
    pub(crate) fn into_spec(self) -> MultiChartSpec {
        MultiChartSpec {
            items: self.tiles.into_iter().map(|t| t.item).collect(),
            space_x: self.space_x,
            space_y: self.space_y,
            theme: self.theme,
            grid_layout: self.grid_layout,
        }
    }

    /// Reconstructs a [`MultiChart`] with fresh per-tile caches on the UI thread from `spec`.
    pub(crate) fn from_spec(spec: MultiChartSpec) -> Self {
        let mut mc = Self::new(spec.items)
            .with_x_space(spec.space_x)
            .with_y_space(spec.space_y)
            .with_theme(spec.theme);
        mc.grid_layout = spec.grid_layout;
        mc
    }

    /// Exports the entire grid (2D charts, 3D charts, and raw RGB8 images) to a file at `path`
    /// with dimensions `width × height` in the chosen [`ExportFormat`] (`Svg`, `Png`, `Gif`, or
    /// `AnimatedGif`).
    ///
    /// Active 2D pan/zoom transforms, 3D camera orientations, manual grid dimensions
    /// (`with_columns` / `with_grid`), legend positions, and [`ChartTheme`] styling are all
    /// preserved in the exported output.
    ///
    /// # Errors
    ///
    /// Returns [`std::io::Error`] if `width == 0`, `height == 0`, parent directory creation fails,
    /// or the underlying `plotters` SVG/bitmap/GIF encoder reports an error.
    pub fn export(
        &self,
        path: impl AsRef<std::path::Path>,
        width: u32,
        height: u32,
        format: ExportFormat,
    ) -> std::io::Result<()> {
        let tile_inputs: Vec<ExportTileInput<'_>> = self
            .tiles
            .iter()
            .map(|t| ExportTileInput {
                item: &t.item,
                view_2d: t.view_2d.get(),
                camera_3d: t.effective_3d_render_camera(),
            })
            .collect();
        export_multi_chart(
            path.as_ref(),
            width,
            height,
            format,
            &tile_inputs,
            self.grid_dimensions(),
            self.space_x,
            self.space_y,
            self.theme,
        )
    }

    /// Renders the entire grid (2D charts, interactive 3D charts, and raw RGB8 images) into a
    /// single self-contained, interactive HTML5 document string with zero external network or CDN
    /// dependencies.
    ///
    /// - **2D charts:** Exported as vector `<svg>` graphics with interactive hover crosshairs,
    ///   nearest-point snapping, `y ± σ` tooltips, and `linked_x_group` synchronization.
    /// - **3D charts:** Exported as interactive `<canvas>` views supporting left-drag rotation,
    ///   right/`Shift`-drag panning, scroll-wheel zoom, and double-click reset.
    /// - **Images:** Embedded losslessly as Base64 RGB8 data rendered onto `<canvas>`.
    ///
    /// Any active 2D pan/zoom or 3D camera adjustments on this `MultiChart` are preserved in the
    /// exported view.
    #[must_use]
    pub fn to_html(&self, title: impl AsRef<str>) -> String {
        let tile_inputs: Vec<HtmlTileInput<'_>> = self
            .tiles
            .iter()
            .map(|t| HtmlTileInput {
                item: &t.item,
                view_2d: t.view_2d.get(),
                camera_3d: t.effective_3d_render_camera(),
            })
            .collect();
        render_multi_chart_html(
            title.as_ref(),
            &tile_inputs,
            self.grid_dimensions(),
            self.space_x,
            self.space_y,
            self.theme,
        )
    }

    /// Saves a self-contained interactive HTML5 representation of this grid (see [`Self::to_html`])
    /// to `path`, creating parent directories if necessary.
    ///
    /// # Errors
    ///
    /// Returns any [`std::io::Error`] encountered while creating directories or writing `path`.
    pub fn save_html(
        &self,
        title: impl AsRef<str>,
        path: impl AsRef<std::path::Path>,
    ) -> std::io::Result<()> {
        let html = self.to_html(title);
        write_html_file(path, &html)
    }

    /// Writes a self-contained interactive HTML5 file into the OS temporary directory, opens it
    /// **non-blockingly** in the system's default web browser, and immediately returns the written
    /// [`std::path::PathBuf`] so calling code can continue executing without waiting.
    ///
    /// # Errors
    ///
    /// Returns any [`std::io::Error`] encountered while writing the temporary HTML file or
    /// spawning the platform browser launcher (`open`, `xdg-open`, or `cmd /C start`).
    pub fn show_in_browser(&self, title: impl AsRef<str>) -> std::io::Result<std::path::PathBuf> {
        let html = self.to_html(title);
        open_html_in_browser(&html)
    }

    fn tile_element<'a, Message: 'a>(&'a self, tile_idx: usize) -> Element<'a, Message> {
        let tile = &self.tiles[tile_idx];
        match &tile.item {
            GridItem::Chart(_) => {
                let base_chart: Element<'a, Message> = ChartWidget::new(Tile2DView {
                    tile,
                    theme: self.theme,
                })
                .width(Length::Fill)
                .height(Length::Fill)
                .into();

                let overlay: Element<'a, Message> = canvas::Canvas::new(Tile2DOverlay {
                    tiles: &self.tiles,
                    tile_idx,
                    theme: self.theme,
                })
                .width(Length::Fill)
                .height(Length::Fill)
                .into();

                Stack::new()
                    .push(base_chart)
                    .push(overlay)
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .into()
            }
            GridItem::Chart3D(chart) => {
                let base_chart: Element<'a, Message> = ChartWidget::new(Tile3DView {
                    tile,
                    theme: self.theme,
                })
                .width(Length::Fill)
                .height(Length::Fill)
                .into();

                let overlay: Element<'a, Message> = canvas::Canvas::new(Tile3DOverlay { tile })
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .into();

                let mut stack = Stack::new().push(base_chart);
                if chart.has_textured_surface() {
                    let gpu_surface: Element<'a, Message> = shader(TexturedSurface3DProgram {
                        chart,
                        camera_fn: move || tile.effective_3d_render_camera(),
                        plot_area: Rc::clone(&tile.plot_area_3d),
                    })
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .into();
                    stack = stack.push(gpu_surface);
                }

                stack
                    .push(overlay)
                    .width(Length::Fill)
                    .height(Length::Fill)
                    .into()
            }
            GridItem::Image(img) => {
                let mut col = Column::new()
                    .spacing(4)
                    .align_x(Alignment::Center)
                    .width(Length::Fill)
                    .height(Length::Fill);

                if !img.title.is_empty() {
                    let [r, g, b] = self.theme.foreground;
                    col = col.push(
                        text(&img.title)
                            .size(16)
                            .color(Color::from_rgb8(r, g, b)),
                    );
                }

                if let Some(handle) = &tile.image_handle {
                    col = col.push(
                        iced_image(handle.clone())
                            .width(Length::Fill)
                            .height(Length::Fill)
                            .content_fit(ContentFit::Contain),
                    );
                }

                if let Some([r, g, b]) = self.theme.background {
                    container(col)
                        .padding(6)
                        .width(Length::Fill)
                        .height(Length::Fill)
                        .style(move |_| container::Style {
                            background: Some(Background::Color(Color::from_rgb8(r, g, b))),
                            ..Default::default()
                        })
                        .into()
                } else {
                    container(col)
                        .padding(6)
                        .width(Length::Fill)
                        .height(Length::Fill)
                        .into()
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Series, Series3D, SeriesStyle};

    #[test]
    fn rgb8_to_rgba8_bytes_sets_opaque_alpha() {
        let rgba = rgb8_to_rgba8_bytes(&[10, 20, 30, 40, 50, 60]);
        assert_eq!(&rgba[..], &[10, 20, 30, 255, 40, 50, 60, 255]);
    }

    #[test]
    fn mutators_return_typed_errors_and_isolate_tile_cache_invalidation() {
        let chart0 = SingleChart::new("2D-0").add_series(Series::new(
            "s0",
            SeriesStyle::Line {
                width: 2,
                color: None,
            },
        ));
        let chart1 = SingleChart::new("2D-1").add_series(Series::new(
            "s1",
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

        let mut mc = MultiChart::new(vec![chart0.into(), chart1.into(), chart3d.into(), img.into()]);
        assert_eq!(mc.len(), 4);
        assert!(mc.chart(0).is_some());
        assert!(mc.chart(1).is_some());
        assert!(mc.chart3d(2).is_some());
        assert!(mc.image(3).is_some());
        assert!(mc.chart(3).is_none());

        // Typed errors
        assert_eq!(
            mc.push_to_series(99, 0, (1.0, 2.0)),
            Err(CartesiusError::IndexOutOfBounds { idx: 99, len: 4 })
        );
        assert_eq!(
            mc.push_to_series(3, 0, (1.0, 2.0)),
            Err(CartesiusError::WrongItemKind {
                idx: 3,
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
        assert!(mc.set_image_data(3, vec![0; 5]).is_err());

        // Mutating tile 0 must ONLY invalidate tile 0's cache generation
        let gen_before = (
            mc.tile_cache_generation(0),
            mc.tile_cache_generation(1),
            mc.tile_cache_generation(2),
            mc.tile_cache_generation(3),
        );
        assert!(mc.push_to_series(0, 0, (1.0, 2.0)).is_ok());
        assert_eq!(mc.tile_cache_generation(0), Some(gen_before.0.unwrap() + 1));
        assert_eq!(mc.tile_cache_generation(1), gen_before.1);
        assert_eq!(mc.tile_cache_generation(2), gen_before.2);
        assert_eq!(mc.tile_cache_generation(3), gen_before.3);

        // Mutating image tile 3 only invalidates tile 3
        assert!(mc.set_image_data(3, vec![42; 12]).is_ok());
        assert_eq!(mc.tile_cache_generation(1), gen_before.1);
        assert_eq!(mc.tile_cache_generation(3), Some(gen_before.3.unwrap() + 1));

        // Updating theme invalidates all tiles
        mc.set_theme(ChartTheme::dark());
        assert_eq!(mc.theme(), ChartTheme::dark());
        assert_eq!(mc.tile_cache_generation(1), Some(gen_before.1.unwrap() + 1));
    }

    #[test]
    fn local_3d_mouse_interaction_is_isolated_per_tile() {
        let mc = MultiChart::new(vec![Chart3D::new("Left 3D").into(), Chart3D::new("Right 3D").into()]);

        let overlay0 = Tile3DOverlay { tile: &mc.tiles[0] };
        let mut state0 = Tile3DInteractionState::default();
        let bounds = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 300.0,
            height: 300.0,
        };
        let inside_start = Cursor::Available(Point::new(100.0, 100.0));
        let inside_moved = Point::new(150.0, 130.0);

        // Press inside tile 0
        let action = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
            bounds,
            inside_start,
        );
        assert_eq!(action.expect("captured").into_inner().2, Status::Captured);
        assert_eq!(
            <Tile3DOverlay<'_> as canvas::Program<()>>::mouse_interaction(
                &overlay0,
                &state0,
                bounds,
                inside_start
            ),
            Interaction::Grabbing
        );

        // Drag inside tile 0
        let action = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::CursorMoved {
                position: inside_moved,
            }),
            bounds,
            Cursor::Available(inside_moved),
        );
        assert_eq!(action.expect("captured").into_inner().2, Status::Captured);

        // Scroll zoom inside tile 0
        let action = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::WheelScrolled {
                delta: ScrollDelta::Lines { x: 0.0, y: 2.0 },
            }),
            bounds,
            Cursor::Available(inside_moved),
        );
        assert_eq!(action.expect("captured").into_inner().2, Status::Captured);

        // Release
        let action = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
            bounds,
            Cursor::Available(inside_moved),
        );
        assert_eq!(action.expect("captured").into_inner().2, Status::Captured);

        // Tile 0 moved & zoomed; tile 1 stayed untouched!
        let cam0 = mc.effective_3d_camera(0).expect("cam0");
        let cam1 = mc.effective_3d_camera(1).expect("cam1");
        assert!((cam0.0 - 0.5).abs() > 0.1);
        assert!((cam0.1 - 0.5).abs() > 0.1);
        assert!(cam0.2 > 0.7);
        assert!((cam1.0 - 0.5).abs() < f64::EPSILON);
        assert!((cam1.1 - 0.5).abs() < f64::EPSILON);
        assert!((cam1.2 - 0.7).abs() < f64::EPSILON);
        assert!(mc.tile_cache_generation(0).unwrap() >= 2);
        assert_eq!(mc.tile_cache_generation(1), Some(0));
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
    fn headless_per_tile_draw_never_panics_on_edge_cases_and_dark_theme() {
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

        let chart_3d = Chart3D::default()
            .add_series(
                Series3D::new(
                    "3d-scatter",
                    SeriesStyle::Scatter {
                        radius: 4,
                        filled: true,
                        color: None,
                    },
                )
                .with_points([
                    Point3D::new(0.0, 0.0, 0.0),
                    Point3D::new(f32::NAN, 1.0, 1.0),
                    Point3D::new(1.0, 2.0, 3.0),
                    Point3D::new(2.0, 3.0, 4.0),
                ]),
            )
            .add_series(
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

        let mc = MultiChart::new(vec![log_chart.into(), chart_3d.into()])
            .with_theme(ChartTheme::dark());

        // Render tile 0 (2D) headlessly
        let mut buf2d = vec![0u8; 320 * 240 * 3];
        {
            let root = BitMapBackend::with_buffer(&mut buf2d, (320, 240)).into_drawing_area();
            let view = Tile2DView {
                tile: &mc.tiles[0],
                theme: mc.theme,
            };
            <Tile2DView<'_> as Chart<()>>::draw_chart(&view, &(), root);
        }
        assert_eq!(mc.tile_redraw_count(0), Some(1));
        assert_eq!(mc.tile_redraw_count(1), Some(0));

        // Render tile 1 (3D) headlessly
        let mut buf3d = vec![0u8; 320 * 240 * 3];
        {
            let root = BitMapBackend::with_buffer(&mut buf3d, (320, 240)).into_drawing_area();
            let view = Tile3DView {
                tile: &mc.tiles[1],
                theme: mc.theme,
            };
            <Tile3DView<'_> as Chart<()>>::draw_chart(&view, &(), root);
        }
        assert_eq!(mc.tile_redraw_count(0), Some(1));
        assert_eq!(mc.tile_redraw_count(1), Some(1));
        assert_eq!(mc.redraw_count(), 2);

        // Tiny tile guard (< 60px) does not panic
        let mut tiny = vec![0u8; 40 * 40 * 3];
        {
            let root = BitMapBackend::with_buffer(&mut tiny, (40, 40)).into_drawing_area();
            let view = Tile3DView {
                tile: &mc.tiles[1],
                theme: mc.theme,
            };
            <Tile3DView<'_> as Chart<()>>::draw_chart(&view, &(), root);
        }
        assert_eq!(mc.tile_redraw_count(1), Some(2));
    }

    #[test]
    fn local_3d_pan_and_double_click_reset_work_with_expected_directions() {
        // pitch=0, yaw=0 => screen +X maps to +X, screen +Y (down) maps to -Y.
        let c0 = Chart3D::new("Zero").view_orientation(0.0, 0.0);
        let c1 = Chart3D::new("Sibling").view_orientation(0.5, 0.5);
        let mut mc = MultiChart::new(vec![c0.into(), c1.into()]);

        let overlay0 = Tile3DOverlay { tile: &mc.tiles[0] };
        let mut state0 = Tile3DInteractionState::default();
        let bounds = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 300.0,
            height: 300.0,
        };
        let start = Point::new(150.0, 150.0);
        // Drag right (+40) and up (-40): data follows cursor => window shifts -X and -Y.
        let moved = Point::new(190.0, 110.0);

        let action = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Right)),
            bounds,
            Cursor::Available(start),
        );
        assert_eq!(action.expect("captured").into_inner().2, Status::Captured);
        assert_eq!(
            <Tile3DOverlay<'_> as canvas::Program<()>>::mouse_interaction(
                &overlay0,
                &state0,
                bounds,
                Cursor::Available(start)
            ),
            Interaction::Move
        );

        let action = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::CursorMoved { position: moved }),
            bounds,
            Cursor::Available(moved),
        );
        assert_eq!(action.expect("captured").into_inner().2, Status::Captured);

        let _ = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Right)),
            bounds,
            Cursor::Available(moved),
        );

        let pan0 = mc.effective_3d_pan(0).expect("pan0");
        assert!(pan0.0 < -0.1, "expected negative X window shift, got {pan0:?}");
        assert!(pan0.1 < -0.1, "expected negative Y window shift, got {pan0:?}");
        assert!(pan0.2.abs() < 1e-6);
        assert_eq!(mc.effective_3d_pan(1), Some((0.0, 0.0, 0.0)));

        // Shift + left click also enters pan mode
        let _ = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Keyboard(keyboard::Event::ModifiersChanged(keyboard::Modifiers::SHIFT)),
            bounds,
            Cursor::Available(start),
        );
        let _ = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
            bounds,
            Cursor::Available(start),
        );
        assert_eq!(state0.drag_mode, Some(DragMode::Pan));
        let _ = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
            bounds,
            Cursor::Available(start),
        );
        let _ = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Keyboard(keyboard::Event::ModifiersChanged(keyboard::Modifiers::empty())),
            bounds,
            Cursor::Available(start),
        );

        // Double left-click resets pan, zoom, and rotation
        let _ = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
            bounds,
            Cursor::Available(start),
        );
        let _ = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
            bounds,
            Cursor::Available(start),
        );
        let _ = <Tile3DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
            bounds,
            Cursor::Available(start),
        );
        assert_eq!(mc.effective_3d_pan(0), Some((0.0, 0.0, 0.0)));

        // Programmatic pan_3d works and isolates sibling tile
        assert!(mc.pan_3d(0, 0.25, -0.5, 0.1).is_ok());
        assert_eq!(mc.effective_3d_pan(0), Some((0.25, -0.5, 0.1)));
        assert_eq!(mc.effective_3d_pan(1), Some((0.0, 0.0, 0.0)));
    }

    #[test]
    fn local_2d_pan_zoom_and_double_click_reset_are_isolated_per_tile() {
        let mut mc = MultiChart::new(vec![
            SingleChart::new("2D Left").into(),
            SingleChart::new("2D Right").into(),
        ]);

        let bounds = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 335.0, // left margin 35 -> plot_w = 300
            height: 249.0, // top 24 + bottom 25 -> plot_h = 200
        };
        let start = Point::new(185.0, 124.0);
        // Drag right (+60px) and up (-40px): data follows cursor => window shifts -X and -Y.
        let moved = Point::new(245.0, 84.0);

        {
            let overlay0 = Tile2DOverlay {
                tiles: &mc.tiles,
                tile_idx: 0,
                theme: mc.theme,
            };
            let mut state0 = Tile2DOverlayState::default();

            let action = <Tile2DOverlay<'_> as canvas::Program<()>>::update(
                &overlay0,
                &mut state0,
                &Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
                bounds,
                Cursor::Available(start),
            );
            assert_eq!(action.expect("captured").into_inner().2, Status::Captured);
            assert_eq!(
                <Tile2DOverlay<'_> as canvas::Program<()>>::mouse_interaction(
                    &overlay0,
                    &state0,
                    bounds,
                    Cursor::Available(start)
                ),
                Interaction::Grabbing
            );

            let _ = <Tile2DOverlay<'_> as canvas::Program<()>>::update(
                &overlay0,
                &mut state0,
                &Event::Mouse(mouse::Event::CursorMoved { position: moved }),
                bounds,
                Cursor::Available(moved),
            );
            let _ = <Tile2DOverlay<'_> as canvas::Program<()>>::update(
                &overlay0,
                &mut state0,
                &Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
                bounds,
                Cursor::Available(moved),
            );

            let pan0 = mc.effective_2d_pan(0).expect("pan0");
            assert!((pan0.0 - (-0.2)).abs() < 1e-4, "expected -0.2, got {pan0:?}");
            assert!((pan0.1 - (-0.2)).abs() < 1e-4, "expected -0.2, got {pan0:?}");
            assert_eq!(mc.effective_2d_pan(1), Some((0.0, 0.0)));
            assert_eq!(mc.tile_cache_generation(1), Some(0));

            // Reset via double-click, then verify cursor-centered zoom keeps right edge fixed
            let _ = <Tile2DOverlay<'_> as canvas::Program<()>>::update(
                &overlay0,
                &mut state0,
                &Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
                bounds,
                Cursor::Available(start),
            );
            assert_eq!(mc.effective_2d_pan(0), Some((0.0, 0.0)));

            // Shift + wheel zooms only X axis (anchor near right edge, strictly inside bounds)
            let right_edge = Cursor::Available(Point::new(334.0, 124.0));
            let _ = <Tile2DOverlay<'_> as canvas::Program<()>>::update(
                &overlay0,
                &mut state0,
                &Event::Keyboard(keyboard::Event::ModifiersChanged(keyboard::Modifiers::SHIFT)),
                bounds,
                right_edge,
            );
            let _ = <Tile2DOverlay<'_> as canvas::Program<()>>::update(
                &overlay0,
                &mut state0,
                &Event::Mouse(mouse::Event::WheelScrolled {
                    delta: ScrollDelta::Lines { x: 0.0, y: 2.0 },
                }),
                bounds,
                right_edge,
            );
            let zoom0 = mc.effective_2d_zoom(0).expect("zoom0");
            assert!(zoom0.0 > 1.1);
            assert!((zoom0.1 - 1.0).abs() < 1e-6);
            assert!(mc.effective_2d_pan(0).expect("pan0").0 > 0.0);
        }

        // Programmatic API works and isolates sibling tile
        assert!(mc.reset_2d_view(0).is_ok());
        assert!(mc.pan_2d(0, 0.3, -0.1).is_ok());
        assert!(mc.zoom_2d(0, 2.0, 4.0).is_ok());
        assert_eq!(mc.effective_2d_pan(0), Some((0.3, -0.1)));
        assert_eq!(mc.effective_2d_zoom(0), Some((2.0, 4.0)));
        assert_eq!(mc.effective_2d_zoom(1), Some((1.0, 1.0)));
    }

    #[test]
    fn box_zoom_and_linked_x_groups_synchronize_view_and_hover_without_chart_redraws() {
        let mk_chart = |title: &str, group: Option<&str>| {
            let s = Series::new(
                "sig",
                SeriesStyle::Line {
                    width: 2,
                    color: None,
                },
            )
            .with_points([(0.0, 0.0), (10.0, 10.0)]);
            let mut chart = SingleChart::new(title)
                .add_series(s)
                .try_with_x_range(0.0, 10.0)
                .expect("valid x")
                .try_with_y_range(0.0, 10.0)
                .expect("valid y");
            if let Some(g) = group {
                chart = chart.with_linked_x_group(g);
            }
            chart
        };

        let mc = MultiChart::new(vec![
            mk_chart("Linked A", Some("time")).into(),
            mk_chart("Linked B", Some("time")).into(),
            mk_chart("Independent", None).into(),
        ]);

        let bounds = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 335.0, // plot_x in [35, 335] (w=300)
            height: 249.0, // plot_y in [24, 224] (h=200)
        };
        let overlay0 = Tile2DOverlay {
            tiles: &mc.tiles,
            tile_idx: 0,
            theme: mc.theme,
        };
        let mut state0 = Tile2DOverlayState::default();

        // 1. Hovering in tile 0 updates linked hover in tile 1 without invalidating ANY chart cache
        let hover_pt = Point::new(185.0, 124.0); // fx = 0.5 -> data_x = 5.0
        let _ = <Tile2DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::CursorMoved { position: hover_pt }),
            bounds,
            Cursor::Available(hover_pt),
        );
        assert_eq!(mc.tile_cache_generation(0), Some(0));
        assert_eq!(mc.tile_cache_generation(1), Some(0));
        assert_eq!(mc.tile_cache_generation(2), Some(0));
        assert!(matches!(mc.tiles[0].hover_2d.get(), Some(Hover2D::Local { .. })));
        assert!(matches!(
            mc.tiles[1].hover_2d.get(),
            Some(Hover2D::LinkedX { data_x }) if (data_x - 5.0).abs() < 1e-3
        ));
        assert_eq!(mc.tiles[2].hover_2d.get(), None);

        // 2. Cmd/Ctrl + drag box-zoom over right half [185..335] and upper half [24..124]
        let _ = <Tile2DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Keyboard(keyboard::Event::ModifiersChanged(keyboard::Modifiers::COMMAND)),
            bounds,
            Cursor::Available(Point::new(185.0, 24.0)),
        );
        let _ = <Tile2DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::ButtonPressed(mouse::Button::Left)),
            bounds,
            Cursor::Available(Point::new(185.0, 24.0)),
        );
        assert_eq!(
            <Tile2DOverlay<'_> as canvas::Program<()>>::mouse_interaction(
                &overlay0,
                &state0,
                bounds,
                Cursor::Available(Point::new(185.0, 24.0))
            ),
            Interaction::Crosshair
        );
        let _ = <Tile2DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::CursorMoved {
                position: Point::new(335.0, 124.0),
            }),
            bounds,
            Cursor::Available(Point::new(334.0, 124.0)),
        );
        let _ = <Tile2DOverlay<'_> as canvas::Program<()>>::update(
            &overlay0,
            &mut state0,
            &Event::Mouse(mouse::Event::ButtonReleased(mouse::Button::Left)),
            bounds,
            Cursor::Available(Point::new(334.0, 124.0)),
        );

        // Tile 0 zoomed 2x on both X and Y; tile 1 synchronized X only (Y stayed 1.0); tile 2 untouched
        let z0 = mc.effective_2d_zoom(0).expect("z0");
        let z1 = mc.effective_2d_zoom(1).expect("z1");
        let z2 = mc.effective_2d_zoom(2).expect("z2");
        assert!((z0.0 - 2.0).abs() < 1e-3 && (z0.1 - 2.0).abs() < 1e-3);
        assert!((z1.0 - 2.0).abs() < 1e-3 && (z1.1 - 1.0).abs() < 1e-6);
        assert_eq!(z2, (1.0, 1.0));
        assert!((mc.effective_2d_pan(0).expect("p0").0 - 0.25).abs() < 1e-3);
        assert!((mc.effective_2d_pan(1).expect("p1").0 - 0.25).abs() < 1e-3);
        assert_eq!(mc.tile_cache_generation(2), Some(0));
    }

    #[test]
    fn manual_grid_layout_resolves_and_survives_spec_roundtrip() {
        let charts = || {
            vec![
                SingleChart::new("A").into(),
                SingleChart::new("B").into(),
                SingleChart::new("C").into(),
            ]
        };

        let auto = MultiChart::new(charts());
        assert_eq!(auto.grid_dimensions(), (1, 3));

        let stacked = MultiChart::new(charts()).with_columns(1);
        assert_eq!(stacked.grid_dimensions(), (3, 1));

        let fixed = MultiChart::new(charts()).with_grid(2, 2);
        assert_eq!(fixed.grid_dimensions(), (2, 2));

        // Never drops tiles if rows * cols < len
        let expanded = MultiChart::new(charts()).with_grid(1, 2);
        assert_eq!(expanded.grid_dimensions(), (2, 2));

        // Zero resets to Auto
        assert_eq!(stacked.with_columns(0).grid_dimensions(), (1, 3));

        let roundtripped = MultiChart::from_spec(fixed.into_spec());
        assert_eq!(roundtripped.grid_dimensions(), (2, 2));
    }
}
