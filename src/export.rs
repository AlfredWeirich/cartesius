//! Unified headless file export for [`crate::MultiChart`] across vector (`.svg`) and raster
//! (`.png`, static `.gif`, and animated 3D turntable `.gif`) formats.
//!
//! All rendering reuses `plotters`' built-in `SVGBackend` and `BitMapBackend` (including
//! `BitMapBackend::gif`), so exporting requires **zero additional crate dependencies** in
//! `Cargo.toml`.
//!
//! # Tile Rendering Strategy
//!
//! Each [`GridItem`] tile is laid out into a uniform `(rows, cols)` grid cell matching
//! [`crate::MultiChart::grid_dimensions`] and rendered according to its type:
//!
//! - **2D charts ([`crate::SingleChart`]):** Rendered with `draw_native_y_label = true` so
//!   rotated −90° Y-axis descriptions appear directly inside the exported SVG or bitmap (unlike
//!   interactive `iced` mode, which draws rotated labels in the live canvas overlay).
//! - **3D charts ([`crate::Chart3D`]):** Rendered using the tile's active [`Camera3DView`]
//!   (falling back to the chart's configured `pitch`, `yaw`, and `scale`) plus any per-frame
//!   `yaw_offset` applied by [`ExportFormat::AnimatedGif`].
//! - **Raw RGB8 images ([`RawImage`]):** Rendered aspect-preserving inside the available cell area
//!   using nearest-neighbor cell sampling capped at `200 × 200` cells so vector SVG exports stay
//!   fast and compact.
//!
//! # Guarantees
//!
//! - Zero width or height is rejected upfront with [`std::io::ErrorKind::InvalidInput`].
//! - Non-empty parent directories of the destination path are created automatically.

use std::f64::consts::TAU;
use std::fs;
use std::io;
use std::path::Path;

use plotters::coord::Shift;
use plotters::prelude::*;

use crate::layout::View2DTransform;
use crate::model::{GridItem, RawImage};
use crate::render_2d::draw_single_chart_with_options;
use crate::render_3d::{Camera3DView, draw_single_chart_3d};
use crate::theme::ChartTheme;

/// Output file format selector for [`crate::MultiChart::export`].
///
/// Choose [`ExportFormat::Svg`] for resolution-independent vector figures, [`ExportFormat::Png`]
/// for crisp lossless raster snapshots, [`ExportFormat::Gif`] for single-frame GIF output, or
/// [`ExportFormat::AnimatedGif`] for a 360° rotating turntable showcase of 3D tiles.
///
/// # Example
///
/// ```no_run
/// use cartesius::{ExportFormat, GridItem, MultiChart, PointData, Series, SeriesStyle, SingleChart};
///
/// fn main() -> std::io::Result<()> {
///     let series = Series::new(
///         "Signal",
///         SeriesStyle::Line {
///             width: 2,
///             color: Some([30, 136, 229]),
///         },
///     )
///     .with_points([PointData::new(0.0, 1.0), PointData::new(1.0, 2.5)]);
///
///     let grid = MultiChart::new(vec![GridItem::from(
///         SingleChart::new("Export Demo").add_series(series),
///     )]);
///
///     grid.export("chart.svg", 960, 600, ExportFormat::Svg)?;
///     grid.export("chart.png", 960, 600, ExportFormat::Png)?;
///     Ok(())
/// }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFormat {
    /// Scalable Vector Graphics (`.svg`) rendered via `plotters`' `SVGBackend`.
    ///
    /// Produces crisp, infinitely scalable paths and text suitable for publications and web embedding.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use cartesius::{ExportFormat, GridItem, MultiChart, SingleChart};
    ///
    /// # fn main() -> std::io::Result<()> {
    /// let grid = MultiChart::new(vec![GridItem::from(SingleChart::new("Vector Plot"))]);
    /// grid.export("figure.svg", 1200, 800, ExportFormat::Svg)?;
    /// # Ok(())
    /// # }
    /// ```
    Svg,
    /// Lossless PNG raster image (`.png`) rendered via `plotters`' `BitMapBackend`.
    ///
    /// Note: `plotters`' PNG encoder infers the image format from the target file extension, so
    /// `path` should end with `.png`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use cartesius::{ExportFormat, GridItem, MultiChart, SingleChart};
    ///
    /// # fn main() -> std::io::Result<()> {
    /// let grid = MultiChart::new(vec![GridItem::from(SingleChart::new("Raster Plot"))]);
    /// grid.export("figure.png", 1200, 800, ExportFormat::Png)?;
    /// # Ok(())
    /// # }
    /// ```
    Png,
    /// Single-frame GIF image (`.gif`) rendered via `plotters`' `BitMapBackend::gif`.
    ///
    /// Useful when targeting legacy viewers or pipelines that specifically expect a static `.gif`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use cartesius::{ExportFormat, GridItem, MultiChart, SingleChart};
    ///
    /// # fn main() -> std::io::Result<()> {
    /// let grid = MultiChart::new(vec![GridItem::from(SingleChart::new("Static GIF"))]);
    /// grid.export("snapshot.gif", 800, 600, ExportFormat::Gif)?;
    /// # Ok(())
    /// # }
    /// ```
    Gif,
    /// Animated 3D turntable GIF (`.gif`) rotating all [`crate::Chart3D`] tiles by 360° across
    /// `frames` frames at `frame_delay_ms` milliseconds per frame.
    ///
    /// Any [`crate::SingleChart`] or [`RawImage`] tiles in the same grid remain static across
    /// frames while every [`crate::Chart3D`] tile sweeps smoothly around its vertical Z axis.
    /// Internally, `frames` is clamped to `>= 1` and `frame_delay_ms` to `>= 10`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use cartesius::{Chart3D, ColorMap, ExportFormat, GridItem, MultiChart, Surface3D};
    ///
    /// # fn main() -> std::io::Result<()> {
    /// let surface = Surface3D::from_fn("Wave", (-3.0, 3.0), (-3.0, 3.0), 20, 20, |x, y| {
    ///     (x * x + y * y).sqrt().cos()
    /// })
    /// .with_colormap(ColorMap::Viridis);
    ///
    /// let chart_3d = Chart3D::new("Turntable Surface").add_surface(surface);
    /// let grid = MultiChart::new(vec![GridItem::from(chart_3d)]);
    ///
    /// grid.export(
    ///     "turntable.gif",
    ///     640,
    ///     480,
    ///     ExportFormat::AnimatedGif {
    ///         frames: 24,
    ///         frame_delay_ms: 80,
    ///     },
    /// )?;
    /// # Ok(())
    /// # }
    /// ```
    AnimatedGif {
        /// Number of animation frames (clamped to `>= 1`).
        frames: u32,
        /// Delay between consecutive frames in milliseconds (clamped to `>= 10`).
        frame_delay_ms: u32,
    },
}

/// Borrowed export snapshot of a single [`crate::MultiChart`] tile paired with its active
/// interactive 2D pan/zoom or 3D camera state.
///
/// Decoupling tile data and view state from [`crate::MultiChart`]'s `iced::widget::canvas::Cache`
/// handles allows [`export_multi_chart`] to render completely headlessly without touching UI caches.
///
/// # Example
///
/// ```ignore
/// use crate::export::ExportTileInput;
/// use crate::layout::View2DTransform;
///
/// let input = ExportTileInput {
///     item: &grid_item,
///     view_2d: View2DTransform::default(),
///     camera_3d: None,
/// };
/// ```
pub(crate) struct ExportTileInput<'a> {
    /// Underlying chart or image item.
    pub item: &'a GridItem,
    /// Active 2D pan/zoom transform applied when `item` is [`GridItem::Chart`].
    pub view_2d: View2DTransform,
    /// Active 3D camera parameters used when `item` is [`GridItem::Chart3D`].
    pub camera_3d: Option<Camera3DView>,
}

/// Renders a multi-tile grid headlessly and writes it to `path` in the requested [`ExportFormat`].
///
/// Automatically creates any missing non-empty parent directories on disk, splits the target
/// canvas evenly into `grid_dims` (`(rows, cols)`) cells padded by `(space_x, space_y)`, and
/// dispatches each tile to its 2D, 3D, or RGB8 image renderer.
///
/// # Arguments
///
/// - `path` — Destination file path (PNG exports must use a `.png` extension for `plotters`).
/// - `width`, `height` — Output dimensions in pixels (both must be `> 0`).
/// - `format` — Target [`ExportFormat`] (`Svg`, `Png`, `Gif`, or `AnimatedGif`).
/// - `tiles` — Slice of [`ExportTileInput`] snapshots to lay out in row-major order.
/// - `grid_dims` — Resolved `(rows, cols)` grid dimensions (minimum `1 × 1`).
/// - `space_x`, `space_y` — Horizontal and vertical inter-tile spacing in pixels.
/// - `theme` — Color palette applied to backgrounds, grids, axes, labels, and legends.
///
/// # Errors
///
/// Returns an [`io::Error`] if `width == 0` or `height == 0` ([`io::ErrorKind::InvalidInput`]),
/// if creating parent directories fails, or if the underlying `plotters` backend returns an encoding
/// or filesystem write error.
///
/// # Example
///
/// ```ignore
/// use std::path::Path;
/// use crate::export::{ExportFormat, export_multi_chart};
/// use crate::theme::ChartTheme;
///
/// export_multi_chart(
///     Path::new("out/report.png"),
///     1280,
///     800,
///     ExportFormat::Png,
///     &tile_inputs,
///     (2, 2),
///     16,
///     16,
///     ChartTheme::light(),
/// )?;
/// ```
#[allow(clippy::too_many_arguments)]
#[tracing::instrument(skip(tiles), fields(path = %path.display(), width, height, ?format), err)]
pub(crate) fn export_multi_chart(
    path: &Path,
    width: u32,
    height: u32,
    format: ExportFormat,
    tiles: &[ExportTileInput<'_>],
    grid_dims: (usize, usize),
    space_x: u32,
    space_y: u32,
    theme: ChartTheme,
) -> io::Result<()> {
    // Fail fast on degenerate canvas dimensions before touching the filesystem or backends.
    if width == 0 || height == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("export dimensions must be non-zero, got {width}x{height}"),
        ));
    }

    // Create missing parent directories only when a non-empty directory prefix exists
    // (relative bare filenames such as "chart.svg" have `parent() == Some("")`).
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }

    match format {
        ExportFormat::Svg => {
            let area = SVGBackend::new(path, (width, height)).into_drawing_area();
            render_grid_to_area(&area, tiles, grid_dims, space_x, space_y, theme, 0.0);
            area.present()
                .map_err(|err| io::Error::other(err.to_string()))?;
        }
        ExportFormat::Png => {
            let area = BitMapBackend::new(path, (width, height)).into_drawing_area();
            render_grid_to_area(&area, tiles, grid_dims, space_x, space_y, theme, 0.0);
            area.present()
                .map_err(|err| io::Error::other(err.to_string()))?;
        }
        ExportFormat::Gif => {
            // Single-frame GIF: pass a nominal 100 ms delay; only one frame is presented.
            let backend = BitMapBackend::gif(path, (width, height), 100)
                .map_err(|err| io::Error::other(err.to_string()))?;
            let area = backend.into_drawing_area();
            render_grid_to_area(&area, tiles, grid_dims, space_x, space_y, theme, 0.0);
            area.present()
                .map_err(|err| io::Error::other(err.to_string()))?;
        }
        ExportFormat::AnimatedGif {
            frames,
            frame_delay_ms,
        } => {
            // Clamp frame count and frame delay so neither division by zero nor ultra-fast
            // 0 ms GIF timers (which browsers clamp inconsistently) can be produced.
            let frame_count = frames.max(1);
            let delay = frame_delay_ms.max(10);
            let backend = BitMapBackend::gif(path, (width, height), delay)
                .map_err(|err| io::Error::other(err.to_string()))?;
            let area = backend.into_drawing_area();
            for frame_idx in 0..frame_count {
                // Step `0..frame_count` uniformly over `[0, TAU)` so frame N wraps cleanly back
                // to frame 0 without duplicating the `0` / `2π` angle at the loop seam.
                let yaw_offset = TAU * f64::from(frame_idx) / f64::from(frame_count);
                render_grid_to_area(&area, tiles, grid_dims, space_x, space_y, theme, yaw_offset);
                area.present()
                    .map_err(|err| io::Error::other(err.to_string()))?;
            }
        }
    }

    Ok(())
}

/// Renders every tile in `tiles` into a `plotters` `DrawingArea` divided by `grid_dims`.
///
/// Separates the grid layout pass from file/backend setup so both single-frame exporters
/// ([`ExportFormat::Svg`], [`ExportFormat::Png`], [`ExportFormat::Gif`]) and multi-frame
/// animation loops ([`ExportFormat::AnimatedGif`]) share identical cell geometry.
///
/// # Arguments
///
/// - `area` — Root `DrawingArea` backed by either `SVGBackend` or `BitMapBackend`.
/// - `tiles` — Tiles to lay out row-by-row inside `area`.
/// - `grid_dims` — `(rows, cols)` cell counts (clamped to `>= 1`).
/// - `space_x`, `space_y` — Total horizontal/vertical gutter per cell in pixels (split equally on
///   both sides as cell margins).
/// - `theme` — Shared [`ChartTheme`] for background fills and child charts.
/// - `yaw_offset` — Additional camera yaw rotation in radians applied to every 3D chart tile.
///
/// # Example
///
/// ```ignore
/// let root = SVGBackend::new(path, (800, 600)).into_drawing_area();
/// render_grid_to_area(&root, &tiles, (1, 2), 16, 16, ChartTheme::light(), 0.0);
/// ```
fn render_grid_to_area<DB: DrawingBackend>(
    area: &DrawingArea<DB, Shift>,
    tiles: &[ExportTileInput<'_>],
    grid_dims: (usize, usize),
    space_x: u32,
    space_y: u32,
    theme: ChartTheme,
    yaw_offset: f64,
) {
    // Transparent themes (`background_rgb() == None`) fall back to an opaque white canvas so
    // raster/SVG exports never suffer from uninitialized pixels or black-on-black terminal previews.
    let page_bg = theme.background_rgb().unwrap_or(WHITE);
    if let Err(err) = area.fill(&page_bg) {
        tracing::warn!(?err, "failed to fill export background");
    }

    if tiles.is_empty() {
        return;
    }

    let (rows, cols) = (grid_dims.0.max(1), grid_dims.1.max(1));
    let areas = area.split_evenly((rows, cols));
    let pad_x = space_x / 2;
    let pad_y = space_y / 2;

    // `zip` stops naturally after `tiles.len()` even when `rows * cols > tiles.len()`, leaving
    // trailing empty grid cells cleanly filled with `page_bg`.
    for (tile, cell) in tiles.iter().zip(areas.iter()) {
        let sub = cell.margin(pad_y, pad_y, pad_x, pad_x);
        let (tw, th) = sub.dim_in_pixel();
        // Skip sub-20px degenerate cells where axes and fonts cannot be placed safely by plotters.
        if tw < 20 || th < 20 {
            continue;
        }

        match tile.item {
            GridItem::Chart(chart) => {
                // Draw native rotated -90° Y-axis label because static exports have no iced overlay.
                draw_single_chart_with_options(chart, tile.view_2d, &sub, &theme, true);
            }
            GridItem::Chart3D(chart) => {
                let mut cam = tile.camera_3d.unwrap_or(Camera3DView {
                    pitch: chart.pitch,
                    yaw: chart.yaw,
                    base_scale: chart.scale,
                    zoom: 1.0,
                    pan: (0.0, 0.0, 0.0),
                });
                cam.yaw = (cam.yaw + yaw_offset).rem_euclid(TAU);
                draw_single_chart_3d(chart, cam, &sub, &theme);
            }
            GridItem::Image(img) => {
                draw_image_tile(&sub, img, &theme);
            }
        }
    }
}

/// Renders a [`RawImage`] tile with optional title caption into `area`, preserving aspect ratio.
///
/// Scales the source bitmap uniformly into the available cell area (centered with letterbox margins)
/// and samples at most `200 × 200` rectangular cells so high-resolution images remain fast to
/// emit and lightweight in SVG exports.
///
/// # Arguments
///
/// - `area` — Padded tile `DrawingArea` to paint into.
/// - `img` — Source RGB8 image buffer and optional title string.
/// - `theme` — Theme providing optional tile background and title text color.
///
/// # Example
///
/// ```ignore
/// let root = BitMapBackend::new(path, (640, 480)).into_drawing_area();
/// draw_image_tile(&root, &raw_image, &ChartTheme::dark());
/// ```
fn draw_image_tile<DB: DrawingBackend>(
    area: &DrawingArea<DB, Shift>,
    img: &RawImage,
    theme: &ChartTheme,
) {
    if let Some(bg) = theme.background_rgb()
        && let Err(err) = area.fill(&bg)
    {
        tracing::warn!(?err, "failed to fill exported image tile background");
    }

    let (w, h) = area.dim_in_pixel();
    let fg = theme.foreground_rgb();
    // Reserve a 24 px top banner whenever a caption is present; otherwise use the full tile height.
    let title_h = if img.title.is_empty() {
        0
    } else {
        let style = ("sans-serif", 16)
            .into_font()
            .color(&fg)
            .into_text_style(area);
        let pos = ((w / 2) as i32, 6);
        if let Err(err) = area.draw(&Text::new(img.title.as_str(), pos, style)) {
            tracing::warn!(?err, "failed to draw exported image title");
        }
        24_u32
    };

    // Leave a 4 px safety border around all sides (8 px total width, 8 px + title height vertically).
    let avail_w = w.saturating_sub(8);
    let avail_h = h.saturating_sub(title_h + 8);
    if avail_w == 0 || avail_h == 0 || img.width() == 0 || img.height() == 0 {
        return;
    }

    // Fit uniformly within (avail_w, avail_h) and center the drawn rectangle inside the cell.
    let scale_x = f64::from(avail_w) / f64::from(img.width());
    let scale_y = f64::from(avail_h) / f64::from(img.height());
    let scale = scale_x.min(scale_y);
    let draw_w = ((f64::from(img.width()) * scale).round() as u32).max(1);
    let draw_h = ((f64::from(img.height()) * scale).round() as u32).max(1);
    let off_x = ((w - draw_w) / 2) as i32;
    let off_y = (title_h + (avail_h.saturating_sub(draw_h)) / 2) as i32;

    // Cap SVG/bitmap grid cells to <= 200x200 samples so vector exports stay fast and compact.
    let grid_w = draw_w.min(img.width()).min(200);
    let grid_h = draw_h.min(img.height()).min(200);
    let src_w = img.width() as usize;
    let src_h = img.height() as usize;

    for gy in 0..grid_h {
        let sy = ((gy as usize * src_h) / grid_h as usize).min(src_h - 1);
        let py0 = off_y + ((gy * draw_h) / grid_h) as i32;
        let py1 = off_y + (((gy + 1) * draw_h) / grid_h) as i32;
        // Guarantee at least a 1 px extent so integer truncation cannot create hairline gaps.
        let py1 = py1.max(py0 + 1);
        for gx in 0..grid_w {
            let sx = ((gx as usize * src_w) / grid_w as usize).min(src_w - 1);
            let Some([r, g, b]) = img.pixel_rgb(sx, sy) else {
                continue;
            };
            let color = RGBColor(r, g, b);
            let px0 = off_x + ((gx * draw_w) / grid_w) as i32;
            let px1 = off_x + (((gx + 1) * draw_w) / grid_w) as i32;
            let px1 = px1.max(px0 + 1);
            if let Err(err) = area.draw(&Rectangle::new([(px0, py0), (px1, py1)], color.filled()))
            {
                // Abort the remaining cell loop on the first backend failure to avoid log spam.
                tracing::warn!(?err, "failed to draw exported image cell");
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{
        Chart3D, ColorMap, Heatmap2D, LegendPosition, PointData, Series, SeriesStyle, SingleChart,
        Surface3D, TickFormat,
    };

    /// Builds a mixed 2D/3D sample dashboard (histogram, error bars, 2D heatmap with colorbar,
    /// legend, and 3D surface with colorbar) for export smoke tests.
    fn sample_export_items() -> Vec<GridItem> {
        let c2 = SingleChart::new("Export 2D")
            .with_heatmap(
                Heatmap2D::from_fn((0.0, 4.0), (0.0, 3.0), 8, 6, |x, y| x + y)
                    .with_colormap(ColorMap::Cividis)
                    .with_contours(3),
            )
            .add_series(Series::histogram("Dist", &[1.0, 1.5, 2.2, 2.8, 3.5], 3, None))
            .add_series(
                Series::new(
                    "Points",
                    SeriesStyle::Scatter {
                        radius: 3,
                        filled: true,
                        color: None,
                    },
                )
                .with_points([PointData::new(2.0, 1.5).with_y_err(0.5)]),
            )
            .with_legend_position(LegendPosition::UpperLeft)
            .x_label("X")
            .y_label("Y")
            .z_label("Z")
            .with_z_tick_format(TickFormat::fixed(1));

        let c3 = Chart3D::new("Export 3D")
            .add_surface(
                Surface3D::from_fn("z", (-1.0, 1.0), (-1.0, 1.0), 5, 5, |x, y| x * x + y * y)
                    .with_colormap(ColorMap::Viridis),
            )
            .labels("X", "Y", "Height")
            .with_colorbar(true)
            .with_legend_position(LegendPosition::Hidden);

        vec![GridItem::from(c2), GridItem::from(c3)]
    }

    /// Verifies that SVG, PNG, static GIF, and animated GIF files are produced with valid headers,
    /// and that zero-dimension exports fail cleanly.
    #[test]
    fn export_writes_valid_svg_png_gif_and_animated_gif_files() {
        let items = sample_export_items();
        let inputs: Vec<ExportTileInput<'_>> = items
            .iter()
            .map(|item| ExportTileInput {
                item,
                view_2d: View2DTransform::default(),
                camera_3d: match item {
                    GridItem::Chart3D(c) => Some(Camera3DView {
                        pitch: c.pitch,
                        yaw: c.yaw,
                        base_scale: c.scale,
                        zoom: 1.0,
                        pan: (0.0, 0.0, 0.0),
                    }),
                    _ => None,
                },
            })
            .collect();

        let pid = std::process::id();
        let dir = std::env::temp_dir();

        // 1. SVG
        let svg_path = dir.join(format!("cartesius_export_{pid}.svg"));
        export_multi_chart(
            &svg_path,
            640,
            400,
            ExportFormat::Svg,
            &inputs,
            (2, 1),
            12,
            12,
            ChartTheme::light(),
        )
        .expect("svg export");
        let svg_text = fs::read_to_string(&svg_path).expect("read svg");
        let _ = fs::remove_file(&svg_path);
        assert!(svg_text.contains("<svg"));

        // 2. PNG
        let png_path = dir.join(format!("cartesius_export_{pid}.png"));
        export_multi_chart(
            &png_path,
            640,
            400,
            ExportFormat::Png,
            &inputs,
            (2, 1),
            12,
            12,
            ChartTheme::dark(),
        )
        .expect("png export");
        let png_bytes = fs::read(&png_path).expect("read png");
        let _ = fs::remove_file(&png_path);
        assert!(png_bytes.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 3. Static GIF
        let gif_path = dir.join(format!("cartesius_export_{pid}_static.gif"));
        export_multi_chart(
            &gif_path,
            320,
            240,
            ExportFormat::Gif,
            &inputs,
            (2, 1),
            10,
            10,
            ChartTheme::light(),
        )
        .expect("gif export");
        let gif_bytes = fs::read(&gif_path).expect("read gif");
        let _ = fs::remove_file(&gif_path);
        assert!(gif_bytes.starts_with(b"GIF89a"));

        // 4. Animated 3D GIF
        let anim_path = dir.join(format!("cartesius_export_{pid}_anim.gif"));
        export_multi_chart(
            &anim_path,
            320,
            240,
            ExportFormat::AnimatedGif {
                frames: 4,
                frame_delay_ms: 50,
            },
            &inputs,
            (2, 1),
            10,
            10,
            ChartTheme::light(),
        )
        .expect("animated gif export");
        let anim_bytes = fs::read(&anim_path).expect("read anim gif");
        let _ = fs::remove_file(&anim_path);
        assert!(anim_bytes.starts_with(b"GIF89a"));
        assert!(anim_bytes.len() > gif_bytes.len());

        // 5. Reject 0x0 dimensions
        let bad_path = dir.join(format!("cartesius_export_{pid}_bad.svg"));
        assert!(
            export_multi_chart(
                &bad_path,
                0,
                100,
                ExportFormat::Svg,
                &inputs,
                (1, 2),
                10,
                10,
                ChartTheme::light()
            )
            .is_err()
        );
    }
}
