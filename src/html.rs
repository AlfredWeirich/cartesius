//! Self-contained interactive HTML/SVG export and non-blocking browser launcher.
//!
//! Renders an entire [`crate::MultiChart`] grid (2D charts, interactive 3D charts, and raw RGB8
//! images) into a single standalone HTML5 document with **zero external CDN or network
//! dependencies**:
//!
//! - **2D chart tiles ([`SingleChart`]):** Rendered as crisp vector `<svg>` elements via
//!   `plotters::prelude::SVGBackend` (including native −90° rotated Y-axis labels, logarithmic
//!   axes, and clipped vertical error bars), paired with a lightweight inline vanilla-JS overlay
//!   providing hover crosshairs, nearest-point snapping, `y ± σ` tooltips, and synchronized
//!   `linked_x_group` crosshairs.
//! - **3D chart tiles ([`Chart3D`]):** Rendered onto an interactive HTML5 `<canvas>` implementing
//!   orthographic `pitch`/`yaw` projection, 3D box clipping, back-to-front painter's depth sorting,
//!   left-drag rotation, right/`Shift`-drag panning, scroll-wheel zoom, and double-click reset.
//! - **Image tiles ([`RawImage`]):** Embedded as Base64-encoded RGB8 byte buffers and decoded losslessly
//!   onto an HTML5 `<canvas>` without requiring any external image-codec crate.

use std::fmt::Write as _;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use plotters::prelude::{IntoDrawingArea, SVGBackend};

use crate::layout::{
    View2DTransform, bounds_for_chart_3d, infer_bar_width, resolve_2d_bounds_dual_with_view,
    trace_heatmap_contours,
};
use crate::model::{
    Chart3D, ColorMap, GridItem, LegendPosition, RawImage, SeriesStyle, SingleChart, TickFormat,
    TimeFormat, YAxis,
};
use crate::render_2d::{
    colorbar_margin_2d, draw_single_chart_with_options, plot_margins_2d, series_rgb,
};
use crate::render_3d::Camera3DView;
use crate::theme::ChartTheme;

/// Default logical SVG/Canvas width (in viewBox pixels) used for exported chart tiles.
const EXPORT_TILE_W: u32 = 640;
/// Default logical SVG/Canvas height (in viewBox pixels) used for exported chart tiles.
const EXPORT_TILE_H: u32 = 440;

/// Monotonic per-process counter ensuring unique temporary HTML filenames across rapid calls.
static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// Export snapshot of a single grid tile paired with its current interactive 2D/3D view state.
pub(crate) struct HtmlTileInput<'a> {
    /// Underlying chart or image item.
    pub item: &'a GridItem,
    /// Active 2D pan/zoom transform (used for 2D charts).
    pub view_2d: View2DTransform,
    /// Optional active 3D camera parameters (used for 3D charts).
    pub camera_3d: Option<Camera3DView>,
}

/// Renders a slice of [`HtmlTileInput`] items into a complete, standalone, interactive HTML5 string.
#[must_use]
pub(crate) fn render_multi_chart_html(
    title: &str,
    tiles: &[HtmlTileInput<'_>],
    grid_dims: (usize, usize),
    space_x: u32,
    space_y: u32,
    theme: ChartTheme,
) -> String {
    let cols = grid_dims.1.max(1);
    let page_bg = theme.background.unwrap_or([245, 247, 250]);
    let tile_bg = theme.background.unwrap_or([255, 255, 255]);
    let [fr, fg, fb] = theme.foreground;
    let [lbr, lbg, lbb] = theme.legend_background;
    let [lrr, lrg, lrb] = theme.legend_border;
    let [gr, gg, gb] = theme.grid;
    let grid_alpha = theme.grid_alpha.clamp(0.0, 1.0);
    let legend_bg_alpha = theme.legend_background_alpha.clamp(0.0, 1.0);
    let legend_border_alpha = theme.legend_border_alpha.clamp(0.0, 1.0);

    let mut tiles_html = String::new();
    let mut meta_2d_json = String::from("[");
    let mut meta_3d_json = String::from("[");
    let mut images_json = String::from("[");

    let mut count_2d = 0usize;
    let mut count_3d = 0usize;
    let mut count_img = 0usize;

    for tile in tiles {
        match tile.item {
            GridItem::Chart(chart) => {
                if count_2d > 0 {
                    meta_2d_json.push(',');
                }
                let idx_2d = count_2d;
                count_2d += 1;

                let svg = render_2d_svg(chart, tile.view_2d, &theme);
                append_2d_metadata_json(&mut meta_2d_json, chart, tile.view_2d, &theme);

                let _ = write!(
                    tiles_html,
                    r#"<div class="tile tile-2d" data-idx2d="{idx_2d}">
  <div class="svg-wrap">
    <div class="svg-host">{svg}</div>
    <svg class="overlay-2d" viewBox="0 0 {EXPORT_TILE_W} {EXPORT_TILE_H}" preserveAspectRatio="xMidYMid meet">
      <rect class="box-zoom" x="0" y="0" width="0" height="0" visibility="hidden"/>
      <line class="ch-v" x1="0" y1="0" x2="0" y2="0" visibility="hidden"/>
      <line class="ch-h" x1="0" y1="0" x2="0" y2="0" visibility="hidden"/>
      <circle class="snap-halo" cx="0" cy="0" r="6.5" visibility="hidden"/>
      <circle class="snap-dot" cx="0" cy="0" r="4.5" visibility="hidden"/>
    </svg>
    <div class="tooltip" hidden></div>
  </div>
</div>
"#
                );
            }
            GridItem::Chart3D(chart) => {
                if count_3d > 0 {
                    meta_3d_json.push(',');
                }
                let idx_3d = count_3d;
                count_3d += 1;

                let cam = tile.camera_3d.unwrap_or(Camera3DView {
                    pitch: chart.pitch,
                    yaw: chart.yaw,
                    base_scale: chart.scale,
                    zoom: 1.0,
                    pan: (0.0, 0.0, 0.0),
                });
                append_3d_metadata_json(&mut meta_3d_json, chart, cam);

                let _ = write!(
                    tiles_html,
                    r#"<div class="tile tile-3d">
  <canvas class="canvas-3d" data-idx3d="{idx_3d}" width="{EXPORT_TILE_W}" height="{EXPORT_TILE_H}"></canvas>
</div>
"#
                );
            }
            GridItem::Image(img) => {
                if count_img > 0 {
                    images_json.push(',');
                }
                let idx_img = count_img;
                count_img += 1;

                append_image_json(&mut images_json, img);
                let caption_html = if img.title.is_empty() {
                    String::new()
                } else {
                    format!(r#"<div class="img-title">{}</div>"#, escape_html(&img.title))
                };

                let _ = write!(
                    tiles_html,
                    r#"<div class="tile tile-img">
  {caption_html}
  <canvas class="canvas-img" data-idximg="{idx_img}" width="{}" height="{}"></canvas>
</div>
"#,
                    img.width(),
                    img.height()
                );
            }
        }
    }

    meta_2d_json.push(']');
    meta_3d_json.push(']');
    images_json.push(']');

    if tiles.is_empty() {
        tiles_html.push_str(r#"<div class="empty-grid">Empty MultiChart</div>"#);
    }

    let escaped_title = escape_html(title);

    format!(
        r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escaped_title}</title>
<style>
  :root {{
    --page-bg: rgb({}, {}, {});
    --tile-bg: rgb({}, {}, {});
    --fg: rgb({fr}, {fg}, {fb});
    --fg-muted: rgba({fr}, {fg}, {fb}, 0.45);
    --grid-stroke: rgba({gr}, {gg}, {gb}, {grid_alpha:.3});
    --legend-bg: rgba({lbr}, {lbg}, {lbb}, {legend_bg_alpha:.3});
    --legend-border: rgba({lrr}, {lrg}, {lrb}, {legend_border_alpha:.3});
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 14px;
    background: var(--page-bg);
    color: var(--fg);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }}
  header {{
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    margin-bottom: 10px;
    padding: 0 4px;
  }}
  header h1 {{
    margin: 0;
    font-size: 16px;
    font-weight: 600;
  }}
  header .hint {{
    font-size: 12px;
    opacity: 0.72;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat({cols}, minmax(0, 1fr));
    gap: {space_y}px {space_x}px;
    align-items: stretch;
  }}
  .tile {{
    background: var(--tile-bg);
    border: 1px solid var(--legend-border);
    border-radius: 6px;
    overflow: hidden;
    position: relative;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }}
  .svg-wrap {{
    position: relative;
    width: 100%;
    user-select: none;
  }}
  .svg-host > svg {{
    width: 100%;
    height: auto;
    display: block;
  }}
  .overlay-2d {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    cursor: grab;
  }}
  .box-zoom {{
    fill: rgba(30, 136, 229, 0.16);
    stroke: rgba(30, 136, 229, 0.85);
    stroke-width: 1.5;
    pointer-events: none;
  }}
  .ch-v, .ch-h {{
    stroke: var(--fg-muted);
    stroke-width: 1;
    pointer-events: none;
  }}
  .snap-halo {{
    fill: rgb({lbr}, {lbg}, {lbb});
    pointer-events: none;
  }}
  .snap-dot {{
    pointer-events: none;
  }}
  .tooltip {{
    position: absolute;
    pointer-events: none;
    background: var(--legend-bg);
    border: 1px solid var(--legend-border);
    color: var(--fg);
    font-size: 12px;
    line-height: 1.35;
    padding: 4px 8px;
    border-radius: 4px;
    white-space: nowrap;
    z-index: 10;
  }}
  .tooltip .tt-series {{
    font-weight: 600;
  }}
  .canvas-3d {{
    width: 100%;
    height: auto;
    display: block;
    cursor: grab;
  }}
  .canvas-3d:active {{
    cursor: grabbing;
  }}
  .tile-img {{
    align-items: center;
    padding: 6px;
  }}
  .img-title {{
    font-size: 15px;
    font-weight: 500;
    margin-bottom: 4px;
  }}
  .canvas-img {{
    max-width: 100%;
    height: auto;
    image-rendering: pixelated;
  }}
</style>
</head>
<body>
<header>
  <h1>{escaped_title}</h1>
  <span class="hint">2D: Drag pan, Cmd/Ctrl+Drag box zoom, Wheel zoom (Shift=X, Alt=Y), Double-click reset, Hover y &plusmn; &sigma; &bull; 3D: Drag rotate, Right/Shift-drag pan, Wheel zoom</span>
</header>
<main class="grid">
{tiles_html}</main>
<script>
(() => {{
  const THEME = {{
    fg: "rgb({fr}, {fg}, {fb})",
    grid: "rgba({gr}, {gg}, {gb}, {grid_alpha:.3})",
    legendBg: "rgba({lbr}, {lbg}, {lbb}, {legend_bg_alpha:.3})",
    legendBorder: "rgba({lrr}, {lrg}, {lrb}, {legend_border_alpha:.3})"
  }};
  const META_2D = {meta_2d_json};
  const META_3D = {meta_3d_json};
  const IMAGES = {images_json};
  {JS_RUNTIME}
}})();
</script>
</body>
</html>
"#,
        page_bg[0], page_bg[1], page_bg[2], tile_bg[0], tile_bg[1], tile_bg[2]
    )
}

/// Writes `html` to `path`, creating parent directories if needed.
#[tracing::instrument(skip(html), fields(path = %path.as_ref().display()), err)]
pub(crate) fn write_html_file(path: impl AsRef<Path>, html: &str) -> io::Result<()> {
    let path = path.as_ref();
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    fs::write(path, html.as_bytes())
}

/// Writes `html` into a unique temporary `.html` file and launches it non-blockingly in the OS
/// default web browser (`open` on macOS, `xdg-open` on Unix, `cmd /C start` on Windows).
#[tracing::instrument(skip(html), err)]
pub(crate) fn open_html_in_browser(html: &str) -> io::Result<PathBuf> {
    let pid = std::process::id();
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("cartesius_{pid}_{seq}.html"));
    write_html_file(&path, html)?;
    spawn_system_browser(&path)?;
    Ok(path)
}

/// Spawns the platform-native browser opener without waiting for the browser process to exit.
fn spawn_system_browser(path: &Path) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        Command::new("open").arg(path).spawn().map(|_| ())
    }
    #[cfg(target_os = "windows")]
    {
        Command::new("cmd")
            .args(["/C", "start", ""])
            .arg(path)
            .spawn()
            .map(|_| ())
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        Command::new("xdg-open").arg(path).spawn().map(|_| ())
    }
}

/// Renders a [`SingleChart`] into an inline `<svg>` string using `plotters`' [`SVGBackend`].
fn render_2d_svg(chart: &SingleChart, view: View2DTransform, theme: &ChartTheme) -> String {
    let mut svg = String::new();
    {
        let area = SVGBackend::with_string(&mut svg, (EXPORT_TILE_W, EXPORT_TILE_H))
            .into_drawing_area();
        draw_single_chart_with_options(chart, view, &area, theme, true);
        if let Err(err) = area.present() {
            tracing::warn!(?err, "failed to finalize 2D SVG chart output");
        }
    }
    svg
}

/// Serializes [`LegendPosition`] to a compact JS tag (`"ul"`, `"ur"`, `"ll"`, `"lr"`, `"hidden"`).
fn legend_pos_code(pos: LegendPosition) -> &'static str {
    match pos {
        LegendPosition::UpperLeft => "ul",
        LegendPosition::UpperRight => "ur",
        LegendPosition::LowerLeft => "ll",
        LegendPosition::LowerRight => "lr",
        LegendPosition::Hidden => "hidden",
    }
}

/// Serializes [`TickFormat`] to a compact JSON descriptor consumed by `JS_RUNTIME`.
///
/// [`TickFormat::Custom`] closures serialize as `"auto"` because arbitrary Rust closures cannot
/// run in browser JavaScript (initial static SVG output still renders the Rust closure result).
fn append_tick_format_json(out: &mut String, fmt: &TickFormat) {
    match fmt {
        TickFormat::Auto | TickFormat::Custom(_) => out.push_str(r#"{"k":"auto"}"#),
        TickFormat::Fixed(d) => {
            let _ = write!(out, r#"{{"k":"fix","d":{}}}"#, (*d).min(12));
        }
        TickFormat::Scientific(d) => {
            let _ = write!(out, r#"{{"k":"sci","d":{}}}"#, (*d).min(12));
        }
        TickFormat::Unit { decimals, suffix } => {
            let d_json = match decimals {
                Some(d) => (*d).min(12).to_string(),
                None => "null".to_owned(),
            };
            let _ = write!(
                out,
                r#"{{"k":"unit","d":{d_json},"s":"{}"}}"#,
                escape_json_str(suffix)
            );
        }
        TickFormat::Si { decimals, unit } => {
            let _ = write!(
                out,
                r#"{{"k":"si","d":{},"u":"{}"}}"#,
                (*decimals).min(12),
                escape_json_str(unit)
            );
        }
        TickFormat::Percent { decimals } => {
            let _ = write!(out, r#"{{"k":"pct","d":{}}}"#, (*decimals).min(12));
        }
        TickFormat::Time(TimeFormat::MinutesSeconds) => out.push_str(r#"{"k":"tms"}"#),
        TickFormat::Time(TimeFormat::HoursMinutesSeconds) => out.push_str(r#"{"k":"thms"}"#),
        TickFormat::Time(TimeFormat::UnixOffset {
            base_unix_secs,
            show_date,
        }) => {
            let _ = write!(
                out,
                r#"{{"k":"tunix","b":{base_unix_secs},"dt":{show_date}}}"#
            );
        }
    }
}

/// Appends JSON array of `#rrggbb` hex stops for `colormap`.
fn append_colormap_stops_json(out: &mut String, colormap: ColorMap) {
    out.push('[');
    for (i, &[r, g, b]) in colormap.stops().iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"#{r:02x}{g:02x}{b:02x}\"");
    }
    out.push(']');
}

/// Appends full JSON scene & metadata for a 2D chart tile so the browser runtime can support
/// interactive drag-panning, cursor-centered wheel zooming, `Cmd`/`Ctrl` box-zooming, double-click
/// reset, `linked_x_group` synchronization, dual Y axes, 2D heatmaps with colorbars, formatted
/// ticks, and nearest-point / `(x, y, z)` tooltips.
fn append_2d_metadata_json(
    out: &mut String,
    chart: &SingleChart,
    view: View2DTransform,
    theme: &ChartTheme,
) {
    let margins = plot_margins_2d(chart);
    let cb_w = colorbar_margin_2d(chart);
    let right_pad = if chart.has_secondary_y() || chart.has_colorbar() {
        margins.right
    } else {
        10_u32
    };
    let plot_x0 = margins.left as f32;
    let plot_y0 = margins.top as f32;
    let plot_w = (EXPORT_TILE_W.saturating_sub(margins.left + right_pad)).max(1) as f32;
    let plot_h = (EXPORT_TILE_H.saturating_sub(margins.top + margins.bottom)).max(1) as f32;
    let (x_range, y_range, y2_range_opt) = resolve_2d_bounds_dual_with_view(chart, view);

    let y2_json = match y2_range_opt {
        Some((lo, hi)) => format!("[{},{}]", json_f32(lo), json_f32(hi)),
        None => "null".to_owned(),
    };
    let group_json = match chart.linked_x_group() {
        Some(g) => format!("\"{}\"", escape_json_str(g)),
        None => "null".to_owned(),
    };
    let legend_pos = legend_pos_code(chart.legend_position());
    let has_custom_fmt = matches!(chart.x_tick_format(), TickFormat::Custom(_))
        || matches!(chart.y_tick_format(), TickFormat::Custom(_))
        || matches!(chart.y2_tick_format(), TickFormat::Custom(_))
        || (chart.has_colorbar() && matches!(chart.z_tick_format(), TickFormat::Custom(_)));
    let x_labels_json = match chart.x_labels() {
        Some(n) => n.to_string(),
        None => "null".to_owned(),
    };
    let y_labels_json = match chart.y_labels() {
        Some(n) => n.to_string(),
        None => "null".to_owned(),
    };

    let _ = write!(
        out,
        r#"{{"title":"{}","xl":"{}","yl":"{}","y2l":"{}","zl":"{}","cbW":{cb_w},"rect":[{plot_x0},{plot_y0},{plot_w},{plot_h}],"xr":[{},{}],"yr":[{},{}],"y2r":{y2_json},"logX":{},"logY":{},"logY2":{},"crosshair":{},"grid":{},"xLabels":{x_labels_json},"yLabels":{y_labels_json},"legendPos":"{legend_pos}","hasCustomFmt":{has_custom_fmt},"group":{group_json},"xf":"#,
        escape_json_str(&chart.title),
        escape_json_str(chart.x_axis_label.as_deref().unwrap_or("")),
        escape_json_str(chart.y_axis_label.as_deref().unwrap_or("")),
        escape_json_str(chart.y2_axis_label().unwrap_or("")),
        escape_json_str(chart.z_axis_label().unwrap_or("")),
        json_f32(x_range.0),
        json_f32(x_range.1),
        json_f32(y_range.0),
        json_f32(y_range.1),
        chart.log_x(),
        chart.log_y(),
        chart.log_y2(),
        chart.crosshair(),
        chart.grid(),
    );
    append_tick_format_json(out, chart.x_tick_format());
    out.push_str(r#","yf":"#);
    append_tick_format_json(out, chart.y_tick_format());
    out.push_str(r#","y2f":"#);
    append_tick_format_json(out, chart.y2_tick_format());
    out.push_str(r#","zf":"#);
    append_tick_format_json(out, chart.z_tick_format());
    out.push_str(r#","hm":"#);
    if let Some(hm) = chart.heatmap().filter(|h| !h.is_empty())
        && let Some((tex_w, tex_h, rgba)) = hm.to_rgba_texture_bytes(512)
    {
        let (hx0, hx1) = hm.x_range();
        let (hy0, hy1) = hm.y_range();
        let (zlo, zhi) = hm.resolved_z_range();
        let rgba_b64 = encode_base64(rgba.as_ref());

        // Downsample scalar z grid to <= 256x256 LE f32 bytes for compact exact hover tooltips.
        let znx = hm.nx().min(256);
        let zny = hm.ny().min(256);
        let mut z_bytes = Vec::with_capacity(znx * zny * 4);
        let zs = hm.z_values();
        for oy in 0..zny {
            let iy = ((oy * hm.ny()) / zny).min(hm.ny() - 1);
            for ox in 0..znx {
                let ix = ((ox * hm.nx()) / znx).min(hm.nx() - 1);
                z_bytes.extend_from_slice(&zs[iy * hm.nx() + ix].to_le_bytes());
            }
        }
        let z_b64 = encode_base64(&z_bytes);
        let [cr, cg, cb_col] = hm.contour_color().unwrap_or(theme.foreground);
        let contours =
            trace_heatmap_contours(hm, (hx0, hx1, hy0, hy1), chart.log_x(), chart.log_y());

        let _ = write!(
            out,
            r##"{{"label":"{}","xr":[{},{}],"yr":[{},{}],"zr":[{},{}],"tw":{tex_w},"th":{tex_h},"rgba":"{rgba_b64}","znx":{znx},"zny":{zny},"zF32":"{z_b64}","interp":{},"logZ":{},"cb":{},"cbTicks":{},"cColor":"rgba({cr},{cg},{cb_col},{:.3})","stops":"##,
            escape_json_str(&hm.label),
            json_f32(hx0),
            json_f32(hx1),
            json_f32(hy0),
            json_f32(hy1),
            json_f32(zlo),
            json_f32(zhi),
            hm.interpolate(),
            hm.log_z(),
            chart.has_colorbar(),
            chart.colorbar().ticks().unwrap_or(6),
            hm.contour_alpha(),
        );
        append_colormap_stops_json(out, hm.colormap());
        out.push_str(r#","contours":["#);
        for (ci, &(a, b)) in contours.iter().enumerate() {
            if ci > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "[{},{},{},{}]",
                json_f32(a.0),
                json_f32(a.1),
                json_f32(b.0),
                json_f32(b.1),
            );
        }
        out.push_str("]}");
    } else {
        out.push_str("null");
    }
    out.push_str(r#","seriesDefs":["#);

    for (k, s) in chart.series.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        let [dr, dg, db] = series_rgb(s.style, k);
        let (kind, size_or_width, filled, bar_w) = match s.style {
            SeriesStyle::Line { width, .. } => ("line", width, true, 0.0_f32),
            SeriesStyle::Scatter { radius, filled, .. } => ("scatter", radius, filled, 0.0_f32),
            SeriesStyle::Bars { .. } => ("bars", 1, true, infer_bar_width(s)),
        };
        let ya = match s.y_axis() {
            YAxis::Primary => 0,
            YAxis::Secondary => 1,
        };
        let _ = write!(
            out,
            r##"{{"label":"{}","kind":"{kind}","size":{size_or_width},"filled":{filled},"barWidth":{},"ya":{ya},"color":"#{dr:02x}{dg:02x}{db:02x}","pts":["##,
            escape_json_str(&s.label),
            json_f32(bar_w),
        );

        let mut first_pt = true;
        for p in s.points() {
            if !first_pt {
                out.push(',');
            }
            first_pt = false;
            if !p.x.is_finite() || !p.y.is_finite() {
                out.push_str("null");
                continue;
            }
            let err_json = match p.y_err.filter(|e| e.is_finite() && *e > 0.0) {
                Some(e) => json_f32(e),
                None => "null".to_owned(),
            };
            let color_json = match p.color {
                Some([r, g, b]) => format!("\"#{r:02x}{g:02x}{b:02x}\""),
                None => "null".to_owned(),
            };
            let radius_json = match p.radius {
                Some(r) => r.to_string(),
                None => "null".to_owned(),
            };
            let _ = write!(
                out,
                "[{},{},{err_json},{color_json},{radius_json}]",
                json_f32(p.x),
                json_f32(p.y),
            );
        }
        out.push_str("]}");
    }
    out.push_str("]}");
}

/// Appends JSON scene data for an interactive 3D `<canvas>` chart tile.
fn append_3d_metadata_json(out: &mut String, chart: &Chart3D, cam: Camera3DView) {
    let base_bounds = bounds_for_chart_3d(chart);
    let ((bx0, bx1), (by0, by1), (bz0, bz1)) = base_bounds;
    let legend_pos = legend_pos_code(chart.legend_position());

    let _ = write!(
        out,
        r#"{{"title":"{}","xl":"{}","yl":"{}","zl":"{}","legendPos":"{legend_pos}","bounds":[[{},{}],[{},{}],[{},{}]],"pitch":{:.6},"yaw":{:.6},"scale":{:.6},"zoom":{:.6},"pan":[{:.6},{:.6},{:.6}],"xf":"#,
        escape_json_str(&chart.title),
        escape_json_str(chart.x_label.as_deref().unwrap_or("")),
        escape_json_str(chart.y_label.as_deref().unwrap_or("")),
        escape_json_str(chart.z_label.as_deref().unwrap_or("")),
        json_f32(bx0),
        json_f32(bx1),
        json_f32(by0),
        json_f32(by1),
        json_f32(bz0),
        json_f32(bz1),
        cam.pitch,
        cam.yaw,
        cam.base_scale,
        cam.zoom,
        cam.pan.0,
        cam.pan.1,
        cam.pan.2,
    );
    append_tick_format_json(out, chart.x_tick_format());
    out.push_str(r#","yf":"#);
    append_tick_format_json(out, chart.y_tick_format());
    out.push_str(r#","zf":"#);
    append_tick_format_json(out, chart.z_tick_format());
    out.push_str(r#","series":["#);

    for (k, s) in chart.series.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        let [dr, dg, db] = series_rgb(s.style, k);

        let (kind, size_or_width, filled) = match s.style {
            SeriesStyle::Line { width, .. } => ("line", width, true),
            SeriesStyle::Scatter { radius, filled, .. } => ("scatter", radius, filled),
            SeriesStyle::Bars { .. } => ("bars", 1, true),
        };

        let _ = write!(
            out,
            r##"{{"label":"{}","kind":"{kind}","size":{size_or_width},"filled":{filled},"color":"#{dr:02x}{dg:02x}{db:02x}","pts":["##,
            escape_json_str(&s.label),
        );

        let mut first = true;
        for p in s.points() {
            if !first {
                out.push(',');
            }
            first = false;
            if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
                out.push_str("null");
                continue;
            }
            let color_override = match p.color {
                Some([r, g, b]) => format!("\"#{r:02x}{g:02x}{b:02x}\""),
                None => "null".to_owned(),
            };
            let radius_override = match p.radius {
                Some(r) => r.to_string(),
                None => "null".to_owned(),
            };
            let _ = write!(
                out,
                "[{},{},{},{color_override},{radius_override}]",
                json_f32(p.x),
                json_f32(p.y),
                json_f32(p.z),
            );
        }
        out.push_str("]}");
    }

    out.push_str(r#"],"surfaces":["#);
    let mut first_surf = true;
    for surface in chart.surfaces() {
        let xs = surface.x_coords();
        let ys = surface.y_coords();
        let zs = surface.z_values();
        let nx = xs.len();
        let ny = ys.len();
        if nx < 2 || ny < 2 || zs.len() < nx * ny {
            continue;
        }
        if !first_surf {
            out.push(',');
        }
        first_surf = false;

        let (z_lo, z_hi) = surface.resolved_z_range();
        let z_span = z_hi - z_lo;
        let [sr, sg, sb] = surface
            .texture()
            .map_or_else(|| surface.colormap().sample(0.65), |t| t.sample_rgb(0.5, 0.5));
        let wireframe = surface.wireframe() && surface.texture().is_none();

        let _ = write!(
            out,
            r##"{{"label":"{}","nx":{nx},"ny":{ny},"wireframe":{wireframe},"alpha":{:.3},"swatch":"#{sr:02x}{sg:02x}{sb:02x}","xs":["##,
            escape_json_str(&surface.label),
            surface.alpha(),
        );
        for (i, &x) in xs.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&json_f32(x));
        }
        out.push_str(r#"],"ys":["#);
        for (i, &y) in ys.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&json_f32(y));
        }
        out.push_str(r#"],"zs":["#);
        for (i, &z) in zs.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            if z.is_finite() {
                out.push_str(&json_f32(z));
            } else {
                out.push_str("null");
            }
        }
        out.push_str(r#"],"colors":["#);
        let mut first_col = true;
        for iy in 0..(ny - 1) {
            for ix in 0..(nx - 1) {
                if !first_col {
                    out.push(',');
                }
                first_col = false;
                let [r, g, b] = if let Some(tex) = surface.texture() {
                    let u = (ix as f32 + 0.5) / (nx - 1) as f32;
                    let v = (iy as f32 + 0.5) / (ny - 1) as f32;
                    tex.sample_rgb(u, v)
                } else {
                    let z00 = zs[iy * nx + ix];
                    let z10 = zs[iy * nx + ix + 1];
                    let z11 = zs[(iy + 1) * nx + ix + 1];
                    let z01 = zs[(iy + 1) * nx + ix];
                    let z_norm = if z00.is_finite()
                        && z10.is_finite()
                        && z11.is_finite()
                        && z01.is_finite()
                        && z_span.abs() > f32::EPSILON
                    {
                        (0.25 * (z00 + z10 + z11 + z01) - z_lo) / z_span
                    } else {
                        0.5
                    };
                    surface.colormap().sample(z_norm)
                };
                let _ = write!(out, "\"#{r:02x}{g:02x}{b:02x}\"");
            }
        }
        out.push_str("]}");
    }
    out.push_str(r#"],"cb":"#);
    if let Some((cmap, (zlo, zhi))) = chart.colorbar_surface_spec() {
        let _ = write!(
            out,
            r#"{{"zr":[{},{}],"label":"{}","ticks":{},"zf":"#,
            json_f32(zlo),
            json_f32(zhi),
            escape_json_str(chart.effective_colorbar_label().unwrap_or("")),
            chart.colorbar().ticks().unwrap_or(6),
        );
        append_tick_format_json(out, chart.effective_colorbar_tick_format());
        out.push_str(r#","stops":"#);
        append_colormap_stops_json(out, cmap);
        out.push('}');
    } else {
        out.push_str("null");
    }
    out.push('}');
}

/// Appends Base64-encoded RGB8 image metadata for a [`RawImage`] tile.
fn append_image_json(out: &mut String, img: &RawImage) {
    let rgb = img.to_rgb_bytes();
    let b64 = encode_base64(rgb.as_ref());
    let _ = write!(
        out,
        r#"{{"w":{},"h":{},"rgb":"{b64}"}}"#,
        img.width(),
        img.height()
    );
}

/// Formats a finite `f32` concisely for JSON output, mapping non-finite values to `0.0`.
fn json_f32(v: f32) -> String {
    if v.is_finite() {
        format!("{v}")
    } else {
        "0".to_owned()
    }
}

/// Escapes special HTML characters (`&`, `<`, `>`, `"`, `'`) in text content and attributes.
pub(crate) fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            other => out.push(other),
        }
    }
    out
}

/// Escapes a string for safe embedding inside a JSON string literal within an HTML `<script>` tag.
///
/// Escapes `<` as `\u003c` so sequences like `</script>` can never prematurely close the script.
pub(crate) fn escape_json_str(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '<' => out.push_str("\\u003c"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            other => out.push(other),
        }
    }
    out
}

/// Minimal RFC 4648 standard Base64 encoder for embedding raw RGB8 image buffers without external
/// crate dependencies.
#[must_use]
pub(crate) fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);

    let (chunks, rem) = bytes.as_chunks::<3>();
    for &[b0, b1, b2] in chunks {
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        out.push(TABLE[(b2 & 0x3f) as usize] as char);
    }

    match *rem {
        [b0] => {
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[((b0 & 0x03) << 4) as usize] as char);
            out.push_str("==");
        }
        [b0, b1] => {
            out.push(TABLE[(b0 >> 2) as usize] as char);
            out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
            out.push(TABLE[((b1 & 0x0f) << 2) as usize] as char);
            out.push('=');
        }
        _ => {}
    }

    out
}

/// Embedded vanilla-JS runtime providing 2D hover crosshairs, nearest-point snapping, `y ± σ`
/// tooltips, `linked_x_group` synchronization, `RawImage` decoding, and interactive 3D `<canvas>`
/// rotation/panning/zooming.
const JS_RUNTIME: &str = r#"
  const LEGEND_FONT_FAMILY = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif';
  const LEGEND_FONT = `11.5px ${LEGEND_FONT_FAMILY}`;
  let _legendMeasureCtx = null;
  const measureLegendText = (text) => {
    if (!_legendMeasureCtx && typeof document !== "undefined") {
      const c = document.createElement("canvas");
      _legendMeasureCtx = c.getContext ? c.getContext("2d") : null;
    }
    if (_legendMeasureCtx) {
      _legendMeasureCtx.font = LEGEND_FONT;
      return _legendMeasureCtx.measureText(text).width;
    }
    return text.length * 8.0;
  };
  const fitLegendText = (text, maxW) => {
    const fullW = measureLegendText(text);
    if (fullW <= maxW) return { text, width: fullW };
    const chars = Array.from(text);
    while (chars.length > 0) {
      chars.pop();
      const cand = chars.join("") + "…";
      const w = measureLegendText(cand);
      if (w <= maxW) return { text: cand, width: w };
    }
    const ellW = Math.min(maxW, measureLegendText("…"));
    return { text: "…", width: ellW };
  };
  const cleanNegZero = (s) => {
    if (s.startsWith("-")) {
      const m = s.slice(1).split(/[eE]/)[0];
      if (m.length > 0 && /^[0.]+$/.test(m)) return s.slice(1);
    }
    return s;
  };
  const fmt = (v) => {
    if (!Number.isFinite(v)) return String(v);
    const a = Math.abs(v);
    if (a >= 10000 || (a > 0 && a < 0.001)) return cleanNegZero(v.toExponential(2).replace("e+", "e"));
    const s = v.toFixed(3).replace(/\.?0+$/, "");
    return s === "-0" ? "0" : s;
  };
  const pad2 = (n) => String(Math.trunc(n)).padStart(2, "0");
  const civilFromDays = (days) => {
    const z = days + 719468;
    const era = Math.trunc((z >= 0 ? z : z - 146096) / 146097);
    const doe = z - era * 146097;
    const yoe = Math.trunc((doe - Math.trunc(doe / 1460) + Math.trunc(doe / 36524) - Math.trunc(doe / 146096)) / 365);
    const y = yoe + era * 400;
    const doy = doe - (365 * yoe + Math.trunc(yoe / 4) - Math.trunc(yoe / 100));
    const mp = Math.trunc((5 * doy + 2) / 153);
    const d = doy - Math.trunc((153 * mp + 2) / 5) + 1;
    const m = mp < 10 ? mp + 3 : mp - 9;
    return [y + (m <= 2 ? 1 : 0), m, d];
  };
  const fmtTick = (v, spec) => {
    if (!Number.isFinite(v)) return String(v);
    if (!spec || spec.k === "auto") return fmt(v);
    switch (spec.k) {
      case "fix":
        return cleanNegZero(v.toFixed(Math.min(12, spec.d || 0)));
      case "sci":
        return cleanNegZero(v.toExponential(Math.min(12, spec.d || 0)).replace("e+", "e"));
      case "unit": {
        const num = spec.d !== null && spec.d !== undefined
          ? cleanNegZero(v.toFixed(Math.min(12, spec.d)))
          : fmt(v);
        return `${num}${spec.s || ""}`;
      }
      case "si": {
        const prefixes = ["y", "z", "a", "f", "p", "n", "µ", "m", "", "k", "M", "G", "T", "P", "E", "Z", "Y"];
        const d = Math.min(12, spec.d || 0);
        const u = spec.u || "";
        const abs = Math.abs(v);
        if (abs === 0) {
          const z = cleanNegZero((0).toFixed(d));
          return u ? `${z} ${u}` : z;
        }
        const exp3 = Math.floor(Math.floor(Math.log10(abs)) / 3);
        if (exp3 >= -8 && exp3 <= 8) {
          const scaled = v / Math.pow(10, exp3 * 3);
          const num = cleanNegZero(scaled.toFixed(d));
          const p = prefixes[exp3 + 8];
          return (p === "" && u === "") ? num : `${num} ${p}${u}`;
        }
        const sci = cleanNegZero(v.toExponential(d).replace("e+", "e"));
        return u ? `${sci} ${u}` : sci;
      }
      case "pct":
        return `${cleanNegZero((v * 100).toFixed(Math.min(12, spec.d || 0)))}%`;
      case "tms": {
        const total = Math.round(v);
        const sign = total < 0 ? "-" : "";
        const a = Math.abs(total);
        return `${sign}${pad2(Math.floor(a / 60))}:${pad2(a % 60)}`;
      }
      case "thms": {
        const total = Math.round(v);
        const sign = total < 0 ? "-" : "";
        const a = Math.abs(total);
        const h = Math.floor(a / 3600), m = Math.floor((a % 3600) / 60), s = a % 60;
        return `${sign}${pad2(h)}:${pad2(m)}:${pad2(s)}`;
      }
      case "tunix": {
        const total = (spec.b || 0) + Math.round(v);
        const days = Math.floor(total / 86400);
        const sod = total - days * 86400;
        const h = Math.floor(sod / 3600), m = Math.floor((sod % 3600) / 60), s = sod % 60;
        const hms = `${pad2(h)}:${pad2(m)}:${pad2(s)}`;
        if (!spec.dt) return hms;
        const [yr, mo, dy] = civilFromDays(days);
        const yrStr = String(yr).padStart(4, "0");
        return `${yrStr}-${pad2(mo)}-${pad2(dy)} ${hms}`;
      }
      default:
        return fmt(v);
    }
  };
  const fmtDelta = (v, spec) => {
    if (spec && (spec.k === "tms" || spec.k === "thms" || spec.k === "tunix")) {
      return `${fmt(v)} s`;
    }
    return fmtTick(v, spec);
  };

  // --- 1. Decode RawImage tiles onto <canvas> ---
  document.querySelectorAll(".canvas-img").forEach((cv) => {
    const m = IMAGES[Number(cv.dataset.idximg)];
    if (!m) return;
    const bin = atob(m.rgb);
    const ctx = cv.getContext("2d");
    const img = ctx.createImageData(m.w, m.h);
    const dst = img.data;
    for (let i = 0, j = 0; i + 2 < bin.length; i += 3, j += 4) {
      dst[j] = bin.charCodeAt(i);
      dst[j + 1] = bin.charCodeAt(i + 1);
      dst[j + 2] = bin.charCodeAt(i + 2);
      dst[j + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  });

  // --- 2. Interactive 2D charts (pan, wheel zoom, box zoom, reset, hover & linked-X) ---
  const SVG_NS = "http://www.w3.org/2000/svg";
  const MIN_2D_ZOOM = 0.1, MAX_2D_ZOOM = 100.0, MAX_2D_PAN = 50.0;
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
  const escXml = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

  const transformAxis2D = (base, pan, zoom, isLog) => {
    if (Math.abs(zoom - 1) < 1e-6 && Math.abs(pan) < 1e-9) return [base[0], base[1]];
    if (isLog) {
      if (base[0] <= 0 || base[1] <= 0) return [base[0], base[1]];
      const u0 = Math.log10(base[0]), u1 = Math.log10(base[1]);
      const span = u1 - u0;
      const center = 0.5 * (u0 + u1) + pan * span;
      const half = 0.5 * span / zoom;
      return [Math.pow(10, clamp(center - half, -37, 38)), Math.pow(10, clamp(center + half, -37, 38))];
    }
    const span = base[1] - base[0];
    const center = 0.5 * (base[0] + base[1]) + pan * span;
    const half = 0.5 * span / zoom;
    return [center - half, center + half];
  };

  const dataToFrac = (v, r, isLog) => {
    if (isLog) {
      if (v <= 0 || r[0] <= 0 || r[1] <= 0) return null;
      const lo = Math.log10(r[0]), hi = Math.log10(r[1]);
      return (Math.log10(v) - lo) / (hi - lo);
    }
    return (v - r[0]) / (r[1] - r[0]);
  };
  const fracToData = (f, r, isLog) => {
    const c = clamp(f, 0, 1);
    if (isLog && r[0] > 0 && r[1] > 0) {
      const lo = Math.log10(r[0]), hi = Math.log10(r[1]);
      return Math.pow(10, lo + c * (hi - lo));
    }
    return r[0] + c * (r[1] - r[0]);
  };

  const computeTicks = (range, isLog, targetCount) => {
    const [lo, hi] = range;
    if (!(hi > lo)) return [];
    if (isLog && lo > 0 && hi > 0) {
      const eMin = Math.max(-37, Math.floor(Math.log10(lo)));
      const eMax = Math.min(38, Math.ceil(Math.log10(hi)));
      const spanDecades = eMax - eMin;
      const bases = spanDecades > 6 ? [1] : [1, 2, 5];
      const out = [];
      for (let e = eMin; e <= eMax; e++) {
        const dec = Math.pow(10, e);
        for (const b of bases) {
          const v = b * dec;
          if (v >= lo && v <= hi) out.push(v);
        }
      }
      return out.length ? out : [lo, hi];
    }
    const rawStep = (hi - lo) / Math.max(2, targetCount);
    const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
    const norm = rawStep / mag;
    const step = (norm <= 1.5 ? 1 : norm <= 3.5 ? 2 : norm <= 7.5 ? 5 : 10) * mag;
    const start = Math.ceil(lo / step) * step;
    const out = [];
    for (let v = start; v <= hi + step * 1e-6 && out.length < 40; v += step) {
      out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    }
    return out;
  };

  const tiles2D = [];

  const syncLinkedXView = (source) => {
    if (!source.m.group) return;
    const visXr = source.visXr();
    for (const t of tiles2D) {
      if (t === source || t.m.group !== source.m.group) continue;
      const base = t.m.xr;
      if (t.m.logX) {
        if (base[0] <= 0 || base[1] <= 0 || visXr[0] <= 0 || visXr[1] <= 0) continue;
        const bLo = Math.log10(base[0]), bHi = Math.log10(base[1]);
        const vLo = Math.log10(visXr[0]), vHi = Math.log10(visXr[1]);
        const bSpan = bHi - bLo, vSpan = vHi - vLo;
        if (bSpan > 1e-12 && vSpan > 1e-12) {
          t.st.zoomX = clamp(bSpan / vSpan, MIN_2D_ZOOM, MAX_2D_ZOOM);
          t.st.panX = clamp((0.5 * (vLo + vHi) - 0.5 * (bLo + bHi)) / bSpan, -MAX_2D_PAN, MAX_2D_PAN);
          t.renderChart();
        }
      } else {
        const bSpan = base[1] - base[0], vSpan = visXr[1] - visXr[0];
        if (bSpan > 1e-12 && vSpan > 1e-12) {
          t.st.zoomX = clamp(bSpan / vSpan, MIN_2D_ZOOM, MAX_2D_ZOOM);
          t.st.panX = clamp((0.5 * (visXr[0] + visXr[1]) - 0.5 * (base[0] + base[1])) / bSpan, -MAX_2D_PAN, MAX_2D_PAN);
          t.renderChart();
        }
      }
    }
  };

  document.querySelectorAll(".tile-2d").forEach((el) => {
    const idx = Number(el.dataset.idx2d);
    const m = META_2D[idx];
    if (!m) return;
    const host = el.querySelector(".svg-host");
    const ov = el.querySelector(".overlay-2d");
    const boxRect = ov.querySelector(".box-zoom");
    const chV = ov.querySelector(".ch-v");
    const chH = ov.querySelector(".ch-h");
    const halo = ov.querySelector(".snap-halo");
    const dot = ov.querySelector(".snap-dot");
    const tt = el.querySelector(".tooltip");

    const st = { panX: 0, panY: 0, zoomX: 1, zoomY: 1, drag: null, lastClient: null, boxStart: null, boxCur: null };
    const visXr = () => transformAxis2D(m.xr, st.panX, st.zoomX, m.logX);
    const visYr = () => transformAxis2D(m.yr, st.panY, st.zoomY, m.logY);
    const visY2r = () => m.y2r ? transformAxis2D(m.y2r, st.panY, st.zoomY, m.logY2) : null;

    // Decode optional 2D heatmap RGBA8 texture (into a reusable PNG data URL) & Float32 scalar grid
    let hmDataUrl = null;
    let hmZValues = null;
    if (m.hm && typeof document !== "undefined") {
      try {
        const bin = atob(m.hm.rgba);
        const hc = document.createElement("canvas");
        hc.width = m.hm.tw;
        hc.height = m.hm.th;
        const hctx = hc.getContext("2d");
        if (hctx) {
          const imgData = hctx.createImageData(m.hm.tw, m.hm.th);
          const dst = imgData.data;
          // Flip bottom-to-top rows (`iy = 0` at bottom) into top-to-bottom `<canvas>` scanlines
          for (let iy = 0; iy < m.hm.th; iy++) {
            const srcRow = (m.hm.th - 1 - iy) * m.hm.tw * 4;
            const dstRow = iy * m.hm.tw * 4;
            for (let k = 0; k < m.hm.tw * 4; k++) {
              dst[dstRow + k] = bin.charCodeAt(srcRow + k);
            }
          }
          hctx.putImageData(imgData, 0, 0);
          hmDataUrl = hc.toDataURL();
        }
        const zBin = atob(m.hm.zF32);
        const u8 = new Uint8Array(zBin.length);
        for (let i = 0; i < zBin.length; i++) u8[i] = zBin.charCodeAt(i);
        hmZValues = new Float32Array(u8.buffer);
      } catch (_) {}
    }

    const sampleHmZ = (dx, dy) => {
      if (!m.hm || !hmZValues) return null;
      const [hx0, hx1] = m.hm.xr, [hy0, hy1] = m.hm.yr;
      if (dx < hx0 || dx > hx1 || dy < hy0 || dy > hy1) return null;
      const u = clamp((dx - hx0) / (hx1 - hx0), 0, 1);
      const v = clamp((dy - hy0) / (hy1 - hy0), 0, 1);
      const nx = m.hm.znx, ny = m.hm.zny;
      if (!m.hm.interp || (nx === 1 && ny === 1)) {
        const ix = Math.min(nx - 1, Math.floor(u * nx));
        const iy = Math.min(ny - 1, Math.floor(v * ny));
        const val = hmZValues[iy * nx + ix];
        return Number.isFinite(val) ? val : null;
      }
      const gx = clamp(u * nx - 0.5, 0, nx - 1);
      const gy = clamp(v * ny - 0.5, 0, ny - 1);
      const ix0 = Math.min(nx - 1, Math.floor(gx)), iy0 = Math.min(ny - 1, Math.floor(gy));
      const ix1 = Math.min(nx - 1, ix0 + 1), iy1 = Math.min(ny - 1, iy0 + 1);
      const tx = gx - ix0, ty = gy - iy0;
      const cands = [
        [hmZValues[iy0 * nx + ix0], (1 - tx) * (1 - ty)],
        [hmZValues[iy0 * nx + ix1], tx * (1 - ty)],
        [hmZValues[iy1 * nx + ix0], (1 - tx) * ty],
        [hmZValues[iy1 * nx + ix1], tx * ty],
      ];
      let wSum = 0, vSum = 0;
      for (const [val, w] of cands) {
        if (Number.isFinite(val) && (!m.hm.logZ || val > 0) && w > 0) {
          vSum += val * w;
          wSum += w;
        }
      }
      return wSum > 0 ? (vSum / wSum) : null;
    };

    const renderChart = () => {
      const [x0, y0, pw, ph] = m.rect;
      const x1 = x0 + pw, y1 = y0 + ph;
      const xr = visXr(), yr = visYr(), y2r = visY2r();
      const xTicks = computeTicks(xr, m.logX, m.xLabels ?? 7);
      const yTicks = computeTicks(yr, m.logY, m.yLabels ?? 6);

      let parts = [`<svg viewBox="0 0 640 440" preserveAspectRatio="xMidYMid meet" xmlns="${SVG_NS}">`];
      let defs = `<clipPath id="clip2d-${idx}"><rect x="${x0}" y="${y0}" width="${pw}" height="${ph}"/></clipPath>`;
      if (m.hm && m.hm.cb && m.hm.stops && m.hm.stops.length > 0) {
        defs += `<linearGradient id="cb2d-${idx}" x1="0" y1="1" x2="0" y2="0">`;
        const last = Math.max(1, m.hm.stops.length - 1);
        m.hm.stops.forEach((col, si) => {
          defs += `<stop offset="${((si / last) * 100).toFixed(1)}%" stop-color="${col}"/>`;
        });
        defs += `</linearGradient>`;
      }
      parts.push(`<defs>${defs}</defs>`);

      if (m.title) {
        parts.push(`<text x="320" y="17" text-anchor="middle" fill="${THEME.fg}" font-size="16" font-weight="500">${escXml(m.title)}</text>`);
      }

      // Clipped 2D heatmap backdrop drawn underneath grid lines and series
      if (m.hm && hmDataUrl) {
        const fx0 = dataToFrac(m.hm.xr[0], xr, m.logX);
        const fx1 = dataToFrac(m.hm.xr[1], xr, m.logX);
        const fy0 = dataToFrac(m.hm.yr[0], yr, m.logY);
        const fy1 = dataToFrac(m.hm.yr[1], yr, m.logY);
        if (fx0 !== null && fx1 !== null && fy0 !== null && fy1 !== null) {
          const hx = x0 + fx0 * pw;
          const hw = (fx1 - fx0) * pw;
          const hy = y0 + (1 - fy1) * ph;
          const hh = (fy1 - fy0) * ph;
          if (hw > 0.5 && hh > 0.5) {
            const ir = m.hm.interp ? "auto" : "pixelated";
            parts.push(`<g clip-path="url(#clip2d-${idx})"><image href="${hmDataUrl}" x="${hx.toFixed(2)}" y="${hy.toFixed(2)}" width="${hw.toFixed(2)}" height="${hh.toFixed(2)}" preserveAspectRatio="none" style="image-rendering:${ir}"/></g>`);
          }
        }
      }

      // Grid lines & tick labels
      let gridD = "";
      for (const tx of xTicks) {
        const fx = dataToFrac(tx, xr, m.logX);
        if (fx === null || fx < -1e-4 || fx > 1 + 1e-4) continue;
        const sx = x0 + fx * pw;
        gridD += `M${sx.toFixed(2)},${y0}V${y1}`;
        parts.push(`<line x1="${sx.toFixed(2)}" y1="${y1}" x2="${sx.toFixed(2)}" y2="${y1 + 4}" stroke="${THEME.fg}" stroke-width="1"/>`);
        parts.push(`<text x="${sx.toFixed(2)}" y="${y1 + 16}" text-anchor="middle" fill="${THEME.fg}" font-size="11">${escXml(fmtTick(tx, m.xf))}</text>`);
      }
      for (const ty of yTicks) {
        const fy = dataToFrac(ty, yr, m.logY);
        if (fy === null || fy < -1e-4 || fy > 1 + 1e-4) continue;
        const sy = y0 + (1 - fy) * ph;
        gridD += `M${x0},${sy.toFixed(2)}H${x1}`;
        parts.push(`<line x1="${x0 - 4}" y1="${sy.toFixed(2)}" x2="${x0}" y2="${sy.toFixed(2)}" stroke="${THEME.fg}" stroke-width="1"/>`);
        parts.push(`<text x="${x0 - 7}" y="${(sy + 3.5).toFixed(2)}" text-anchor="end" fill="${THEME.fg}" font-size="11">${escXml(fmtTick(ty, m.yf))}</text>`);
      }
      if (y2r) {
        const y2Ticks = computeTicks(y2r, m.logY2, 6);
        for (const ty2 of y2Ticks) {
          const fy = dataToFrac(ty2, y2r, m.logY2);
          if (fy === null || fy < -1e-4 || fy > 1 + 1e-4) continue;
          const sy = y0 + (1 - fy) * ph;
          parts.push(`<line x1="${x1}" y1="${sy.toFixed(2)}" x2="${x1 + 4}" y2="${sy.toFixed(2)}" stroke="${THEME.fg}" stroke-width="1"/>`);
          parts.push(`<text x="${x1 + 7}" y="${(sy + 3.5).toFixed(2)}" text-anchor="start" fill="${THEME.fg}" font-size="11">${escXml(fmtTick(ty2, m.y2f))}</text>`);
        }
      }
      if (m.grid !== false && gridD) parts.push(`<path d="${gridD}" stroke="${THEME.grid}" stroke-width="1" fill="none"/>`);
      parts.push(`<rect x="${x0}" y="${y0}" width="${pw}" height="${ph}" fill="none" stroke="${THEME.fg}" stroke-width="1"/>`);

      if (m.xl) {
        parts.push(`<text x="${(x0 + pw * 0.5).toFixed(1)}" y="434" text-anchor="middle" fill="${THEME.fg}" font-size="13.5">${escXml(m.xl)}</text>`);
      }
      if (m.yl) {
        const cy = (y0 + ph * 0.5).toFixed(1);
        parts.push(`<text x="13" y="${cy}" text-anchor="middle" fill="${THEME.fg}" font-size="13.5" transform="rotate(-90, 13, ${cy})">${escXml(m.yl)}</text>`);
      }
      if (m.y2l) {
        const cy = (y0 + ph * 0.5).toFixed(1);
        const y2x = 640 - (m.cbW || 0) - 11;
        parts.push(`<text x="${y2x}" y="${cy}" text-anchor="middle" fill="${THEME.fg}" font-size="13.5" transform="rotate(90, ${y2x}, ${cy})">${escXml(m.y2l)}</text>`);
      }
      if (m.hm && m.hm.cb && m.cbW > 0) {
        const stripX0 = 640 - m.cbW;
        const cbX0 = stripX0 + 14, cbW = 14, cbX1 = cbX0 + cbW;
        parts.push(`<rect x="${cbX0}" y="${y0}" width="${cbW}" height="${ph}" fill="url(#cb2d-${idx})" stroke="${THEME.fg}" stroke-width="1"/>`);
        const cbTicks = computeTicks(m.hm.zr, m.hm.logZ, m.hm.cbTicks || 6);
        for (const tz of cbTicks) {
          const fz = dataToFrac(tz, m.hm.zr, m.hm.logZ);
          if (fz === null || fz < -1e-4 || fz > 1 + 1e-4) continue;
          const sy = y0 + (1 - fz) * ph;
          parts.push(`<line x1="${cbX1}" y1="${sy.toFixed(2)}" x2="${cbX1 + 4}" y2="${sy.toFixed(2)}" stroke="${THEME.fg}" stroke-width="1"/>`);
          parts.push(`<text x="${cbX1 + 8}" y="${(sy + 3.5).toFixed(2)}" text-anchor="start" fill="${THEME.fg}" font-size="11">${escXml(fmtTick(tz, m.zf))}</text>`);
        }
        if (m.zl) {
          const cy = (y0 + ph * 0.5).toFixed(1);
          parts.push(`<text x="629" y="${cy}" text-anchor="middle" fill="${THEME.fg}" font-size="13.5" transform="rotate(90, 629, ${cy})">${escXml(m.zl)}</text>`);
        }
      }

      // Clipped data layer: contours, bars, error bars, lines, scatter points (primary & secondary Y axes)
      parts.push(`<g clip-path="url(#clip2d-${idx})">`);
      if (m.hm && m.hm.contours && m.hm.contours.length > 0) {
        let cd = "";
        for (const seg of m.hm.contours) {
          const ax = dataToFrac(seg[0], xr, m.logX), ay = dataToFrac(seg[1], yr, m.logY);
          const bx = dataToFrac(seg[2], xr, m.logX), by = dataToFrac(seg[3], yr, m.logY);
          if (ax === null || ay === null || bx === null || by === null) continue;
          cd += `M${(x0 + ax * pw).toFixed(2)},${(y0 + (1 - ay) * ph).toFixed(2)}L${(x0 + bx * pw).toFixed(2)},${(y0 + (1 - by) * ph).toFixed(2)}`;
        }
        if (cd) parts.push(`<path d="${cd}" stroke="${m.hm.cColor}" stroke-width="1" fill="none"/>`);
      }
      const drawErrBars = (s, sYr, sLogY) => {
        for (const p of s.pts) {
          if (!p || p[2] === null) continue;
          if ((m.logX && p[0] <= 0) || (sLogY && p[1] <= 0)) continue;
          const fx = dataToFrac(p[0], xr, m.logX);
          if (fx === null || fx < -0.05 || fx > 1.05) continue;
          const sx = x0 + fx * pw;
          const rawLo = p[1] - p[2], rawHi = p[1] + p[2];
          if (sLogY && rawHi <= 0) continue;
          const lowClamped = sLogY && rawLo <= 0;
          const fyLo = lowClamped ? 0 : dataToFrac(rawLo, sYr, sLogY);
          const fyHi = dataToFrac(rawHi, sYr, sLogY);
          if (fyLo === null || fyHi === null) continue;
          const syLo = y0 + (1 - fyLo) * ph;
          const syHi = y0 + (1 - fyHi) * ph;
          const col = p[3] || s.color;
          let ebD = `M${sx.toFixed(2)},${syLo.toFixed(2)}V${syHi.toFixed(2)}`;
          if (!lowClamped) ebD += `M${(sx - 3).toFixed(2)},${syLo.toFixed(2)}H${(sx + 3).toFixed(2)}`;
          ebD += `M${(sx - 3).toFixed(2)},${syHi.toFixed(2)}H${(sx + 3).toFixed(2)}`;
          parts.push(`<path d="${ebD}" stroke="${col}" stroke-width="1" fill="none"/>`);
        }
      };

      for (const s of m.seriesDefs) {
        const sYr = (s.ya === 1 && y2r) ? y2r : yr;
        const sLogY = (s.ya === 1 && y2r) ? m.logY2 : m.logY;
        if (s.kind === "bars") {
          const halfW = s.barWidth * 0.5;
          const baseY = sLogY ? sYr[0] : clamp(0, sYr[0], sYr[1]);
          for (const p of s.pts) {
            if (!p || (m.logX && p[0] <= 0) || (sLogY && p[1] <= 0)) continue;
            const bx0 = Math.max(p[0] - halfW, xr[0]);
            const bx1 = Math.min(p[0] + halfW, xr[1]);
            if ((m.logX && bx0 <= 0) || bx0 >= bx1) continue;
            const rawLo = Math.min(p[1], baseY), rawHi = Math.max(p[1], baseY);
            if (rawHi < sYr[0] || rawLo > sYr[1]) continue;
            const by0 = clamp(rawLo, sYr[0], sYr[1]), by1 = clamp(rawHi, sYr[0], sYr[1]);
            if (by0 >= by1) continue;
            const fx0 = dataToFrac(bx0, xr, m.logX), fx1 = dataToFrac(bx1, xr, m.logX);
            const fy0 = dataToFrac(by0, sYr, sLogY), fy1 = dataToFrac(by1, sYr, sLogY);
            if (fx0 === null || fx1 === null || fy0 === null || fy1 === null) continue;
            const sx0 = x0 + fx0 * pw, sx1 = x0 + fx1 * pw;
            const sy0 = y0 + (1 - fy1) * ph, sy1 = y0 + (1 - fy0) * ph;
            const col = p[3] || s.color;
            parts.push(`<rect x="${sx0.toFixed(2)}" y="${sy0.toFixed(2)}" width="${Math.max(1, sx1 - sx0).toFixed(2)}" height="${Math.max(1, sy1 - sy0).toFixed(2)}" fill="${col}"/>`);
          }
          drawErrBars(s, sYr, sLogY);
          continue;
        }

        drawErrBars(s, sYr, sLogY);
        if (s.kind === "line") {
          let d = "", penDown = false;
          for (const p of s.pts) {
            if (!p || (m.logX && p[0] <= 0) || (sLogY && p[1] <= 0)) { penDown = false; continue; }
            const fx = dataToFrac(p[0], xr, m.logX);
            const fy = dataToFrac(p[1], sYr, sLogY);
            if (fx === null || fy === null || !Number.isFinite(fx) || !Number.isFinite(fy)) { penDown = false; continue; }
            const sx = x0 + fx * pw, sy = y0 + (1 - fy) * ph;
            d += `${penDown ? "L" : "M"}${sx.toFixed(2)},${sy.toFixed(2)}`;
            penDown = true;
          }
          if (d) parts.push(`<path d="${d}" stroke="${s.color}" stroke-width="${s.size}" fill="none"/>`);
        } else {
          for (const p of s.pts) {
            if (!p || (m.logX && p[0] <= 0) || (sLogY && p[1] <= 0)) continue;
            const fx = dataToFrac(p[0], xr, m.logX);
            const fy = dataToFrac(p[1], sYr, sLogY);
            if (fx === null || fy === null || fx < -0.05 || fx > 1.05 || fy < -0.05 || fy > 1.05) continue;
            const sx = x0 + fx * pw, sy = y0 + (1 - fy) * ph;
            const col = p[3] || s.color;
            const r = p[4] !== null ? p[4] : s.size;
            if (s.filled) {
              parts.push(`<circle cx="${sx.toFixed(2)}" cy="${sy.toFixed(2)}" r="${r}" fill="${col}"/>`);
            } else {
              parts.push(`<circle cx="${sx.toFixed(2)}" cy="${sy.toFixed(2)}" r="${r}" fill="none" stroke="${col}" stroke-width="2"/>`);
            }
          }
        }
      }
      parts.push(`</g>`);

      // Legend box (respecting legendPos, actual font metrics, clamping & truncation)
      const labeled = m.seriesDefs.filter((s) => s.label && s.label.length > 0);
      if (labeled.length > 0 && m.legendPos !== "hidden") {
        const padX = 10, padY = 6, swatchW = 16, gap = 8, rowH = 18;
        const maxBoxW = Math.max(60, (x1 - x0) - 16);
        const maxTextW = Math.max(20, maxBoxW - 2 * padX - swatchW - gap);
        const maxRows = Math.max(1, Math.floor(((y1 - y0) - 16 - 2 * padY) / rowH));
        const rows = [];
        if (labeled.length <= maxRows) {
          for (const s of labeled) {
            const fitted = fitLegendText(s.label, maxTextW);
            rows.push({ kind: s.kind, color: s.color, size: s.size, filled: s.filled, label: fitted.text, tw: fitted.width, hasSwatch: true });
          }
        } else {
          const keep = maxRows - 1;
          for (let i = 0; i < keep; i++) {
            const s = labeled[i];
            const fitted = fitLegendText(s.label, maxTextW);
            rows.push({ kind: s.kind, color: s.color, size: s.size, filled: s.filled, label: fitted.text, tw: fitted.width, hasSwatch: true });
          }
          const summary = fitLegendText(`… (+${labeled.length - keep} more)`, Math.max(20, maxBoxW - 2 * padX));
          rows.push({ label: summary.text, tw: summary.width, hasSwatch: false });
        }
        const contentW = Math.max(...rows.map((r) => (r.hasSwatch ? swatchW + gap + r.tw + 4 : r.tw + 4)));
        const lw = Math.min(maxBoxW, Math.max(60, Math.ceil(2 * padX + contentW)));
        const lh = 2 * padY + rows.length * rowH;
        const rawLx = (m.legendPos === "ul" || m.legendPos === "ll") ? (x0 + 8) : (x1 - lw - 8);
        const rawLy = (m.legendPos === "ll" || m.legendPos === "lr") ? (y1 - lh - 8) : (y0 + 8);
        const lx = Math.max(x0 + 4, Math.min(Math.max(x0 + 4, x1 - lw - 4), rawLx));
        const ly = Math.max(y0 + 4, Math.min(Math.max(y0 + 4, y1 - lh - 4), rawLy));
        parts.push(`<rect x="${lx}" y="${ly}" width="${lw}" height="${lh}" rx="3" fill="${THEME.legendBg}" stroke="${THEME.legendBorder}" stroke-width="1"/>`);
        rows.forEach((r, i) => {
          const rowCy = ly + padY + i * rowH + rowH / 2;
          const sx = lx + padX;
          let textX = sx;
          if (r.hasSwatch) {
            if (r.kind === "line") {
              parts.push(`<line x1="${sx}" y1="${rowCy}" x2="${sx + swatchW}" y2="${rowCy}" stroke="${r.color}" stroke-width="${Math.min(5, Math.max(1, r.size))}"/>`);
            } else if (r.kind === "bars") {
              parts.push(`<rect x="${sx}" y="${rowCy - 4.5}" width="${swatchW}" height="9" fill="${r.color}"/>`);
            } else if (r.filled) {
              parts.push(`<circle cx="${sx + swatchW / 2}" cy="${rowCy}" r="${Math.min(5, Math.max(2.5, r.size))}" fill="${r.color}"/>`);
            } else {
              parts.push(`<circle cx="${sx + swatchW / 2}" cy="${rowCy}" r="${Math.min(5, Math.max(2.5, r.size))}" fill="none" stroke="${r.color}" stroke-width="1.8"/>`);
            }
            textX = sx + swatchW + gap;
          }
          parts.push(`<text x="${textX}" y="${rowCy}" dominant-baseline="central" fill="${THEME.fg}" font-size="11.5" font-family="${escXml(LEGEND_FONT_FAMILY)}">${escXml(r.label)}</text>`);
        });
      }

      parts.push(`</svg>`);
      host.innerHTML = parts.join("");
    };

    const hideHover = () => {
      chV.setAttribute("visibility", "hidden");
      chH.setAttribute("visibility", "hidden");
      halo.setAttribute("visibility", "hidden");
      dot.setAttribute("visibility", "hidden");
      tt.hidden = true;
    };

    const entry = { idx, el, m, st, visXr, visYr, visY2r, renderChart, hide: hideHover };
    tiles2D.push(entry);

    const clientToViewBox = (clientX, clientY) => {
      const b = ov.getBoundingClientRect();
      return [((clientX - b.left) / b.width) * 640, ((clientY - b.top) / b.height) * 440];
    };

    const placeTooltip = (vx, vy, seriesName, coordsText) => {
      const b = ov.getBoundingClientRect();
      const px = (vx / 640) * b.width;
      const py = (vy / 440) * b.height;
      tt.textContent = "";
      if (seriesName) {
        const sDiv = document.createElement("div");
        sDiv.className = "tt-series";
        sDiv.textContent = seriesName;
        tt.appendChild(sDiv);
      }
      const cDiv = document.createElement("div");
      cDiv.textContent = coordsText;
      tt.appendChild(cDiv);
      tt.hidden = false;
      const tw = tt.offsetWidth, th = tt.offsetHeight;
      let left = px + 12, top = py - 12 - th;
      if (left + tw > b.width - 6) left = Math.max(6, px - 12 - tw);
      if (top < 6) top = Math.min(b.height - th - 6, py + 12);
      tt.style.left = `${left}px`;
      tt.style.top = `${top}px`;
    };

    const findNearest = (vx, vyOrNull) => {
      const [x0, y0, pw, ph] = m.rect;
      const xr = visXr(), yr = visYr(), y2r = visY2r();
      let best = null, bestD2 = 28 * 28;
      for (const s of m.seriesDefs) {
        const sYr = (s.ya === 1 && y2r) ? y2r : yr;
        const sLogY = (s.ya === 1 && y2r) ? m.logY2 : m.logY;
        for (const p of s.pts) {
          if (!p) continue;
          const fx = dataToFrac(p[0], xr, m.logX);
          const fy = dataToFrac(p[1], sYr, sLogY);
          if (fx === null || fy === null || fx < 0 || fx > 1 || fy < 0 || fy > 1) continue;
          const sx = x0 + fx * pw;
          const sy = y0 + (1 - fy) * ph;
          const dx = sx - vx;
          const d2 = vyOrNull === null ? dx * dx : dx * dx + (sy - vyOrNull) * (sy - vyOrNull);
          if (d2 <= bestD2) {
            bestD2 = d2;
            best = { x: p[0], y: p[1], err: p[2], ya: s.ya || 0, color: p[3] || s.color, label: s.label, sx, sy };
          }
        }
      }
      return best;
    };

    const formatSnapText = (snap) => {
      const ySpec = (snap.ya === 1 && m.y2r) ? m.y2f : m.yf;
      const yTag = !m.y2r ? "y" : (snap.ya === 1 ? "y2" : "y1");
      const errTxt = snap.err !== null ? ` \u00b1 ${fmtDelta(snap.err, ySpec)}` : "";
      return `x: ${fmtTick(snap.x, m.xf)}   ${yTag}: ${fmtTick(snap.y, ySpec)}${errTxt}`;
    };

    entry.renderLinkedX = (dataX) => {
      if (!m.crosshair || dataX === null || st.drag) { hideHover(); return; }
      const xr = visXr();
      const fx = dataToFrac(dataX, xr, m.logX);
      if (fx === null || fx < 0 || fx > 1) { hideHover(); return; }
      const [x0, y0, pw, ph] = m.rect;
      const cx = x0 + fx * pw;
      chV.setAttribute("x1", cx); chV.setAttribute("x2", cx);
      chV.setAttribute("y1", y0); chV.setAttribute("y2", y0 + ph);
      chV.setAttribute("visibility", "visible");
      chH.setAttribute("visibility", "hidden");
      const snap = findNearest(cx, null);
      if (snap) {
        halo.setAttribute("cx", snap.sx); halo.setAttribute("cy", snap.sy);
        dot.setAttribute("cx", snap.sx); dot.setAttribute("cy", snap.sy);
        dot.setAttribute("fill", snap.color);
        halo.setAttribute("visibility", "visible");
        dot.setAttribute("visibility", "visible");
        placeTooltip(snap.sx, snap.sy, snap.label, formatSnapText(snap));
      } else {
        halo.setAttribute("visibility", "hidden");
        dot.setAttribute("visibility", "hidden");
        tt.hidden = true;
      }
    };

    // Initial vector render so subsequent drag/zoom transitions have zero style shift
    // (preserve Rust-rendered initial SVG whenever Custom Rust closures are configured).
    if (!m.hasCustomFmt) renderChart();

    ov.addEventListener("contextmenu", (ev) => ev.preventDefault());

    ov.addEventListener("mousedown", (ev) => {
      ev.preventDefault();
      const [vx, vy] = clientToViewBox(ev.clientX, ev.clientY);
      hideHover();
      if (m.group) tiles2D.forEach((t) => { if (t !== entry && t.m.group === m.group) t.hide(); });

      if (ev.button === 0 && (ev.metaKey || ev.ctrlKey)) {
        st.drag = "box";
        st.boxStart = [vx, vy];
        st.boxCur = [vx, vy];
        ov.style.cursor = "crosshair";
      } else {
        st.drag = "pan";
        st.lastClient = [ev.clientX, ev.clientY];
        ov.style.cursor = "grabbing";
      }
    });

    window.addEventListener("mousemove", (ev) => {
      if (!st.drag) return;
      const [x0, y0, pw, ph] = m.rect;
      if (st.drag === "pan" && st.lastClient) {
        const b = ov.getBoundingClientRect();
        const dvx = ((ev.clientX - st.lastClient[0]) / Math.max(1, b.width)) * 640;
        const dvy = ((ev.clientY - st.lastClient[1]) / Math.max(1, b.height)) * 440;
        st.lastClient = [ev.clientX, ev.clientY];
        st.panX = clamp(st.panX - (dvx / pw) / st.zoomX, -MAX_2D_PAN, MAX_2D_PAN);
        st.panY = clamp(st.panY + (dvy / ph) / st.zoomY, -MAX_2D_PAN, MAX_2D_PAN);
        renderChart();
        syncLinkedXView(entry);
      } else if (st.drag === "box" && st.boxStart) {
        const [vx, vy] = clientToViewBox(ev.clientX, ev.clientY);
        st.boxCur = [vx, vy];
        const bx0 = clamp(Math.min(st.boxStart[0], vx), x0, x0 + pw);
        const bx1 = clamp(Math.max(st.boxStart[0], vx), x0, x0 + pw);
        const by0 = clamp(Math.min(st.boxStart[1], vy), y0, y0 + ph);
        const by1 = clamp(Math.max(st.boxStart[1], vy), y0, y0 + ph);
        boxRect.setAttribute("x", bx0);
        boxRect.setAttribute("y", by0);
        boxRect.setAttribute("width", Math.max(0, bx1 - bx0));
        boxRect.setAttribute("height", Math.max(0, by1 - by0));
        boxRect.setAttribute("visibility", "visible");
      }
    });

    window.addEventListener("mouseup", () => {
      if (!st.drag) return;
      if (st.drag === "box" && st.boxStart && st.boxCur) {
        boxRect.setAttribute("visibility", "hidden");
        const [x0, y0, pw, ph] = m.rect;
        if (Math.abs(st.boxCur[0] - st.boxStart[0]) >= 8 && Math.abs(st.boxCur[1] - st.boxStart[1]) >= 8) {
          const fx0 = clamp((Math.min(st.boxStart[0], st.boxCur[0]) - x0) / pw, 0, 1);
          const fx1 = clamp((Math.max(st.boxStart[0], st.boxCur[0]) - x0) / pw, 0, 1);
          const fy0 = clamp(1 - (Math.max(st.boxStart[1], st.boxCur[1]) - y0) / ph, 0, 1);
          const fy1 = clamp(1 - (Math.min(st.boxStart[1], st.boxCur[1]) - y0) / ph, 0, 1);
          const zoomAxis = (pan, zoom, lo, hi) => {
            const spanFrac = clamp(hi - lo, 1e-4, 1);
            const winLo = pan - 0.5 / zoom;
            const selLo = winLo + lo / zoom, selHi = winLo + hi / zoom;
            return [
              clamp(0.5 * (selLo + selHi), -MAX_2D_PAN, MAX_2D_PAN),
              clamp(zoom / spanFrac, MIN_2D_ZOOM, MAX_2D_ZOOM),
            ];
          };
          [st.panX, st.zoomX] = zoomAxis(st.panX, st.zoomX, fx0, fx1);
          [st.panY, st.zoomY] = zoomAxis(st.panY, st.zoomY, fy0, fy1);
          renderChart();
          syncLinkedXView(entry);
        }
      }
      st.drag = null;
      st.lastClient = null;
      st.boxStart = null;
      st.boxCur = null;
      ov.style.cursor = "grab";
    });

    ov.addEventListener("wheel", (ev) => {
      ev.preventDefault();
      const [vx, vy] = clientToViewBox(ev.clientX, ev.clientY);
      const [x0, y0, pw, ph] = m.rect;
      const factor = clamp(1 - ev.deltaY * 0.0018, 0.5, 1.5);
      const fxFactor = ev.altKey ? 1.0 : factor;
      const fyFactor = ev.shiftKey ? 1.0 : factor;
      const fx = clamp((vx - x0) / pw, 0, 1);
      const fy = clamp(1 - (vy - y0) / ph, 0, 1);
      const newZx = clamp(st.zoomX * fxFactor, MIN_2D_ZOOM, MAX_2D_ZOOM);
      const newZy = clamp(st.zoomY * fyFactor, MIN_2D_ZOOM, MAX_2D_ZOOM);
      st.panX = clamp(st.panX + (fx - 0.5) * (1 / st.zoomX - 1 / newZx), -MAX_2D_PAN, MAX_2D_PAN);
      st.panY = clamp(st.panY + (fy - 0.5) * (1 / st.zoomY - 1 / newZy), -MAX_2D_PAN, MAX_2D_PAN);
      st.zoomX = newZx;
      st.zoomY = newZy;
      hideHover();
      renderChart();
      if (Math.abs(fxFactor - 1) > 1e-6) syncLinkedXView(entry);
    }, { passive: false });

    ov.addEventListener("dblclick", (ev) => {
      ev.preventDefault();
      st.panX = 0; st.panY = 0; st.zoomX = 1; st.zoomY = 1;
      hideHover();
      renderChart();
      syncLinkedXView(entry);
    });

    ov.addEventListener("mousemove", (ev) => {
      if (st.drag) return;
      ov.style.cursor = (ev.metaKey || ev.ctrlKey) ? "crosshair" : "grab";
      if (!m.crosshair) return;
      const [vx, vy] = clientToViewBox(ev.clientX, ev.clientY);
      const [x0, y0, pw, ph] = m.rect;
      if (vx < x0 || vx > x0 + pw || vy < y0 || vy > y0 + ph) {
        hideHover();
        if (m.group) tiles2D.forEach((t) => { if (t !== entry && t.m.group === m.group) t.hide(); });
        return;
      }
      const xr = visXr(), yr = visYr(), y2r = visY2r();
      const snap = findNearest(vx, vy);
      const cx = snap ? snap.sx : vx;
      const cy = snap ? snap.sy : vy;
      chV.setAttribute("x1", cx); chV.setAttribute("x2", cx);
      chV.setAttribute("y1", y0); chV.setAttribute("y2", y0 + ph);
      chH.setAttribute("x1", x0); chH.setAttribute("x2", x0 + pw);
      chH.setAttribute("y1", cy); chH.setAttribute("y2", cy);
      chV.setAttribute("visibility", "visible");
      chH.setAttribute("visibility", "visible");
      const dataX = fracToData((vx - x0) / pw, xr, m.logX);
      if (snap) {
        halo.setAttribute("cx", snap.sx); halo.setAttribute("cy", snap.sy);
        dot.setAttribute("cx", snap.sx); dot.setAttribute("cy", snap.sy);
        dot.setAttribute("fill", snap.color);
        halo.setAttribute("visibility", "visible");
        dot.setAttribute("visibility", "visible");
        let txt = formatSnapText(snap);
        if (snap.ya === 0) {
          const hz = sampleHmZ(snap.x, snap.y);
          if (hz !== null) txt += `   z: ${fmtTick(hz, m.zf)}`;
        }
        placeTooltip(snap.sx, snap.sy, snap.label, txt);
      } else {
        halo.setAttribute("visibility", "hidden");
        dot.setAttribute("visibility", "hidden");
        const fy = 1 - (vy - y0) / ph;
        const dataY = fracToData(fy, yr, m.logY);
        const hz = sampleHmZ(dataX, dataY);
        const zSuffix = hz !== null ? `   z: ${fmtTick(hz, m.zf)}` : "";
        const ttHeader = (hz !== null && m.hm && m.hm.label) ? m.hm.label : "";
        const ttLine = y2r
          ? `x: ${fmtTick(dataX, m.xf)}   y1: ${fmtTick(dataY, m.yf)}   y2: ${fmtTick(fracToData(fy, y2r, m.logY2), m.y2f)}${zSuffix}`
          : `x: ${fmtTick(dataX, m.xf)}   y: ${fmtTick(dataY, m.yf)}${zSuffix}`;
        placeTooltip(vx, vy, ttHeader, ttLine);
      }
      if (m.group) {
        tiles2D.forEach((t) => { if (t !== entry && t.m.group === m.group) t.renderLinkedX(dataX); });
      }
    });

    ov.addEventListener("mouseleave", () => {
      if (!st.drag) {
        hideHover();
        if (m.group) tiles2D.forEach((t) => { if (t !== entry && t.m.group === m.group) t.hide(); });
      }
    });
  });

  // --- 3. Interactive 3D <canvas> tiles (rotate, pan, zoom, depth-sort) ---
  document.querySelectorAll(".canvas-3d").forEach((cv) => {
    const m = META_3D[Number(cv.dataset.idx3d)];
    if (!m) return;
    const ctx = cv.getContext("2d");
    const init = { pitch: m.pitch, yaw: m.yaw, zoom: m.zoom, pan: [...m.pan] };
    const st = { pitch: m.pitch, yaw: m.yaw, zoom: m.zoom, pan: [...m.pan], drag: null, last: null };
    const MAX_PITCH = Math.PI / 2 - 0.05;

    const effBounds = () => m.bounds.map(([lo, hi], a) => {
      const span = hi - lo;
      const center = 0.5 * (lo + hi) + st.pan[a] * span;
      const half = 0.5 * span / st.zoom;
      return [center - half, center + half];
    });

    const cbPad3D = m.cb ? 92 : 0;
    const availW3D = () => cv.width - cbPad3D;

    const project = (x, y, z, bds) => {
      const nx = ((x - bds[0][0]) / (bds[0][1] - bds[0][0])) * 2 - 1;
      const ny = ((y - bds[1][0]) / (bds[1][1] - bds[1][0])) * 2 - 1;
      const nz = ((z - bds[2][0]) / (bds[2][1] - bds[2][0])) * 2 - 1;
      const cy = Math.cos(st.yaw), sy = Math.sin(st.yaw);
      const cp = Math.cos(st.pitch), sp = Math.sin(st.pitch);
      const rx = nx * cy - nz * sy;
      const rz = nx * sy + nz * cy;
      const ry = ny * cp - rz * sp;
      const depth = ny * sp + rz * cp;
      const aw = availW3D();
      const scale = Math.min(aw, cv.height) * 0.42 * Math.min(0.72, Math.max(0.1, m.scale));
      return [aw * 0.5 + rx * scale, cv.height * 0.54 - ry * scale, depth];
    };

    const clipSeg3D = (p0, p1, b) => {
      let t0 = 0, t1 = 1;
      const d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
      const checks = [
        [-d[0], p0[0] - b[0][0]], [d[0], b[0][1] - p0[0]],
        [-d[1], p0[1] - b[1][0]], [d[1], b[1][1] - p0[1]],
        [-d[2], p0[2] - b[2][0]], [d[2], b[2][1] - p0[2]],
      ];
      for (const [p, q] of checks) {
        if (Math.abs(p) < 1e-7) { if (q < 0) return null; }
        else {
          const r = q / p;
          if (p < 0) { if (r > t1) return null; if (r > t0) t0 = r; }
          else { if (r < t0) return null; if (r < t1) t1 = r; }
        }
      }
      return [
        [p0[0] + t0 * d[0], p0[1] + t0 * d[1], p0[2] + t0 * d[2]],
        [p0[0] + t1 * d[0], p0[1] + t1 * d[1], p0[2] + t1 * d[2]],
      ];
    };

    const draw = () => {
      ctx.clearRect(0, 0, cv.width, cv.height);
      const bds = effBounds();
      if (m.title) {
        ctx.fillStyle = THEME.fg;
        ctx.font = "17px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(m.title, cv.width / 2, 24);
      }
      // Wireframe bounding cube
      const [[x0, x1], [y0, y1], [z0, z1]] = bds;
      const corners = [
        [x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],
        [x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]
      ].map((c) => project(c[0], c[1], c[2], bds));
      const edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]];
      ctx.strokeStyle = THEME.grid;
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (const [a, b] of edges) {
        ctx.moveTo(corners[a][0], corners[a][1]);
        ctx.lineTo(corners[b][0], corners[b][1]);
      }
      ctx.stroke();

      const primitives = [];
      for (const sf of (m.surfaces || [])) {
        let qIdx = 0;
        for (let iy = 0; iy < sf.ny - 1; iy++) {
          const sy0 = sf.ys[iy], sy1 = sf.ys[iy + 1];
          for (let ix = 0; ix < sf.nx - 1; ix++) {
            const col = sf.colors[qIdx++];
            const sx0 = sf.xs[ix], sx1 = sf.xs[ix + 1];
            const z00 = sf.zs[iy * sf.nx + ix];
            const z10 = sf.zs[iy * sf.nx + ix + 1];
            const z11 = sf.zs[(iy + 1) * sf.nx + ix + 1];
            const z01 = sf.zs[(iy + 1) * sf.nx + ix];
            if (z00 === null || z10 === null || z11 === null || z01 === null) continue;
            const qxMin = Math.min(sx0, sx1), qxMax = Math.max(sx0, sx1);
            const qyMin = Math.min(sy0, sy1), qyMax = Math.max(sy0, sy1);
            const qzMin = Math.min(z00, z10, z11, z01), qzMax = Math.max(z00, z10, z11, z01);
            if (qxMax < x0 || qxMin > x1 || qyMax < y0 || qyMin > y1 || qzMax < z0 || qzMin > z1) continue;
            const cl = (px, py, pz) => [clamp(px, x0, x1), clamp(py, y0, y1), clamp(pz, z0, z1)];
            const rawCorners = [
              cl(sx0, sy0, z00), cl(sx1, sy0, z10),
              cl(sx1, sy1, z11), cl(sx0, sy1, z01)
            ];
            const projCorners = rawCorners.map(([px, py, pz]) => project(px, py, pz, bds));
            const cx = 0.25 * (rawCorners[0][0] + rawCorners[1][0] + rawCorners[2][0] + rawCorners[3][0]);
            const cy = 0.25 * (rawCorners[0][1] + rawCorners[1][1] + rawCorners[2][1] + rawCorners[3][1]);
            const cz = 0.25 * (rawCorners[0][2] + rawCorners[1][2] + rawCorners[2][2] + rawCorners[3][2]);
            const cd = project(cx, cy, cz, bds)[2];
            primitives.push({
              kind: "quad", d: cd, pts: projCorners, c: col,
              alpha: sf.alpha, wf: sf.wireframe
            });
          }
        }
      }
      for (const s of m.series) {
        if (s.kind === "line") {
          ctx.strokeStyle = s.color;
          ctx.lineWidth = s.size;
          ctx.beginPath();
          let prev = null;
          for (const pt of s.pts) {
            if (!pt) { prev = null; continue; }
            if (prev) {
              const seg = clipSeg3D(prev, pt, bds);
              if (seg) {
                const a = project(seg[0][0], seg[0][1], seg[0][2], bds);
                const b = project(seg[1][0], seg[1][1], seg[1][2], bds);
                ctx.moveTo(a[0], a[1]);
                ctx.lineTo(b[0], b[1]);
              }
            }
            prev = pt;
          }
          ctx.stroke();
        } else if (s.kind === "scatter") {
          for (const pt of s.pts) {
            if (!pt) continue;
            if (pt[0] < x0 || pt[0] > x1 || pt[1] < y0 || pt[1] > y1 || pt[2] < z0 || pt[2] > z1) continue;
            const pr = project(pt[0], pt[1], pt[2], bds);
            primitives.push({
              kind: "marker",
              x: pr[0], y: pr[1], d: pr[2],
              r: pt[4] !== null ? pt[4] : s.size,
              c: pt[3] || s.color,
              filled: s.filled
            });
          }
        }
      }
      primitives.sort((a, b) => b.d - a.d);
      for (const pr of primitives) {
        if (pr.kind === "quad") {
          ctx.save();
          ctx.globalAlpha = pr.alpha;
          ctx.fillStyle = pr.c;
          ctx.beginPath();
          ctx.moveTo(pr.pts[0][0], pr.pts[0][1]);
          ctx.lineTo(pr.pts[1][0], pr.pts[1][1]);
          ctx.lineTo(pr.pts[2][0], pr.pts[2][1]);
          ctx.lineTo(pr.pts[3][0], pr.pts[3][1]);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
          if (pr.wf) {
            ctx.save();
            ctx.globalAlpha = 0.25;
            ctx.strokeStyle = THEME.fg;
            ctx.lineWidth = 0.8;
            ctx.stroke();
            ctx.restore();
          }
        } else {
          ctx.beginPath();
          ctx.arc(pr.x, pr.y, pr.r, 0, Math.PI * 2);
          if (pr.filled) { ctx.fillStyle = pr.c; ctx.fill(); }
          else { ctx.strokeStyle = pr.c; ctx.lineWidth = 2; ctx.stroke(); }
        }
      }

      // Dynamic outer-axis ticks & labels drawn after 3D geometry so rotation keeps them on outer faces
      const axisTexts = [m.xl, m.yl, m.zl];
      const axisFmts = [m.xf, m.yf, m.zf];
      const mins = [x0, y0, z0], maxs = [x1, y1, z1];
      const baseDepth = project(mins[0], mins[1], mins[2], bds)[2];
      const panelConst = [mins[0], mins[1], mins[2]];
      for (let p = 0; p < 3; p++) {
        const flipped = [...mins];
        flipped[p] = maxs[p];
        if (baseDepth < project(flipped[0], flipped[1], flipped[2], bds)[2]) {
          panelConst[p] = maxs[p];
        }
      }
      const cubeCenter = project(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1), bds);
      const titleTop = m.title ? 34 : 10;

      for (let axisIdx = 0; axisIdx < 3; axisIdx++) {
        let bestDSum = Infinity, bestYSum = Infinity;
        let bestS = null, bestE = null, bestSWorld = null, bestEWorld = null;
        for (let panelAxis = 0; panelAxis < 3; panelAxis++) {
          if (panelAxis === axisIdx) continue;
          const otherAxis = 3 - axisIdx - panelAxis;
          for (const otherVal of [mins[otherAxis], maxs[otherAxis]]) {
            const s = [...mins];
            s[panelAxis] = panelConst[panelAxis];
            s[otherAxis] = otherVal;
            const e = [...s];
            s[axisIdx] = mins[axisIdx];
            e[axisIdx] = maxs[axisIdx];
            const ps = project(s[0], s[1], s[2], bds);
            const pe = project(e[0], e[1], e[2], bds);
            const dSum = ps[2] + pe[2];
            const ySum = ps[1] + pe[1];
            if (dSum < bestDSum - 1e-5 || (Math.abs(dSum - bestDSum) <= 1e-5 && ySum < bestYSum)) {
              bestDSum = dSum;
              bestYSum = ySum;
              bestS = ps;
              bestE = pe;
              bestSWorld = s;
              bestEWorld = e;
            }
          }
        }

        if (!bestS || !bestE || !bestSWorld || !bestEWorld) continue;
        const mx = 0.5 * (bestS[0] + bestE[0]), my = 0.5 * (bestS[1] + bestE[1]);
        const outX = mx - cubeCenter[0], outY = my - cubeCenter[1];
        const ex = bestE[0] - bestS[0], ey = bestE[1] - bestS[1];
        const edgeLen = Math.hypot(ex, ey);
        let nx, ny;
        if (edgeLen >= 12) {
          const cxN = -ey / edgeLen, cyN = ex / edgeLen;
          if (cxN * outX + cyN * outY >= 0) { nx = cxN; ny = cyN; }
          else { nx = -cxN; ny = -cyN; }
        } else {
          const outLen = Math.hypot(outX, outY);
          if (outLen > 1e-6) { nx = outX / outLen; ny = outY / outLen; }
          else { nx = 0; ny = 1; }
        }

        let align = "center", base = "middle";
        if (Math.abs(nx) > 0.45) {
          align = nx > 0 ? "left" : "right";
          base = ny > 0.45 ? "top" : (ny < -0.45 ? "bottom" : "middle");
        } else {
          align = "center";
          base = ny >= 0 ? "top" : "bottom";
        }

        // Outer axis tick marks and formatted tick labels
        const fmtSpec = axisFmts[axisIdx];
        const ticks3D = computeTicks(bds[axisIdx], false, 3);
        let maxTickW = 0;
        ctx.font = "11px sans-serif";
        ctx.fillStyle = THEME.fg;
        ctx.strokeStyle = THEME.fg;
        ctx.lineWidth = 1;
        for (const tv of ticks3D) {
          const tp = [...bestSWorld];
          tp[axisIdx] = tv;
          const pt = project(tp[0], tp[1], tp[2], bds);
          ctx.beginPath();
          ctx.moveTo(pt[0], pt[1]);
          ctx.lineTo(pt[0] + nx * 4, pt[1] + ny * 4);
          ctx.stroke();

          const tStr = fmtTick(tv, fmtSpec);
          maxTickW = Math.max(maxTickW, ctx.measureText(tStr).width);
          let tx = pt[0] + nx * 8;
          let ty = pt[1] + ny * 8;
          const maxRight = availW3D() - 8;
          tx = clamp(tx, 10, maxRight);
          ty = clamp(ty, titleTop, cv.height - 10);
          ctx.textAlign = align;
          ctx.textBaseline = base;
          ctx.fillText(tStr, tx, ty);
        }

        const labelText = axisTexts[axisIdx];
        if (!labelText) continue;

        ctx.font = "13px sans-serif";
        const maxRight = availW3D();
        const lblOut = Math.max(28, 18 + Math.abs(nx) * maxTickW * 0.85);
        let lx = mx + nx * lblOut;
        let ly = my + ny * Math.max(26, 18 + Math.abs(ny) * 14);
        const tw = ctx.measureText(labelText).width;
        const th = 14;
        if (align === "left") lx = clamp(lx, 8, Math.max(8, maxRight - 8 - tw));
        else if (align === "right") lx = clamp(lx, Math.min(maxRight - 8, 8 + tw), maxRight - 8);
        else lx = clamp(lx, Math.min(maxRight - 8, 8 + tw / 2), Math.max(8, maxRight - 8 - tw / 2));

        if (base === "top") ly = clamp(ly, titleTop, Math.max(titleTop, cv.height - 8 - th));
        else if (base === "bottom") ly = clamp(ly, Math.min(cv.height - 8, titleTop + th), cv.height - 8);
        else ly = clamp(ly, Math.min(cv.height - 8, titleTop + th / 2), Math.max(titleTop, cv.height - 8 - th / 2));

        ctx.textAlign = align;
        ctx.textBaseline = base;
        ctx.fillText(labelText, lx, ly);
      }
      ctx.textBaseline = "alphabetic";

      // 3D Legend (respecting legendPos, actual Canvas font metrics, clamping & truncation)
      const items3D = [
        ...(m.surfaces || []).filter((sf) => sf.label).map((sf) => ({ label: sf.label, kind: "surface", color: sf.swatch })),
        ...m.series.filter((s) => s.label).map((s) => ({ label: s.label, kind: s.kind, color: s.color, size: s.size, filled: s.filled }))
      ];
      if (items3D.length > 0 && m.legendPos !== "hidden") {
        ctx.font = LEGEND_FONT;
        const padX = 10, padY = 6, swatchW = 16, gap = 8, rowH = 18;
        const maxBoxW = Math.max(60, cv.width - 24);
        const maxTextW = Math.max(20, maxBoxW - 2 * padX - swatchW - gap);
        const maxRows = Math.max(1, Math.floor((cv.height - 24 - 2 * padY) / rowH));
        const rows3D = [];
        const measure3D = (txt) => ctx.measureText(txt).width;
        const fit3D = (txt, limitW) => {
          const fw = measure3D(txt);
          if (fw <= limitW) return { text: txt, width: fw };
          const chars = Array.from(txt);
          while (chars.length > 0) {
            chars.pop();
            const cand = chars.join("") + "…";
            const w = measure3D(cand);
            if (w <= limitW) return { text: cand, width: w };
          }
          return { text: "…", width: Math.min(limitW, measure3D("…")) };
        };
        if (items3D.length <= maxRows) {
          for (const it of items3D) {
            const fitted = fit3D(it.label, maxTextW);
            rows3D.push({ kind: it.kind, color: it.color, size: it.size, filled: it.filled, label: fitted.text, tw: fitted.width, hasSwatch: true });
          }
        } else {
          const keep = maxRows - 1;
          for (let i = 0; i < keep; i++) {
            const it = items3D[i];
            const fitted = fit3D(it.label, maxTextW);
            rows3D.push({ kind: it.kind, color: it.color, size: it.size, filled: it.filled, label: fitted.text, tw: fitted.width, hasSwatch: true });
          }
          const summary = fit3D(`… (+${items3D.length - keep} more)`, Math.max(20, maxBoxW - 2 * padX));
          rows3D.push({ label: summary.text, tw: summary.width, hasSwatch: false });
        }
        const contentW = Math.max(...rows3D.map((r) => (r.hasSwatch ? swatchW + gap + r.tw + 4 : r.tw + 4)));
        const lw = Math.min(maxBoxW, Math.max(60, Math.ceil(2 * padX + contentW)));
        const lh = 2 * padY + rows3D.length * rowH;
        const rawLx = (m.legendPos === "ul" || m.legendPos === "ll") ? 12 : (availW3D() - lw - 12);
        const rawLy = (m.legendPos === "ll" || m.legendPos === "lr") ? (cv.height - lh - 12) : 12;
        const lx = Math.max(6, Math.min(Math.max(6, availW3D() - lw - 6), rawLx));
        const ly = Math.max(6, Math.min(Math.max(6, cv.height - lh - 6), rawLy));
        ctx.fillStyle = THEME.legendBg;
        ctx.strokeStyle = THEME.legendBorder;
        ctx.lineWidth = 1;
        ctx.fillRect(lx, ly, lw, lh);
        ctx.strokeRect(lx, ly, lw, lh);
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        rows3D.forEach((it, i) => {
          const rowCy = ly + padY + i * rowH + rowH / 2;
          const sx = lx + padX;
          let textX = sx;
          if (it.hasSwatch) {
            if (it.kind === "surface") {
              ctx.fillStyle = it.color;
              ctx.fillRect(sx, rowCy - 4.5, swatchW, 9);
            } else if (it.kind === "line") {
              ctx.strokeStyle = it.color;
              ctx.lineWidth = Math.min(5, Math.max(1, it.size));
              ctx.beginPath();
              ctx.moveTo(sx, rowCy);
              ctx.lineTo(sx + swatchW, rowCy);
              ctx.stroke();
            } else {
              ctx.beginPath();
              ctx.arc(sx + swatchW / 2, rowCy, Math.min(5, Math.max(2.5, it.size)), 0, Math.PI * 2);
              if (it.filled) { ctx.fillStyle = it.color; ctx.fill(); }
              else { ctx.strokeStyle = it.color; ctx.lineWidth = 1.8; ctx.stroke(); }
            }
            textX = sx + swatchW + gap;
          }
          ctx.fillStyle = THEME.fg;
          ctx.fillText(it.label, textX, rowCy);
        });
        ctx.textBaseline = "alphabetic";
      }

      // Optional 3D vertical Colorbar on the right of the <canvas>
      if (m.cb && m.cb.stops && m.cb.stops.length > 0) {
        const barX = availW3D() + 12, barW = 14;
        const barY0 = (m.title ? 44 : 22), barY1 = cv.height - 26, barH = Math.max(20, barY1 - barY0);
        const grad = ctx.createLinearGradient(0, barY0 + barH, 0, barY0);
        const last = Math.max(1, m.cb.stops.length - 1);
        m.cb.stops.forEach((col, si) => grad.addColorStop(si / last, col));
        ctx.fillStyle = grad;
        ctx.fillRect(barX, barY0, barW, barH);
        ctx.strokeStyle = THEME.fg;
        ctx.lineWidth = 1;
        ctx.strokeRect(barX, barY0, barW, barH);

        const cbTicks = computeTicks(m.cb.zr, false, m.cb.ticks || 6);
        ctx.font = "11px sans-serif";
        ctx.fillStyle = THEME.fg;
        ctx.textAlign = "left";
        ctx.textBaseline = "middle";
        for (const tz of cbTicks) {
          const fz = dataToFrac(tz, m.cb.zr, false);
          if (fz === null || fz < -1e-4 || fz > 1 + 1e-4) continue;
          const sy = barY0 + (1 - fz) * barH;
          ctx.beginPath();
          ctx.moveTo(barX + barW, sy);
          ctx.lineTo(barX + barW + 4, sy);
          ctx.stroke();
          ctx.fillText(fmtTick(tz, m.cb.zf), barX + barW + 7, sy);
        }
        if (m.cb.label) {
          ctx.save();
          ctx.translate(cv.width - 10, barY0 + barH * 0.5);
          ctx.rotate(Math.PI / 2);
          ctx.font = "13px sans-serif";
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(m.cb.label, 0, 0);
          ctx.restore();
        }
        ctx.textBaseline = "alphabetic";
      }
    };

    cv.addEventListener("contextmenu", (e) => e.preventDefault());
    cv.addEventListener("mousedown", (e) => {
      st.drag = (e.button === 2 || e.button === 1 || e.shiftKey) ? "pan" : "rot";
      st.last = [e.clientX, e.clientY];
    });
    window.addEventListener("mouseup", () => { st.drag = null; });
    window.addEventListener("mousemove", (e) => {
      if (!st.drag || !st.last) return;
      const dx = e.clientX - st.last[0], dy = e.clientY - st.last[1];
      st.last = [e.clientX, e.clientY];
      if (st.drag === "rot") {
        st.yaw = (st.yaw - dx * 0.01) % (Math.PI * 2);
        st.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, st.pitch + dy * 0.01));
      } else {
        const scale = 220 * st.zoom;
        const cy = Math.cos(st.yaw), sy = Math.sin(st.yaw);
        st.pan[0] = Math.max(-10, Math.min(10, st.pan[0] - (dx * cy) / scale));
        st.pan[1] = Math.max(-10, Math.min(10, st.pan[1] + dy / scale));
        st.pan[2] = Math.max(-10, Math.min(10, st.pan[2] + (dx * sy) / scale));
      }
      draw();
    });
    cv.addEventListener("wheel", (e) => {
      e.preventDefault();
      const f = Math.max(0.7, Math.min(1.4, 1 - e.deltaY * 0.0015));
      st.zoom = Math.max(0.25, Math.min(20, st.zoom * f));
      draw();
    }, { passive: false });
    cv.addEventListener("dblclick", () => {
      st.pitch = init.pitch; st.yaw = init.yaw; st.zoom = init.zoom; st.pan = [...init.pan];
      draw();
    });
    draw();
  });
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ColorMap, Point3D, PointData, Series, Series3D, Surface3D};

    #[test]
    fn base64_encoder_matches_rfc4648_test_vectors() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foob"), "Zm9vYg==");
        assert_eq!(encode_base64(b"fooba"), "Zm9vYmE=");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }

    #[test]
    fn html_and_json_escaping_prevent_script_breakout() {
        assert_eq!(escape_html("<a & \"b\">"), "&lt;a &amp; &quot;b&quot;&gt;");
        let json_safe = escape_json_str("bad </script> \"quote\" \n");
        assert!(!json_safe.contains("</script>"));
        assert!(json_safe.contains("\\u003c/script>"));
    }

    #[test]
    fn render_multi_chart_html_embeds_2d_3d_and_image_tiles_cleanly() {
        let chart_2d = GridItem::from(
            SingleChart::new("Decay </script> Test")
                .add_series(Series::histogram("Bins", &[1.0, 1.5, 2.0, 2.2], 2, None))
                .add_series(
                    Series::new(
                        "Counts",
                        SeriesStyle::Scatter {
                            radius: 3,
                            filled: true,
                            color: None,
                        },
                    )
                    .with_points([
                        PointData::new(1.0, 50.0).with_y_err(7.5),
                        PointData::new(2.0, 25.0).with_y_err(5.0),
                    ]),
                )
                .add_series(
                    Series::new(
                        "Phase",
                        SeriesStyle::Line {
                            width: 2,
                            color: Some([30, 136, 229]),
                        },
                    )
                    .on_secondary_y_axis()
                    .with_points([(1.0, -45.0), (2.0, -90.0)]),
                )
                .with_legend_position(LegendPosition::Hidden)
                .x_label("Time")
                .y_label("Counts")
                .y2_label("Phase")
                .with_x_tick_format(TickFormat::minutes_seconds())
                .with_y_tick_format(TickFormat::fixed(1))
                .with_y2_tick_format(TickFormat::unit_fixed(0, "°"))
                .with_linked_x_group("g1"),
        );

        let chart_3d = GridItem::from(
            Chart3D::new("Helix 3D")
                .add_surface(
                    Surface3D::from_fn("Wave", (-1.0, 1.0), (-1.0, 1.0), 4, 4, |x, y| x + y)
                        .with_colormap(ColorMap::Plasma),
                )
                .add_series(
                    Series3D::new(
                        "pts",
                        SeriesStyle::Scatter {
                            radius: 4,
                            filled: true,
                            color: None,
                        },
                    )
                    .with_points([Point3D::new(0.0, 1.0, 2.0), Point3D::new(1.0, 2.0, 3.0)]),
                )
                .with_x_tick_format(TickFormat::unit_fixed(1, " m"))
                .with_z_tick_format(TickFormat::scientific(1))
                .with_legend_position(LegendPosition::UpperLeft),
        );

        let image = GridItem::from(
            RawImage::try_new("2x2 RGB", 2, 2, vec![255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0])
                .expect("valid image"),
        );

        let inputs = [
            HtmlTileInput {
                item: &chart_2d,
                view_2d: View2DTransform::default(),
                camera_3d: None,
            },
            HtmlTileInput {
                item: &chart_3d,
                view_2d: View2DTransform::default(),
                camera_3d: None,
            },
            HtmlTileInput {
                item: &image,
                view_2d: View2DTransform::default(),
                camera_3d: None,
            },
        ];

        let html = render_multi_chart_html("Report <1>", &inputs, (3, 1), 15, 15, ChartTheme::dark());
        assert!(html.contains("<title>Report &lt;1&gt;</title>"));
        assert!(html.contains("grid-template-columns: repeat(1, minmax(0, 1fr))"));
        assert!(html.contains("\"legendPos\":\"hidden\""));
        assert!(html.contains("\"kind\":\"bars\""));
        assert!(html.contains("\"surfaces\":[{"));
        assert!(html.contains("\"ya\":1"));
        assert!(html.contains("\"y2l\":\"Phase\""));
        assert!(html.contains("\"k\":\"tms\""));
        assert!(html.contains("\"k\":\"sci\""));
        assert!(html.contains("<svg"));
        assert!(html.contains("canvas-3d"));
        assert!(html.contains("canvas-img"));
        // Verify `</script>` inside chart title never appears unescaped inside `<script>`.
        assert_eq!(html.matches("</script>").count(), 1);

        // Verify `write_html_file` roundtrip to a temporary path
        let tmp_path = std::env::temp_dir().join(format!(
            "cartesius_test_save_{}.html",
            std::process::id()
        ));
        write_html_file(&tmp_path, &html).expect("save html");
        let loaded = fs::read_to_string(&tmp_path).expect("read saved html");
        let _ = fs::remove_file(&tmp_path);
        assert_eq!(loaded, html);
    }

    #[test]
    fn html_export_samples_surface3d_texture_colors() {
        let tex = RawImage::try_new("Teal", 2, 2, [16, 180, 170].repeat(4)).expect("tex");
        let surf = Surface3D::from_fn("TexSurf", (0.0, 1.0), (0.0, 1.0), 3, 3, |x, y| x + y)
            .with_texture(tex);
        let c3 = Chart3D::new("Textured 3D").add_surface(surf);
        let item = GridItem::from(c3);
        let inputs = [HtmlTileInput {
            item: &item,
            view_2d: View2DTransform::default(),
            camera_3d: Some(Camera3DView {
                pitch: 0.5,
                yaw: 0.5,
                base_scale: 0.7,
                zoom: 1.0,
                pan: (0.0, 0.0, 0.0),
            }),
        }];
        let html = render_multi_chart_html("Tex HTML", &inputs, (1, 1), 10, 10, ChartTheme::light());
        assert!(html.contains("#10b4aa"), "expected sampled texture hex #10b4aa in HTML");
    }

    #[test]
    fn html_export_embeds_2d_heatmap_contours_and_2d_3d_colorbars() {
        use crate::model::Heatmap2D;

        let hm_chart = GridItem::from(
            SingleChart::new("Spectrogram HTML")
                .with_heatmap(
                    Heatmap2D::from_fn((0.0, 2.0), (0.0, 100.0), 8, 6, |t, f| -20.0 * t + 0.1 * f)
                        .with_label("PSD")
                        .with_colormap(ColorMap::Inferno)
                        .with_interpolate(true)
                        .with_contours(3),
                )
                .z_label("Power")
                .with_z_tick_format(TickFormat::unit_fixed(0, " dB")),
        );

        let surf_chart = GridItem::from(
            Chart3D::new("3D Colorbar HTML")
                .add_surface(
                    Surface3D::from_fn("Dipole", (-1.0, 1.0), (-1.0, 1.0), 5, 5, |x, y| x - y)
                        .with_colormap(ColorMap::Coolwarm)
                        .with_z_range(-2.0, 2.0),
                )
                .labels("X", "Y", "Potential")
                .with_colorbar(true),
        );

        let inputs = [
            HtmlTileInput {
                item: &hm_chart,
                view_2d: View2DTransform::default(),
                camera_3d: None,
            },
            HtmlTileInput {
                item: &surf_chart,
                view_2d: View2DTransform::default(),
                camera_3d: None,
            },
        ];

        let html = render_multi_chart_html("Heatmaps", &inputs, (1, 2), 12, 12, ChartTheme::dark());
        assert!(html.contains("\"zl\":\"Power\""));
        assert!(html.contains("\"label\":\"PSD\""));
        assert!(html.contains("\"contours\":["));
        assert!(html.contains("\"cb\":{\"zr\":[-2,2]"));
        assert!(html.contains("#3b4cc0")); // Coolwarm low stop
        assert_eq!(html.matches("</script>").count(), 1);
    }
}
