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
    View2DTransform, bounds_for_chart_3d, calculate_grid, resolve_2d_bounds_with_view,
};
use crate::model::{Chart3D, GridItem, RawImage, SeriesStyle, SingleChart};
use crate::render_2d::{draw_single_chart_with_options, plot_margins_2d, series_rgb};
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
    space_x: u32,
    space_y: u32,
    theme: ChartTheme,
) -> String {
    let (_, cols) = calculate_grid(tiles.len());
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
                append_2d_metadata_json(&mut meta_2d_json, chart, tile.view_2d);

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

/// Appends full JSON scene & metadata for a 2D chart tile so the browser runtime can support
/// interactive drag-panning, cursor-centered wheel zooming, `Cmd`/`Ctrl` box-zooming, double-click
/// reset, `linked_x_group` synchronization, and nearest-point `y ± σ` tooltips.
fn append_2d_metadata_json(out: &mut String, chart: &SingleChart, view: View2DTransform) {
    let (left, top, bottom) = plot_margins_2d(chart);
    let right_pad = 10_u32;
    let plot_x0 = left as f32;
    let plot_y0 = top as f32;
    let plot_w = (EXPORT_TILE_W.saturating_sub(left + right_pad)).max(1) as f32;
    let plot_h = (EXPORT_TILE_H.saturating_sub(top + bottom)).max(1) as f32;
    let (x_range, y_range) = resolve_2d_bounds_with_view(chart, view);

    let group_json = match chart.linked_x_group() {
        Some(g) => format!("\"{}\"", escape_json_str(g)),
        None => "null".to_owned(),
    };

    let _ = write!(
        out,
        r#"{{"title":"{}","xl":"{}","yl":"{}","rect":[{plot_x0},{plot_y0},{plot_w},{plot_h}],"xr":[{},{}],"yr":[{},{}],"logX":{},"logY":{},"crosshair":{},"group":{group_json},"seriesDefs":["#,
        escape_json_str(&chart.title),
        escape_json_str(chart.x_axis_label.as_deref().unwrap_or("")),
        escape_json_str(chart.y_axis_label.as_deref().unwrap_or("")),
        json_f32(x_range.0),
        json_f32(x_range.1),
        json_f32(y_range.0),
        json_f32(y_range.1),
        chart.log_x(),
        chart.log_y(),
        chart.crosshair(),
    );

    for (k, s) in chart.series.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        let [dr, dg, db] = series_rgb(s.style, k);
        let (kind, size_or_width, filled) = match s.style {
            SeriesStyle::Line { width, .. } => ("line", width, true),
            SeriesStyle::Scatter { radius, filled, .. } => ("scatter", radius, filled),
        };
        let _ = write!(
            out,
            r##"{{"label":"{}","kind":"{kind}","size":{size_or_width},"filled":{filled},"color":"#{dr:02x}{dg:02x}{db:02x}","pts":["##,
            escape_json_str(&s.label),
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

    let _ = write!(
        out,
        r#"{{"title":"{}","xl":"{}","yl":"{}","zl":"{}","bounds":[[{},{}],[{},{}],[{},{}]],"pitch":{:.6},"yaw":{:.6},"scale":{:.6},"zoom":{:.6},"pan":[{:.6},{:.6},{:.6}],"series":["#,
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

    for (k, s) in chart.series.iter().enumerate() {
        if k > 0 {
            out.push(',');
        }
        let [dr, dg, db] = series_rgb(s.style, k);

        let (kind, size_or_width, filled) = match s.style {
            SeriesStyle::Line { width, .. } => ("line", width, true),
            SeriesStyle::Scatter { radius, filled, .. } => ("scatter", radius, filled),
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
    out.push_str("]}");
}

/// Appends Base64-encoded RGB8 image metadata for a [`RawImage`] tile.
fn append_image_json(out: &mut String, img: &RawImage) {
    let b64 = encode_base64(img.pixels());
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
  const fmt = (v) => {
    if (!Number.isFinite(v)) return String(v);
    const a = Math.abs(v);
    if (a >= 10000 || (a > 0 && a < 0.001)) return v.toExponential(2);
    const s = v.toFixed(3).replace(/\.?0+$/, "");
    return s === "-0" ? "0" : s;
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

    const renderChart = () => {
      const [x0, y0, pw, ph] = m.rect;
      const x1 = x0 + pw, y1 = y0 + ph;
      const xr = visXr(), yr = visYr();
      const xTicks = computeTicks(xr, m.logX, 7);
      const yTicks = computeTicks(yr, m.logY, 6);

      let parts = [`<svg viewBox="0 0 640 440" preserveAspectRatio="xMidYMid meet" xmlns="${SVG_NS}">`];
      parts.push(`<defs><clipPath id="clip2d-${idx}"><rect x="${x0}" y="${y0}" width="${pw}" height="${ph}"/></clipPath></defs>`);

      if (m.title) {
        parts.push(`<text x="320" y="17" text-anchor="middle" fill="${THEME.fg}" font-size="16" font-weight="500">${escXml(m.title)}</text>`);
      }

      // Grid lines & tick labels
      let gridD = "";
      for (const tx of xTicks) {
        const fx = dataToFrac(tx, xr, m.logX);
        if (fx === null || fx < -1e-4 || fx > 1 + 1e-4) continue;
        const sx = x0 + fx * pw;
        gridD += `M${sx.toFixed(2)},${y0}V${y1}`;
        parts.push(`<line x1="${sx.toFixed(2)}" y1="${y1}" x2="${sx.toFixed(2)}" y2="${y1 + 4}" stroke="${THEME.fg}" stroke-width="1"/>`);
        parts.push(`<text x="${sx.toFixed(2)}" y="${y1 + 16}" text-anchor="middle" fill="${THEME.fg}" font-size="11">${escXml(fmt(tx))}</text>`);
      }
      for (const ty of yTicks) {
        const fy = dataToFrac(ty, yr, m.logY);
        if (fy === null || fy < -1e-4 || fy > 1 + 1e-4) continue;
        const sy = y0 + (1 - fy) * ph;
        gridD += `M${x0},${sy.toFixed(2)}H${x1}`;
        parts.push(`<line x1="${x0 - 4}" y1="${sy.toFixed(2)}" x2="${x0}" y2="${sy.toFixed(2)}" stroke="${THEME.fg}" stroke-width="1"/>`);
        parts.push(`<text x="${x0 - 7}" y="${(sy + 3.5).toFixed(2)}" text-anchor="end" fill="${THEME.fg}" font-size="11">${escXml(fmt(ty))}</text>`);
      }
      if (gridD) parts.push(`<path d="${gridD}" stroke="${THEME.grid}" stroke-width="1" fill="none"/>`);
      parts.push(`<rect x="${x0}" y="${y0}" width="${pw}" height="${ph}" fill="none" stroke="${THEME.fg}" stroke-width="1"/>`);

      if (m.xl) {
        parts.push(`<text x="${(x0 + pw * 0.5).toFixed(1)}" y="434" text-anchor="middle" fill="${THEME.fg}" font-size="13.5">${escXml(m.xl)}</text>`);
      }
      if (m.yl) {
        const cy = (y0 + ph * 0.5).toFixed(1);
        parts.push(`<text x="13" y="${cy}" text-anchor="middle" fill="${THEME.fg}" font-size="13.5" transform="rotate(-90, 13, ${cy})">${escXml(m.yl)}</text>`);
      }

      // Clipped data layer: error bars first, then lines / scatter points
      parts.push(`<g clip-path="url(#clip2d-${idx})">`);
      for (const s of m.seriesDefs) {
        for (const p of s.pts) {
          if (!p || p[2] === null) continue;
          if ((m.logX && p[0] <= 0) || (m.logY && p[1] <= 0)) continue;
          const fx = dataToFrac(p[0], xr, m.logX);
          if (fx === null || fx < -0.05 || fx > 1.05) continue;
          const sx = x0 + fx * pw;
          const rawLo = p[1] - p[2], rawHi = p[1] + p[2];
          if (m.logY && rawHi <= 0) continue;
          const lowClamped = m.logY && rawLo <= 0;
          const fyLo = lowClamped ? 0 : dataToFrac(rawLo, yr, m.logY);
          const fyHi = dataToFrac(rawHi, yr, m.logY);
          if (fyLo === null || fyHi === null) continue;
          const syLo = y0 + (1 - fyLo) * ph;
          const syHi = y0 + (1 - fyHi) * ph;
          const col = p[3] || s.color;
          let ebD = `M${sx.toFixed(2)},${syLo.toFixed(2)}V${syHi.toFixed(2)}`;
          if (!lowClamped) ebD += `M${(sx - 3).toFixed(2)},${syLo.toFixed(2)}H${(sx + 3).toFixed(2)}`;
          ebD += `M${(sx - 3).toFixed(2)},${syHi.toFixed(2)}H${(sx + 3).toFixed(2)}`;
          parts.push(`<path d="${ebD}" stroke="${col}" stroke-width="1" fill="none"/>`);
        }

        if (s.kind === "line") {
          let d = "", penDown = false;
          for (const p of s.pts) {
            if (!p || (m.logX && p[0] <= 0) || (m.logY && p[1] <= 0)) { penDown = false; continue; }
            const fx = dataToFrac(p[0], xr, m.logX);
            const fy = dataToFrac(p[1], yr, m.logY);
            if (fx === null || fy === null || !Number.isFinite(fx) || !Number.isFinite(fy)) { penDown = false; continue; }
            const sx = x0 + fx * pw, sy = y0 + (1 - fy) * ph;
            d += `${penDown ? "L" : "M"}${sx.toFixed(2)},${sy.toFixed(2)}`;
            penDown = true;
          }
          if (d) parts.push(`<path d="${d}" stroke="${s.color}" stroke-width="${s.size}" fill="none"/>`);
        } else {
          for (const p of s.pts) {
            if (!p || (m.logX && p[0] <= 0) || (m.logY && p[1] <= 0)) continue;
            const fx = dataToFrac(p[0], xr, m.logX);
            const fy = dataToFrac(p[1], yr, m.logY);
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

      // Legend box (upper-right)
      const labeled = m.seriesDefs.filter((s) => s.label && s.label.length > 0);
      if (labeled.length > 0) {
        const maxLen = Math.max(...labeled.map((s) => s.label.length));
        const lw = Math.max(90, maxLen * 6.8 + 36);
        const lh = labeled.length * 18 + 10;
        const lx = x1 - lw - 8, ly = y0 + 8;
        parts.push(`<rect x="${lx}" y="${ly}" width="${lw}" height="${lh}" rx="3" fill="${THEME.legendBg}" stroke="${THEME.legendBorder}" stroke-width="1"/>`);
        labeled.forEach((s, i) => {
          const rowY = ly + 14 + i * 18;
          if (s.kind === "line") {
            parts.push(`<line x1="${lx + 8}" y1="${rowY - 4}" x2="${lx + 24}" y2="${rowY - 4}" stroke="${s.color}" stroke-width="${s.size}"/>`);
          } else if (s.filled) {
            parts.push(`<circle cx="${lx + 16}" cy="${rowY - 4}" r="${Math.min(5, Math.max(2.5, s.size))}" fill="${s.color}"/>`);
          } else {
            parts.push(`<circle cx="${lx + 16}" cy="${rowY - 4}" r="${Math.min(5, Math.max(2.5, s.size))}" fill="none" stroke="${s.color}" stroke-width="1.8"/>`);
          }
          parts.push(`<text x="${lx + 30}" y="${rowY}" fill="${THEME.fg}" font-size="11.5">${escXml(s.label)}</text>`);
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

    const entry = { idx, el, m, st, visXr, visYr, renderChart, hide: hideHover };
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
      const xr = visXr(), yr = visYr();
      let best = null, bestD2 = 28 * 28;
      for (const s of m.seriesDefs) {
        for (const p of s.pts) {
          if (!p) continue;
          const fx = dataToFrac(p[0], xr, m.logX);
          const fy = dataToFrac(p[1], yr, m.logY);
          if (fx === null || fy === null || fx < 0 || fx > 1 || fy < 0 || fy > 1) continue;
          const sx = x0 + fx * pw;
          const sy = y0 + (1 - fy) * ph;
          const dx = sx - vx;
          const d2 = vyOrNull === null ? dx * dx : dx * dx + (sy - vyOrNull) * (sy - vyOrNull);
          if (d2 <= bestD2) {
            bestD2 = d2;
            best = { x: p[0], y: p[1], err: p[2], color: p[3] || s.color, label: s.label, sx, sy };
          }
        }
      }
      return best;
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
        const errTxt = snap.err !== null ? ` \u00b1 ${fmt(snap.err)}` : "";
        placeTooltip(snap.sx, snap.sy, snap.label, `x: ${fmt(snap.x)}   y: ${fmt(snap.y)}${errTxt}`);
      } else {
        halo.setAttribute("visibility", "hidden");
        dot.setAttribute("visibility", "hidden");
        tt.hidden = true;
      }
    };

    // Initial vector render so subsequent drag/zoom transitions have zero style shift
    renderChart();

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
      const xr = visXr(), yr = visYr();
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
        const errTxt = snap.err !== null ? ` \u00b1 ${fmt(snap.err)}` : "";
        placeTooltip(snap.sx, snap.sy, snap.label, `x: ${fmt(snap.x)}   y: ${fmt(snap.y)}${errTxt}`);
      } else {
        halo.setAttribute("visibility", "hidden");
        dot.setAttribute("visibility", "hidden");
        const dataY = fracToData(1 - (vy - y0) / ph, yr, m.logY);
        placeTooltip(vx, vy, "", `x: ${fmt(dataX)}   y: ${fmt(dataY)}`);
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
      const scale = Math.min(cv.width, cv.height) * 0.42 * Math.min(0.72, Math.max(0.1, m.scale));
      return [cv.width * 0.5 + rx * scale, cv.height * 0.54 - ry * scale, depth];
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

      ctx.fillStyle = THEME.fg;
      ctx.font = "13px sans-serif";
      ctx.textAlign = "left";
      if (m.xl) { const p = project(x1, y0, z0, bds); ctx.fillText(` ${m.xl}`, p[0], p[1]); }
      if (m.yl) { const p = project(x0, y1, z0, bds); ctx.fillText(` ${m.yl}`, p[0], p[1]); }
      if (m.zl) { const p = project(x0, y0, z1, bds); ctx.fillText(` ${m.zl}`, p[0], p[1]); }

      const markers = [];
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
        } else {
          for (const pt of s.pts) {
            if (!pt) continue;
            if (pt[0] < x0 || pt[0] > x1 || pt[1] < y0 || pt[1] > y1 || pt[2] < z0 || pt[2] > z1) continue;
            const pr = project(pt[0], pt[1], pt[2], bds);
            markers.push({
              x: pr[0], y: pr[1], d: pr[2],
              r: pt[4] !== null ? pt[4] : s.size,
              c: pt[3] || s.color,
              filled: s.filled
            });
          }
        }
      }
      markers.sort((a, b) => b.d - a.d);
      for (const mk of markers) {
        ctx.beginPath();
        ctx.arc(mk.x, mk.y, mk.r, 0, Math.PI * 2);
        if (mk.filled) { ctx.fillStyle = mk.c; ctx.fill(); }
        else { ctx.strokeStyle = mk.c; ctx.lineWidth = 2; ctx.stroke(); }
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
    use crate::model::{Point3D, PointData, Series, Series3D};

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
                .x_label("Time")
                .y_label("Counts")
                .with_linked_x_group("g1"),
        );

        let chart_3d = GridItem::from(
            Chart3D::new("Helix 3D").add_series(
                Series3D::new(
                    "pts",
                    SeriesStyle::Scatter {
                        radius: 4,
                        filled: true,
                        color: None,
                    },
                )
                .with_points([Point3D::new(0.0, 1.0, 2.0), Point3D::new(1.0, 2.0, 3.0)]),
            ),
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

        let html = render_multi_chart_html("Report <1>", &inputs, 15, 15, ChartTheme::dark());
        assert!(html.contains("<title>Report &lt;1&gt;</title>"));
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
}
