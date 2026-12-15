//! 2D Cartesian chart and vertical error-bar rendering.
//!
//! Renders [`SingleChart`] instances onto any `plotters` [`DrawingBackend`] (both `iced` canvas
//! tiles and headless `BitMapBackend` buffers used in tests) across all four combinations of
//! linear and logarithmic X/Y axes.
//!
//! # Rendering Order
//!
//! 1. Optional tile background fill from [`ChartTheme`].
//! 2. Axis mesh, tick labels, grid lines, and X-axis description (`y_axis_label` is drawn rotated
//!    −90° on the `iced` canvas in `multi_chart::Tile2DView::draw`).
//! 3. Per-series viewport-clipped vertical error bars (`y ± y_err`), drawn **before** markers and
//!    polylines so data points remain visually crisp on top.
//! 4. Clipped 2D polylines (`SeriesStyle::Line`) or scatter markers (`SeriesStyle::Scatter`).
//! 5. Optional upper-right legend box when at least one series has a non-empty label.

use plotters::coord::Shift;
use plotters::prelude::*;
use plotters::style::text_anchor::{HPos, Pos, VPos};

use crate::layout::{
    View2DTransform, default_log_keys_f32, resolve_2d_bounds_with_view, split_and_clip_polyline,
};
use crate::model::{LegendPosition, Series, SeriesStyle, SingleChart};
use crate::theme::ChartTheme;

/// Returns the `(left, top, bottom)` label/caption pixel margins reserved around a 2D plot area.
///
/// This function is the single source of truth shared between `plotters` chart construction
/// ([`draw_single_chart`]), the rotated Y-axis label placement, and all 2D mouse interactions
/// (crosshair, nearest-point snapping, panning, zooming, and box zoom).
///
/// # Defaults
///
/// - `left`: `chart.y_label_area_size()` or `64` px when a Y-axis label is present (`35` px otherwise).
/// - `top`: `24` px when a non-empty title caption is present (`0` px otherwise).
/// - `bottom`: `chart.x_label_area_size()` or `45` px when an X-axis label is present (`25` px otherwise).
#[must_use]
pub(crate) fn plot_margins_2d(chart: &SingleChart) -> (u32, u32, u32) {
    let default_left = if chart.y_axis_label.is_some() { 64 } else { 35 };
    let default_bottom = if chart.x_axis_label.is_some() { 45 } else { 25 };
    let left = chart.y_label_area_size().unwrap_or(default_left);
    let top = if chart.title.is_empty() { 0 } else { 24 };
    let bottom = chart.x_label_area_size().unwrap_or(default_bottom);
    (left, top, bottom)
}

/// Dispatches `ChartBuilder::build_cartesian_2d` across all four linear/logarithmic axis
/// combinations without duplicating rendering code, logging a warning instead of panicking
/// if context construction fails.
macro_rules! with_chart_ctx {
    ($builder:expr, $xr:expr, $yr:expr, $logx:expr, $logy:expr, $xkeys:expr, $ykeys:expr, |$ctx:ident| $body:block) => {{
        match ($logx, $logy) {
            (true, true) => {
                let x_pts = $xkeys
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| default_log_keys_f32(($xr).start, ($xr).end));
                let y_pts = $ykeys
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| default_log_keys_f32(($yr).start, ($yr).end));
                let xspec = ($xr).log_scale().with_key_points(x_pts);
                let yspec = ($yr).log_scale().with_key_points(y_pts);
                match $builder.build_cartesian_2d(xspec, yspec) {
                    Ok(mut $ctx) => $body,
                    Err(err) => {
                        tracing::warn!(?err, "failed to build log-log 2D chart context");
                    }
                }
            }
            (true, false) => {
                let x_pts = $xkeys
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| default_log_keys_f32(($xr).start, ($xr).end));
                let xspec = ($xr).log_scale().with_key_points(x_pts);
                match $builder.build_cartesian_2d(xspec, $yr) {
                    Ok(mut $ctx) => $body,
                    Err(err) => {
                        tracing::warn!(?err, "failed to build log-x 2D chart context");
                    }
                }
            }
            (false, true) => {
                let y_pts = $ykeys
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| default_log_keys_f32(($yr).start, ($yr).end));
                let yspec = ($yr).log_scale().with_key_points(y_pts);
                match $builder.build_cartesian_2d($xr, yspec) {
                    Ok(mut $ctx) => $body,
                    Err(err) => {
                        tracing::warn!(?err, "failed to build log-y 2D chart context");
                    }
                }
            }
            (false, false) => match $builder.build_cartesian_2d($xr, $yr) {
                Ok(mut $ctx) => $body,
                Err(err) => {
                    tracing::warn!(?err, "failed to build linear 2D chart context");
                }
            },
        }
    }};
}

/// Renders a single 2D chart into `area` using `view` and `theme` without panicking on backend
/// or bounds errors.
///
/// Delegates to [`draw_single_chart_with_options`] with `include_native_y_desc = false` because
/// the `iced` canvas tile renders its rotated Y-axis label directly on the cached `iced` frame.
pub(crate) fn draw_single_chart<DB: DrawingBackend>(
    single_chart: &SingleChart,
    view: View2DTransform,
    area: &DrawingArea<DB, Shift>,
    theme: &ChartTheme,
) {
    draw_single_chart_with_options(single_chart, view, area, theme, false);
}

/// Renders a single 2D chart into `area`, optionally delegating `y_axis_label` to `plotters`'
/// `mesh.y_desc(...)` when the target backend (such as `SVGBackend`) natively supports rotated text.
pub(crate) fn draw_single_chart_with_options<DB: DrawingBackend>(
    single_chart: &SingleChart,
    view: View2DTransform,
    area: &DrawingArea<DB, Shift>,
    theme: &ChartTheme,
    include_native_y_desc: bool,
) {
    if let Some(bg) = theme.background_rgb()
        && let Err(err) = area.fill(&bg)
    {
        tracing::warn!(?err, "failed to fill 2D chart background");
    }

    let ((xmin, xmax), (ymin, ymax)) = resolve_2d_bounds_with_view(single_chart, view);
    let fg = theme.foreground_rgb();

    let mut cb = ChartBuilder::on(area);
    if !single_chart.title.is_empty() {
        cb.caption(&single_chart.title, ("sans-serif", 18).into_font().color(&fg));
    }

    let (y_margin, _, x_margin) = plot_margins_2d(single_chart);

    with_chart_ctx!(
        cb.x_label_area_size(x_margin).y_label_area_size(y_margin),
        xmin..xmax,
        ymin..ymax,
        single_chart.log_x(),
        single_chart.log_y(),
        single_chart.log_x_key_points(),
        single_chart.log_y_key_points(),
        |chart| {
            let mut mesh = chart.configure_mesh();
            if let Some(x_lab) = &single_chart.x_axis_label {
                mesh.x_desc(x_lab);
            }
            if include_native_y_desc
                && let Some(y_lab) = &single_chart.y_axis_label
            {
                mesh.y_desc(y_lab);
            }

            if let Err(err) = mesh
                .axis_style(fg)
                .label_style(("sans-serif", 12).into_font().color(&fg))
                .axis_desc_style(("sans-serif", 15).into_font().color(&fg))
                .bold_line_style(theme.grid_rgba())
                .light_line_style(theme.grid_rgba())
                .draw()
            {
                tracing::warn!(?err, "failed to draw 2D chart mesh");
                return;
            }

            let mut legend_entries: Vec<LegendEntry<'_>> = Vec::new();
            for (k, series) in single_chart.series.iter().enumerate() {
                let default_color = resolve_series_color(series.style, k);
                draw_series_impl(
                    &mut chart,
                    series,
                    default_color,
                    (xmin, xmax, ymin, ymax),
                    single_chart.log_x(),
                    single_chart.log_y(),
                );
                if !series.label.is_empty() {
                    let swatch = match series.style {
                        SeriesStyle::Line { width, .. } => LegendSwatch::Line {
                            color: default_color,
                            width,
                        },
                        SeriesStyle::Scatter { radius, filled, .. } => LegendSwatch::Scatter {
                            color: default_color,
                            radius,
                            filled,
                        },
                        SeriesStyle::Bars { .. } => LegendSwatch::Rect {
                            color: default_color,
                        },
                    };
                    legend_entries.push(LegendEntry {
                        label: &series.label,
                        swatch,
                    });
                }
            }

            let plot_area = chart.plotting_area().strip_coord_spec();
            draw_legend_box(
                &plot_area,
                &legend_entries,
                single_chart.legend_position(),
                theme,
            );
        }
    );
}

/// Visual swatch style drawn beside each legend entry.
#[derive(Clone, Copy, Debug)]
pub(crate) enum LegendSwatch {
    /// Horizontal line segment representing a [`SeriesStyle::Line`] series.
    Line { color: RGBColor, width: u32 },
    /// Circular marker representing a [`SeriesStyle::Scatter`] series.
    Scatter {
        color: RGBColor,
        radius: u32,
        filled: bool,
    },
    /// Filled color swatch representing a [`SeriesStyle::Bars`] or [`crate::Surface3D`] item.
    Rect { color: RGBColor },
}

/// A single labeled entry rendered inside [`draw_legend_box`].
#[derive(Clone, Copy, Debug)]
pub(crate) struct LegendEntry<'a> {
    /// Human-readable series or surface label.
    pub label: &'a str,
    /// Swatch symbol rendered to the left of `label`.
    pub swatch: LegendSwatch,
}

/// Conservative per-character pixel-width floor at 12 px `sans-serif`.
///
/// Used alongside `area.estimate_text_size` so legend boxes never clip text when a backend's
/// built-in font metric estimator (e.g. `plotters`' default metric or wide Unicode symbols such
/// as `±`, `σ`, `W`, `M`) underestimates the rendered glyph widths.
#[must_use]
fn estimate_char_width_12px(text: &str) -> i32 {
    let sum: f32 = text
        .chars()
        .map(|ch| match ch {
            'i' | 'l' | 'I' | 'j' | 't' | 'f' | 'r' | '1' | '|' | '.' | ',' | ':' | ';' | '!'
            | '\'' | '"' | '(' | ')' | '[' | ']' | '/' | '\\' | '-' | ' ' => 4.8,
            'W' | 'M' | 'm' | 'w' | '@' | '%' | '±' | 'σ' | 'μ' | 'Ω' | 'Σ' | 'Δ' | '—'
            | '–' | '…' => 10.2,
            c if c.is_ascii_uppercase() => 8.6,
            _ => 7.4,
        })
        .sum();
    (sum.ceil() as i32) + 6
}

/// Measures the rendered pixel width of `text` using the maximum of the backend's estimate and
/// our proportional 12 px floor.
fn measure_legend_text_width<DB: DrawingBackend>(
    area: &DrawingArea<DB, Shift>,
    text: &str,
    style: &TextStyle<'_>,
) -> i32 {
    let backend_w = area
        .estimate_text_size(text, style)
        .map(|(w, _)| w as i32)
        .unwrap_or(0);
    backend_w.max(estimate_char_width_12px(text))
}

/// Truncates `label` with a trailing `"…"` on valid `char` boundaries until it fits within
/// `max_width` pixels, returning the final string and its measured pixel width.
fn truncate_legend_label<DB: DrawingBackend>(
    area: &DrawingArea<DB, Shift>,
    label: &str,
    max_width: i32,
    style: &TextStyle<'_>,
) -> (String, i32) {
    let full_w = measure_legend_text_width(area, label, style);
    if full_w <= max_width {
        return (label.to_owned(), full_w);
    }

    let mut chars: Vec<char> = label.chars().collect();
    while !chars.is_empty() {
        chars.pop();
        let mut candidate: String = chars.iter().collect();
        candidate.push('…');
        let w = measure_legend_text_width(area, &candidate, style);
        if w <= max_width {
            return (candidate, w);
        }
    }

    let ellipsis = String::from("…");
    let w = measure_legend_text_width(area, &ellipsis, style).min(max_width);
    (ellipsis, w)
}

/// Draws a self-contained, measured, viewport-clamped legend box inside `area`.
///
/// Unlike `plotters`' built-in `configure_series_labels().draw()`, this helper:
/// - measures label widths conservatively (`max(backend_estimate, proportional_floor)`),
/// - truncates overly long labels with `"…"` so text can never overflow the legend border,
/// - caps vertical rows to the available height with an `"… (+N more)"` overflow summary, and
/// - centers every swatch vertically against its label baseline across all backends (`iced`, SVG,
///   and bitmap).
pub(crate) fn draw_legend_box<DB: DrawingBackend>(
    area: &DrawingArea<DB, Shift>,
    entries: &[LegendEntry<'_>],
    position: LegendPosition,
    theme: &ChartTheme,
) {
    if entries.is_empty() || position == LegendPosition::Hidden {
        return;
    }

    let (area_w, area_h) = area.dim_in_pixel();
    if area_w < 30 || area_h < 20 {
        return;
    }

    const FONT_SIZE: i32 = 12;
    const ROW_H: i32 = 18;
    const PAD_X: i32 = 10;
    const PAD_Y: i32 = 7;
    const SWATCH_W: i32 = 18;
    const GAP: i32 = 8;
    const MARGIN: i32 = 8;

    let fg = theme.foreground_rgb();
    let mut text_style = ("sans-serif", FONT_SIZE).into_font().color(&fg);
    text_style.pos = Pos::new(HPos::Left, VPos::Center);

    let max_box_w = (area_w as i32 - 2 * MARGIN).max(40);
    let max_text_w = (max_box_w - 2 * PAD_X - SWATCH_W - GAP).max(16);
    let max_rows = ((area_h as i32 - 2 * MARGIN - 2 * PAD_Y) / ROW_H).max(1) as usize;

    let mut rows: Vec<(String, Option<LegendSwatch>, i32)> = Vec::new();
    if entries.len() <= max_rows {
        for entry in entries {
            let (text, w) = truncate_legend_label(area, entry.label, max_text_w, &text_style);
            rows.push((text, Some(entry.swatch), w));
        }
    } else {
        let keep = max_rows - 1;
        for entry in entries.iter().take(keep) {
            let (text, w) = truncate_legend_label(area, entry.label, max_text_w, &text_style);
            rows.push((text, Some(entry.swatch), w));
        }
        let omitted = entries.len() - keep;
        let summary_raw = format!("… (+{omitted} more)");
        let summary_max_w = (max_box_w - 2 * PAD_X).max(16);
        let (summary, w) = truncate_legend_label(area, &summary_raw, summary_max_w, &text_style);
        rows.push((summary, None, w));
    }

    let mut content_w = 0_i32;
    for (_, swatch, tw) in &rows {
        let row_w = if swatch.is_some() {
            SWATCH_W + GAP + *tw
        } else {
            *tw
        };
        content_w = content_w.max(row_w);
    }

    let box_w = (2 * PAD_X + content_w).clamp(40, max_box_w);
    let box_h = 2 * PAD_Y + (rows.len() as i32) * ROW_H;

    let max_x = (area_w as i32 - box_w).max(0);
    let max_y = (area_h as i32 - box_h).max(0);
    let (raw_x, raw_y) = match position {
        LegendPosition::UpperLeft => (MARGIN, MARGIN),
        LegendPosition::UpperRight => (area_w as i32 - box_w - MARGIN, MARGIN),
        LegendPosition::LowerLeft => (MARGIN, area_h as i32 - box_h - MARGIN),
        LegendPosition::LowerRight => (area_w as i32 - box_w - MARGIN, area_h as i32 - box_h - MARGIN),
        LegendPosition::Hidden => return,
    };
    let box_x = raw_x.clamp(0, max_x);
    let box_y = raw_y.clamp(0, max_y);

    if let Err(err) = area.draw(&Rectangle::new(
        [(box_x, box_y), (box_x + box_w, box_y + box_h)],
        theme.legend_bg_rgba().filled(),
    )) {
        tracing::warn!(?err, "failed to draw legend background");
        return;
    }
    if let Err(err) = area.draw(&Rectangle::new(
        [(box_x, box_y), (box_x + box_w, box_y + box_h)],
        theme.legend_border_rgba().stroke_width(1),
    )) {
        tracing::warn!(?err, "failed to draw legend border");
    }

    let sx = box_x + PAD_X;
    for (idx, (label, swatch, _)) in rows.iter().enumerate() {
        let row_cy = box_y + PAD_Y + (idx as i32) * ROW_H + ROW_H / 2;
        let text_x = if let Some(sw) = swatch {
            match *sw {
                LegendSwatch::Line { color, width } => {
                    let style = ShapeStyle::from(&color).stroke_width(width.clamp(1, 5));
                    let _ = area.draw(&PathElement::new([(sx, row_cy), (sx + SWATCH_W, row_cy)], style));
                }
                LegendSwatch::Scatter {
                    color,
                    radius,
                    filled,
                } => {
                    let style = if filled {
                        ShapeStyle::from(&color).filled()
                    } else {
                        ShapeStyle::from(&color).stroke_width(2)
                    };
                    let _ = area.draw(&Circle::new(
                        (sx + SWATCH_W / 2, row_cy),
                        radius.clamp(2, 6) as i32,
                        style,
                    ));
                }
                LegendSwatch::Rect { color } => {
                    let _ = area.draw(&Rectangle::new(
                        [(sx + 1, row_cy - 5), (sx + SWATCH_W - 1, row_cy + 5)],
                        ShapeStyle::from(&color).filled(),
                    ));
                }
            }
            sx + SWATCH_W + GAP
        } else {
            sx
        };

        if let Err(err) = area.draw_text(label, &text_style, (text_x, row_cy)) {
            tracing::warn!(?err, "failed to draw legend label");
        }
    }
}

/// Resolves the `[r, g, b]` color for series `idx`, falling back to `Palette99` when no explicit
/// color override is configured on `style`.
#[must_use]
pub(crate) fn series_rgb(style: SeriesStyle, idx: usize) -> [u8; 3] {
    if let Some(rgb) = style.color() {
        rgb
    } else {
        let (r, g, b) = Palette99::pick(idx).to_rgba().rgb();
        [r, g, b]
    }
}

/// Resolves the `plotters` [`RGBColor`] for series `idx`.
fn resolve_series_color(style: SeriesStyle, idx: usize) -> RGBColor {
    let [r, g, b] = series_rgb(style, idx);
    RGBColor(r, g, b)
}

/// Half-width (in backend pixels) of the horizontal end caps drawn on vertical error bars
/// (`2 * ERROR_BAR_CAP_HALF_PX = 6 px` total cap width).
const ERROR_BAR_CAP_HALF_PX: i32 = 3;

/// Clipped vertical error bar geometry in data coordinates ready for linear or logarithmic
/// rendering.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ClippedErrorBar {
    /// Horizontal data coordinate of the bar.
    x: f32,
    /// Lower vertical endpoint after clipping to `[ymin, ymax]` (and `> 0.0` when `log_y` is active).
    y_lo: f32,
    /// Upper vertical endpoint after clipping to `[ymin, ymax]`.
    y_hi: f32,
    /// Whether the lower end cap lies inside the visible domain and should be drawn.
    draw_low_cap: bool,
    /// Whether the upper end cap lies inside the visible domain and should be drawn.
    draw_high_cap: bool,
}

/// Clips a symmetric vertical error bar (`y ± err`) against the visible 2D plot `bounds`,
/// preserving logarithmic-axis positivity (`> 0.0`) and suppressing end caps on clipped ends.
///
/// Returns `None` if `x`, `y`, or `err` is non-finite, `err <= 0.0`, `x` lies outside `[xmin, xmax]`
/// (or `<= 0.0` on a log-X axis), or the vertical interval `[y - err, y + err]` does not overlap
/// `[ymin, ymax]`.
#[must_use]
fn clip_vertical_error_bar(
    x: f32,
    y: f32,
    err: f32,
    bounds: (f32, f32, f32, f32),
    log_x: bool,
    log_y: bool,
) -> Option<ClippedErrorBar> {
    let (xmin, xmax, ymin, ymax) = bounds;
    if !x.is_finite() || !y.is_finite() || !err.is_finite() || err <= 0.0 {
        return None;
    }
    if (log_x && x <= 0.0) || x < xmin || x > xmax {
        return None;
    }
    if log_y && (ymin <= 0.0 || ymax <= 0.0) {
        return None;
    }

    let raw_lo = y - err;
    let raw_hi = y + err;
    if !raw_hi.is_finite() || (log_y && raw_hi <= 0.0) {
        return None;
    }
    if raw_hi < ymin {
        return None;
    }

    let low_below_log_domain = log_y && raw_lo <= 0.0;
    if !low_below_log_domain && (!raw_lo.is_finite() || raw_lo > ymax) {
        return None;
    }

    let y_lo = if low_below_log_domain {
        ymin
    } else {
        raw_lo.clamp(ymin, ymax)
    };
    let y_hi = raw_hi.clamp(ymin, ymax);
    if y_lo > y_hi {
        return None;
    }

    Some(ClippedErrorBar {
        x,
        y_lo,
        y_hi,
        draw_low_cap: !low_below_log_domain && raw_lo >= ymin && raw_lo <= ymax,
        draw_high_cap: raw_hi >= ymin && raw_hi <= ymax,
    })
}

/// Draws viewport-clipped vertical error bars (`y ± y_err`) with horizontal end caps for all
/// points in `series` that specify a valid positive `y_err`, without drawing an extra midpoint
/// marker or polluting the legend.
///
/// Uses a fast-path early return when no point in `series` carries `y_err`, and batches all stems
/// and caps into two `chart.draw_series(...)` calls so rendering works identically across linear
/// and logarithmic coordinate specs.
fn draw_vertical_error_bars<DB, CTX>(
    chart: &mut ChartContext<DB, CTX>,
    series: &Series,
    default_color: RGBColor,
    bounds: (f32, f32, f32, f32),
    log_x: bool,
    log_y: bool,
) where
    DB: DrawingBackend,
    CTX: CoordTranslate,
    CTX::From: From<(f32, f32)> + Clone + 'static,
{
    if !series.points().iter().any(|p| p.y_err.is_some()) {
        return;
    }

    let bars: Vec<(ClippedErrorBar, ShapeStyle)> = series
        .points()
        .iter()
        .filter_map(|p| {
            let err = p.y_err?;
            let bar = clip_vertical_error_bar(p.x, p.y, err, bounds, log_x, log_y)?;
            let color = p
                .color
                .map(|c| RGBColor(c[0], c[1], c[2]))
                .unwrap_or(default_color);
            let style = ShapeStyle::from(&color).stroke_width(1);
            Some((bar, style))
        })
        .collect();

    if bars.is_empty() {
        return;
    }

    if let Err(err) = chart.draw_series(bars.iter().map(|(bar, style)| {
        let lo: CTX::From = (bar.x, bar.y_lo).into();
        let hi: CTX::From = (bar.x, bar.y_hi).into();
        PathElement::new([lo, hi], *style)
    })) {
        tracing::warn!(?err, "failed to draw 2D vertical error bar stems");
    }

    if let Err(err) = chart.draw_series(bars.iter().flat_map(|(bar, style)| {
        let low_cap = bar.draw_low_cap.then(|| {
            let c: CTX::From = (bar.x, bar.y_lo).into();
            EmptyElement::at(c)
                + PathElement::new(
                    [(-ERROR_BAR_CAP_HALF_PX, 0), (ERROR_BAR_CAP_HALF_PX, 0)],
                    *style,
                )
        });
        let high_cap = bar.draw_high_cap.then(|| {
            let c: CTX::From = (bar.x, bar.y_hi).into();
            EmptyElement::at(c)
                + PathElement::new(
                    [(-ERROR_BAR_CAP_HALF_PX, 0), (ERROR_BAR_CAP_HALF_PX, 0)],
                    *style,
                )
        });
        low_cap.into_iter().chain(high_cap)
    })) {
        tracing::warn!(?err, "failed to draw 2D vertical error bar caps");
    }
}

/// Draws a single 2D [`Series`] (line, scatter, or vertical bars) into `chart`, clipping
/// geometry against `bounds`, filtering non-finite and invalid logarithmic values, rendering any
/// per-point vertical error bars, and attaching a legend entry whenever `series.label` is non-empty.
fn draw_series_impl<DB, CTX>(
    chart: &mut ChartContext<DB, CTX>,
    series: &Series,
    default_color: RGBColor,
    bounds: (f32, f32, f32, f32),
    log_x: bool,
    log_y: bool,
) where
    DB: DrawingBackend,
    CTX: CoordTranslate,
    CTX::From: From<(f32, f32)> + Clone + 'static,
{
    let (xmin, xmax, ymin, ymax) = bounds;

    match series.style {
        SeriesStyle::Line { width, .. } => {
            draw_vertical_error_bars(chart, series, default_color, bounds, log_x, log_y);
            let style = ShapeStyle::from(&default_color).stroke_width(width);
            let polylines = split_and_clip_polyline(series.points(), bounds, log_x, log_y);

            if polylines.is_empty() {
                return;
            }

            for segment in polylines {
                if let Err(err) = chart.draw_series(LineSeries::new(
                    segment.into_iter().map(Into::<CTX::From>::into),
                    style,
                )) {
                    tracing::warn!(?err, "failed to draw 2D line series segment");
                }
            }
        }
        SeriesStyle::Scatter {
            radius: def_radius,
            filled,
            ..
        } => {
            draw_vertical_error_bars(chart, series, default_color, bounds, log_x, log_y);
            let draw_res = chart.draw_series(series.points().iter().filter_map(|p| {
                if !p.x.is_finite()
                    || !p.y.is_finite()
                    || (log_x && p.x <= 0.0)
                    || (log_y && p.y <= 0.0)
                    || p.x < xmin
                    || p.x > xmax
                    || p.y < ymin
                    || p.y > ymax
                {
                    return None;
                }

                let color = p
                    .color
                    .map(|c| RGBColor(c[0], c[1], c[2]))
                    .unwrap_or(default_color);
                let r = p.radius.unwrap_or(def_radius) as i32;

                let style = if filled {
                    ShapeStyle::from(&color).filled()
                } else {
                    ShapeStyle::from(&color).stroke_width(2)
                };

                let c: CTX::From = (p.x, p.y).into();
                Some(Circle::new(c, r, style))
            }));

            if let Err(err) = draw_res {
                tracing::warn!(?err, "failed to draw 2D scatter series");
            }
        }
        SeriesStyle::Bars { .. } => {
            let half_w = crate::layout::infer_bar_width(series) * 0.5;
            let base_y = if log_y { ymin } else { 0.0_f32.clamp(ymin, ymax) };

            let bars: Vec<(f32, f32, f32, f32, RGBColor)> = series
                .points()
                .iter()
                .filter_map(|p| {
                    if !p.x.is_finite()
                        || !p.y.is_finite()
                        || (log_x && p.x <= 0.0)
                        || (log_y && p.y <= 0.0)
                    {
                        return None;
                    }
                    let x0 = (p.x - half_w).max(xmin);
                    let x1 = (p.x + half_w).min(xmax);
                    if (log_x && x0 <= 0.0) || x0 >= x1 {
                        return None;
                    }

                    let raw_lo = p.y.min(base_y);
                    let raw_hi = p.y.max(base_y);
                    if raw_hi < ymin || raw_lo > ymax {
                        return None;
                    }
                    let y0 = raw_lo.clamp(ymin, ymax);
                    let y1 = raw_hi.clamp(ymin, ymax);
                    if y0 >= y1 {
                        return None;
                    }

                    let color = p
                        .color
                        .map(|c| RGBColor(c[0], c[1], c[2]))
                        .unwrap_or(default_color);
                    Some((x0, y0, x1, y1, color))
                })
                .collect();

            let draw_res = chart.draw_series(bars.iter().map(|&(x0, y0, x1, y1, color)| {
                let c0: CTX::From = (x0, y0).into();
                let c1: CTX::From = (x1, y1).into();
                Rectangle::new([c0, c1], ShapeStyle::from(&color).filled())
            }));

            if let Err(err) = draw_res {
                tracing::warn!(?err, "failed to draw 2D bar series");
            }

            if !bars.is_empty()
                && let Err(err) = chart.draw_series(bars.iter().map(|&(x0, y0, x1, y1, color)| {
                    let c0: CTX::From = (x0, y0).into();
                    let c1: CTX::From = (x1, y1).into();
                    Rectangle::new([c0, c1], ShapeStyle::from(&color.mix(0.85)).stroke_width(1))
                }))
            {
                tracing::warn!(?err, "failed to draw 2D bar outlines");
            }

            // Draw error bars after filled bar rectangles so bars never occlude their uncertainty stems.
            draw_vertical_error_bars(chart, series, default_color, bounds, log_x, log_y);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::PointData;

    #[test]
    fn clip_vertical_error_bar_handles_linear_log_and_viewport_clipping() {
        let bounds = (0.0, 10.0, 0.0, 100.0);

        // Fully visible linear error bar keeps both caps
        let bar = clip_vertical_error_bar(5.0, 50.0, 10.0, bounds, false, false).expect("visible");
        assert_eq!(bar.y_lo, 40.0);
        assert_eq!(bar.y_hi, 60.0);
        assert!(bar.draw_low_cap && bar.draw_high_cap);

        // Clipped at top suppresses upper cap only
        let top_clipped =
            clip_vertical_error_bar(5.0, 95.0, 20.0, bounds, false, false).expect("top clipped");
        assert_eq!(top_clipped.y_lo, 75.0);
        assert_eq!(top_clipped.y_hi, 100.0);
        assert!(top_clipped.draw_low_cap);
        assert!(!top_clipped.draw_high_cap);

        // Point above viewport whose error bar extends back into viewport is still drawn
        let overhanging =
            clip_vertical_error_bar(5.0, 110.0, 25.0, bounds, false, false).expect("overhanging");
        assert_eq!(overhanging.y_lo, 85.0);
        assert_eq!(overhanging.y_hi, 100.0);
        assert!(overhanging.draw_low_cap);
        assert!(!overhanging.draw_high_cap);

        // Completely outside viewport or invalid error is rejected
        assert!(clip_vertical_error_bar(5.0, 130.0, 10.0, bounds, false, false).is_none());
        assert!(clip_vertical_error_bar(12.0, 50.0, 10.0, bounds, false, false).is_none());
        assert!(clip_vertical_error_bar(5.0, 50.0, 0.0, bounds, false, false).is_none());
        assert!(clip_vertical_error_bar(5.0, 50.0, -5.0, bounds, false, false).is_none());
        assert!(clip_vertical_error_bar(5.0, 50.0, f32::NAN, bounds, false, false).is_none());

        // Logarithmic Y axis clamps y - err <= 0.0 to ymin and suppresses bottom cap
        let log_bounds = (0.0, 10.0, 1.0, 1000.0);
        let log_bar =
            clip_vertical_error_bar(5.0, 5.0, 12.0, log_bounds, false, true).expect("log bar");
        assert_eq!(log_bar.y_lo, 1.0);
        assert_eq!(log_bar.y_hi, 17.0);
        assert!(!log_bar.draw_low_cap);
        assert!(log_bar.draw_high_cap);
    }

    #[test]
    fn draw_single_chart_renders_error_bars_on_linear_and_log_charts() {
        let theme = ChartTheme::light();

        // Linear scatter + line with error bars under zoom
        let scatter = Series::new(
            "Measured",
            SeriesStyle::Scatter {
                radius: 3,
                filled: true,
                color: Some([200, 40, 40]),
            },
        )
        .with_points([
            PointData::new(1.0, 10.0).with_y_err(3.0),
            PointData::new(2.0, 20.0).with_y_err(15.0).with_color(235, 125, 20),
            PointData::new(3.0, 5.0).with_y_err(8.0),
        ]);
        let line = Series::new(
            "Curve",
            SeriesStyle::Line {
                width: 2,
                color: Some([30, 120, 220]),
            },
        )
        .with_points([
            PointData::new(1.0, 11.0).with_y_err(1.5),
            PointData::new(2.0, 18.0).with_y_err(2.0),
            PointData::new(3.0, 7.0).with_y_err(1.0),
        ]);

        let linear_chart = SingleChart::new("Error Bars Linear")
            .add_series(scatter.clone())
            .add_series(line);
        let mut buf_linear = vec![255u8; 320 * 240 * 3];
        {
            let root =
                BitMapBackend::with_buffer(&mut buf_linear, (320, 240)).into_drawing_area();
            draw_single_chart(
                &linear_chart,
                View2DTransform {
                    pan_x: 0.0,
                    pan_y: 0.0,
                    zoom_x: 1.5,
                    zoom_y: 2.0,
                },
                &root,
                &theme,
            );
        }
        assert!(
            buf_linear
                .as_chunks::<3>()
                .0
                .iter()
                .any(|px| *px != [255, 255, 255]),
            "expected non-blank linear chart pixels"
        );

        // Semi-log chart with y - err <= 0.0 renders cleanly without panic
        let log_chart = SingleChart::new("Error Bars Semi-Log")
            .add_series(scatter)
            .log_scale(false, true);
        let mut buf_log = vec![255u8; 320 * 240 * 3];
        {
            let root = BitMapBackend::with_buffer(&mut buf_log, (320, 240)).into_drawing_area();
            draw_single_chart(&log_chart, View2DTransform::default(), &root, &theme);
        }
        assert!(
            buf_log
                .as_chunks::<3>()
                .0
                .iter()
                .any(|px| *px != [255, 255, 255]),
            "expected non-blank semi-log chart pixels"
        );
    }

    #[test]
    fn plot_margins_2d_respects_defaults_and_custom_overrides() {
        let plain = SingleChart::new("");
        assert_eq!(plot_margins_2d(&plain), (35, 0, 25));

        let labeled = SingleChart::new("Title").x_label("X").y_label("Y");
        assert_eq!(plot_margins_2d(&labeled), (64, 24, 45));

        let custom = labeled.with_y_label_area_size(80).with_x_label_area_size(52);
        assert_eq!(custom.y_label_area_size(), Some(80));
        assert_eq!(custom.x_label_area_size(), Some(52));
        assert_eq!(plot_margins_2d(&custom), (80, 24, 52));
    }

    #[test]
    fn draw_single_chart_renders_bars_and_legend_positions_headlessly() {
        use crate::model::LegendPosition;

        let hist = Series::histogram("Histogram", &[1.0, 1.2, 2.5, 2.7, 2.9, 4.1], 3, Some([30, 136, 229]));
        let chart = SingleChart::new("Histogram Test")
            .add_series(hist)
            .with_legend_position(LegendPosition::LowerLeft);

        let mut buf = vec![255u8; 320 * 240 * 3];
        {
            let root = BitMapBackend::with_buffer(&mut buf, (320, 240)).into_drawing_area();
            draw_single_chart(&chart, View2DTransform::default(), &root, &ChartTheme::light());
        }
        assert!(
            buf.as_chunks::<3>().0.iter().any(|px| *px != [255, 255, 255]),
            "expected rendered histogram pixels"
        );

        let hidden_chart = chart.with_legend_position(LegendPosition::Hidden);
        let mut buf_hidden = vec![255u8; 320 * 240 * 3];
        {
            let root = BitMapBackend::with_buffer(&mut buf_hidden, (320, 240)).into_drawing_area();
            draw_single_chart(
                &hidden_chart,
                View2DTransform::default(),
                &root,
                &ChartTheme::light(),
            );
        }
        assert_ne!(buf, buf_hidden, "hiding legend should change rendered pixels");
    }

    #[test]
    fn estimate_char_width_distinguishes_wide_unicode_and_narrow_glyphs() {
        let narrow = estimate_char_width_12px("iiii");
        let uppercase = estimate_char_width_12px("ABCD");
        let wide = estimate_char_width_12px("WWWW");
        let unicode_wide = estimate_char_width_12px("±σμΩ");

        assert!(narrow < uppercase, "narrow={narrow}, uppercase={uppercase}");
        assert!(uppercase < wide, "uppercase={uppercase}, wide={wide}");
        assert_eq!(unicode_wide, wide);
    }

    #[test]
    fn draw_legend_box_clamps_and_truncates_on_narrow_canvases() {
        let entries = [
            LegendEntry {
                label: "Very Long Measured Signal Name With Wide Glyphs (±σ / MMM / WWW)",
                swatch: LegendSwatch::Line {
                    color: RGBColor(30, 136, 229),
                    width: 2,
                },
            },
            LegendEntry {
                label: "Detector Efficiency Channel Alpha Beta Gamma Delta",
                swatch: LegendSwatch::Scatter {
                    color: RGBColor(0, 150, 136),
                    radius: 4,
                    filled: true,
                },
            },
            LegendEntry {
                label: "Histogram Bins (15 buckets)",
                swatch: LegendSwatch::Rect {
                    color: RGBColor(230, 81, 0),
                },
            },
            LegendEntry {
                label: "Fourth Overflow Entry",
                swatch: LegendSwatch::Scatter {
                    color: RGBColor(120, 40, 180),
                    radius: 4,
                    filled: false,
                },
            },
            LegendEntry {
                label: "Fifth Overflow Entry",
                swatch: LegendSwatch::Line {
                    color: RGBColor(40, 40, 40),
                    width: 3,
                },
            },
        ];

        let theme = ChartTheme::dark();
        for pos in [
            LegendPosition::UpperLeft,
            LegendPosition::UpperRight,
            LegendPosition::LowerLeft,
            LegendPosition::LowerRight,
        ] {
            let mut buf = vec![0u8; 160 * 90 * 3];
            {
                let root = BitMapBackend::with_buffer(&mut buf, (160, 90)).into_drawing_area();
                draw_legend_box(&root, &entries, pos, &theme);
            }
            assert!(
                buf.iter().any(|&b| b != 0),
                "expected legend box pixels for {pos:?}"
            );
        }

        // Hidden leaves canvas untouched
        let mut hidden_buf = vec![0u8; 160 * 90 * 3];
        {
            let root =
                BitMapBackend::with_buffer(&mut hidden_buf, (160, 90)).into_drawing_area();
            draw_legend_box(&root, &entries, LegendPosition::Hidden, &theme);
        }
        assert!(hidden_buf.iter().all(|&b| b == 0));

        // Verify SVG output actually truncates overly wide labels with "…" and includes "(+N more)"
        let svg_path = std::env::temp_dir().join(format!(
            "cartesius_legend_trunc_{}.svg",
            std::process::id()
        ));
        {
            let root = SVGBackend::new(&svg_path, (160, 90)).into_drawing_area();
            draw_legend_box(&root, &entries, LegendPosition::UpperRight, &theme);
            root.present().expect("present svg");
        }
        let svg = std::fs::read_to_string(&svg_path).expect("read svg");
        let _ = std::fs::remove_file(&svg_path);
        assert!(svg.contains('…'), "expected truncated ellipsis in narrow SVG");
        assert!(svg.contains("more)"), "expected overflow row summary in short SVG");
    }
}
