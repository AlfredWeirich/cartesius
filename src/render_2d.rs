//! 2D Cartesian chart rendering.

use plotters::coord::Shift;
use plotters::prelude::*;

use crate::layout::{
    View2DTransform, default_log_keys_f32, resolve_2d_bounds_with_view, split_and_clip_polyline,
};
use crate::model::{Series, SeriesStyle, SingleChart};
use crate::theme::ChartTheme;

/// Returns the `(left, top, bottom)` label/caption pixel margins reserved around a 2D plot area.
#[must_use]
pub(crate) fn plot_margins_2d(chart: &SingleChart) -> (u32, u32, u32) {
    let left = if chart.y_axis_label.is_some() { 45 } else { 35 };
    let top = if chart.title.is_empty() { 0 } else { 24 };
    let bottom = if chart.x_axis_label.is_some() { 45 } else { 25 };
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
pub(crate) fn draw_single_chart<DB: DrawingBackend>(
    single_chart: &SingleChart,
    view: View2DTransform,
    area: &DrawingArea<DB, Shift>,
    theme: &ChartTheme,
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

    let has_legend = single_chart.series.iter().any(|s| !s.label.is_empty());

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
            if let Some(y_lab) = &single_chart.y_axis_label {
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
            }

            if has_legend
                && let Err(err) = chart
                    .configure_series_labels()
                    .label_font(("sans-serif", 12).into_font().color(&fg))
                    .border_style(theme.legend_border_rgba())
                    .background_style(theme.legend_bg_rgba())
                    .position(SeriesLabelPosition::UpperRight)
                    .draw()
            {
                tracing::warn!(?err, "failed to draw 2D chart legend");
            }
        }
    );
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

/// Draws a single 2D [`Series`] (line or scatter) into `chart`, clipping polylines against
/// `bounds`, filtering non-finite and invalid logarithmic values, and attaching a legend entry
/// whenever `series.label` is non-empty.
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
            let style = ShapeStyle::from(&default_color).stroke_width(width);
            let polylines = split_and_clip_polyline(series.points(), bounds, log_x, log_y);

            if polylines.is_empty() {
                if !series.label.is_empty()
                    && let Ok(anno) = chart.draw_series(LineSeries::new(
                        std::iter::empty::<CTX::From>(),
                        style,
                    ))
                {
                    anno.label(&series.label).legend(move |(x, y)| {
                        PathElement::new([(x, y + 5), (x + 18, y + 5)], style)
                    });
                }
                return;
            }

            for (seg_idx, segment) in polylines.into_iter().enumerate() {
                match chart.draw_series(LineSeries::new(
                    segment.into_iter().map(Into::<CTX::From>::into),
                    style,
                )) {
                    Ok(anno) => {
                        if seg_idx == 0 && !series.label.is_empty() {
                            anno.label(&series.label).legend(move |(x, y)| {
                                PathElement::new([(x, y + 5), (x + 18, y + 5)], style)
                            });
                        }
                    }
                    Err(err) => {
                        tracing::warn!(?err, "failed to draw 2D line series segment");
                    }
                }
            }
        }
        SeriesStyle::Scatter {
            radius: def_radius,
            filled,
            ..
        } => {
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

            match draw_res {
                Ok(anno) => {
                    if !series.label.is_empty() {
                        let legend_r = def_radius.clamp(2, 8) as i32;
                        anno.label(&series.label).legend(move |(x, y)| {
                            let style = if filled {
                                ShapeStyle::from(&default_color).filled()
                            } else {
                                ShapeStyle::from(&default_color).stroke_width(2)
                            };
                            Circle::new((x + 9, y + 5), legend_r, style)
                        });
                    }
                }
                Err(err) => {
                    tracing::warn!(?err, "failed to draw 2D scatter series");
                }
            }
        }
    }
}
