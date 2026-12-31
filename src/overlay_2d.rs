//! Lightweight interactive 2D canvas overlay drawing (crosshair, nearest-point tooltip, and box zoom).
//!
//! This overlay renders on an `iced` canvas stacked above the cached `plotters` chart tile so that
//! cursor movement, crosshair updates, and box-zoom previews never invalidate or redraw the
//! underlying chart geometry.

use iced::widget::canvas::{Frame, Path, Stroke, Text};
use iced::{Color, Point, Size};

use crate::layout::{
    View2DTransform, data_to_screen_frac, find_nearest_point_2d, resolve_2d_bounds_dual_with_view,
    screen_frac_to_data,
};
use crate::model::{SingleChart, TickFormat, YAxis};
use crate::theme::ChartTheme;

/// Maximum pixel distance from the cursor within which the crosshair snaps to a data point.
const SNAP_RADIUS_PX: f32 = 28.0;

/// Hover source rendered on a 2D chart tile's overlay layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Hover2D {
    /// Cursor is hovering directly inside this tile at local pixel coordinates `(x, y)`.
    Local { x: f32, y: f32 },
    /// A sibling tile in the same `linked_x_group` is hovered at data coordinate `data_x`.
    LinkedX { data_x: f32 },
}

/// Draws the interactive 2D overlay (box-zoom selection, crosshair, nearest-point highlight, and
/// coordinate tooltip) directly on top of the cached Plotters chart without triggering a chart redraw.
///
/// # Arguments
///
/// - `frame`: Target `iced` canvas frame covering the tile bounds.
/// - `chart`: Underlying 2D chart model used for bounds, log flags, and nearest-point snapping.
/// - `view`: Current pan/zoom [`View2DTransform`] of this tile.
/// - `plot_rect`: Inner plotting rectangle `(plot_x0, plot_y0, plot_w, plot_h)` in tile-local pixels.
/// - `hover`: Optional local cursor position or linked-X data coordinate from a sibling tile.
/// - `box_zoom`: Optional `(start, end)` drag corners in tile-local pixels while box-zooming;
///   when active, the crosshair/tooltip is suppressed to keep the selection uncluttered.
/// - `theme`: Active [`ChartTheme`] used for crosshair, marker halo, and tooltip styling.
pub(crate) fn draw_2d_overlay(
    frame: &mut Frame,
    chart: &SingleChart,
    view: View2DTransform,
    plot_rect: (f32, f32, f32, f32),
    hover: Option<Hover2D>,
    box_zoom: Option<(Point, Point)>,
    theme: &ChartTheme,
) {
    let (plot_x0, plot_y0, plot_w, plot_h) = plot_rect;
    let plot_x1 = plot_x0 + plot_w;
    let plot_y1 = plot_y0 + plot_h;

    // 1. Draw active box-zoom selection rectangle (if dragging with Cmd/Ctrl)
    if let Some((start, end)) = box_zoom {
        let x0 = start.x.min(end.x).clamp(plot_x0, plot_x1);
        let x1 = start.x.max(end.x).clamp(plot_x0, plot_x1);
        let y0 = start.y.min(end.y).clamp(plot_y0, plot_y1);
        let y1 = start.y.max(end.y).clamp(plot_y0, plot_y1);
        let w = (x1 - x0).max(0.0);
        let h = (y1 - y0).max(0.0);

        if w >= 1.0 && h >= 1.0 {
            let rect = Path::rectangle(Point::new(x0, y0), Size::new(w, h));
            frame.fill(&rect, Color::from_rgba8(30, 136, 229, 0.16));
            frame.stroke(
                &rect,
                Stroke::default()
                    .with_width(1.5)
                    .with_color(Color::from_rgba8(30, 136, 229, 0.85)),
            );
        }
        return;
    }

    // 2. Draw crosshair + nearest-point snap + tooltip when enabled
    if !chart.crosshair() {
        return;
    }
    let Some(hover_state) = hover else {
        return;
    };

    let (x_range, y_range, y2_range_opt) = resolve_2d_bounds_dual_with_view(chart, view);
    let [fr, fg, fb] = theme.foreground;
    let crosshair_color = Color::from_rgba8(fr, fg, fb, 0.42);
    let crosshair_stroke = Stroke::default().with_width(1.0).with_color(crosshair_color);
    let has_y2 = y2_range_opt.is_some();

    match hover_state {
        Hover2D::Local { x, y } => {
            if x < plot_x0 || x > plot_x1 || y < plot_y0 || y > plot_y1 {
                return;
            }

            let nearest = find_nearest_point_2d(chart, view, plot_rect, x, Some(y), SNAP_RADIUS_PX);
            let (cross_x, cross_y) = nearest.as_ref().map_or((x, y), |m| (m.screen_x, m.screen_y));

            frame.stroke(
                &Path::line(Point::new(cross_x, plot_y0), Point::new(cross_x, plot_y1)),
                crosshair_stroke,
            );
            frame.stroke(
                &Path::line(Point::new(plot_x0, cross_y), Point::new(plot_x1, cross_y)),
                crosshair_stroke,
            );

            if let Some(m) = nearest {
                draw_snap_marker(frame, Point::new(m.screen_x, m.screen_y), m.color, theme);
                let line1 = if m.series_label.is_empty() {
                    None
                } else {
                    Some(m.series_label.as_str())
                };
                let (y_fmt, y_tag) = match (has_y2, m.y_axis) {
                    (false, _) => (chart.y_tick_format(), "y"),
                    (true, YAxis::Primary) => (chart.y_tick_format(), "y1"),
                    (true, YAxis::Secondary) => (chart.y2_tick_format(), "y2"),
                };
                let mut line2 =
                    format_point_coords_with(m.x, m.y, m.y_err, chart.x_tick_format(), y_fmt, y_tag);
                if m.y_axis == YAxis::Primary
                    && let Some(z) = chart.heatmap().and_then(|hm| hm.sample_value(m.x, m.y))
                {
                    line2.push_str("   z: ");
                    line2.push_str(&chart.z_tick_format().format(z));
                }
                draw_tooltip(
                    frame,
                    Point::new(m.screen_x, m.screen_y),
                    plot_rect,
                    line1,
                    &line2,
                    theme,
                );
            } else {
                let fx = f64::from((x - plot_x0) / plot_w);
                let fy = f64::from(1.0 - (y - plot_y0) / plot_h);
                let data_x = screen_frac_to_data(fx, x_range, chart.log_x());
                let data_y1 = screen_frac_to_data(fy, y_range, chart.log_y());
                let hm_sample = chart.heatmap().and_then(|hm| {
                    hm.sample_value(data_x, data_y1)
                        .map(|z| (hm.label.as_str(), z))
                });
                let header = hm_sample
                    .and_then(|(lbl, _)| (!lbl.is_empty()).then_some(lbl));
                let line = match (y2_range_opt, hm_sample) {
                    (Some(y2_range), Some((_, z))) => {
                        let data_y2 = screen_frac_to_data(fy, y2_range, chart.log_y2());
                        format!(
                            "x: {}   y1: {}   y2: {}   z: {}",
                            chart.x_tick_format().format(data_x),
                            chart.y_tick_format().format(data_y1),
                            chart.y2_tick_format().format(data_y2),
                            chart.z_tick_format().format(z),
                        )
                    }
                    (Some(y2_range), None) => {
                        let data_y2 = screen_frac_to_data(fy, y2_range, chart.log_y2());
                        format!(
                            "x: {}   y1: {}   y2: {}",
                            chart.x_tick_format().format(data_x),
                            chart.y_tick_format().format(data_y1),
                            chart.y2_tick_format().format(data_y2),
                        )
                    }
                    (None, Some((_, z))) => format!(
                        "x: {}   y: {}   z: {}",
                        chart.x_tick_format().format(data_x),
                        chart.y_tick_format().format(data_y1),
                        chart.z_tick_format().format(z),
                    ),
                    (None, None) => format!(
                        "x: {}   y: {}",
                        chart.x_tick_format().format(data_x),
                        chart.y_tick_format().format(data_y1),
                    ),
                };
                draw_tooltip(frame, Point::new(x, y), plot_rect, header, &line, theme);
            }
        }
        Hover2D::LinkedX { data_x } => {
            let Some(fx) = data_to_screen_frac(data_x, x_range, chart.log_x()) else {
                return;
            };
            let cross_x = plot_x0 + (fx as f32) * plot_w;
            frame.stroke(
                &Path::line(Point::new(cross_x, plot_y0), Point::new(cross_x, plot_y1)),
                crosshair_stroke,
            );

            if let Some(m) =
                find_nearest_point_2d(chart, view, plot_rect, cross_x, None, SNAP_RADIUS_PX)
            {
                draw_snap_marker(frame, Point::new(m.screen_x, m.screen_y), m.color, theme);
                let line1 = if m.series_label.is_empty() {
                    None
                } else {
                    Some(m.series_label.as_str())
                };
                let (y_fmt, y_tag) = match (has_y2, m.y_axis) {
                    (false, _) => (chart.y_tick_format(), "y"),
                    (true, YAxis::Primary) => (chart.y_tick_format(), "y1"),
                    (true, YAxis::Secondary) => (chart.y2_tick_format(), "y2"),
                };
                let line2 =
                    format_point_coords_with(m.x, m.y, m.y_err, chart.x_tick_format(), y_fmt, y_tag);
                draw_tooltip(
                    frame,
                    Point::new(m.screen_x, m.screen_y),
                    plot_rect,
                    line1,
                    &line2,
                    theme,
                );
            }
        }
    }
}

/// Draws a high-contrast halo ring and colored dot highlighting a snapped 2D data point.
///
/// The outer halo uses the theme's legend background color so the highlighted dot stays clearly
/// legible over both light and dark series lines.
fn draw_snap_marker(frame: &mut Frame, center: Point, rgb: [u8; 3], theme: &ChartTheme) {
    let [br, bg, bb] = theme.legend_background;
    frame.fill(&Path::circle(center, 6.5), Color::from_rgb8(br, bg, bb));
    frame.fill(
        &Path::circle(center, 4.5),
        Color::from_rgb8(rgb[0], rgb[1], rgb[2]),
    );
}

/// Draws a themed tooltip box near `anchor`, automatically flipping sides to stay inside `plot_rect`.
///
/// Width is estimated from the longest line's Unicode character count (`chars().count()`) so
/// multi-byte symbols such as `±` do not inflate the box width.
fn draw_tooltip(
    frame: &mut Frame,
    anchor: Point,
    plot_rect: (f32, f32, f32, f32),
    header: Option<&str>,
    coords_line: &str,
    theme: &ChartTheme,
) {
    let (plot_x0, plot_y0, plot_w, plot_h) = plot_rect;
    let plot_x1 = plot_x0 + plot_w;
    let plot_y1 = plot_y0 + plot_h;

    let max_chars = header
        .map_or(0, |s| s.chars().count())
        .max(coords_line.chars().count()) as f32;
    let box_w = (max_chars * 7.2 + 16.0).max(96.0);
    let box_h = if header.is_some() { 40.0 } else { 24.0 };
    let offset = 12.0;

    // Prefer placing the tooltip above-right of the anchor; flip horizontally/vertically when it
    // would overflow the right or top edge of the plot area.
    let mut x = anchor.x + offset;
    if x + box_w > plot_x1 - 4.0 {
        x = (anchor.x - offset - box_w).max(plot_x0 + 4.0);
    }
    let mut y = anchor.y - offset - box_h;
    if y < plot_y0 + 4.0 {
        y = (anchor.y + offset).min((plot_y1 - box_h - 4.0).max(plot_y0 + 4.0));
    }

    let [br, bg, bb] = theme.legend_background;
    let [rr, rg, rb] = theme.legend_border;
    let [fr, fg, fb] = theme.foreground;

    let bg_rect = Path::rectangle(Point::new(x, y), Size::new(box_w, box_h));
    frame.fill(
        &bg_rect,
        Color::from_rgba8(br, bg, bb, theme.legend_background_alpha.clamp(0.0, 1.0) as f32),
    );
    frame.stroke(
        &bg_rect,
        Stroke::default()
            .with_width(1.0)
            .with_color(Color::from_rgba8(
                rr,
                rg,
                rb,
                theme.legend_border_alpha.clamp(0.0, 1.0) as f32,
            )),
    );

    let text_color = Color::from_rgb8(fr, fg, fb);
    if let Some(title) = header {
        frame.fill_text(Text {
            content: title.to_owned(),
            position: Point::new(x + 8.0, y + 4.0),
            color: text_color,
            size: iced::Pixels(12.0),
            ..Text::default()
        });
        frame.fill_text(Text {
            content: coords_line.to_owned(),
            position: Point::new(x + 8.0, y + 20.0),
            color: text_color,
            size: iced::Pixels(12.0),
            ..Text::default()
        });
    } else {
        frame.fill_text(Text {
            content: coords_line.to_owned(),
            position: Point::new(x + 8.0, y + 5.0),
            color: text_color,
            size: iced::Pixels(12.0),
            ..Text::default()
        });
    }
}

/// Formats a snapped 2D point's coordinates and optional vertical uncertainty (`± y_err`) using
/// explicit [`TickFormat`] instances and a vertical axis tag (`"y"`, `"y1"`, or `"y2"`).
#[must_use]
pub(crate) fn format_point_coords_with(
    x: f32,
    y: f32,
    y_err: Option<f32>,
    x_fmt: &TickFormat,
    y_fmt: &TickFormat,
    y_tag: &str,
) -> String {
    match y_err.filter(|e| e.is_finite() && *e > 0.0) {
        Some(err) => format!(
            "x: {}   {y_tag}: {} \u{00b1} {}",
            x_fmt.format(x),
            y_fmt.format(y),
            y_fmt.format_delta(err),
        ),
        None => format!("x: {}   {y_tag}: {}", x_fmt.format(x), y_fmt.format(y)),
    }
}

/// Formats a snapped 2D point's coordinates and optional vertical uncertainty (`± y_err`) with
/// adaptive formatting for unit tests and default callers.
#[must_use]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn format_point_coords(x: f32, y: f32, y_err: Option<f32>) -> String {
    format_point_coords_with(x, y, y_err, &TickFormat::Auto, &TickFormat::Auto, "y")
}

/// Formats a floating-point coordinate concisely for 2D tooltip display.
///
/// Uses scientific notation (`2.50e4`, `2.50e-4`) for very large (`>= 10_000`) or very small
/// (`< 0.001`) magnitudes, and trims trailing fractional zeros (normalizing `-0` to `"0"`)
/// otherwise.
#[must_use]
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn format_coord(value: f32) -> String {
    crate::model::format_adaptive_f32(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_coord_handles_standard_small_large_and_zero_values() {
        assert_eq!(format_coord(0.0), "0");
        assert_eq!(format_coord(-0.0), "0");
        assert_eq!(format_coord(std::f32::consts::PI), "3.142");
        assert_eq!(format_coord(12.5), "12.5");
        assert_eq!(format_coord(42.0), "42");
        assert_eq!(format_coord(25_000.0), "2.50e4");
        assert_eq!(format_coord(0.00025), "2.50e-4");
    }

    #[test]
    fn format_point_coords_includes_valid_y_err_only() {
        assert_eq!(format_point_coords(2.0, 12.5, Some(0.45)), "x: 2   y: 12.5 ± 0.45");
        assert_eq!(format_point_coords(2.0, 12.5, None), "x: 2   y: 12.5");
        assert_eq!(format_point_coords(2.0, 12.5, Some(0.0)), "x: 2   y: 12.5");
        assert_eq!(format_point_coords(2.0, 12.5, Some(-1.0)), "x: 2   y: 12.5");
        assert_eq!(
            format_point_coords(2.0, 12.5, Some(f32::NAN)),
            "x: 2   y: 12.5"
        );
    }

    #[test]
    fn format_point_coords_with_applies_tick_formats_and_safe_deltas() {
        let time_x = TickFormat::minutes_seconds();
        let temp_y = TickFormat::unit_fixed(1, " °C");
        assert_eq!(
            format_point_coords_with(90.0, 21.5, Some(0.5), &time_x, &temp_y, "y1"),
            "x: 01:30   y1: 21.5 °C ± 0.5 °C"
        );

        let si_y2 = TickFormat::si(1, "Pa");
        let dur_y = TickFormat::hours_minutes_seconds();
        assert_eq!(
            format_point_coords_with(1.0, 2400.0, Some(150.0), &TickFormat::Auto, &si_y2, "y2"),
            "x: 1   y2: 2.4 kPa ± 150.0 Pa"
        );
        // Time delta renders as seconds rather than HH:MM:SS clock time
        assert_eq!(
            format_point_coords_with(0.0, 3661.0, Some(2.5), &TickFormat::Auto, &dur_y, "y"),
            "x: 0   y: 01:01:01 ± 2.5 s"
        );
    }
}
