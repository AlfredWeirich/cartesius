//! 3D Cartesian chart rendering with back-to-front depth sorting and theme support.
//!
//! Renders [`Chart3D`] instances onto any `plotters` [`DrawingBackend`]. Camera zoom and pan are
//! applied in 3D world space (by transforming the visible bounding box via [`transform_bounds_3d`])
//! rather than scaling the projection matrix past [`MAX_SAFE_PROJECTION_SCALE`], which prevents
//! `plotters` from clamping or distorting projected coordinates. Scatter markers across all 3D
//! series are globally depth-sorted (painter's algorithm) so nearer points always occlude farther
//! ones.

use plotters::coord::Shift;
use plotters::prelude::*;

use crate::layout::{bounds_for_chart_3d, split_and_clip_polyline_3d, transform_bounds_3d};
use crate::model::{Chart3D, SeriesStyle};
use crate::theme::ChartTheme;

/// Maximum safe `plotters` projection scale so a rotated 3D cube never hits `Rect::truncate`
/// (`0.5 / (0.5 * sqrt(3) * 0.8) ≈ 0.7217`).
pub(crate) const MAX_SAFE_PROJECTION_SCALE: f64 = 0.72;

/// Effective 3D camera parameters used to render a 3D chart tile.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Camera3DView {
    /// Camera elevation angle in radians.
    pub pitch: f64,
    /// Camera azimuth angle in radians.
    pub yaw: f64,
    /// Base projection scale factor configured on [`Chart3D`].
    pub base_scale: f64,
    /// World-space zoom multiplier applied to the visible 3D bounding box.
    pub zoom: f64,
    /// Normalized `(x, y, z)` pan offset in fractions of the base axis spans.
    pub pan: (f64, f64, f64),
}

/// Pre-styled 3D scatter marker ready for back-to-front painter's sorting.
struct DepthSortedMarker {
    /// 3D data-space position `(x, y, z)`.
    pos: (f32, f32, f32),
    /// Marker radius in backend pixels.
    radius: i32,
    /// Resolved fill or stroke style (including any per-point RGB override).
    style: ShapeStyle,
}

/// Sorts `(depth, payload)` items back-to-front (largest projection distance first)
/// according to `plotters`' `projected_depth` convention.
///
/// Drawing markers in this order ensures nearer points always render on top of farther points.
pub(crate) fn sort_back_to_front<T>(items: &mut [(i32, T)]) {
    items.sort_by_key(|a| std::cmp::Reverse(a.0));
}

/// Renders a single 3D chart into `area` using `camera` and `theme`.
///
/// Zooming and panning transform the visible 3D data volume in world space while keeping the
/// projection scale inside `0.1..=MAX_SAFE_PROJECTION_SCALE`, and clip scatter/line geometry
/// cleanly against the visible 3D box so points and lines never stick to viewport edges.
///
/// # Arguments
///
/// - `chart`: The 3D chart model containing series, axis labels, and title.
/// - `camera`: Effective [`Camera3DView`] combining base orientation with local interactive deltas.
/// - `area`: Target `plotters` drawing area for this tile.
/// - `theme`: Active [`ChartTheme`] for background, axes, labels, and legend styling.
pub(crate) fn draw_single_chart_3d<DB: DrawingBackend>(
    chart: &Chart3D,
    camera: Camera3DView,
    area: &DrawingArea<DB, Shift>,
    theme: &ChartTheme,
) {
    if let Some(bg) = theme.background_rgb()
        && let Err(err) = area.fill(&bg)
    {
        tracing::warn!(?err, "failed to fill 3D chart background");
    }

    let fg = theme.foreground_rgb();
    let mut cb = ChartBuilder::on(area);
    if !chart.title.is_empty() {
        cb.caption(&chart.title, ("sans-serif", 18).into_font().color(&fg));
    }

    let bounds = transform_bounds_3d(bounds_for_chart_3d(chart), camera.zoom, camera.pan);
    let ((x_min, x_max), (y_min, y_max), (z_min, z_max)) = bounds;

    let mut chart_ctx = match cb
        .margin(30)
        .build_cartesian_3d(x_min..x_max, y_min..y_max, z_min..z_max)
    {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(?err, "failed to build 3D chart context");
            return;
        }
    };

    let safe_scale = camera.base_scale.clamp(0.1, MAX_SAFE_PROJECTION_SCALE);
    chart_ctx.with_projection(|mut pb| {
        pb.pitch = camera.pitch;
        pb.yaw = camera.yaw;
        pb.scale = safe_scale;
        pb.into_matrix()
    });

    let mut axis_conf = chart_ctx.configure_axes();
    axis_conf
        .axis_panel_style(theme.grid_rgba())
        .bold_grid_style(theme.grid_rgba())
        .light_grid_style(theme.grid_rgba())
        .label_style(("sans-serif", 12).into_font().color(&fg))
        .max_light_lines(3);

    if chart.x_label.is_some() {
        axis_conf.x_labels(3);
    }
    if chart.y_label.is_some() {
        axis_conf.y_labels(3);
    }
    if chart.z_label.is_some() {
        axis_conf.z_labels(3);
    }

    if let Err(err) = axis_conf.draw() {
        tracing::warn!(?err, "failed to draw 3D chart axes");
        return;
    }

    let axis_labels = [
        (chart.x_label.as_deref(), (x_max, y_min, z_min)),
        (chart.y_label.as_deref(), (x_min, y_max, z_min)),
        (chart.z_label.as_deref(), (x_min, y_min, z_max)),
    ];

    if let Err(err) = chart_ctx.draw_series(axis_labels.into_iter().filter_map(|(label, pos)| {
        label.map(|text| {
            Text::new(
                format!("  {text}"),
                pos,
                ("sans-serif", 15).into_font().color(&fg),
            )
        })
    })) {
        tracing::warn!(?err, "failed to draw 3D axis labels");
    }

    let has_legend = chart.series.iter().any(|s| !s.label.is_empty());

    // Collect all scatter markers across series so they can be globally depth-sorted (back-to-front).
    let mut sorted_markers: Vec<(i32, DepthSortedMarker)> = Vec::new();

    for (k, series) in chart.series.iter().enumerate() {
        let default_color = if let Some([r, g, b]) = series.style.color() {
            RGBColor(r, g, b)
        } else {
            let (r, g, b) = Palette99::pick(k).to_rgba().rgb();
            RGBColor(r, g, b)
        };

        match series.style {
            SeriesStyle::Scatter {
                radius: def_radius,
                filled,
                ..
            } => {
                let coord = chart_ctx.as_coord_spec();
                for p in series.points() {
                    if !p.x.is_finite()
                        || !p.y.is_finite()
                        || !p.z.is_finite()
                        || p.x < x_min
                        || p.x > x_max
                        || p.y < y_min
                        || p.y > y_max
                        || p.z < z_min
                        || p.z > z_max
                    {
                        continue;
                    }
                    let depth = coord.projected_depth(&p.x, &p.y, &p.z);
                    let r = p.radius.unwrap_or(def_radius) as i32;
                    let c = p
                        .color
                        .map(|[r, g, b]| RGBColor(r, g, b))
                        .unwrap_or(default_color);
                    let style = if filled {
                        ShapeStyle::from(&c).filled()
                    } else {
                        ShapeStyle::from(&c).stroke_width(2)
                    };
                    sorted_markers.push((
                        depth,
                        DepthSortedMarker {
                            pos: (p.x, p.y, p.z),
                            radius: r,
                            style,
                        },
                    ));
                }

                // Register legend entry independently of sorted drawing order.
                if !series.label.is_empty()
                    && let Ok(anno) =
                        chart_ctx.draw_series(std::iter::empty::<Circle<(f32, f32, f32), i32>>())
                {
                    let legend_r = def_radius.clamp(2, 8) as i32;
                    anno.label(&series.label).legend(move |(x, y)| {
                        let style = if filled {
                            ShapeStyle::from(&default_color).filled()
                        } else {
                            ShapeStyle::from(&default_color).stroke_width(2)
                        };
                        Circle::new((x + 10, y), legend_r, style)
                    });
                }
            }
            SeriesStyle::Line { width, .. } => {
                let style = ShapeStyle::from(&default_color).stroke_width(width);
                let segments = split_and_clip_polyline_3d(series.points(), bounds);

                if segments.is_empty() {
                    if !series.label.is_empty()
                        && let Ok(anno) = chart_ctx.draw_series(LineSeries::new(
                            std::iter::empty::<(f32, f32, f32)>(),
                            style,
                        ))
                    {
                        anno.label(&series.label)
                            .legend(move |(x, y)| PathElement::new([(x, y), (x + 20, y)], style));
                    }
                    continue;
                }

                for (seg_idx, segment) in segments.into_iter().enumerate() {
                    match chart_ctx.draw_series(LineSeries::new(segment, style)) {
                        Ok(anno) => {
                            if seg_idx == 0 && !series.label.is_empty() {
                                anno.label(&series.label).legend(move |(x, y)| {
                                    PathElement::new([(x, y), (x + 20, y)], style)
                                });
                            }
                        }
                        Err(err) => {
                            tracing::warn!(?err, "failed to draw 3D line series segment");
                        }
                    }
                }
            }
        }
    }

    if !sorted_markers.is_empty() {
        sort_back_to_front(&mut sorted_markers);
        if let Err(err) = chart_ctx
            .draw_series(sorted_markers.into_iter().map(|(_, m)| Circle::new(m.pos, m.radius, m.style)))
        {
            tracing::warn!(?err, "failed to draw depth-sorted 3D scatter markers");
        }
    }

    if has_legend
        && let Err(err) = chart_ctx
            .configure_series_labels()
            .label_font(("sans-serif", 12).into_font().color(&fg))
            .border_style(theme.legend_border_rgba())
            .background_style(theme.legend_bg_rgba())
            .position(SeriesLabelPosition::UpperRight)
            .draw()
    {
        tracing::warn!(?err, "failed to draw 3D chart legend");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sort_back_to_front_places_farther_points_first() {
        let mut pts = vec![(10, "near"), (500, "far"), (120, "mid"), (-50, "closest")];
        sort_back_to_front(&mut pts);
        let order: Vec<&str> = pts.into_iter().map(|(_, label)| label).collect();
        assert_eq!(order, vec!["far", "mid", "near", "closest"]);
    }
}
