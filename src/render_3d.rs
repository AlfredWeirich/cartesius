//! 3D Cartesian chart rendering.

use plotters::coord::Shift;
use plotters::prelude::*;

use crate::layout::bounds_for_chart_3d;
use crate::model::{Chart3D, SeriesStyle};

/// Renders a single 3D chart into `area` without panicking on backend or data errors.
pub(crate) fn draw_single_chart_3d<DB: DrawingBackend>(
    chart: &Chart3D,
    area: &DrawingArea<DB, Shift>,
) {
    let mut cb = ChartBuilder::on(area);
    if !chart.title.is_empty() {
        cb.caption(&chart.title, ("sans-serif", 18));
    }

    let ((x_min, x_max), (y_min, y_max), (z_min, z_max)) = bounds_for_chart_3d(chart);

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

    chart_ctx.with_projection(|mut pb| {
        pb.pitch = chart.pitch;
        pb.yaw = chart.yaw;
        pb.scale = chart.scale;
        pb.into_matrix()
    });

    let mut axis_conf = chart_ctx.configure_axes();
    axis_conf
        .light_grid_style(BLACK.mix(0.15))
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
        label.map(|text| Text::new(format!("  {text}"), pos, ("sans-serif", 15).into_font()))
    })) {
        tracing::warn!(?err, "failed to draw 3D axis labels");
    }

    let has_legend = chart.series.iter().any(|s| !s.label.is_empty());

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
                let draw_res = chart_ctx.draw_series(series.points().iter().filter_map(|p| {
                    if !p.x.is_finite() || !p.y.is_finite() || !p.z.is_finite() {
                        return None;
                    }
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
                    Some(Circle::new((p.x, p.y, p.z), r, style))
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
                                Circle::new((x + 10, y), legend_r, style)
                            });
                        }
                    }
                    Err(err) => {
                        tracing::warn!(?err, "failed to draw 3D scatter series");
                    }
                }
            }
            SeriesStyle::Line { width, .. } => {
                let style = ShapeStyle::from(&default_color).stroke_width(width);
                let mut segments: Vec<Vec<(f32, f32, f32)>> = Vec::new();
                let mut current: Vec<(f32, f32, f32)> = Vec::new();

                for p in series.points() {
                    if p.x.is_finite() && p.y.is_finite() && p.z.is_finite() {
                        current.push((p.x, p.y, p.z));
                    } else if current.len() >= 2 {
                        segments.push(std::mem::take(&mut current));
                    } else {
                        current.clear();
                    }
                }
                if current.len() >= 2 {
                    segments.push(current);
                }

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

    if has_legend
        && let Err(err) = chart_ctx
            .configure_series_labels()
            .border_style(BLACK.mix(0.5))
            .background_style(WHITE.mix(0.9))
            .position(SeriesLabelPosition::UpperRight)
            .draw()
    {
        tracing::warn!(?err, "failed to draw 3D chart legend");
    }
}
