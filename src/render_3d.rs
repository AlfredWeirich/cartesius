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
use plotters::style::text_anchor::{HPos, Pos, VPos};

use crate::layout::{bounds_for_chart_3d, split_and_clip_polyline_3d, transform_bounds_3d};
use crate::model::{Chart3D, SeriesStyle};
use crate::render_2d::{
    LegendEntry, LegendSwatch, colorbar_margin_px, draw_colorbar, draw_legend_box,
};
use crate::theme::ChartTheme;

/// Maximum safe `plotters` projection scale on square tiles so a rotated 3D cube never hits
/// `Rect::truncate` (`0.5 / (0.5 * sqrt(3) * 0.8) ≈ 0.7217`).
pub(crate) const MAX_SAFE_PROJECTION_SCALE: f64 = 0.72;
/// Top outer margin (in px) reserved inside a 3D chart tile below the optional title caption.
pub(crate) const MARGIN_3D_TOP: u32 = 6;
/// Bottom outer margin (in px) reserved inside a 3D chart tile for outer axis ticks and labels.
pub(crate) const MARGIN_3D_BOTTOM: u32 = 14;
/// Left outer margin (in px) reserved inside a 3D chart tile for outer axis ticks and labels.
pub(crate) const MARGIN_3D_LEFT: u32 = 10;
/// Right outer margin (in px) reserved inside a 3D chart tile for outer axis ticks and labels.
pub(crate) const MARGIN_3D_RIGHT: u32 = 10;

/// Computes the aspect-aware safe `plotters` projection scale for a 3D plotting area of
/// `(plot_w, plot_h)` pixels.
///
/// On square and landscape tiles (`plot_w >= plot_h`), the upper clamp stays near
/// [`MAX_SAFE_PROJECTION_SCALE`] (`0.72`) so vertical isometric cube corners remain inside the
/// plotting area without triggering `Rect::truncate`. On tall portrait tiles (`plot_h > plot_w`),
/// the horizontal bound limits cube half-extent by `√2` instead of `√3`, safely permitting scales
/// up to `~0.88` to reclaim extra screen space.
#[must_use]
pub(crate) fn safe_projection_scale(base_scale: f64, plot_w: u32, plot_h: u32) -> f64 {
    let w = f64::from(plot_w.max(1));
    let h = f64::from(plot_h.max(1));
    let min_dim = w.min(h);
    let max_scale_x = (w / min_dim) / (0.8 * std::f64::consts::SQRT_2);
    let max_scale_y = (h / min_dim) / (0.8 * 3.0_f64.sqrt());
    let max_safe = max_scale_x.min(max_scale_y).max(MAX_SAFE_PROJECTION_SCALE);
    base_scale.clamp(0.1, max_safe)
}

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

/// Pre-styled 3D primitive (scatter marker or surface quad) ready for back-to-front painter's
/// sorting.
enum DepthSorted3D {
    /// Circular scatter marker at a 3D data position.
    Marker {
        pos: (f32, f32, f32),
        radius: i32,
        style: ShapeStyle,
    },
    /// Color-mapped surface quadrilateral with an optional wireframe edge outline.
    Quad {
        corners: [(f32, f32, f32); 4],
        fill: RGBAColor,
        wireframe: Option<RGBAColor>,
    },
}

/// Sorts `(depth, payload)` items back-to-front (largest projection distance first)
/// according to `plotters`' `projected_depth` convention.
///
/// Drawing markers in this order ensures nearer points always render on top of farther points.
pub(crate) fn sort_back_to_front<T>(items: &mut [(i32, T)]) {
    items.sort_by_key(|a| std::cmp::Reverse(a.0));
}

/// Selects the active outer cube edge `(start, end)` for axis `axis_idx` (`0 = X`, `1 = Y`,
/// `2 = Z`) using `plotters`' back-panel + closest-edge rule.
///
/// Mirrors `Cartesian3d::draw_axis_panel` and `Cartesian3d::draw_axis` so axis titles follow the
/// actual tick-bearing outer edge smoothly regardless of camera `pitch` and `yaw`.
fn active_axis_edge_3d<FDepth, FProj>(
    axis_idx: usize,
    bounds: ((f32, f32), (f32, f32), (f32, f32)),
    mut projected_depth: FDepth,
    mut project_px: FProj,
) -> ([f32; 3], [f32; 3])
where
    FDepth: FnMut([f32; 3]) -> i32,
    FProj: FnMut([f32; 3]) -> (i32, i32),
{
    let mins = [bounds.0.0, bounds.1.0, bounds.2.0];
    let maxs = [bounds.0.1, bounds.1.1, bounds.2.1];

    // Pick each axis's back-panel coordinate (the side farther from the viewer).
    let mut panel_const = mins;
    for p in 0..3 {
        let mut flipped = mins;
        flipped[p] = maxs[p];
        if projected_depth(mins) < projected_depth(flipped) {
            panel_const[p] = maxs[p];
        }
    }

    // Enumerate the 4 cube edges parallel to `axis_idx` lying on the two orthogonal back panels,
    // then choose the one closest to the camera (tie-breaking on highest pixel Y).
    let mut best_key = (i32::MAX, i32::MAX);
    let mut best_edge = (mins, {
        let mut e = mins;
        e[axis_idx] = maxs[axis_idx];
        e
    });

    for panel_axis in 0..3 {
        if panel_axis == axis_idx {
            continue;
        }
        let other_axis = 3 - axis_idx - panel_axis;
        for &other_val in &[mins[other_axis], maxs[other_axis]] {
            let mut s = mins;
            s[panel_axis] = panel_const[panel_axis];
            s[other_axis] = other_val;
            let mut e = s;
            s[axis_idx] = mins[axis_idx];
            e[axis_idx] = maxs[axis_idx];

            let d_sum = projected_depth(s).saturating_add(projected_depth(e));
            let y_sum = project_px(s).1.saturating_add(project_px(e).1);
            let key = (d_sum, y_sum);
            if key < best_key {
                best_key = key;
                best_edge = (s, e);
            }
        }
    }

    best_edge
}

/// Computes an outward-offset screen coordinate and text anchor `(pos, HPos, VPos)` for a 3D
/// axis edge `(p0, p1)` relative to the projected cube center `center`.
#[must_use]
fn compute_axis_label_placement(
    p0: (i32, i32),
    p1: (i32, i32),
    center: (i32, i32),
    offset_x: f64,
    offset_y: f64,
) -> ((i32, i32), HPos, VPos) {
    let mx = 0.5 * f64::from(p0.0 + p1.0);
    let my = 0.5 * f64::from(p0.1 + p1.1);
    let out_x = mx - f64::from(center.0);
    let out_y = my - f64::from(center.1);

    let ex = f64::from(p1.0 - p0.0);
    let ey = f64::from(p1.1 - p0.1);
    let edge_len = ex.hypot(ey);

    let (nx, ny) = if edge_len >= 12.0 {
        let cand_x = -ey / edge_len;
        let cand_y = ex / edge_len;
        if cand_x * out_x + cand_y * out_y >= 0.0 {
            (cand_x, cand_y)
        } else {
            (-cand_x, -cand_y)
        }
    } else {
        let out_len = out_x.hypot(out_y);
        if out_len > 1e-6 {
            (out_x / out_len, out_y / out_len)
        } else {
            (0.0, 1.0)
        }
    };

    let pos = (
        (mx + nx * offset_x).round() as i32,
        (my + ny * offset_y).round() as i32,
    );

    let (h_pos, v_pos) = if nx.abs() > 0.45 {
        let h = if nx > 0.0 { HPos::Left } else { HPos::Right };
        let v = if ny > 0.45 {
            VPos::Top
        } else if ny < -0.45 {
            VPos::Bottom
        } else {
            VPos::Center
        };
        (h, v)
    } else {
        let v = if ny >= 0.0 { VPos::Top } else { VPos::Bottom };
        (HPos::Center, v)
    };

    (pos, h_pos, v_pos)
}

/// Clamps an anchored label position so the rendered text stays inside the tile boundaries and
/// below the optional chart title banner.
#[must_use]
fn clamp_axis_label_pos(
    pos: (i32, i32),
    h_pos: HPos,
    v_pos: VPos,
    text_size: (i32, i32),
    tile_size: (i32, i32),
    title_top: i32,
) -> (i32, i32) {
    let (text_w, text_h) = text_size;
    let (tile_w, tile_h) = tile_size;
    let pad = 8;
    let right_bound = (tile_w - pad).max(pad);
    let bottom_bound = (tile_h - pad).max(title_top);

    let (min_x, max_x) = match h_pos {
        HPos::Left => (pad, (right_bound - text_w).max(pad)),
        HPos::Right => ((pad + text_w).min(right_bound), right_bound),
        HPos::Center => {
            let half = text_w / 2;
            (
                (pad + half).min(right_bound),
                (right_bound - half).max(pad),
            )
        }
    };
    let (min_y, max_y) = match v_pos {
        VPos::Top => (title_top, (bottom_bound - text_h).max(title_top)),
        VPos::Bottom => ((title_top + text_h).min(bottom_bound), bottom_bound),
        VPos::Center => {
            let half = text_h / 2;
            (
                (title_top + half).min(bottom_bound),
                (bottom_bound - half).max(title_top),
            )
        }
    };

    (
        pos.0.clamp(min_x.min(max_x), min_x.max(max_x)),
        pos.1.clamp(min_y.min(max_y), min_y.max(max_y)),
    )
}

/// Returns the horizontal pixel width reserved on the right side of a [`Chart3D`] tile for its
/// 3D [`crate::Colorbar`] (`0` when no 3D colorbar is active).
#[must_use]
pub(crate) fn colorbar_margin_3d(chart: &Chart3D) -> u32 {
    if chart.has_colorbar() {
        colorbar_margin_px(
            chart.effective_colorbar_label(),
            chart.effective_colorbar_tick_format(),
        )
    } else {
        0
    }
}

/// Renders a single 3D chart into `area` using `camera` and `theme` (including native rotated
/// colorbar labels for headless SVG, PNG, and GIF exports).
pub(crate) fn draw_single_chart_3d<DB: DrawingBackend>(
    chart: &Chart3D,
    camera: Camera3DView,
    area: &DrawingArea<DB, Shift>,
    theme: &ChartTheme,
) {
    let _ = draw_single_chart_3d_full(chart, camera, area, theme, false, true);
}

/// Renders a [`Chart3D`] onto `area`, optionally skipping CPU quad rendering for textured surfaces
/// (when the `wgpu` shader layer renders them natively in `iced`), and returns the exact
/// `plotters` plotting-area pixel range `(x_range, y_range)` for GPU alignment.
#[cfg(test)]
pub(crate) fn draw_single_chart_3d_with_options<DB: DrawingBackend>(
    chart: &Chart3D,
    camera: Camera3DView,
    area: &DrawingArea<DB, Shift>,
    theme: &ChartTheme,
    skip_textured_surfaces: bool,
) -> Option<(std::ops::Range<i32>, std::ops::Range<i32>)> {
    draw_single_chart_3d_full(
        chart,
        camera,
        area,
        theme,
        skip_textured_surfaces,
        !skip_textured_surfaces,
    )
}

/// Full 3D renderer allowing `iced` tiles (`include_native_cb_label = false`) to draw rotated
/// colorbar titles directly on the `iced` canvas while headless SVG/PNG/GIF exports
/// (`include_native_cb_label = true`) render them via `plotters`' `FontTransform::Rotate90`.
pub(crate) fn draw_single_chart_3d_full<DB: DrawingBackend>(
    chart: &Chart3D,
    camera: Camera3DView,
    area: &DrawingArea<DB, Shift>,
    theme: &ChartTheme,
    skip_textured_surfaces: bool,
    include_native_cb_label: bool,
) -> Option<(std::ops::Range<i32>, std::ops::Range<i32>)> {
    if let Some(bg) = theme.background_rgb()
        && let Err(err) = area.fill(&bg)
    {
        tracing::warn!(?err, "failed to fill 3D chart background");
    }

    let (tile_w, tile_h) = area.dim_in_pixel();
    let cb_w = if tile_w > 180 {
        colorbar_margin_3d(chart)
    } else {
        0
    };

    let fg = theme.foreground_rgb();
    let mut cb = ChartBuilder::on(area);
    if !chart.title.is_empty() {
        cb.caption(&chart.title, ("sans-serif", 18).into_font().color(&fg));
    }

    let bounds = transform_bounds_3d(bounds_for_chart_3d(chart), camera.zoom, camera.pan);
    let ((x_min, x_max), (y_min, y_max), (z_min, z_max)) = bounds;

    let mut chart_ctx = match cb
        .margin_top(MARGIN_3D_TOP)
        .margin_bottom(MARGIN_3D_BOTTOM)
        .margin_left(MARGIN_3D_LEFT)
        .margin_right(MARGIN_3D_RIGHT + cb_w)
        .build_cartesian_3d(x_min..x_max, y_min..y_max, z_min..z_max)
    {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(?err, "failed to build 3D chart context");
            return None;
        }
    };

    let plot_pixel_range = chart_ctx.plotting_area().get_pixel_range();
    let (plot_w, plot_h) = chart_ctx.plotting_area().dim_in_pixel();
    let safe_scale = safe_projection_scale(camera.base_scale, plot_w, plot_h);
    chart_ctx.with_projection(|mut pb| {
        pb.pitch = camera.pitch;
        pb.yaw = camera.yaw;
        pb.scale = safe_scale;
        pb.into_matrix()
    });

    let x_fmt_fn = |v: &f32| chart.x_tick_format().format(*v);
    let y_fmt_fn = |v: &f32| chart.y_tick_format().format(*v);
    let z_fmt_fn = |v: &f32| chart.z_tick_format().format(*v);

    let mut axis_conf = chart_ctx.configure_axes();
    axis_conf
        .axis_panel_style(theme.grid_rgba())
        .label_style(("sans-serif", 12).into_font().color(&fg));

    if chart.grid() {
        axis_conf.bold_grid_style(theme.grid_rgba());
        if chart.minor_grid() {
            axis_conf
                .light_grid_style(theme.grid_rgba())
                .max_light_lines(chart.minor_lines().unwrap_or(3));
        } else {
            axis_conf
                .light_grid_style(TRANSPARENT)
                .max_light_lines(0);
        }
    } else {
        axis_conf
            .bold_grid_style(TRANSPARENT)
            .light_grid_style(TRANSPARENT)
            .max_light_lines(0);
    }

    if !chart.x_tick_format().is_auto() {
        axis_conf.x_formatter(&x_fmt_fn);
    }
    if !chart.y_tick_format().is_auto() {
        axis_conf.y_formatter(&y_fmt_fn);
    }
    if !chart.z_tick_format().is_auto() {
        axis_conf.z_formatter(&z_fmt_fn);
    }

    if let Some(n) = chart.x_labels() {
        axis_conf.x_labels(n);
    } else if chart.x_label.is_some() {
        axis_conf.x_labels(3);
    } else if !chart.x_tick_format().is_auto() {
        axis_conf.x_labels(4);
    }
    if let Some(n) = chart.y_labels() {
        axis_conf.y_labels(n);
    } else if chart.y_label.is_some() {
        axis_conf.y_labels(3);
    } else if !chart.y_tick_format().is_auto() {
        axis_conf.y_labels(4);
    }
    if let Some(n) = chart.z_labels() {
        axis_conf.z_labels(n);
    } else if chart.z_label.is_some() {
        axis_conf.z_labels(3);
    } else if !chart.z_tick_format().is_auto() {
        axis_conf.z_labels(4);
    }

    if let Err(err) = axis_conf.draw() {
        tracing::warn!(?err, "failed to draw 3D chart axes");
        return Some(plot_pixel_range);
    }

    // Collect all scatter markers and surface quads so they can be globally depth-sorted
    // (back-to-front painter's algorithm), alongside legend entries drawn last via `draw_legend_box`.
    let mut sorted_primitives: Vec<(i32, DepthSorted3D)> = Vec::new();
    let mut legend_entries: Vec<LegendEntry<'_>> = Vec::new();

    for surface in chart.surfaces() {
        let xs = surface.x_coords();
        let ys = surface.y_coords();
        let zs = surface.z_values();
        let nx = xs.len();
        let ny = ys.len();
        if nx < 2 || ny < 2 || zs.len() < nx * ny {
            continue;
        }

        let (z_lo, z_hi) = surface.resolved_z_range();
        let z_span = z_hi - z_lo;

        if skip_textured_surfaces && surface.texture().is_some() {
            if !surface.label.is_empty() {
                let [r, g, b] = surface
                    .texture()
                    .map_or_else(|| surface.colormap().sample(0.65), |t| t.sample_rgb(0.5, 0.5));
                legend_entries.push(LegendEntry {
                    label: &surface.label,
                    swatch: LegendSwatch::Rect {
                        color: RGBColor(r, g, b),
                    },
                });
            }
            continue;
        }

        let coord = chart_ctx.as_coord_spec();
        let wf_color = (surface.wireframe() && surface.texture().is_none()).then(|| fg.mix(0.28));
        for iy in 0..(ny - 1) {
            let y0 = ys[iy];
            let y1 = ys[iy + 1];
            if !y0.is_finite() || !y1.is_finite() {
                continue;
            }
            for ix in 0..(nx - 1) {
                let x0 = xs[ix];
                let x1 = xs[ix + 1];
                if !x0.is_finite() || !x1.is_finite() {
                    continue;
                }
                let z00 = zs[iy * nx + ix];
                let z10 = zs[iy * nx + ix + 1];
                let z11 = zs[(iy + 1) * nx + ix + 1];
                let z01 = zs[(iy + 1) * nx + ix];
                if !z00.is_finite() || !z10.is_finite() || !z11.is_finite() || !z01.is_finite() {
                    continue;
                }

                // Reject quads completely outside the visible 3D box (when zoomed/panned).
                let qx_min = x0.min(x1);
                let qx_max = x0.max(x1);
                let qy_min = y0.min(y1);
                let qy_max = y0.max(y1);
                let qz_min = z00.min(z10).min(z11).min(z01);
                let qz_max = z00.max(z10).max(z11).max(z01);
                if qx_max < x_min
                    || qx_min > x_max
                    || qy_max < y_min
                    || qy_min > y_max
                    || qz_max < z_min
                    || qz_min > z_max
                {
                    continue;
                }

                let clamp_pt = |(px, py, pz): (f32, f32, f32)| {
                    (
                        px.clamp(x_min, x_max),
                        py.clamp(y_min, y_max),
                        pz.clamp(z_min, z_max),
                    )
                };
                let corners = [
                    clamp_pt((x0, y0, z00)),
                    clamp_pt((x1, y0, z10)),
                    clamp_pt((x1, y1, z11)),
                    clamp_pt((x0, y1, z01)),
                ];
                let cx = 0.25 * (corners[0].0 + corners[1].0 + corners[2].0 + corners[3].0);
                let cy = 0.25 * (corners[0].1 + corners[1].1 + corners[2].1 + corners[3].1);
                let cz = 0.25 * (corners[0].2 + corners[1].2 + corners[2].2 + corners[3].2);
                let depth = coord.projected_depth(&cx, &cy, &cz);

                let [r, g, b] = if let Some(tex) = surface.texture() {
                    let u = (ix as f32 + 0.5) / (nx - 1) as f32;
                    let v = (iy as f32 + 0.5) / (ny - 1) as f32;
                    tex.sample_rgb(u, v)
                } else {
                    let z_norm = if z_span.abs() > f32::EPSILON {
                        (0.25 * (z00 + z10 + z11 + z01) - z_lo) / z_span
                    } else {
                        0.5
                    };
                    surface.colormap().sample(z_norm)
                };
                let fill = RGBColor(r, g, b).mix(surface.alpha());

                sorted_primitives.push((
                    depth,
                    DepthSorted3D::Quad {
                        corners,
                        fill,
                        wireframe: wf_color,
                    },
                ));
            }
        }

        if !surface.label.is_empty() {
            let [r, g, b] = surface.colormap().sample(0.65);
            legend_entries.push(LegendEntry {
                label: &surface.label,
                swatch: LegendSwatch::Rect {
                    color: RGBColor(r, g, b),
                },
            });
        }
    }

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
                    sorted_primitives.push((
                        depth,
                        DepthSorted3D::Marker {
                            pos: (p.x, p.y, p.z),
                            radius: r,
                            style,
                        },
                    ));
                }

                if !series.label.is_empty() {
                    legend_entries.push(LegendEntry {
                        label: &series.label,
                        swatch: LegendSwatch::Scatter {
                            color: default_color,
                            radius: def_radius,
                            filled,
                        },
                    });
                }
            }
            SeriesStyle::Line { width, .. } => {
                let style = ShapeStyle::from(&default_color).stroke_width(width);
                let segments = split_and_clip_polyline_3d(series.points(), bounds);

                for segment in segments {
                    if let Err(err) = chart_ctx.draw_series(LineSeries::new(segment, style)) {
                        tracing::warn!(?err, "failed to draw 3D line series segment");
                    }
                }
                if !series.label.is_empty() {
                    legend_entries.push(LegendEntry {
                        label: &series.label,
                        swatch: LegendSwatch::Line {
                            color: default_color,
                            width,
                        },
                    });
                }
            }
            SeriesStyle::Bars { .. } => {
                tracing::debug!(label = %series.label, "ignoring 2D Bars series style in 3D chart");
            }
        }
    }

    if !sorted_primitives.is_empty() {
        sort_back_to_front(&mut sorted_primitives);
        let draw_res = chart_ctx.draw_series(sorted_primitives.into_iter().flat_map(|(_, prim)| {
            let mut elems: Vec<DynElement<'_, DB, (f32, f32, f32)>> = Vec::with_capacity(2);
            match prim {
                DepthSorted3D::Marker { pos, radius, style } => {
                    elems.push(Circle::new(pos, radius, style).into_dyn());
                }
                DepthSorted3D::Quad {
                    corners,
                    fill,
                    wireframe,
                } => {
                    elems.push(Polygon::new(corners.to_vec(), fill.filled()).into_dyn());
                    if let Some(wf) = wireframe {
                        elems.push(
                            PathElement::new(
                                [corners[0], corners[1], corners[2], corners[3], corners[0]],
                                wf.stroke_width(1),
                            )
                            .into_dyn(),
                        );
                    }
                }
            }
            elems
        }));
        if let Err(err) = draw_res {
            tracing::warn!(?err, "failed to draw depth-sorted 3D primitives");
        }
    }

    // Project the active outer axis edges before dropping `chart_ctx` so we can draw the axis
    // descriptions directly onto `area` without borrow conflicts.
    let (ax_range, ay_range) = area.get_pixel_range();
    let (center_local, projected_axis_edges) = {
        let coord = chart_ctx.as_coord_spec();
        let to_local = |p: [f32; 3]| -> (i32, i32) {
            let (gx, gy) = coord.translate(&(p[0], p[1], p[2]));
            (gx - ax_range.start, gy - ay_range.start)
        };
        let depth_of = |p: [f32; 3]| -> i32 { coord.projected_depth(&p[0], &p[1], &p[2]) };

        let center = to_local([
            0.5 * (x_min + x_max),
            0.5 * (y_min + y_max),
            0.5 * (z_min + z_max),
        ]);
        let labels = [
            chart.x_label.as_deref(),
            chart.y_label.as_deref(),
            chart.z_label.as_deref(),
        ];
        let mut edges = [None, None, None];
        for (idx, lbl) in labels.iter().enumerate() {
            if lbl.is_some() {
                let (s, e) = active_axis_edge_3d(idx, bounds, depth_of, to_local);
                edges[idx] = Some((to_local(s), to_local(e)));
            }
        }
        (center, edges)
    };

    let plot_area = chart_ctx.plotting_area().strip_coord_spec();
    draw_legend_box(&plot_area, &legend_entries, chart.legend_position(), theme);
    drop(chart_ctx);

    let title_top = if chart.title.is_empty() { 8 } else { 28 };
    let labels = [
        chart.x_label.as_deref(),
        chart.y_label.as_deref(),
        chart.z_label.as_deref(),
    ];
    let tick_formats = [
        chart.x_tick_format(),
        chart.y_tick_format(),
        chart.z_tick_format(),
    ];
    for (idx, label) in labels.into_iter().enumerate() {
        let (Some(text), Some((p0, p1))) = (label, projected_axis_edges[idx]) else {
            continue;
        };
        let est_chars = tick_formats[idx].estimated_max_chars();
        let offset_x = (46.0 + (est_chars.saturating_sub(5) as f64) * 4.5).clamp(46.0, 80.0);
        let (pos, h_pos, v_pos) =
            compute_axis_label_placement(p0, p1, center_local, offset_x, 30.0);
        let mut style = ("sans-serif", 14).into_font().color(&fg);
        style.pos = Pos::new(h_pos, v_pos);
        let backend_w = area
            .estimate_text_size(text, &style)
            .map(|(w, _)| w as i32)
            .unwrap_or(0);
        let text_w = backend_w.max((text.chars().count() as i32) * 8 + 4);
        let clamped = clamp_axis_label_pos(
            pos,
            h_pos,
            v_pos,
            (text_w, 16),
            (tile_w.saturating_sub(cb_w) as i32, tile_h as i32),
            title_top,
        );
        if let Err(err) = area.draw_text(text, &style, clamped) {
            tracing::warn!(?err, "failed to draw 3D axis label");
        }
    }

    if cb_w > 0
        && let Some((cmap, z_range)) = chart.colorbar_surface_spec()
    {
        let bar_y0 = (plot_pixel_range.1.start - ay_range.start + 12).max(title_top + 4);
        let bar_y1 = (plot_pixel_range.1.end - ay_range.start - 12).max(bar_y0 + 20);
        draw_colorbar(
            area,
            tile_w.saturating_sub(cb_w) as i32,
            bar_y0,
            bar_y1,
            cmap,
            z_range,
            false,
            chart.effective_colorbar_label(),
            chart.effective_colorbar_tick_format(),
            chart.colorbar().ticks().unwrap_or(6),
            theme,
            include_native_cb_label,
        );
    }

    Some(plot_pixel_range)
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

    #[test]
    fn draw_single_chart_3d_renders_surface_and_scatter_without_panic() {
        use crate::model::{ColorMap, LegendPosition, Point3D, Series3D, Surface3D};

        let surface = Surface3D::from_fn("Wave", (-2.0, 2.0), (-2.0, 2.0), 8, 8, |x, y| {
            (x * x + y * y).sqrt().cos()
        })
        .with_colormap(ColorMap::Turbo);

        let scatter = Series3D::new(
            "Peaks",
            SeriesStyle::Scatter {
                radius: 4,
                filled: true,
                color: Some([255, 80, 0]),
            },
        )
        .with_points([Point3D::new(0.0, 0.0, 1.0)]);

        let chart = Chart3D::new("Surface + Scatter")
            .add_surface(surface)
            .add_series(scatter)
            .with_legend_position(LegendPosition::UpperLeft)
            .labels("X", "Y", "Z");

        let cam = Camera3DView {
            pitch: 0.5,
            yaw: 0.5,
            base_scale: 0.7,
            zoom: 1.0,
            pan: (0.0, 0.0, 0.0),
        };
        let mut buf = vec![255u8; 320 * 240 * 3];
        {
            let root = BitMapBackend::with_buffer(&mut buf, (320, 240)).into_drawing_area();
            draw_single_chart_3d(&chart, cam, &root, &ChartTheme::light());
        }
        assert!(
            buf.as_chunks::<3>().0.iter().any(|px| *px != [255, 255, 255]),
            "expected rendered 3D surface pixels"
        );

        // Rotate across negative pitch and +180° yaw quadrants and confirm axis labels still render cleanly
        for (pitch, yaw) in [
            (-0.5, 0.5 + std::f64::consts::PI),
            (0.4, 0.5 + std::f64::consts::FRAC_PI_2),
            (0.35, 0.5 + 1.5 * std::f64::consts::PI),
        ] {
            let mut rot_buf = vec![255u8; 320 * 240 * 3];
            let rot_cam = Camera3DView {
                pitch,
                yaw,
                ..cam
            };
            {
                let root = BitMapBackend::with_buffer(&mut rot_buf, (320, 240)).into_drawing_area();
                draw_single_chart_3d(&chart, rot_cam, &root, &ChartTheme::light());
            }
            assert!(
                rot_buf
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .any(|px| *px != [255, 255, 255]),
                "expected non-blank rotated 3D chart for pitch={pitch}, yaw={yaw}"
            );
        }
    }

    #[test]
    fn active_axis_edge_follows_rotation_across_quadrants() {
        let bounds = ((0.0_f32, 10.0), (-5.0_f32, 5.0), (1.0_f32, 2.0));
        let project = |p: [f32; 3], pitch: f64, yaw: f64| -> (i32, (i32, i32)) {
            let nx = ((p[0] - 0.0) / 10.0) * 2.0 - 1.0;
            let ny = ((p[1] + 5.0) / 10.0) * 2.0 - 1.0;
            let nz = ((p[2] - 1.0) / 1.0) * 2.0 - 1.0;
            let (cy, sy) = (yaw.cos(), yaw.sin());
            let (cp, sp) = (pitch.cos(), pitch.sin());
            let nx = f64::from(nx);
            let ny = f64::from(ny);
            let nz = f64::from(nz);
            let rx = nx * cy - nz * sy;
            let rz = nx * sy + nz * cy;
            let ry = ny * cp - rz * sp;
            let depth = ny * sp + rz * cp;
            (
                (depth * 1000.0).round() as i32,
                ((160.0 + rx * 100.0) as i32, (120.0 - ry * 100.0) as i32),
            )
        };

        let edge_at = |axis_idx: usize, pitch: f64, yaw: f64| {
            active_axis_edge_3d(
                axis_idx,
                bounds,
                |p| project(p, pitch, yaw).0,
                |p| project(p, pitch, yaw).1,
            )
        };

        for (pitch, yaw) in [
            (0.5, 0.5),
            (0.5, 0.5 + std::f64::consts::FRAC_PI_2),
            (0.5, 0.5 + std::f64::consts::PI),
            (-0.5, 0.5),
        ] {
            for axis_idx in 0..3 {
                let (s, e) = edge_at(axis_idx, pitch, yaw);
                let axis_min = [bounds.0.0, bounds.1.0, bounds.2.0][axis_idx];
                let axis_max = [bounds.0.1, bounds.1.1, bounds.2.1][axis_idx];
                assert_eq!(s[axis_idx], axis_min);
                assert_eq!(e[axis_idx], axis_max);
                for other in 0..3 {
                    if other != axis_idx {
                        assert_eq!(s[other], e[other]);
                    }
                }
            }
        }

        // Rotating 180° in yaw must move the chosen X and Z edges to opposite corners
        assert_ne!(edge_at(0, 0.5, 0.5), edge_at(0, 0.5, 0.5 + std::f64::consts::PI));
        assert_ne!(edge_at(2, 0.5, 0.5), edge_at(2, 0.5, 0.5 + std::f64::consts::PI));
        // Flipping pitch sign moves X/Z edges vertically onto top/opposite face
        assert_ne!(edge_at(0, 0.5, 0.5), edge_at(0, -0.5, 0.5));
    }

    #[test]
    fn safe_projection_scale_respects_bounds_for_landscape_and_portrait() {
        // Lower clamp holds on tiny scales
        assert!((safe_projection_scale(0.01, 400, 300) - 0.1).abs() < 1e-9);

        // Square and landscape tiles stay capped near MAX_SAFE_PROJECTION_SCALE (~0.7217)
        let square = safe_projection_scale(1.0, 400, 400);
        assert!(
            (square - MAX_SAFE_PROJECTION_SCALE).abs() < 0.003,
            "square={square}"
        );
        let landscape = safe_projection_scale(1.0, 640, 400);
        assert!(
            (landscape - MAX_SAFE_PROJECTION_SCALE).abs() < 0.003,
            "landscape={landscape}"
        );

        // Tall portrait tiles safely permit larger scale up to ~0.88 without X clipping
        let portrait = safe_projection_scale(0.95, 300, 600);
        assert!(portrait > 0.85 && portrait <= 0.89, "portrait={portrait}");
        assert!((safe_projection_scale(0.7, 300, 600) - 0.7).abs() < 1e-9);
    }

    #[test]
    fn draw_single_chart_3d_applies_custom_tick_formats_to_svg() {
        use crate::model::{Surface3D, TickFormat};

        let surface = Surface3D::from_fn("Thermal", (0.0, 10.0), (0.0, 10.0), 4, 4, |x, y| {
            300.0 + x + y
        });
        let chart = Chart3D::new("3D Ticks")
            .add_surface(surface)
            .labels("Width", "Depth", "Temp")
            .with_x_tick_format(TickFormat::unit_fixed(0, " mm"))
            .with_y_tick_format(TickFormat::unit_fixed(0, " cm"))
            .with_z_tick_format(TickFormat::unit_fixed(0, " K"));

        let cam = Camera3DView {
            pitch: 0.5,
            yaw: 0.5,
            base_scale: 0.7,
            zoom: 1.0,
            pan: (0.0, 0.0, 0.0),
        };
        let mut svg = String::new();
        {
            let root = SVGBackend::with_string(&mut svg, (480, 360)).into_drawing_area();
            draw_single_chart_3d(&chart, cam, &root, &ChartTheme::light());
            root.present().expect("present 3d svg");
        }
        assert!(svg.contains("mm"), "expected formatted 3D X unit ticks in SVG");
        assert!(svg.contains("cm"), "expected formatted 3D Y unit ticks in SVG");
        assert!(svg.contains(" K"), "expected formatted 3D Z unit ticks in SVG");
    }

    #[test]
    fn chart3d_grid_and_label_count_options_reduce_rendered_svg_grid_lines() {
        use crate::model::Series3D;

        let make_chart = || {
            let s = Series3D::new(
                "Pts",
                SeriesStyle::Scatter {
                    radius: 3,
                    filled: true,
                    color: Some([30, 136, 229]),
                },
            )
            .with_points([(0.0, 0.0, 0.0), (10.0, 10.0, 10.0)]);
            Chart3D::new("3D Grid Test").add_series(s)
        };

        let cam = Camera3DView {
            pitch: 0.5,
            yaw: 0.5,
            base_scale: 0.7,
            zoom: 1.0,
            pan: (0.0, 0.0, 0.0),
        };
        let render_svg = |chart: &Chart3D| -> String {
            let mut svg = String::new();
            {
                let root = SVGBackend::with_string(&mut svg, (480, 360)).into_drawing_area();
                draw_single_chart_3d(chart, cam, &root, &ChartTheme::light());
                root.present().expect("present 3d grid svg");
            }
            svg
        };

        let default_svg = render_svg(&make_chart());
        let one_minor_svg = render_svg(&make_chart().with_minor_lines(1));
        let major_only_svg = render_svg(&make_chart().with_minor_grid(false));
        let no_grid_svg = render_svg(
            &make_chart()
                .with_grid(false)
                .with_x_labels(3)
                .with_y_labels(3)
                .with_z_labels(3),
        );

        let count_lines = |s: &str| s.matches("<line ").count() + s.matches("<polyline ").count();
        assert!(
            count_lines(&one_minor_svg) < count_lines(&default_svg),
            "expected limiting 3D minor lines to 1 to draw fewer grid lines ({} vs {})",
            count_lines(&one_minor_svg),
            count_lines(&default_svg)
        );
        assert!(
            count_lines(&major_only_svg) < count_lines(&one_minor_svg),
            "expected disabling 3D minor grid to draw fewer grid lines than 1 minor line ({} vs {})",
            count_lines(&major_only_svg),
            count_lines(&one_minor_svg)
        );
        assert!(
            count_lines(&no_grid_svg) < count_lines(&major_only_svg),
            "expected disabling 3D grid entirely to draw fewer grid lines ({} vs {})",
            count_lines(&no_grid_svg),
            count_lines(&major_only_svg)
        );
    }

    #[test]
    fn textured_surface_renders_cpu_fallback_and_skips_when_gpu_enabled() {
        use crate::model::{RawImage, Surface3D};

        let img = RawImage::try_new("Solid", 2, 2, [12, 234, 56].repeat(4)).expect("img");
        let surface = Surface3D::from_fn("Tex", (0.0, 1.0), (0.0, 1.0), 4, 4, |x, y| x * y)
            .with_texture(img);
        let chart = Chart3D::new("Textured Fallback").add_surface(surface);
        let cam = Camera3DView {
            pitch: 0.5,
            yaw: 0.5,
            base_scale: 0.7,
            zoom: 1.0,
            pan: (0.0, 0.0, 0.0),
        };

        let mut svg_cpu = String::new();
        {
            let root = SVGBackend::with_string(&mut svg_cpu, (480, 360)).into_drawing_area();
            let range =
                draw_single_chart_3d_with_options(&chart, cam, &root, &ChartTheme::light(), false);
            assert!(range.is_some());
            root.present().expect("present cpu textured svg");
        }
        assert!(
            svg_cpu.contains("#0CEA38"),
            "expected sampled texture RGB #0CEA38 in CPU SVG fallback"
        );

        let mut svg_gpu_base = String::new();
        {
            let root = SVGBackend::with_string(&mut svg_gpu_base, (480, 360)).into_drawing_area();
            let range =
                draw_single_chart_3d_with_options(&chart, cam, &root, &ChartTheme::light(), true);
            assert!(range.is_some());
            root.present().expect("present gpu base svg");
        }
        assert!(
            svg_gpu_base.matches("<polygon ").count() < svg_cpu.matches("<polygon ").count(),
            "expected skipping textured surface quads when GPU layer is active"
        );
    }

    #[test]
    fn chart3d_renders_vertical_colorbar_when_enabled() {
        use crate::model::{ColorMap, Surface3D, TickFormat};

        let surf = Surface3D::from_fn("Wave", (-2.0, 2.0), (-2.0, 2.0), 8, 8, |x, y| x - y)
            .with_colormap(ColorMap::Inferno)
            .with_z_range(-4.0, 4.0);
        let chart = Chart3D::new("3D Colorbar")
            .add_surface(surf)
            .labels("X", "Y", "Intensity")
            .with_z_tick_format(TickFormat::unit_fixed(1, " W"))
            .with_colorbar(true);
        let cam = Camera3DView {
            pitch: 0.5,
            yaw: 0.6,
            base_scale: 0.7,
            zoom: 1.0,
            pan: (0.0, 0.0, 0.0),
        };

        let mut svg = String::new();
        {
            let root = SVGBackend::with_string(&mut svg, (640, 440)).into_drawing_area();
            draw_single_chart_3d(&chart, cam, &root, &ChartTheme::light());
            root.present().expect("present 3d colorbar svg");
        }
        assert!(svg.contains("0.0 W"), "expected formatted colorbar tick in 3D SVG");
        assert!(svg.contains("Intensity"), "expected colorbar/Z label in 3D SVG");
    }
}
