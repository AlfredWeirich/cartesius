//! Layout, bounds calculation, logarithmic tick generation, 2D/3D clipping, and snapping helpers.
//!
//! All functions in this module are pure, deterministic math utilities decoupled from `iced` and
//! `plotters` rendering backends so they can be unit-tested headlessly.
//!
//! # Responsibilities
//!
//! - **Grid layout:** [`calculate_grid`] computes near-square `(rows, cols)` dimensions.
//! - **2D bounds & transforms:** [`pad_axis`], [`bounds_for_chart`], [`resolve_2d_bounds_with_view`],
//!   [`transform_axis_2d`], [`apply_box_zoom_2d`], and [`sync_x_view_from_range`] handle linear and
//!   logarithmic axis scaling, error-bar expansion, panning, zooming, and linked-X synchronization.
//! - **2D hover snapping:** [`find_nearest_point_2d`], [`data_to_screen_frac`], and
//!   [`screen_frac_to_data`] map between data coordinates and tile-local pixels.
//! - **2D & 3D clipping:** Liang-Barsky segment clippers ([`clip_segment_to_rect`],
//!   [`clip_segment_to_box_3d`]) and polyline splitters ([`split_and_clip_polyline`],
//!   [`split_and_clip_polyline_3d`]) prevent out-of-bounds geometry from drawing over axes or
//!   connecting across `NaN` gaps.

use std::collections::VecDeque;

use crate::model::{
    Chart3D, Heatmap2D, Point3D, PointData, Series, SeriesStyle, SingleChart, YAxis,
};

/// A `(min, max)` coordinate interval for a single axis.
pub(crate) type AxisBounds = (f32, f32);

/// `(x_bounds, y_bounds, z_bounds)` for a 3D chart.
pub(crate) type Bounds3D = (AxisBounds, AxisBounds, AxisBounds);

/// A 3D coordinate triple `(x, y, z)`.
pub(crate) type Vec3 = (f32, f32, f32);

/// Computes a near-square `(rows, cols)` grid layout for `n` items.
#[must_use]
pub(crate) fn calculate_grid(n: usize) -> (usize, usize) {
    if n == 0 {
        return (1, 1);
    }
    let rows = (n as f64).sqrt().floor() as usize;
    let rows = rows.max(1);
    let cols = n.div_ceil(rows);
    (rows, cols)
}

/// Pads an axis `[min, max]` interval using linear or multiplicative logarithmic padding.
///
/// - **Linear (`is_log == false`):** Expands `[min, max]` by 5 % on each side, or `±1.0` when
///   `min == max`.
/// - **Logarithmic (`is_log == true`):** Expands by 5 % in `log10` space (or `±0.5` decades for a
///   single point), clamping exponents to `[-37.0, 38.0]` so results stay strictly positive and
///   finite in `f32`. Falls back to `(0.1, 10.0)` if inputs are non-finite or non-positive.
#[must_use]
pub(crate) fn pad_axis(min: f32, max: f32, is_log: bool) -> (f32, f32) {
    if is_log {
        if !min.is_finite() || !max.is_finite() || min <= 0.0 || max <= 0.0 {
            return (0.1, 10.0);
        }
        let lmin = min.log10();
        let lmax = max.log10();
        let span = lmax - lmin;
        let pad = if span.abs() < f32::EPSILON {
            0.5
        } else {
            span * 0.05
        };
        let lo = 10f32.powf((lmin - pad).max(-37.0));
        let hi = 10f32.powf((lmax + pad).min(38.0));
        if lo.is_finite() && hi.is_finite() && lo > 0.0 && lo < hi {
            (lo, hi)
        } else {
            (0.1, 10.0)
        }
    } else if (max - min).abs() < f32::EPSILON {
        (min - 1.0, max + 1.0)
    } else {
        let p = (max - min) * 0.05;
        (min - p, max + p)
    }
}

/// Infers the X-axis bar width (in data units) for a [`SeriesStyle::Bars`] series.
///
/// Uses the explicit `bar_width` when finite and strictly positive; otherwise computes `0.8` times
/// the minimum positive horizontal spacing between sorted finite points, falling back to `0.8`
/// when fewer than two distinct X positions are present.
#[must_use]
pub(crate) fn infer_bar_width(series: &Series) -> f32 {
    if let SeriesStyle::Bars {
        bar_width: Some(w), ..
    } = series.style
        && w.is_finite()
        && w > 0.0
    {
        return w;
    }

    let mut xs: Vec<f32> = series
        .points()
        .iter()
        .filter_map(|p| p.x.is_finite().then_some(p.x))
        .collect();
    xs.sort_by(f32::total_cmp);

    let mut min_dx = f32::INFINITY;
    for pair in xs.windows(2) {
        let dx = pair[1] - pair[0];
        if dx.is_finite() && dx > f32::EPSILON {
            min_dx = min_dx.min(dx);
        }
    }

    if min_dx.is_finite() {
        (min_dx * 0.8).max(f32::EPSILON)
    } else {
        0.8
    }
}

/// Computes auto-scaled `(x, y_primary, y_secondary)` bounds for a 2D chart, respecting
/// logarithmic axes, vertical error bars, bar chart widths/baselines, and primary/secondary Y-axis
/// series assignments.
///
/// Only scans axes that have at least one unset manual bound. Horizontal X bounds aggregate all
/// valid points across both [`YAxis::Primary`] and [`YAxis::Secondary`] series; vertical bounds are
/// accumulated independently per Y axis (`y_primary` vs. `y_secondary`).
#[must_use]
pub(crate) fn bounds_for_chart_dual(
    chart: &SingleChart,
) -> (Option<AxisBounds>, Option<AxisBounds>, Option<AxisBounds>) {
    let need_x = chart.x_min().is_none() || chart.x_max().is_none();
    let need_y1 = chart.y_min().is_none() || chart.y_max().is_none();
    let need_y2 = chart.has_secondary_y() && (chart.y2_min().is_none() || chart.y2_max().is_none());

    if !need_x && !need_y1 && !need_y2 {
        return (None, None, None);
    }

    let log_x = chart.log_x();
    let log_y1 = chart.log_y();
    let log_y2 = chart.log_y2();

    let mut xmin = f32::INFINITY;
    let mut xmax = f32::NEG_INFINITY;
    let mut y1min = f32::INFINITY;
    let mut y1max = f32::NEG_INFINITY;
    let mut y2min = f32::INFINITY;
    let mut y2max = f32::NEG_INFINITY;
    let mut has_x = false;
    let mut has_y1 = false;
    let mut has_y2 = false;

    // Seed X and primary Y bounds from an attached Heatmap2D (if valid for active linear/log axes).
    // Heatmap domains fit tightly edge-to-edge against the axes unless overlaid series extend beyond them.
    let mut hm_x_domain: Option<AxisBounds> = None;
    let mut hm_y1_domain: Option<AxisBounds> = None;
    if let Some(hm) = chart.heatmap().filter(|h| !h.is_empty()) {
        let (hx0, hx1) = hm.x_range();
        if need_x && hx0.is_finite() && hx1.is_finite() && hx0 < hx1 && (!log_x || hx1 > 0.0) {
            let eff_x0 = if log_x && hx0 <= 0.0 {
                (hx1 * 1e-3).max(f32::MIN_POSITIVE)
            } else {
                hx0
            };
            if eff_x0 < hx1 {
                xmin = xmin.min(eff_x0);
                xmax = xmax.max(hx1);
                has_x = true;
                hm_x_domain = Some((eff_x0, hx1));
            }
        }

        let (hy0, hy1) = hm.y_range();
        if need_y1 && hy0.is_finite() && hy1.is_finite() && hy0 < hy1 && (!log_y1 || hy1 > 0.0) {
            let eff_y0 = if log_y1 && hy0 <= 0.0 {
                (hy1 * 1e-3).max(f32::MIN_POSITIVE)
            } else {
                hy0
            };
            if eff_y0 < hy1 {
                y1min = y1min.min(eff_y0);
                y1max = y1max.max(hy1);
                has_y1 = true;
                hm_y1_domain = Some((eff_y0, hy1));
            }
        }
    }

    for series in &chart.series {
        let is_sec = series.y_axis() == YAxis::Secondary;
        let eff_log_y = if is_sec { log_y2 } else { log_y1 };
        let need_series_y = if is_sec { need_y2 } else { need_y1 };
        let is_bars = matches!(series.style, SeriesStyle::Bars { .. });
        let half_w = if is_bars {
            infer_bar_width(series) * 0.5
        } else {
            0.0
        };
        let mut series_has_finite = false;

        for p in series.points() {
            if !p.x.is_finite() || !p.y.is_finite() {
                continue;
            }
            if (log_x && p.x <= 0.0) || (eff_log_y && p.y <= 0.0) {
                continue;
            }
            series_has_finite = true;
            if need_x {
                if is_bars {
                    let x_lo = p.x - half_w;
                    let x_hi = p.x + half_w;
                    xmin = xmin.min(if !log_x || x_lo > 0.0 { x_lo } else { p.x });
                    xmax = xmax.max(if x_hi.is_finite() { x_hi } else { p.x });
                } else {
                    xmin = xmin.min(p.x);
                    xmax = xmax.max(p.x);
                }
                has_x = true;
            }
            if need_series_y {
                let err = p.y_err.filter(|e| e.is_finite() && *e > 0.0);
                let y_lo = match err {
                    Some(e) => {
                        let low = p.y - e;
                        if low.is_finite() && (!eff_log_y || low > 0.0) {
                            low
                        } else {
                            p.y
                        }
                    }
                    None => p.y,
                };
                let y_hi = match err {
                    Some(e) => {
                        let high = p.y + e;
                        if high.is_finite() { high } else { p.y }
                    }
                    None => p.y,
                };
                if is_sec {
                    y2min = y2min.min(y_lo);
                    y2max = y2max.max(y_hi);
                    has_y2 = true;
                } else {
                    y1min = y1min.min(y_lo);
                    y1max = y1max.max(y_hi);
                    has_y1 = true;
                }
            }
        }

        if is_bars && series_has_finite && need_series_y && !eff_log_y {
            if is_sec {
                y2min = y2min.min(0.0);
                y2max = y2max.max(0.0);
            } else {
                y1min = y1min.min(0.0);
                y1max = y1max.max(0.0);
            }
        }
    }

    let x_bounds = has_x.then(|| match hm_x_domain {
        Some((hx0, hx1)) if xmin >= hx0 && xmax <= hx1 => (hx0, hx1),
        _ => pad_axis(xmin, xmax, log_x),
    });
    let y1_bounds = has_y1.then(|| match hm_y1_domain {
        Some((hy0, hy1)) if y1min >= hy0 && y1max <= hy1 => (hy0, hy1),
        _ => pad_axis(y1min, y1max, log_y1),
    });
    let y2_bounds = has_y2.then(|| pad_axis(y2min, y2max, log_y2));
    (x_bounds, y1_bounds, y2_bounds)
}

/// Interactive 2D viewport transform storing normalized pan offsets and per-axis zoom factors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct View2DTransform {
    /// Horizontal pan offset in fractions of the base X axis span (linear or log10 space).
    pub pan_x: f64,
    /// Vertical pan offset in fractions of the base Y axis span (linear or log10 space).
    pub pan_y: f64,
    /// Horizontal zoom factor (`> 1.0` zooms in, `< 1.0` zooms out).
    pub zoom_x: f64,
    /// Vertical zoom factor (`> 1.0` zooms in, `< 1.0` zooms out).
    pub zoom_y: f64,
}

impl Default for View2DTransform {
    fn default() -> Self {
        Self {
            pan_x: 0.0,
            pan_y: 0.0,
            zoom_x: 1.0,
            zoom_y: 1.0,
        }
    }
}

/// Applies normalized `pan` and `zoom` to a single 2D axis interval, operating linearly for
/// linear axes and multiplicatively in log10 space for logarithmic axes.
#[must_use]
pub(crate) fn transform_axis_2d(
    base: AxisBounds,
    pan: f64,
    zoom: f64,
    is_log: bool,
) -> AxisBounds {
    let eff_zoom = if zoom.is_finite() && zoom > 0.0 {
        zoom
    } else {
        1.0
    };
    let eff_pan = if pan.is_finite() { pan } else { 0.0 };

    if (eff_zoom - 1.0).abs() < 1e-6 && eff_pan.abs() < 1e-9 {
        return base;
    }

    if is_log {
        if base.0 <= 0.0 || base.1 <= 0.0 || !base.0.is_finite() || !base.1.is_finite() {
            return base;
        }
        let u_min = f64::from(base.0).log10();
        let u_max = f64::from(base.1).log10();
        let span = u_max - u_min;
        let center = 0.5 * (u_min + u_max) + eff_pan * span;
        let half = 0.5 * span / eff_zoom;
        let lo = 10_f64.powf((center - half).clamp(-37.0, 38.0)) as f32;
        let hi = 10_f64.powf((center + half).clamp(-37.0, 38.0)) as f32;
        if lo.is_finite() && hi.is_finite() && lo > 0.0 && lo < hi {
            (lo, hi)
        } else {
            base
        }
    } else {
        let u_min = f64::from(base.0);
        let u_max = f64::from(base.1);
        let span = u_max - u_min;
        let center = 0.5 * (u_min + u_max) + eff_pan * span;
        let half = 0.5 * span / eff_zoom;
        let lo = (center - half) as f32;
        let hi = (center + half) as f32;
        if lo.is_finite() && hi.is_finite() && lo < hi {
            (lo, hi)
        } else {
            base
        }
    }
}

/// Resolves final, validated X and Y axis bounds for a 2D chart using its base (unzoomed) bounds.
#[must_use]
pub(crate) fn resolve_2d_bounds(chart: &SingleChart) -> (AxisBounds, AxisBounds) {
    resolve_2d_bounds_with_view(chart, View2DTransform::default())
}

/// Resolves final, validated X and primary Y axis bounds for a 2D chart with an interactive
/// pan/zoom [`View2DTransform`].
#[must_use]
pub(crate) fn resolve_2d_bounds_with_view(
    chart: &SingleChart,
    view: View2DTransform,
) -> (AxisBounds, AxisBounds) {
    let (x_range, y1_range, _) = resolve_2d_bounds_dual_with_view(chart, view);
    (x_range, y1_range)
}

/// Resolves final, validated `(x_range, y1_range, y2_range)` bounds for a 2D chart with an
/// interactive pan/zoom [`View2DTransform`], transforming both Y axes proportionally.
#[must_use]
pub(crate) fn resolve_2d_bounds_dual_with_view(
    chart: &SingleChart,
    view: View2DTransform,
) -> (AxisBounds, AxisBounds, Option<AxisBounds>) {
    let (auto_x, auto_y1, auto_y2) = bounds_for_chart_dual(chart);
    let default_x = if chart.log_x() {
        (0.1, 10.0)
    } else {
        (0.0, 1.0)
    };
    let default_y1 = if chart.log_y() {
        (0.1, 10.0)
    } else {
        (0.0, 1.0)
    };

    let (auto_xmin, auto_xmax) = auto_x.unwrap_or(default_x);
    let (auto_y1min, auto_y1max) = auto_y1.unwrap_or(default_y1);

    let xmin = chart.x_min().unwrap_or(auto_xmin);
    let xmax = chart.x_max().unwrap_or(auto_xmax);
    let y1min = chart.y_min().unwrap_or(auto_y1min);
    let y1max = chart.y_max().unwrap_or(auto_y1max);

    let base_x = sanitize_axis_range(xmin, xmax, chart.log_x(), default_x, "x");
    let base_y1 = sanitize_axis_range(y1min, y1max, chart.log_y(), default_y1, "y");

    let x_range = transform_axis_2d(base_x, view.pan_x, view.zoom_x, chart.log_x());
    let y1_range = transform_axis_2d(base_y1, view.pan_y, view.zoom_y, chart.log_y());

    let y2_range = if chart.has_secondary_y() {
        let default_y2 = if chart.log_y2() {
            (0.1, 10.0)
        } else {
            (0.0, 1.0)
        };
        let (auto_y2min, auto_y2max) = auto_y2.unwrap_or(default_y2);
        let y2min = chart.y2_min().unwrap_or(auto_y2min);
        let y2max = chart.y2_max().unwrap_or(auto_y2max);
        let base_y2 = sanitize_axis_range(y2min, y2max, chart.log_y2(), default_y2, "y2");
        Some(transform_axis_2d(
            base_y2,
            view.pan_y,
            view.zoom_y,
            chart.log_y2(),
        ))
    } else {
        None
    };

    (x_range, y1_range, y2_range)
}

/// Maps a normalized plot-area fraction `frac ∈ [0.0, 1.0]` to a data coordinate along `range`,
/// operating linearly for linear axes and exponentially in log10 space for logarithmic axes.
#[must_use]
pub(crate) fn screen_frac_to_data(frac: f64, range: AxisBounds, is_log: bool) -> f32 {
    let frac = frac.clamp(0.0, 1.0);
    if is_log && range.0 > 0.0 && range.1 > 0.0 {
        let lo = f64::from(range.0).log10();
        let hi = f64::from(range.1).log10();
        10_f64.powf(lo + frac * (hi - lo)) as f32
    } else {
        (f64::from(range.0) + frac * (f64::from(range.1) - f64::from(range.0))) as f32
    }
}

/// Maps a data coordinate `value` into a normalized plot-area fraction `∈ [0.0, 1.0]` along `range`.
///
/// Returns `None` if `value` is non-finite, non-positive on a logarithmic axis, or outside `range`.
#[must_use]
pub(crate) fn data_to_screen_frac(value: f32, range: AxisBounds, is_log: bool) -> Option<f64> {
    if !value.is_finite() {
        return None;
    }
    let frac = if is_log {
        if value <= 0.0 || range.0 <= 0.0 || range.1 <= 0.0 {
            return None;
        }
        let lo = f64::from(range.0).log10();
        let hi = f64::from(range.1).log10();
        let span = hi - lo;
        if span.abs() < f64::EPSILON {
            return None;
        }
        (f64::from(value).log10() - lo) / span
    } else {
        let lo = f64::from(range.0);
        let hi = f64::from(range.1);
        let span = hi - lo;
        if span.abs() < f64::EPSILON {
            return None;
        }
        (f64::from(value) - lo) / span
    };

    (0.0..=1.0).contains(&frac).then_some(frac)
}

/// Computes the updated [`View2DTransform`] produced by box-zooming onto the normalized plot
/// sub-rectangle `x_fracs × y_fracs` (`0` = left/bottom, `1` = right/top).
#[must_use]
pub(crate) fn apply_box_zoom_2d(
    current: View2DTransform,
    x_fracs: (f64, f64),
    y_fracs: (f64, f64),
    min_zoom: f64,
    max_zoom: f64,
    max_pan: f64,
) -> View2DTransform {
    let (fx_lo, fx_hi) = if x_fracs.0 <= x_fracs.1 {
        x_fracs
    } else {
        (x_fracs.1, x_fracs.0)
    };
    let (fy_lo, fy_hi) = if y_fracs.0 <= y_fracs.1 {
        y_fracs
    } else {
        (y_fracs.1, y_fracs.0)
    };

    let zoom_axis = |pan: f64, zoom: f64, lo: f64, hi: f64| {
        let span_frac = (hi - lo).clamp(1e-4, 1.0);
        let win_lo = pan - 0.5 / zoom;
        let sel_lo = win_lo + lo / zoom;
        let sel_hi = win_lo + hi / zoom;
        let new_zoom = (zoom / span_frac).clamp(min_zoom, max_zoom);
        let new_pan = (0.5 * (sel_lo + sel_hi)).clamp(-max_pan, max_pan);
        (new_pan, new_zoom)
    };

    let (pan_x, zoom_x) = zoom_axis(current.pan_x, current.zoom_x, fx_lo, fx_hi);
    let (pan_y, zoom_y) = zoom_axis(current.pan_y, current.zoom_y, fy_lo, fy_hi);

    View2DTransform {
        pan_x,
        pan_y,
        zoom_x,
        zoom_y,
    }
}

/// Updates only the X-axis `(pan_x, zoom_x)` of `current` so that `target_chart` displays the
/// exact visible data interval `vis_x`, preserving its independent Y-axis `(pan_y, zoom_y)`.
#[must_use]
pub(crate) fn sync_x_view_from_range(
    target_chart: &SingleChart,
    current: View2DTransform,
    vis_x: AxisBounds,
    min_zoom: f64,
    max_zoom: f64,
    max_pan: f64,
) -> View2DTransform {
    let (base_x, _) = resolve_2d_bounds(target_chart);
    let is_log = target_chart.log_x();

    let (base_lo, base_hi, vis_lo, vis_hi) = if is_log {
        if base_x.0 <= 0.0 || base_x.1 <= 0.0 || vis_x.0 <= 0.0 || vis_x.1 <= 0.0 {
            return current;
        }
        (
            f64::from(base_x.0).log10(),
            f64::from(base_x.1).log10(),
            f64::from(vis_x.0).log10(),
            f64::from(vis_x.1).log10(),
        )
    } else {
        (
            f64::from(base_x.0),
            f64::from(base_x.1),
            f64::from(vis_x.0),
            f64::from(vis_x.1),
        )
    };

    let base_span = base_hi - base_lo;
    let vis_span = vis_hi - vis_lo;
    if !base_span.is_finite()
        || !vis_span.is_finite()
        || base_span <= f64::EPSILON
        || vis_span <= f64::EPSILON
    {
        return current;
    }

    let base_center = 0.5 * (base_lo + base_hi);
    let vis_center = 0.5 * (vis_lo + vis_hi);

    let zoom_x = (base_span / vis_span).clamp(min_zoom, max_zoom);
    let pan_x = ((vis_center - base_center) / base_span).clamp(-max_pan, max_pan);

    View2DTransform {
        pan_x,
        zoom_x,
        ..current
    }
}

/// Result of snapping a 2D hover cursor (or linked X crosshair) to the nearest visible data point.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NearestPointMatch {
    /// Label of the matched series (may be empty).
    pub series_label: String,
    /// Data X coordinate of the snapped point.
    pub x: f32,
    /// Data Y coordinate of the snapped point (interpreted against `y_axis`).
    pub y: f32,
    /// Axis assignment of the snapped series (`Primary` left vs. `Secondary` right).
    pub y_axis: YAxis,
    /// Optional validated positive symmetric Y uncertainty (`± y_err`) of the snapped point.
    pub y_err: Option<f32>,
    /// Local tile X pixel coordinate of the snapped point.
    pub screen_x: f32,
    /// Local tile Y pixel coordinate of the snapped point.
    pub screen_y: f32,
    /// RGB display color of the snapped point or its series.
    pub color: [u8; 3],
}

/// Finds the nearest visible data point in `chart` to a local cursor position inside `plot_rect`.
///
/// When `cursor_y` is `Some(py)` (direct hover on this tile), minimizes 2D Euclidean pixel
/// distance within `snap_radius_px`. When `cursor_y` is `None` (linked X crosshair from a sibling
/// tile), minimizes horizontal pixel distance to `cursor_x` within `snap_radius_px`.
#[must_use]
pub(crate) fn find_nearest_point_2d(
    chart: &SingleChart,
    view: View2DTransform,
    plot_rect: (f32, f32, f32, f32),
    cursor_x: f32,
    cursor_y: Option<f32>,
    snap_radius_px: f32,
) -> Option<NearestPointMatch> {
    let (plot_x0, plot_y0, plot_w, plot_h) = plot_rect;
    let (x_range, y1_range, y2_range_opt) = resolve_2d_bounds_dual_with_view(chart, view);
    let max_dist_sq = snap_radius_px * snap_radius_px;

    let mut best_dist_sq = max_dist_sq;
    let mut best: Option<NearestPointMatch> = None;

    for (k, series) in chart.series.iter().enumerate() {
        let series_rgb = crate::render_2d::series_rgb(series.style, k);
        let y_axis = series.y_axis();
        let (series_y_range, series_log_y) = match (y_axis, y2_range_opt) {
            (YAxis::Secondary, Some(y2)) => (y2, chart.log_y2()),
            _ => (y1_range, chart.log_y()),
        };
        for p in series.points() {
            let Some(fx) = data_to_screen_frac(p.x, x_range, chart.log_x()) else {
                continue;
            };
            let Some(fy) = data_to_screen_frac(p.y, series_y_range, series_log_y) else {
                continue;
            };

            let sx = plot_x0 + (fx as f32) * plot_w;
            let sy = plot_y0 + (1.0 - fy as f32) * plot_h;
            let dx = sx - cursor_x;
            let dist_sq = match cursor_y {
                Some(cy) => {
                    let dy = sy - cy;
                    dx * dx + dy * dy
                }
                None => dx * dx,
            };

            if dist_sq <= best_dist_sq {
                best_dist_sq = dist_sq;
                best = Some(NearestPointMatch {
                    series_label: series.label.clone(),
                    x: p.x,
                    y: p.y,
                    y_axis,
                    y_err: p.y_err.filter(|e| e.is_finite() && *e > 0.0),
                    screen_x: sx,
                    screen_y: sy,
                    color: p.color.unwrap_or(series_rgb),
                });
            }
        }
    }

    best
}

/// Validates that `[min, max]` is finite, ordered (`min < max`), and strictly positive when
/// `is_log` is enabled; logs a warning and returns `fallback` otherwise.
fn sanitize_axis_range(
    min: f32,
    max: f32,
    is_log: bool,
    fallback: (f32, f32),
    axis_name: &str,
) -> (f32, f32) {
    let valid = min.is_finite() && max.is_finite() && min < max && (!is_log || min > 0.0);
    if valid {
        (min, max)
    } else {
        tracing::warn!(
            axis = axis_name,
            min,
            max,
            is_log,
            "invalid 2D axis range encountered during rendering; falling back to default bounds"
        );
        fallback
    }
}

/// Computes padded 3D bounds for a [`Chart3D`], falling back to `[0.0, 1.0]` per axis when empty.
#[must_use]
pub(crate) fn bounds_for_chart_3d(chart: &Chart3D) -> ((f32, f32), (f32, f32), (f32, f32)) {
    let mut x_min = f32::INFINITY;
    let mut x_max = f32::NEG_INFINITY;
    let mut y_min = f32::INFINITY;
    let mut y_max = f32::NEG_INFINITY;
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut has_data = false;

    for s in &chart.series {
        for p in s.points() {
            if p.x.is_finite() && p.y.is_finite() && p.z.is_finite() {
                x_min = x_min.min(p.x);
                x_max = x_max.max(p.x);
                y_min = y_min.min(p.y);
                y_max = y_max.max(p.y);
                z_min = z_min.min(p.z);
                z_max = z_max.max(p.z);
                has_data = true;
            }
        }
    }

    for surface in chart.surfaces() {
        let xs = surface.x_coords();
        let ys = surface.y_coords();
        let zs = surface.z_values();
        let nx = xs.len();
        for (iy, &y) in ys.iter().enumerate() {
            for (ix, &x) in xs.iter().enumerate() {
                if let Some(&z) = zs.get(iy * nx + ix)
                    && x.is_finite()
                    && y.is_finite()
                    && z.is_finite()
                {
                    x_min = x_min.min(x);
                    x_max = x_max.max(x);
                    y_min = y_min.min(y);
                    y_max = y_max.max(y);
                    z_min = z_min.min(z);
                    z_max = z_max.max(z);
                    has_data = true;
                }
            }
        }
    }

    if !has_data {
        return ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0));
    }

    let pad = |min: f32, max: f32| {
        let diff = max - min;
        if diff < f32::EPSILON {
            (min - 0.5, max + 0.5)
        } else {
            (min - diff * 0.05, max + diff * 0.05)
        }
    };

    (pad(x_min, x_max), pad(y_min, y_max), pad(z_min, z_max))
}

/// Generates logarithmic 1-2-5 tick key points inside `[min, max]`, safe against exponent overflow.
///
/// Iterates over decades `10^e` with `e ∈ [-37, 38]` (the safe finite `f32` range) and emits
/// `{1, 2, 5} × 10^e` values falling inside `[min, max]`. If the interval is narrower than a
/// 1-2-5 step, falls back to `[min, max]` so `plotters` still draws visible tick marks.
#[must_use]
pub(crate) fn default_log_keys_f32(min: f32, max: f32) -> Vec<f32> {
    if !min.is_finite() || !max.is_finite() || min <= 0.0 || max <= 0.0 || min >= max {
        return Vec::new();
    }

    let min64 = f64::from(min);
    let max64 = f64::from(max);
    let e_min = (min64.log10().floor() as i32).clamp(-37, 38);
    let e_max = (max64.log10().ceil() as i32).clamp(-37, 38);
    let bases = [1.0_f64, 2.0, 5.0];

    let mut keys = Vec::new();
    for e in e_min..=e_max {
        let decade = 10_f64.powi(e);
        for &b in &bases {
            let v64 = b * decade;
            if v64 >= min64 && v64 <= max64 {
                let v = v64 as f32;
                if v.is_finite() && v > 0.0 {
                    keys.push(v);
                }
            }
        }
    }

    if keys.is_empty() {
        keys.extend([min, max]);
    }
    keys
}

/// Computes human-friendly scalar Z tick values along `[z_min, z_max]` for a [`crate::Colorbar`].
///
/// Generates 1-2-2.5-5-10 steps on linear scales and 1-2-5 decade steps (falling back to pure
/// powers of 10 over wide decade spans) on logarithmic scales.
#[must_use]
pub(crate) fn compute_colorbar_ticks(
    z_range: AxisBounds,
    log_z: bool,
    target_count: usize,
) -> Vec<f32> {
    let (lo, hi) = z_range;
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return Vec::new();
    }
    let target = target_count.clamp(2, 24);

    if log_z {
        if lo <= 0.0 || hi <= 0.0 {
            return Vec::new();
        }
        let all = default_log_keys_f32(lo, hi);
        if all.len() <= target * 2 {
            return all;
        }
        // Over wide decade spans, keep pure powers of 10 (`10^e`).
        let e_min = (f64::from(lo).log10().floor() as i32).clamp(-37, 38);
        let e_max = (f64::from(hi).log10().ceil() as i32).clamp(-37, 38);
        let step_e = ((e_max - e_min) as usize).div_ceil(target).max(1) as i32;
        let mut decades = Vec::new();
        let mut e = e_min;
        while e <= e_max {
            let v = 10_f64.powi(e) as f32;
            if v.is_finite() && v >= lo && v <= hi {
                decades.push(v);
            }
            e += step_e;
        }
        return if decades.is_empty() {
            vec![lo, hi]
        } else {
            decades
        };
    }

    let span = f64::from(hi) - f64::from(lo);
    let raw_step = span / (target.saturating_sub(1).max(1)) as f64;
    if !raw_step.is_finite() || raw_step <= 0.0 {
        return vec![lo, hi];
    }
    let mag = 10_f64.powf(raw_step.log10().floor());
    let norm = raw_step / mag;
    let nice_mult = if norm <= 1.3 {
        1.0
    } else if norm <= 2.2 {
        2.0
    } else if norm <= 3.5 {
        2.5
    } else if norm <= 7.0 {
        5.0
    } else {
        10.0
    };
    let step = nice_mult * mag;
    let start_idx = (f64::from(lo) / step - 1e-7).ceil();
    let end_idx = (f64::from(hi) / step + 1e-7).floor();

    let mut ticks = Vec::new();
    let mut k = start_idx;
    while k <= end_idx && ticks.len() < 32 {
        let mut v = (k * step) as f32;
        if f64::from(v.abs()) < step * 1e-6 {
            v = 0.0;
        }
        if v.is_finite() {
            ticks.push(v.clamp(lo, hi));
        }
        k += 1.0;
    }
    if ticks.is_empty() {
        ticks.extend([lo, hi]);
    }
    ticks
}

/// Traces viewport-clipped 2D iso-contour segments across a [`Heatmap2D`] using Marching Squares
/// with an asymptotic center-average saddle decider.
#[must_use]
pub(crate) fn trace_heatmap_contours(
    hm: &Heatmap2D,
    bounds: (f32, f32, f32, f32),
    log_x: bool,
    log_y: bool,
) -> Vec<((f32, f32), (f32, f32))> {
    if !hm.has_contours() || hm.is_empty() {
        return Vec::new();
    }
    let z_range = hm.resolved_z_range();
    let levels = hm.resolved_contour_levels(z_range);
    if levels.is_empty() {
        return Vec::new();
    }

    let (xmin, xmax, ymin, ymax) = bounds;
    let (hx0, hx1) = hm.x_range();
    let (hy0, hy1) = hm.y_range();
    let nx = hm.nx();
    let ny = hm.ny();
    let zs = hm.z_values();
    let dx = (hx1 - hx0) / nx as f32;
    let dy = (hy1 - hy0) / ny as f32;

    let interp = |a: f32, b: f32, za: f32, zb: f32, iso: f32| -> f32 {
        let denom = zb - za;
        let t = if denom.abs() > 1e-12 {
            ((iso - za) / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        a + t * (b - a)
    };

    let mut segments = Vec::new();
    for iy in 0..(ny - 1) {
        let y0 = hy0 + (iy as f32 + 0.5) * dy;
        let y1 = hy0 + (iy as f32 + 1.5) * dy;
        if y1 < ymin || y0 > ymax || (log_y && y1 <= 0.0) {
            continue;
        }

        for ix in 0..(nx - 1) {
            let x0 = hx0 + (ix as f32 + 0.5) * dx;
            let x1 = hx0 + (ix as f32 + 1.5) * dx;
            if x1 < xmin || x0 > xmax || (log_x && x1 <= 0.0) {
                continue;
            }

            let z00 = zs[iy * nx + ix];
            let z10 = zs[iy * nx + ix + 1];
            let z11 = zs[(iy + 1) * nx + ix + 1];
            let z01 = zs[(iy + 1) * nx + ix];
            if !z00.is_finite() || !z10.is_finite() || !z11.is_finite() || !z01.is_finite() {
                continue;
            }

            let q_min = z00.min(z10).min(z11).min(z01);
            let q_max = z00.max(z10).max(z11).max(z01);
            let z_center = 0.25 * (z00 + z10 + z11 + z01);

            for &iso in &levels {
                if iso < q_min || iso > q_max {
                    continue;
                }
                let mask = u8::from(z00 >= iso)
                    | (u8::from(z10 >= iso) << 1)
                    | (u8::from(z11 >= iso) << 2)
                    | (u8::from(z01 >= iso) << 3);
                if mask == 0 || mask == 15 {
                    continue;
                }

                // Edge mid/interpolated crossings: 0 = bottom, 1 = right, 2 = top, 3 = left.
                let edge_pt = |edge: u8| -> (f32, f32) {
                    match edge {
                        0 => (interp(x0, x1, z00, z10, iso), y0),
                        1 => (x1, interp(y0, y1, z10, z11, iso)),
                        2 => (interp(x0, x1, z01, z11, iso), y1),
                        _ => (x0, interp(y0, y1, z00, z01, iso)),
                    }
                };

                let pairs: &[(u8, u8)] = match mask {
                    1 | 14 => &[(3, 0)],
                    2 | 13 => &[(0, 1)],
                    3 | 12 => &[(3, 1)],
                    4 | 11 => &[(1, 2)],
                    6 | 9 => &[(0, 2)],
                    7 | 8 => &[(3, 2)],
                    5 => {
                        if z_center >= iso {
                            &[(3, 2), (0, 1)]
                        } else {
                            &[(3, 0), (1, 2)]
                        }
                    }
                    10 => {
                        if z_center >= iso {
                            &[(3, 0), (1, 2)]
                        } else {
                            &[(3, 2), (0, 1)]
                        }
                    }
                    _ => &[],
                };

                for &(ea, eb) in pairs {
                    let pa = edge_pt(ea);
                    let pb = edge_pt(eb);
                    if (log_x && (pa.0 <= 0.0 || pb.0 <= 0.0))
                        || (log_y && (pa.1 <= 0.0 || pb.1 <= 0.0))
                    {
                        continue;
                    }
                    if let Some(clipped) = clip_segment_to_rect(pa, pb, bounds) {
                        segments.push(clipped);
                    }
                }
            }
        }
    }

    segments
}

/// Clips a 2D line segment `(p0, p1)` against the axis-aligned rectangle `bounds = (xmin, xmax, ymin, ymax)`
/// using the Liang-Barsky algorithm.
///
/// Parameterizes the segment as `P(t) = p0 + t * (p1 - p0)` for `t ∈ [0, 1]` and narrows `[t0, t1]`
/// against each of the four half-space constraints `p * t <= q`. Returns `None` if the segment lies
/// completely outside `bounds`.
#[must_use]
pub(crate) fn clip_segment_to_rect(
    p0: (f32, f32),
    p1: (f32, f32),
    bounds: (f32, f32, f32, f32),
) -> Option<((f32, f32), (f32, f32))> {
    let (xmin, xmax, ymin, ymax) = bounds;
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;

    for (p, q) in [
        (-dx, p0.0 - xmin),
        (dx, xmax - p0.0),
        (-dy, p0.1 - ymin),
        (dy, ymax - p0.1),
    ] {
        if p.abs() < f32::EPSILON {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                t0 = t0.max(r);
            } else {
                if r < t0 {
                    return None;
                }
                t1 = t1.min(r);
            }
        }
    }

    Some(((p0.0 + t0 * dx, p0.1 + t0 * dy), (p0.0 + t1 * dx, p0.1 + t1 * dy)))
}

/// Splits a 2D point sequence at non-finite values, invalid log values, and viewport exits,
/// returning clipped continuous polylines with no phantom cross-chart connectors.
#[must_use]
pub(crate) fn split_and_clip_polyline(
    points: &VecDeque<PointData>,
    bounds: (f32, f32, f32, f32),
    log_x: bool,
    log_y: bool,
) -> Vec<Vec<(f32, f32)>> {
    let is_valid = |p: &PointData| {
        p.x.is_finite() && p.y.is_finite() && (!log_x || p.x > 0.0) && (!log_y || p.y > 0.0)
    };

    let mut polylines: Vec<Vec<(f32, f32)>> = Vec::new();
    let mut current: Vec<(f32, f32)> = Vec::new();
    let mut prev: Option<(f32, f32)> = None;

    for point in points {
        if !is_valid(point) {
            if current.len() >= 2 {
                polylines.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
            prev = None;
            continue;
        }

        let p1 = (point.x, point.y);
        if let Some(p0) = prev {
            if let Some((c0, c1)) = clip_segment_to_rect(p0, p1, bounds) {
                let continues_prev = current
                    .last()
                    .is_some_and(|&last| (last.0 - c0.0).abs() <= f32::EPSILON && (last.1 - c0.1).abs() <= f32::EPSILON);

                if !continues_prev {
                    if current.len() >= 2 {
                        polylines.push(std::mem::take(&mut current));
                    } else {
                        current.clear();
                    }
                    current.push(c0);
                }
                current.push(c1);

                // If the segment exited the viewport before reaching p1, break the polyline here.
                let exited = (c1.0 - p1.0).abs() > f32::EPSILON || (c1.1 - p1.1).abs() > f32::EPSILON;
                if exited && current.len() >= 2 {
                    polylines.push(std::mem::take(&mut current));
                }
            } else if current.len() >= 2 {
                polylines.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        }
        prev = Some(p1);
    }

    if current.len() >= 2 {
        polylines.push(current);
    }

    polylines
}

/// Applies a normalized `(pan_x, pan_y, pan_z)` shift (in fractions of base axis spans) and
/// scales 3D data bounds around the shifted center by `1 / zoom`, keeping the 3D coordinate
/// cube fully inside the plotters viewport.
#[must_use]
pub(crate) fn transform_bounds_3d(
    bounds: Bounds3D,
    zoom: f64,
    pan: (f64, f64, f64),
) -> Bounds3D {
    let eff_zoom = if zoom.is_finite() && zoom > 0.0 {
        zoom
    } else {
        1.0
    };
    let (px, py, pz) = (
        if pan.0.is_finite() { pan.0 } else { 0.0 },
        if pan.1.is_finite() { pan.1 } else { 0.0 },
        if pan.2.is_finite() { pan.2 } else { 0.0 },
    );

    if (eff_zoom - 1.0).abs() < 1e-6 && px.abs() < 1e-9 && py.abs() < 1e-9 && pz.abs() < 1e-9 {
        return bounds;
    }

    let shift_and_scale = |(min, max): AxisBounds, pan_axis: f64| {
        let span = f64::from(max) - f64::from(min);
        let center = 0.5 * (f64::from(min) + f64::from(max)) + pan_axis * span;
        let half = 0.5 * span / eff_zoom;
        let lo = (center - half) as f32;
        let hi = (center + half) as f32;
        if lo.is_finite() && hi.is_finite() && lo < hi {
            (lo, hi)
        } else {
            (min, max)
        }
    };

    (
        shift_and_scale(bounds.0, px),
        shift_and_scale(bounds.1, py),
        shift_and_scale(bounds.2, pz),
    )
}

/// Scales 3D data bounds around their center by `1 / zoom`.
#[cfg(test)]
#[must_use]
pub(crate) fn zoom_bounds_3d(bounds: Bounds3D, zoom: f64) -> Bounds3D {
    transform_bounds_3d(bounds, zoom, (0.0, 0.0, 0.0))
}

/// Clips a 3D line segment `(p0, p1)` against the axis-aligned box `bounds` using
/// the 3D Liang-Barsky algorithm.
///
/// Parameterizes the segment as `P(t) = p0 + t * (p1 - p0)` for `t ∈ [0, 1]` against all six
/// axis-aligned faces of `bounds`. Returns `None` if the segment does not intersect the box.
#[must_use]
pub(crate) fn clip_segment_to_box_3d(
    p0: Vec3,
    p1: Vec3,
    bounds: Bounds3D,
) -> Option<(Vec3, Vec3)> {
    let ((xmin, xmax), (ymin, ymax), (zmin, zmax)) = bounds;
    let dx = p1.0 - p0.0;
    let dy = p1.1 - p0.1;
    let dz = p1.2 - p0.2;
    let mut t0 = 0.0_f32;
    let mut t1 = 1.0_f32;

    for (p, q) in [
        (-dx, p0.0 - xmin),
        (dx, xmax - p0.0),
        (-dy, p0.1 - ymin),
        (dy, ymax - p0.1),
        (-dz, p0.2 - zmin),
        (dz, zmax - p0.2),
    ] {
        if p.abs() < f32::EPSILON {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                t0 = t0.max(r);
            } else {
                if r < t0 {
                    return None;
                }
                t1 = t1.min(r);
            }
        }
    }

    Some((
        (p0.0 + t0 * dx, p0.1 + t0 * dy, p0.2 + t0 * dz),
        (p0.0 + t1 * dx, p0.1 + t1 * dy, p0.2 + t1 * dz),
    ))
}

/// Splits a 3D point sequence at non-finite points and 3D box exits, returning cleanly
/// clipped continuous 3D polylines that never stick to viewport edges.
#[must_use]
pub(crate) fn split_and_clip_polyline_3d(
    points: &VecDeque<Point3D>,
    bounds: Bounds3D,
) -> Vec<Vec<(f32, f32, f32)>> {
    let mut polylines: Vec<Vec<(f32, f32, f32)>> = Vec::new();
    let mut current: Vec<(f32, f32, f32)> = Vec::new();
    let mut prev: Option<(f32, f32, f32)> = None;

    for point in points {
        if !point.x.is_finite() || !point.y.is_finite() || !point.z.is_finite() {
            if current.len() >= 2 {
                polylines.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
            prev = None;
            continue;
        }

        let p1 = (point.x, point.y, point.z);
        if let Some(p0) = prev {
            if let Some((c0, c1)) = clip_segment_to_box_3d(p0, p1, bounds) {
                let continues_prev = current.last().is_some_and(|&last| {
                    (last.0 - c0.0).abs() <= f32::EPSILON
                        && (last.1 - c0.1).abs() <= f32::EPSILON
                        && (last.2 - c0.2).abs() <= f32::EPSILON
                });

                if !continues_prev {
                    if current.len() >= 2 {
                        polylines.push(std::mem::take(&mut current));
                    } else {
                        current.clear();
                    }
                    current.push(c0);
                }
                current.push(c1);

                let exited = (c1.0 - p1.0).abs() > f32::EPSILON
                    || (c1.1 - p1.1).abs() > f32::EPSILON
                    || (c1.2 - p1.2).abs() > f32::EPSILON;
                if exited && current.len() >= 2 {
                    polylines.push(std::mem::take(&mut current));
                }
            } else if current.len() >= 2 {
                polylines.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
        }
        prev = Some(p1);
    }

    if current.len() >= 2 {
        polylines.push(current);
    }

    polylines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Series3D, Surface3D};

    #[test]
    fn calculate_grid_covers_edge_and_typical_counts() {
        assert_eq!(calculate_grid(0), (1, 1));
        assert_eq!(calculate_grid(1), (1, 1));
        assert_eq!(calculate_grid(2), (1, 2));
        assert_eq!(calculate_grid(3), (1, 3));
        assert_eq!(calculate_grid(4), (2, 2));
        assert_eq!(calculate_grid(5), (2, 3));
        assert_eq!(calculate_grid(6), (2, 3));
        assert_eq!(calculate_grid(9), (3, 3));
        assert_eq!(calculate_grid(10), (3, 4));
    }

    #[test]
    fn pad_axis_linear_and_constant() {
        let (lo, hi) = pad_axis(0.0, 100.0, false);
        assert!((lo - (-5.0)).abs() < 1e-4);
        assert!((hi - 105.0).abs() < 1e-4);

        let (lo_c, hi_c) = pad_axis(5.0, 5.0, false);
        assert!((lo_c - 4.0).abs() < 1e-5);
        assert!((hi_c - 6.0).abs() < 1e-5);
    }

    #[test]
    fn pad_axis_log_stays_strictly_positive() {
        let (lo, hi) = pad_axis(0.01, 100.0, true);
        assert!(lo > 0.0 && lo < 0.01);
        assert!(hi > 100.0);

        // Constant positive value on log axis must still stay strictly positive
        let (lo_c, hi_c) = pad_axis(0.5, 0.5, true);
        assert!(lo_c > 0.0 && lo_c < 0.5);
        assert!(hi_c > 0.5);
    }

    #[test]
    fn resolve_2d_bounds_handles_empty_nan_and_log_charts() {
        let empty_linear = SingleChart::new("Empty");
        assert_eq!(resolve_2d_bounds(&empty_linear), ((0.0, 1.0), (0.0, 1.0)));

        let empty_log = SingleChart::new("Empty Log").log_scale(true, true);
        assert_eq!(resolve_2d_bounds(&empty_log), ((0.1, 10.0), (0.1, 10.0)));

        // Mix of invalid (<=0, NaN, Inf) and valid positive points on log-log chart
        let series = Series::new(
            "mixed",
            SeriesStyle::Line {
                width: 1,
                color: None,
            },
        )
        .with_points([
            PointData::new(-5.0, 10.0),
            PointData::new(0.0, 10.0),
            PointData::new(f32::NAN, 5.0),
            PointData::new(f32::INFINITY, 5.0),
            PointData::new(0.01, 0.01),
            PointData::new(100.0, 100.0),
        ]);

        let log_chart = SingleChart::new("Log")
            .add_series(series)
            .log_scale(true, true);
        let ((xmin, xmax), (ymin, ymax)) = resolve_2d_bounds(&log_chart);
        assert!(xmin > 0.0 && xmin < 0.01);
        assert!(xmax > 100.0);
        assert!(ymin > 0.0 && ymin < 0.01);
        assert!(ymax > 100.0);
    }

    #[test]
    fn resolve_2d_bounds_respects_one_sided_and_full_manual_ranges() {
        let series = Series::new(
            "s",
            SeriesStyle::Line {
                width: 1,
                color: None,
            },
        )
        .with_points([(10.0, 20.0), (30.0, 40.0)]);

        let chart = SingleChart::new("Manual")
            .add_series(series)
            .with_x_min(0.0)
            .try_with_y_range(-10.0, 50.0)
            .expect("valid y range");

        let ((xmin, xmax), (ymin, ymax)) = resolve_2d_bounds(&chart);
        assert!((xmin - 0.0).abs() < 1e-5);
        assert!(xmax > 30.0);
        assert!((ymin - (-10.0)).abs() < 1e-5);
        assert!((ymax - 50.0).abs() < 1e-5);
    }

    #[test]
    fn default_log_keys_handles_normal_invalid_narrow_and_extreme_ranges() {
        assert!(default_log_keys_f32(-1.0, 10.0).is_empty());
        assert!(default_log_keys_f32(0.0, 10.0).is_empty());
        assert!(default_log_keys_f32(10.0, 1.0).is_empty());
        assert!(default_log_keys_f32(f32::NAN, 10.0).is_empty());

        let keys = default_log_keys_f32(1.0, 100.0);
        assert_eq!(keys, vec![1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]);

        // Narrow interval without a 1/2/5 tick falls back to [min, max]
        let narrow = default_log_keys_f32(3.1, 3.9);
        assert_eq!(narrow, vec![3.1, 3.9]);

        // Extreme exponents must stay finite and strictly positive
        let extreme = default_log_keys_f32(1e-38, 1e38);
        assert!(!extreme.is_empty());
        assert!(extreme.iter().all(|v| v.is_finite() && *v > 0.0));
    }

    #[test]
    fn clip_segment_to_rect_clips_cleanly() {
        let bounds = (0.0, 10.0, 0.0, 10.0);

        // Fully inside
        assert_eq!(
            clip_segment_to_rect((2.0, 3.0), (8.0, 7.0), bounds),
            Some(((2.0, 3.0), (8.0, 7.0)))
        );

        // Fully outside
        assert_eq!(clip_segment_to_rect((-5.0, -5.0), (-1.0, -1.0), bounds), None);

        // Diagonal crossing [0, 10] x [0, 10]
        let clipped = clip_segment_to_rect((-5.0, -5.0), (15.0, 15.0), bounds).expect("intersects");
        assert!((clipped.0.0 - 0.0).abs() < 1e-5);
        assert!((clipped.0.1 - 0.0).abs() < 1e-5);
        assert!((clipped.1.0 - 10.0).abs() < 1e-5);
        assert!((clipped.1.1 - 10.0).abs() < 1e-5);
    }

    #[test]
    fn split_and_clip_polyline_breaks_at_nan_and_viewport_exits() {
        let pts = VecDeque::from([
            PointData::new(1.0, 5.0),
            PointData::new(2.0, 5.0),
            PointData::new(5.0, 50.0), // exits top of y=[0, 10]
            PointData::new(8.0, 5.0),  // re-enters
            PointData::new(f32::NAN, 5.0),
            PointData::new(9.0, 5.0),
            PointData::new(9.5, 6.0),
        ]);

        let segs = split_and_clip_polyline(&pts, (0.0, 10.0, 0.0, 10.0), false, false);
        assert_eq!(segs.len(), 3);
        assert_eq!(segs[0].len(), 3); // (1,5) -> (2,5) -> clipped exit on y=10
        assert!((segs[0][2].1 - 10.0).abs() < 1e-4);
        assert_eq!(segs[1].len(), 2); // clipped re-entry on y=10 -> (8,5)
        assert!((segs[1][0].1 - 10.0).abs() < 1e-4);
        assert_eq!(segs[2], vec![(9.0, 5.0), (9.5, 6.0)]);
    }

    #[test]
    fn bounds_for_chart_3d_ignores_non_finite_values() {
        let s = Series3D::new(
            "3d",
            SeriesStyle::Scatter {
                radius: 3,
                filled: true,
                color: None,
            },
        )
        .with_points([
            Point3D::new(f32::NAN, 1.0, 1.0),
            Point3D::new(2.0, 2.0, 2.0),
        ]);

        let chart = Chart3D::new("3D").add_series(s);
        let ((xmin, xmax), (ymin, ymax), (zmin, zmax)) = bounds_for_chart_3d(&chart);
        assert!((xmin - 1.5).abs() < 1e-5 && (xmax - 2.5).abs() < 1e-5);
        assert!((ymin - 1.5).abs() < 1e-5 && (ymax - 2.5).abs() < 1e-5);
        assert!((zmin - 1.5).abs() < 1e-5 && (zmax - 2.5).abs() < 1e-5);
    }

    #[test]
    fn zoom_bounds_3d_scales_around_center() {
        let base = ((0.0, 10.0), (-4.0, 4.0), (2.0, 6.0));
        let zoomed_in = zoom_bounds_3d(base, 2.0);
        assert!((zoomed_in.0.0 - 2.5).abs() < 1e-5 && (zoomed_in.0.1 - 7.5).abs() < 1e-5);
        assert!((zoomed_in.1.0 - (-2.0)).abs() < 1e-5 && (zoomed_in.1.1 - 2.0).abs() < 1e-5);
        assert!((zoomed_in.2.0 - 3.0).abs() < 1e-5 && (zoomed_in.2.1 - 5.0).abs() < 1e-5);

        let zoomed_out = zoom_bounds_3d(base, 0.5);
        assert!((zoomed_out.0.0 - (-5.0)).abs() < 1e-5 && (zoomed_out.0.1 - 15.0).abs() < 1e-5);

        let panned = transform_bounds_3d(base, 2.0, (0.5, -0.25, 0.0));
        // Base X is [0, 10] (center 5, span 10): pan +0.5 -> center 10, zoom 2 -> [7.5, 12.5]
        assert!((panned.0.0 - 7.5).abs() < 1e-5 && (panned.0.1 - 12.5).abs() < 1e-5);
        // Base Y is [-4, 4] (center 0, span 8): pan -0.25 -> center -2, zoom 2 -> [-4.0, 0.0]
        assert!((panned.1.0 - (-4.0)).abs() < 1e-5 && (panned.1.1 - 0.0).abs() < 1e-5);
    }

    #[test]
    fn split_and_clip_polyline_3d_clips_to_box_faces_and_breaks_at_nan() {
        let bounds = ((0.0, 10.0), (0.0, 10.0), (0.0, 10.0));
        let pts = VecDeque::from([
            Point3D::new(-5.0, 5.0, 5.0),
            Point3D::new(15.0, 5.0, 5.0),
            Point3D::new(f32::NAN, 5.0, 5.0),
            Point3D::new(2.0, 2.0, 2.0),
            Point3D::new(8.0, 8.0, 8.0),
        ]);
        let segs = split_and_clip_polyline_3d(&pts, bounds);
        assert_eq!(segs.len(), 2);
        assert!((segs[0][0].0 - 0.0).abs() < 1e-4);
        assert!((segs[0][1].0 - 10.0).abs() < 1e-4);
        assert_eq!(segs[1], vec![(2.0, 2.0, 2.0), (8.0, 8.0, 8.0)]);
    }

    #[test]
    fn transform_axis_2d_handles_linear_and_logarithmic_pan_and_zoom() {
        // Linear: [0, 100], pan +0.25 -> center 75, zoom 2.0 -> [50, 100]
        let (lo, hi) = transform_axis_2d((0.0, 100.0), 0.25, 2.0, false);
        assert!((lo - 50.0).abs() < 1e-4);
        assert!((hi - 100.0).abs() < 1e-4);

        // Log10: [1.0, 100.0] (log10 in [0, 2], center 1, span 2),
        // zoom 2.0 centered -> log10 in [0.5, 1.5] => [sqrt(10), 10*sqrt(10)]
        let (log_lo, log_hi) = transform_axis_2d((1.0, 100.0), 0.0, 2.0, true);
        assert!((log_lo - 10f32.powf(0.5)).abs() < 1e-4);
        assert!((log_hi - 10f32.powf(1.5)).abs() < 1e-3);

        // Log10 pan stays strictly positive even when panning far left
        let (neg_pan_lo, neg_pan_hi) = transform_axis_2d((1.0, 100.0), -2.0, 1.0, true);
        assert!(neg_pan_lo > 0.0 && neg_pan_lo < neg_pan_hi);
    }

    #[test]
    fn find_nearest_point_2d_snaps_within_radius_and_supports_linked_x() {
        let s = Series::new(
            "wave",
            SeriesStyle::Line {
                width: 2,
                color: Some([10, 20, 30]),
            },
        )
        .with_points([(0.0, 0.0), (5.0, 5.0), (10.0, 10.0)]);
        let chart = SingleChart::new("Snap")
            .add_series(s)
            .try_with_x_range(0.0, 10.0)
            .expect("x")
            .try_with_y_range(0.0, 10.0)
            .expect("y");
        let plot_rect = (0.0, 0.0, 100.0, 100.0);

        // Direct hover near (50, 50) snaps to (5.0, 5.0)
        let m = find_nearest_point_2d(
            &chart,
            View2DTransform::default(),
            plot_rect,
            54.0,
            Some(47.0),
            20.0,
        )
        .expect("snapped");
        assert_eq!(m.series_label, "wave");
        assert!((m.x - 5.0).abs() < 1e-5 && (m.y - 5.0).abs() < 1e-5);
        assert_eq!(m.color, [10, 20, 30]);

        // Far from any point returns None
        assert!(
            find_nearest_point_2d(
                &chart,
                View2DTransform::default(),
                plot_rect,
                50.0,
                Some(10.0),
                10.0,
            )
            .is_none()
        );

        // Linked-X mode ignores Y distance and snaps by X alone
        let linked = find_nearest_point_2d(
            &chart,
            View2DTransform::default(),
            plot_rect,
            52.0,
            None,
            10.0,
        )
        .expect("linked snap");
        assert!((linked.x - 5.0).abs() < 1e-5);
    }

    #[test]
    fn bounds_for_chart_includes_error_bars_and_preserves_log_y_domain() {
        let linear_series = Series::new(
            "measured",
            SeriesStyle::Scatter {
                radius: 3,
                filled: true,
                color: None,
            },
        )
        .with_points([
            PointData::new(1.0, 10.0).with_y_err(4.0),
            PointData::new(2.0, 20.0).with_y_err(15.0),
            PointData::new(3.0, 15.0).with_y_err(f32::NAN),
            PointData::new(4.0, 12.0).with_y_err(-50.0),
        ]);
        let linear_chart = SingleChart::new("Linear").add_series(linear_series);
        let (_, (ymin, ymax)) = resolve_2d_bounds(&linear_chart);
        // Raw Y bounds with valid errors are [min(6, 5), max(14, 35)] = [5, 35], padded 5% -> [3.5, 36.5]
        assert!(ymin <= 5.0 && ymin > 3.0, "unexpected linear ymin: {ymin}");
        assert!((35.0..38.0).contains(&ymax), "unexpected linear ymax: {ymax}");

        // Semi-log Y where y - err <= 0.0 must NOT collapse pad_axis to (0.1, 10.0)
        let log_series = Series::new(
            "decay",
            SeriesStyle::Scatter {
                radius: 3,
                filled: true,
                color: None,
            },
        )
        .with_points([
            PointData::new(0.0, 500.0).with_y_err(40.0),
            PointData::new(60.0, 5.0).with_y_err(10.0), // y - err = -5.0 <= 0.0
        ]);
        let log_chart = SingleChart::new("Semi-Log")
            .add_series(log_series)
            .log_scale(false, true);
        let (_, (log_ymin, log_ymax)) = resolve_2d_bounds(&log_chart);
        assert!(log_ymin > 0.0 && log_ymin <= 5.0, "unexpected log_ymin: {log_ymin}");
        assert!(log_ymax >= 540.0, "unexpected log_ymax: {log_ymax}");

        // Nearest-point match exposes validated positive y_err and filters invalid ones
        let plot_rect = (0.0, 0.0, 100.0, 100.0);
        let snap_chart = SingleChart::new("SnapErr")
            .add_series(
                Series::new(
                    "s",
                    SeriesStyle::Scatter {
                        radius: 3,
                        filled: true,
                        color: None,
                    },
                )
                .with_points([
                    PointData::new(5.0, 5.0).with_y_err(1.25),
                    PointData::new(9.0, 9.0).with_y_err(-2.0),
                ]),
            )
            .try_with_x_range(0.0, 10.0)
            .expect("x")
            .try_with_y_range(0.0, 10.0)
            .expect("y");
        let m1 = find_nearest_point_2d(
            &snap_chart,
            View2DTransform::default(),
            plot_rect,
            50.0,
            Some(50.0),
            10.0,
        )
        .expect("snap valid err");
        assert_eq!(m1.y_err, Some(1.25));

        let m2 = find_nearest_point_2d(
            &snap_chart,
            View2DTransform::default(),
            plot_rect,
            90.0,
            Some(10.0),
            10.0,
        )
        .expect("snap invalid err");
        assert_eq!(m2.y_err, None);
    }

    #[test]
    fn infer_bar_width_and_bounds_for_bars_and_surface3d_work() {
        let auto_bars = Series::new(
            "bars",
            SeriesStyle::Bars {
                bar_width: None,
                color: None,
            },
        )
        .with_points([(1.0, 4.0), (3.0, 9.0), (5.0, 2.0)]);
        assert!((infer_bar_width(&auto_bars) - 1.6).abs() < 1e-5);

        let bar_chart = SingleChart::new("Bars").add_series(auto_bars);
        let ((xmin, xmax), (ymin, ymax)) = resolve_2d_bounds(&bar_chart);
        // x spans [1.0 - 0.8, 5.0 + 0.8] = [0.2, 5.8], padded 5%
        assert!(xmin < 0.2 && xmax > 5.8);
        // y anchors at 0.0 baseline, padded 5% -> ymin < 0, ymax > 9
        assert!(ymin < 0.0 && ymax > 9.0);

        let surface = Surface3D::from_fn("z", (-2.0, 2.0), (-3.0, 3.0), 3, 3, |x, y| x * x + y);
        let chart3d = Chart3D::new("Surface").add_surface(surface);
        let ((bx0, bx1), (by0, by1), (bz0, bz1)) = bounds_for_chart_3d(&chart3d);
        assert!(bx0 < -2.0 && bx1 > 2.0);
        assert!(by0 < -3.0 && by1 > 3.0);
        assert!(bz0 < -3.0 && bz1 > 7.0);
    }

    #[test]
    fn dual_y_bounds_and_nearest_point_snapping_are_isolated() {
        let primary = Series::new(
            "Temp",
            SeriesStyle::Line {
                width: 2,
                color: Some([255, 0, 0]),
            },
        )
        .with_points([(0.0, 20.0), (10.0, 30.0)]);

        let secondary = Series::new(
            "Pressure",
            SeriesStyle::Line {
                width: 2,
                color: Some([0, 0, 255]),
            },
        )
        .on_secondary_y_axis()
        .with_points([(0.0, 1000.0), (10.0, 2000.0)]);

        let chart = SingleChart::new("Dual")
            .series(vec![primary, secondary])
            .try_with_x_range(0.0, 10.0)
            .expect("x")
            .try_with_y_range(20.0, 30.0)
            .expect("y1")
            .try_with_y2_range(1000.0, 2000.0)
            .expect("y2");

        let (xr, y1r, y2r_opt) = resolve_2d_bounds_dual_with_view(&chart, View2DTransform::default());
        assert_eq!(xr, (0.0, 10.0));
        assert_eq!(y1r, (20.0, 30.0));
        assert_eq!(y2r_opt, Some((1000.0, 2000.0)));

        // Auto-scaling keeps Y1 in [~19.5..30.5] and Y2 in [~950..2050]
        let auto_chart = SingleChart::new("AutoDual").series(vec![
            Series::new("Temp", SeriesStyle::Scatter { radius: 3, filled: true, color: None })
                .with_points([(0.0, 20.0), (10.0, 30.0)]),
            Series::new("Pressure", SeriesStyle::Scatter { radius: 3, filled: true, color: None })
                .on_secondary_y_axis()
                .with_points([(0.0, 1000.0), (10.0, 2000.0)]),
        ]);
        let (ax, ay1, ay2) = bounds_for_chart_dual(&auto_chart);
        let (_, (y1lo, y1hi)) = (ax.expect("x"), ay1.expect("y1"));
        let (y2lo, y2hi) = ay2.expect("y2");
        assert!(y1lo < 20.0 && y1hi > 30.0 && y1hi < 40.0);
        assert!(y2lo < 1000.0 && y2hi > 2000.0);

        // Proportional zoom scales both Y1 and Y2 simultaneously
        let zoomed = View2DTransform {
            pan_x: 0.0,
            pan_y: 0.0,
            zoom_x: 2.0,
            zoom_y: 2.0,
        };
        let (_, zy1, zy2) = resolve_2d_bounds_dual_with_view(&chart, zoomed);
        assert!((zy1.0 - 22.5).abs() < 1e-4 && (zy1.1 - 27.5).abs() < 1e-4);
        let zy2 = zy2.expect("zoomed y2");
        assert!((zy2.0 - 1250.0).abs() < 1e-3 && (zy2.1 - 1750.0).abs() < 1e-3);

        // Snap at bottom-left (0, 100) hits Temp (20.0) and Pressure (1000.0);
        // top of plot (100, 0) has Temp=30 and Pressure=2000, both at pixel (100, 0).
        // Make secondary point distinct at x=5, y2=1800 -> pixel y = 100 - 0.8*100 = 20.
        let snap_chart = SingleChart::new("SnapDual")
            .series(vec![
                Series::new("P", SeriesStyle::Scatter { radius: 3, filled: true, color: None })
                    .with_points([(5.0, 22.0)]), // fy = 0.2 -> sy = 80
                Series::new("S", SeriesStyle::Scatter { radius: 3, filled: true, color: None })
                    .on_secondary_y_axis()
                    .with_points([(5.0, 1800.0)]), // fy = 0.8 -> sy = 20
            ])
            .try_with_x_range(0.0, 10.0)
            .expect("x")
            .try_with_y_range(20.0, 30.0)
            .expect("y1")
            .try_with_y2_range(1000.0, 2000.0)
            .expect("y2");
        let m_sec = find_nearest_point_2d(
            &snap_chart,
            View2DTransform::default(),
            (0.0, 0.0, 100.0, 100.0),
            51.0,
            Some(21.0),
            15.0,
        )
        .expect("snap secondary");
        assert_eq!(m_sec.series_label, "S");
        assert_eq!(m_sec.y_axis, YAxis::Secondary);
        assert!((m_sec.y - 1800.0).abs() < 1e-4);
    }

    #[test]
    fn heatmap_bounds_contours_and_colorbar_ticks_behave_deterministically() {
        let hm = Heatmap2D::from_fn((-2.0, 2.0), (-2.0, 2.0), 20, 20, |x, y| x * x + y * y)
            .with_contour_levels(vec![1.0]);
        let chart = SingleChart::new("Radial").with_heatmap(hm.clone());

        // Heatmap-only chart resolves tight edge-to-edge domain bounds without 5% padding
        let (xr, yr) = resolve_2d_bounds(&chart);
        assert_eq!(xr, (-2.0, 2.0));
        assert_eq!(yr, (-2.0, 2.0));

        // Marching Squares traces a closed ring of segments around r^2 = 1.0
        let segs = trace_heatmap_contours(&hm, (-2.0, 2.0, -2.0, 2.0), false, false);
        assert!(
            segs.len() >= 16,
            "expected circular contour segments, got {}",
            segs.len()
        );
        for (p0, p1) in &segs {
            let r0 = (p0.0 * p0.0 + p0.1 * p0.1).sqrt();
            let r1 = (p1.0 * p1.0 + p1.1 * p1.1).sqrt();
            assert!((r0 - 1.0).abs() < 0.15, "r0 off circle: {r0}");
            assert!((r1 - 1.0).abs() < 0.15, "r1 off circle: {r1}");
        }

        // Nice linear and logarithmic colorbar ticks stay in bounds
        let lin_ticks = compute_colorbar_ticks((-60.0, 0.0), false, 6);
        assert!(lin_ticks.contains(&0.0));
        assert!(lin_ticks.contains(&-60.0));

        let log_ticks = compute_colorbar_ticks((0.01, 100.0), true, 5);
        assert!(log_ticks.contains(&1.0));
        assert!(log_ticks.contains(&10.0));
    }
}
