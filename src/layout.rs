//! Layout, bounds calculation, logarithmic tick generation, and 2D line clipping helpers.

use std::collections::VecDeque;

use crate::model::{Chart3D, Point3D, PointData, SingleChart};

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

/// Computes auto-scaled bounds for a 2D chart, respecting logarithmic axes.
#[must_use]
pub(crate) fn bounds_for_chart(chart: &SingleChart) -> (Option<AxisBounds>, Option<AxisBounds>) {
    let need_x = chart.x_min().is_none() || chart.x_max().is_none();
    let need_y = chart.y_min().is_none() || chart.y_max().is_none();

    if !need_x && !need_y {
        return (None, None);
    }

    let log_x = chart.log_x();
    let log_y = chart.log_y();

    let mut xmin = f32::INFINITY;
    let mut xmax = f32::NEG_INFINITY;
    let mut ymin = f32::INFINITY;
    let mut ymax = f32::NEG_INFINITY;
    let mut has_x = false;
    let mut has_y = false;

    for series in &chart.series {
        for p in series.points() {
            if !p.x.is_finite() || !p.y.is_finite() {
                continue;
            }
            if (log_x && p.x <= 0.0) || (log_y && p.y <= 0.0) {
                continue;
            }
            if need_x {
                xmin = xmin.min(p.x);
                xmax = xmax.max(p.x);
                has_x = true;
            }
            if need_y {
                ymin = ymin.min(p.y);
                ymax = ymax.max(p.y);
                has_y = true;
            }
        }
    }

    let x_bounds = has_x.then(|| pad_axis(xmin, xmax, log_x));
    let y_bounds = has_y.then(|| pad_axis(ymin, ymax, log_y));
    (x_bounds, y_bounds)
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

/// Resolves final, validated X and Y axis bounds for a 2D chart using its base bounds.
#[cfg(test)]
#[must_use]
pub(crate) fn resolve_2d_bounds(chart: &SingleChart) -> (AxisBounds, AxisBounds) {
    resolve_2d_bounds_with_view(chart, View2DTransform::default())
}

/// Resolves final, validated X and Y axis bounds for a 2D chart with an interactive pan/zoom [`View2DTransform`].
#[must_use]
pub(crate) fn resolve_2d_bounds_with_view(
    chart: &SingleChart,
    view: View2DTransform,
) -> (AxisBounds, AxisBounds) {
    let (auto_x, auto_y) = bounds_for_chart(chart);
    let default_x = if chart.log_x() {
        (0.1, 10.0)
    } else {
        (0.0, 1.0)
    };
    let default_y = if chart.log_y() {
        (0.1, 10.0)
    } else {
        (0.0, 1.0)
    };

    let (auto_xmin, auto_xmax) = auto_x.unwrap_or(default_x);
    let (auto_ymin, auto_ymax) = auto_y.unwrap_or(default_y);

    let xmin = chart.x_min().unwrap_or(auto_xmin);
    let xmax = chart.x_max().unwrap_or(auto_xmax);
    let ymin = chart.y_min().unwrap_or(auto_ymin);
    let ymax = chart.y_max().unwrap_or(auto_ymax);

    let base_x = sanitize_axis_range(xmin, xmax, chart.log_x(), default_x, "x");
    let base_y = sanitize_axis_range(ymin, ymax, chart.log_y(), default_y, "y");

    let x_range = transform_axis_2d(base_x, view.pan_x, view.zoom_x, chart.log_x());
    let y_range = transform_axis_2d(base_y, view.pan_y, view.zoom_y, chart.log_y());
    (x_range, y_range)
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

/// Clips a 2D line segment `(p0, p1)` against the axis-aligned rectangle `bounds = (xmin, xmax, ymin, ymax)`
/// using the Liang-Barsky algorithm.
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
    use crate::model::{Point3D, Series, Series3D, SeriesStyle};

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
}
