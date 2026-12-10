//! A lightweight multi-chart widget built on top of `iced` + `plotters-iced`.
//! Supports Line Charts, Scatter/Bubble Plots, Raw Images, and 3D Scatter/Line Plots.

use iced::widget::canvas::Cache;
use iced::widget::container;
use std::collections::VecDeque;

use iced::{Element, Length};

use plotters::{coord::Shift, prelude::*};
use plotters_iced::{Chart, ChartWidget, DrawingArea};
use std::cell::RefCell;

// ==========================================
// 1. Data Structures
// ==========================================

/// A raw image buffer (RGB8)
#[derive(Clone, Debug)]
pub struct RawImage {
    pub title: String,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl RawImage {
    pub fn new(title: impl Into<String>, width: u32, height: u32, pixels: Vec<u8>) -> Self {
        Self {
            title: title.into(),
            width,
            height,
            pixels,
        }
    }
}

/// Data for a single point in a 2D plot.
#[derive(Clone, Copy, Debug)]
pub struct PointData {
    pub x: f32,
    pub y: f32,
    pub color: Option<[u8; 3]>,
    pub radius: Option<i32>,
}

impl PointData {
    pub fn new(x: f32, y: f32) -> Self {
        Self {
            x,
            y,
            color: None,
            radius: None,
        }
    }

    pub fn with_color(mut self, r: u8, g: u8, b: u8) -> Self {
        self.color = Some([r, g, b]);
        self
    }

    pub fn with_radius(mut self, radius: i32) -> Self {
        self.radius = Some(radius);
        self
    }
}

impl From<(f32, f32)> for PointData {
    fn from((x, y): (f32, f32)) -> Self {
        Self::new(x, y)
    }
}

/// Data for a single point in a 3D plot.
#[derive(Clone, Copy, Debug)]
pub struct Point3D {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub color: Option<[u8; 3]>,
    pub radius: Option<i32>,
}

impl Point3D {
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self {
            x,
            y,
            z,
            color: None,
            radius: None,
        }
    }

    pub fn with_color(mut self, r: u8, g: u8, b: u8) -> Self {
        self.color = Some([r, g, b]);
        self
    }

    pub fn with_radius(mut self, radius: i32) -> Self {
        self.radius = Some(radius);
        self
    }
}

impl From<(f32, f32, f32)> for Point3D {
    fn from((x, y, z): (f32, f32, f32)) -> Self {
        Self::new(x, y, z)
    }
}

pub enum GridItem {
    Chart(SingleChart),
    Chart3D(Chart3D),
    Image(RawImage),
}

impl From<SingleChart> for GridItem {
    fn from(c: SingleChart) -> Self {
        Self::Chart(c)
    }
}
impl From<Chart3D> for GridItem {
    fn from(c: Chart3D) -> Self {
        Self::Chart3D(c)
    }
}
impl From<RawImage> for GridItem {
    fn from(img: RawImage) -> Self {
        Self::Image(img)
    }
}

// ==========================================
// 2. Chart Structures
// ==========================================

#[derive(Clone, Copy, Debug)]
pub enum SeriesStyle {
    Line {
        width: u32,
        color: Option<[u8; 3]>,
    },
    Scatter {
        radius: i32,
        filled: bool,
        color: Option<[u8; 3]>,
    },
}

#[derive(Clone, Debug)]
pub struct Series {
    pub label: String,
    pub points: VecDeque<PointData>,
    pub window_len: usize,
    pub style: SeriesStyle,
}

impl Series {
    pub fn new(label: impl Into<String>, style: SeriesStyle) -> Self {
        Self {
            label: label.into(),
            points: VecDeque::new(),
            window_len: 0,
            style,
        }
    }

    pub fn with_window(mut self, len: usize) -> Self {
        self.window_len = len;
        self
    }

    pub fn push_point(&mut self, point: PointData) {
        self.points.push_back(point);
        if self.window_len > 0 && self.points.len() > self.window_len {
            self.points.pop_front();
        }
    }

    pub fn with_color(mut self, r: u8, g: u8, b: u8) -> Self {
        let color = Some([r, g, b]);
        match &mut self.style {
            SeriesStyle::Line { color: c, .. } => *c = color,
            SeriesStyle::Scatter { color: c, .. } => *c = color,
        }
        self
    }
}

#[derive(Clone, Debug)]
pub struct Series3D {
    pub label: String,
    pub points: Vec<Point3D>,
    pub style: SeriesStyle,
}

impl Series3D {
    pub fn new(label: impl Into<String>, style: SeriesStyle) -> Self {
        Self {
            label: label.into(),
            points: Vec::new(),
            style,
        }
    }

    pub fn push_point(&mut self, point: Point3D) {
        self.points.push(point);
    }
}

#[derive(Default)]
pub struct SingleChart {
    pub title: String,
    pub series: Vec<Series>,
    pub x_axis_label: Option<String>,
    pub y_axis_label: Option<String>,
    log_x: bool,
    log_y: bool,
    log_x_key_points: Option<Vec<f32>>,
    log_y_key_points: Option<Vec<f32>>,
    x_min: Option<f32>,
    x_max: Option<f32>,
    y_min: Option<f32>,
    y_max: Option<f32>,
}

impl SingleChart {
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            ..Default::default()
        }
    }

    pub fn series(mut self, series: Vec<Series>) -> Self {
        self.series = series;
        self
    }

    pub fn x_label(mut self, label: impl Into<String>) -> Self {
        self.x_axis_label = Some(label.into());
        self
    }

    pub fn y_label(mut self, label: impl Into<String>) -> Self {
        self.y_axis_label = Some(label.into());
        self
    }

    pub fn log_scale(mut self, x: bool, y: bool) -> Self {
        self.log_x = x;
        self.log_y = y;
        self
    }

    pub fn log_keys(mut self, x_keys: Option<Vec<f32>>, y_keys: Option<Vec<f32>>) -> Self {
        self.log_x_key_points = x_keys;
        self.log_y_key_points = y_keys;
        self
    }

    pub fn with_x_range(mut self, min: f32, max: f32) -> Self {
        self.x_min = Some(min);
        self.x_max = Some(max);
        self
    }
    pub fn with_y_range(mut self, min: f32, max: f32) -> Self {
        self.y_min = Some(min);
        self.y_max = Some(max);
        self
    }
}

#[derive(Default)]
pub struct Chart3D {
    pub title: String,
    pub series: Vec<Series3D>,
    pub x_label: Option<String>,
    pub y_label: Option<String>,
    pub z_label: Option<String>,
    // Camera angles
    pub pitch: f64,
    pub yaw: f64,
    pub scale: f64,
}

impl Chart3D {
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            pitch: 0.5,
            yaw: 0.5,
            scale: 0.7,
            ..Default::default()
        }
    }

    pub fn series(mut self, series: Vec<Series3D>) -> Self {
        self.series = series;
        self
    }

    pub fn labels(mut self, x: &str, y: &str, z: &str) -> Self {
        self.x_label = Some(x.into());
        self.y_label = Some(y.into());
        self.z_label = Some(z.into());
        self
    }

    pub fn view_orientation(mut self, pitch: f64, yaw: f64) -> Self {
        self.pitch = pitch;
        self.yaw = yaw;
        self
    }
}

// ==========================================
// 3. MultiChart Logic
// ==========================================

pub struct MultiChart {
    cache: Cache,
    pub items: Vec<GridItem>,
    redraw_count: RefCell<usize>,
    space_x: i32,
    space_y: i32,
}

impl MultiChart {
    pub fn new(items: Vec<GridItem>) -> Self {
        Self {
            cache: Cache::default(),
            items,
            redraw_count: RefCell::new(0),
            space_x: 15,
            space_y: 15,
        }
    }

    pub fn with_x_space(mut self, space: i32) -> Self {
        self.space_x = space;
        self
    }

    pub fn with_y_space(mut self, space: i32) -> Self {
        self.space_y = space;
        self
    }

    /// Helper to access a specific 2D chart
    pub fn chart_mut(&mut self, idx: usize) -> Option<&mut SingleChart> {
        match self.items.get_mut(idx) {
            Some(GridItem::Chart(c)) => Some(c),
            _ => None,
        }
    }

    /// Helper to access a specific 3D chart
    pub fn chart3d_mut(&mut self, idx: usize) -> Option<&mut Chart3D> {
        match self.items.get_mut(idx) {
            Some(GridItem::Chart3D(c)) => Some(c),
            _ => None,
        }
    }

    /// Helper to access a specific image
    pub fn image_mut(&mut self, idx: usize) -> Option<&mut RawImage> {
        match self.items.get_mut(idx) {
            Some(GridItem::Image(img)) => Some(img),
            _ => None,
        }
    }

    /// Add a point to a specific series in a specific 2D chart
    pub fn push_to_series(&mut self, chart_idx: usize, series_idx: usize, point: PointData) {
        if let Some(c) = self.chart_mut(chart_idx) {
            if let Some(s) = c.series.get_mut(series_idx) {
                s.push_point(point);
                self.cache.clear();
            }
        }
    }

    /// Add a point to a specific series in a specific 3D chart
    pub fn push_to_series_3d(&mut self, chart_idx: usize, series_idx: usize, point: Point3D) {
        if let Some(c) = self.chart3d_mut(chart_idx) {
            if let Some(s) = c.series.get_mut(series_idx) {
                s.push_point(point);
                self.cache.clear();
            }
        }
    }

    /// Replace data for a 2D series
    pub fn set_series_data(&mut self, chart_idx: usize, series_idx: usize, data: Vec<PointData>) {
        if let Some(c) = self.chart_mut(chart_idx) {
            if let Some(s) = c.series.get_mut(series_idx) {
                s.points = data.into();
                self.cache.clear();
            }
        }
    }

    /// Update image data
    pub fn set_image_data(&mut self, idx: usize, new_pixels: Vec<u8>) {
        if let Some(img) = self.image_mut(idx) {
            if new_pixels.len() == (img.width * img.height * 3) as usize {
                img.pixels = new_pixels;
                self.cache.clear();
            }
        }
    }

    pub fn to_element<'a, Message>(&'a self) -> Element<'a, Message>
    where
        Message: 'a,
    {
        ChartWidget::new(self)
            .width(Length::Fill)
            .height(Length::Fill)
            .into()
    }

    fn bounds_for_chart(chart: &SingleChart) -> Option<((f32, f32), (f32, f32))> {
        let mut xmin = f32::INFINITY;
        let mut xmax = f32::NEG_INFINITY;
        let mut ymin = f32::INFINITY;
        let mut ymax = f32::NEG_INFINITY;
        let mut has_data = false;

        for series in &chart.series {
            for p in &series.points {
                if p.x.is_finite() && p.y.is_finite() {
                    xmin = xmin.min(p.x);
                    xmax = xmax.max(p.x);
                    ymin = ymin.min(p.y);
                    ymax = ymax.max(p.y);
                    has_data = true;
                }
            }
        }

        if !has_data {
            return None;
        }

        let pad = |min: f32, max: f32| {
            if (max - min).abs() < f32::EPSILON {
                (min - 1.0, max + 1.0)
            } else {
                let p = (max - min) * 0.05;
                (min - p, max + p)
            }
        };
        Some((pad(xmin, xmax), pad(ymin, ymax)))
    }

    fn calculate_grid(n: usize) -> (usize, usize) {
        if n == 0 {
            return (1, 1);
        }
        let rows = (n as f32).sqrt().floor() as usize;
        let rows = rows.max(1);
        let cols = n.div_ceil(rows);
        (rows, cols)
    }

    /// Rotate all 3D charts by a delta (in radians)
    pub fn rotate_all_3d(&mut self, delta_yaw: f64, delta_pitch: f64) {
        let mut changed = false;
        for item in &mut self.items {
            if let GridItem::Chart3D(chart) = item {
                chart.yaw += delta_yaw;
                chart.pitch += delta_pitch;

                // Optional: Clamp pitch to prevent flipping upside down
                // chart.pitch = chart.pitch.max(-1.5).min(1.5);

                changed = true;
            }
        }
        if changed {
            self.cache.clear(); // Force redraw
        }
    }

    /// Clears the canvas cache to force a redraw.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }
}

// ==========================================
// 4. Rendering Logic
// ==========================================
fn default_log_keys_f32(min: f32, max: f32) -> Vec<f32> {
    if !min.is_finite() || !max.is_finite() || min <= 0.0 || max <= 0.0 || min >= max {
        return Vec::new();
    }
    let mut keys = Vec::new();
    let e_min = min.log10().floor() as i32;
    let e_max = max.log10().ceil() as i32;
    let bases = [1.0f32, 2.0, 5.0];

    for e in e_min..=e_max {
        let decade = 10f32.powi(e);
        for &b in &bases {
            let v = b * decade;
            if v >= min && v <= max {
                keys.push(v);
            }
        }
    }
    if keys.is_empty() {
        keys.extend([min, max]);
    }
    keys
}

macro_rules! with_chart_ctx {
    ($builder:expr, $xr:expr, $yr:expr, $logx:expr, $logy:expr, $xkeys:expr, $ykeys:expr, |$ctx:ident| $body:block) => {{
        match ($logx, $logy) {
            (true, true) => {
                let xspec = ($xr).log_scale().with_key_points(
                    $xkeys
                        .clone()
                        .unwrap_or_else(|| default_log_keys_f32(($xr).start, ($xr).end)),
                );
                let yspec = ($yr).log_scale().with_key_points(
                    $ykeys
                        .clone()
                        .unwrap_or_else(|| default_log_keys_f32(($yr).start, ($yr).end)),
                );
                let mut $ctx = $builder.build_cartesian_2d(xspec, yspec).unwrap();
                $body
            }
            (true, false) => {
                let xspec = ($xr).log_scale().with_key_points(
                    $xkeys
                        .clone()
                        .unwrap_or_else(|| default_log_keys_f32(($xr).start, ($xr).end)),
                );
                let mut $ctx = $builder.build_cartesian_2d(xspec, $yr).unwrap();
                $body
            }
            (false, true) => {
                let yspec = ($yr).log_scale().with_key_points(
                    $ykeys
                        .clone()
                        .unwrap_or_else(|| default_log_keys_f32(($yr).start, ($yr).end)),
                );
                let mut $ctx = $builder.build_cartesian_2d($xr, yspec).unwrap();
                $body
            }
            (false, false) => {
                let mut $ctx = $builder.build_cartesian_2d($xr, $yr).unwrap();
                $body
            }
        }
    }};
}

impl<Message> Chart<Message> for MultiChart {
    type State = ();

    fn build_chart<DB: DrawingBackend>(&self, _state: &Self::State, _builder: ChartBuilder<DB>) {}

    fn draw<R, F>(&self, renderer: &R, size: iced::Size, f: F) -> iced::widget::canvas::Geometry
    where
        R: plotters_iced::Renderer,
        F: Fn(&mut iced::widget::canvas::Frame),
    {
        plotters_iced::Renderer::draw_cache(renderer, &self.cache, size, f)
    }

    fn draw_chart<DB: DrawingBackend>(&self, _state: &Self::State, root: DrawingArea<DB, Shift>) {
        *self.redraw_count.borrow_mut() += 1;

        let (w, h) = root.dim_in_pixel();
        if w < 50 || h < 50 {
            return;
        }

        let n = self.items.len();
        if n == 0 {
            return;
        }

        let (rows, cols) = Self::calculate_grid(n);
        let tiles = root.split_evenly((rows, cols));
        let dx_half = (self.space_x as i32) / 2;
        let dx_rem = (self.space_x as i32) - dx_half;
        let dy_half = (self.space_y as i32) / 2;
        let dy_rem = (self.space_y as i32) - dy_half;

        for (i, area) in tiles.iter().take(n).enumerate() {
            let padded = area.margin(dy_half, dy_rem, dx_half, dx_rem);
            match &self.items[i] {
                GridItem::Chart(chart) => self.draw_single_chart(chart, &padded),
                GridItem::Chart3D(chart) => self.draw_single_chart_3d(chart, &padded),
                GridItem::Image(img) => self.draw_grid_image(img, &padded),
            }
        }
    }
}

// Private rendering helpers
impl MultiChart {
    fn draw_single_chart<DB: DrawingBackend>(
        &self,
        single_chart: &SingleChart,
        area: &DrawingArea<DB, Shift>,
    ) {
        let bounds = Self::bounds_for_chart(single_chart);
        let ((mut xmin, mut xmax), (mut ymin, mut ymax)) =
            bounds.unwrap_or(((0.0, 1.0), (0.0, 1.0)));

        if let (Some(min), Some(max)) = (single_chart.x_min, single_chart.x_max) {
            xmin = min;
            xmax = max;
        }
        if let (Some(min), Some(max)) = (single_chart.y_min, single_chart.y_max) {
            ymin = min;
            ymax = max;
        }

        let mut cb = ChartBuilder::on(area);

        if !single_chart.title.is_empty() {
            cb.caption(&single_chart.title, ("sans-serif", 18));
        }

        let x_margin = if single_chart.x_axis_label.is_some() {
            45
        } else {
            25
        };
        let y_margin = if single_chart.y_axis_label.is_some() {
            45
        } else {
            35
        };

        with_chart_ctx!(
            cb.x_label_area_size(x_margin).y_label_area_size(y_margin),
            xmin..xmax,
            ymin..ymax,
            single_chart.log_x,
            single_chart.log_y,
            single_chart.log_x_key_points, // Neu hinzugefügt
            single_chart.log_y_key_points, // Neu hinzugefügt
            |chart| {
                let mut mesh = chart.configure_mesh();
                if let Some(x_lab) = &single_chart.x_axis_label {
                    mesh.x_desc(x_lab);
                }
                if let Some(y_lab) = &single_chart.y_axis_label {
                    mesh.y_desc(y_lab);
                }

                mesh.axis_desc_style(("sans-serif", 15))
                    .light_line_style(WHITE.mix(0.3))
                    .draw()
                    .unwrap();

                for (k, series) in single_chart.series.iter().enumerate() {
                    let user_color = match series.style {
                        SeriesStyle::Line { color, .. } => color,
                        SeriesStyle::Scatter { color, .. } => color,
                    };

                    let default_color = if let Some([r, g, b]) = user_color {
                        RGBColor(r, g, b)
                    } else {
                        let (r, g, b) = Palette99::pick(k).to_rgba().rgb();
                        RGBColor(r, g, b)
                    };

                    Self::draw_series_impl(
                        &mut chart,
                        series,
                        default_color,
                        (xmin, xmax, ymin, ymax),
                    );
                }

                if !single_chart.series.is_empty() {
                    chart
                        .configure_series_labels()
                        .border_style(BLACK.mix(0.5))
                        .background_style(WHITE.mix(0.9))
                        .position(SeriesLabelPosition::UpperRight)
                        .draw()
                        .ok();
                }
            }
        );
    }

    fn draw_series_impl<DB, CTX>(
        chart: &mut ChartContext<DB, CTX>,
        series: &Series,
        default_color: RGBColor,
        bounds: (f32, f32, f32, f32),
    ) where
        DB: DrawingBackend,
        CTX: CoordTranslate,
        CTX::From: From<(f32, f32)>,
        <CTX as plotters::coord::CoordTranslate>::From: Clone,
        <CTX as plotters::coord::CoordTranslate>::From: 'static,
    {
        let (xmin, xmax, ymin, ymax) = bounds;

        match series.style {
            SeriesStyle::Line { width, .. } => {
                let style = ShapeStyle::from(&default_color).stroke_width(width);
                chart
                    .draw_series(LineSeries::new(
                        series.points.iter().filter_map(|p| {
                            let tolerance = (xmax - xmin) * 0.1;
                            if p.x < xmin - tolerance
                                || p.x > xmax + tolerance
                                || p.y < ymin - tolerance
                                || p.y > ymax + tolerance
                            {
                                return None;
                            }
                            let c: CTX::From = (p.x, p.y).into();
                            Some(c)
                        }),
                        style,
                    ))
                    .unwrap()
                    .label(&series.label)
                    .legend(move |(x, y)| PathElement::new([(x, y + 5), (x + 18, y + 5)], style));
            }
            SeriesStyle::Scatter {
                radius: def_radius,
                filled,
                ..
            } => {
                chart
                    .draw_series(series.points.iter().filter_map(|p| {
                        if p.x < xmin || p.x > xmax || p.y < ymin || p.y > ymax {
                            return None;
                        }

                        let color = p
                            .color
                            .map(|c| RGBColor(c[0], c[1], c[2]))
                            .unwrap_or(default_color);
                        let r = p.radius.unwrap_or(def_radius);

                        let style = if filled {
                            ShapeStyle::from(&color).filled()
                        } else {
                            ShapeStyle::from(&color).stroke_width(2)
                        };

                        let c: CTX::From = (p.x, p.y).into();
                        Some(Circle::new(c, r, style))
                    }))
                    .unwrap()
                    .label(&series.label)
                    .legend(move |(x, y)| {
                        let style = if filled {
                            ShapeStyle::from(&default_color).filled()
                        } else {
                            ShapeStyle::from(&default_color).stroke_width(2)
                        };
                        Circle::new((x + 9, y + 5), def_radius, style)
                    });
            }
        }
    }

    fn draw_single_chart_3d<DB: DrawingBackend>(
        &self,
        chart: &Chart3D,
        area: &DrawingArea<DB, Shift>,
    ) {
        let mut cb = ChartBuilder::on(area);

        if !chart.title.is_empty() {
            cb.caption(&chart.title, ("sans-serif", 18));
        }

        // 1. Calculate Bounds
        let mut x_min = f32::INFINITY;
        let mut x_max = f32::NEG_INFINITY;
        let mut y_min = f32::INFINITY;
        let mut y_max = f32::NEG_INFINITY;
        let mut z_min = f32::INFINITY;
        let mut z_max = f32::NEG_INFINITY;
        let mut has_data = false;

        for s in &chart.series {
            for p in &s.points {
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
            x_min = 0.0;
            x_max = 1.0;
            y_min = 0.0;
            y_max = 1.0;
            z_min = 0.0;
            z_max = 1.0;
        } else {
            // Add padding (5%)
            let pad = |min: f32, max: f32| {
                let diff = max - min;
                if diff < f32::EPSILON {
                    (min - 0.5, max + 0.5)
                } else {
                    (min - diff * 0.05, max + diff * 0.05)
                }
            };
            let (nx, xx) = pad(x_min, x_max);
            x_min = nx;
            x_max = xx;
            let (ny, xy) = pad(y_min, y_max);
            y_min = ny;
            y_max = xy;
            let (nz, xz) = pad(z_min, z_max);
            z_min = nz;
            z_max = xz;
        }

        // 2. Build 3D Cartesian
        // We use a larger margin to ensure manual labels fit
        let mut chart_ctx = cb
            .margin(30)
            .build_cartesian_3d(x_min..x_max, y_min..y_max, z_min..z_max)
            .unwrap();

        chart_ctx.with_projection(|mut pb| {
            pb.pitch = chart.pitch;
            pb.yaw = chart.yaw;
            pb.scale = chart.scale;
            pb.into_matrix()
        });

        // 3. Draw Axes (without unsupported desc calls)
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

        axis_conf.draw().unwrap();

        // 4. Manually Draw Axis Labels
        // We place text at the "max" end of each axis
        chart_ctx
            .draw_series(
                vec![
                    (chart.x_label.as_ref(), (x_max, y_min, z_min)),
                    (chart.y_label.as_ref(), (x_min, y_max, z_min)),
                    (chart.z_label.as_ref(), (x_min, y_min, z_max)),
                ]
                .into_iter()
                .filter_map(|(label, (x, y, z))| {
                    label.map(|text| {
                        Text::new(
                            format!("  {}", text), // Add space to offset slightly
                            (x, y, z),
                            ("sans-serif", 15).into_font(),
                        )
                    })
                }),
            )
            .ok();

        // 5. Draw Series
        for (k, series) in chart.series.iter().enumerate() {
            let user_color = match series.style {
                SeriesStyle::Line { color, .. } => color,
                SeriesStyle::Scatter { color, .. } => color,
            };

            let default_color = if let Some([r, g, b]) = user_color {
                RGBColor(r, g, b)
            } else {
                let (r, g, b) = Palette99::pick(k).to_rgba().rgb();
                RGBColor(r, g, b)
            };

            match series.style {
                SeriesStyle::Scatter { radius, filled, .. } => {
                    chart_ctx
                        .draw_series(series.points.iter().map(|p| {
                            let r = p.radius.unwrap_or(radius);
                            let c = p
                                .color
                                .map(|[r, g, b]| RGBColor(r, g, b))
                                .unwrap_or(default_color);
                            let style = if filled {
                                ShapeStyle::from(&c).filled()
                            } else {
                                ShapeStyle::from(&c).stroke_width(2)
                            };
                            Circle::new((p.x, p.y, p.z), r, style)
                        }))
                        .unwrap()
                        // 6. Add Legend Info
                        .label(&series.label)
                        .legend(move |(x, y)| {
                            let style = if filled {
                                ShapeStyle::from(&default_color).filled()
                            } else {
                                ShapeStyle::from(&default_color).stroke_width(2)
                            };
                            Circle::new((x + 10, y), 5, style)
                        });
                }
                SeriesStyle::Line { width, .. } => {
                    chart_ctx
                        .draw_series(LineSeries::new(
                            series.points.iter().map(|p| (p.x, p.y, p.z)),
                            ShapeStyle::from(&default_color).stroke_width(width),
                        ))
                        .unwrap()
                        // 6. Add Legend Info
                        .label(&series.label)
                        .legend(move |(x, y)| {
                            PathElement::new(
                                vec![(x, y), (x + 20, y)],
                                ShapeStyle::from(&default_color).stroke_width(width),
                            )
                        });
                }
            }
        }

        // 7. Draw the Legend Box
        if !chart.series.is_empty() {
            chart_ctx
                .configure_series_labels()
                .border_style(BLACK.mix(0.5))
                .background_style(WHITE.mix(0.9))
                .position(SeriesLabelPosition::UpperLeft)
                .draw()
                .ok();
        }
    }

    fn draw_grid_image<DB: DrawingBackend>(
        &self,
        raw_img: &RawImage,
        area: &DrawingArea<DB, Shift>,
    ) {
        let mut cb = ChartBuilder::on(area);
        if !raw_img.title.is_empty() {
            cb.caption(&raw_img.title, ("sans-serif", 18));
        }

        let mut chart = cb
            .build_cartesian_2d(0..(raw_img.width as i32), 0..(raw_img.height as i32))
            .unwrap();

        if raw_img.pixels.is_empty() {
            return;
        }

        let (plot_w, plot_h) = chart.plotting_area().dim_in_pixel();

        let target_w = plot_w.max(1).min(300);
        let target_h = plot_h.max(1).min(300);

        // Assumes `image` crate is available in Cargo.toml
        if let Some(img_buffer) =
            image::RgbImage::from_raw(raw_img.width, raw_img.height, raw_img.pixels.clone())
        {
            let dynamic_image = image::DynamicImage::ImageRgb8(img_buffer);
            let resized = dynamic_image.resize_exact(
                target_w,
                target_h,
                image::imageops::FilterType::Nearest,
            );
            let buffer = resized.to_rgb8();
            let (_rw, _rh) = buffer.dimensions();

            let scale_x = raw_img.width as f64 / target_w as f64;
            let scale_y = raw_img.height as f64 / target_h as f64;

            let rects = buffer.enumerate_pixels().map(|(x, y, pixel)| {
                let chart_x0 = (x as f64 * scale_x) as i32;
                let chart_x1 = ((x + 1) as f64 * scale_x) as i32;
                let chart_y1 = (raw_img.height as f64 - (y as f64 * scale_y)) as i32;
                let chart_y0 = (raw_img.height as f64 - ((y + 1) as f64 * scale_y)) as i32;

                let color = RGBColor(pixel[0], pixel[1], pixel[2]);
                Rectangle::new([(chart_x0, chart_y0), (chart_x1, chart_y1)], color.filled())
            });

            chart.draw_series(rects).ok();
        }
    }
}

// ==========================================
// 5. Run Static Helper
// ==========================================

pub fn run_static(title: &'static str, m_chart: MultiChart) -> iced::Result {
    struct SimpleIcedApp {
        multi_chart: MultiChart,
    }

    impl SimpleIcedApp {
        fn new(m_chart: MultiChart) -> Self {
            Self {
                multi_chart: m_chart,
            }
        }
        fn update(&mut self, _: ()) {}
        fn view(&self) -> Element<'_, ()> {
            container(self.multi_chart.to_element())
                .padding(10)
                .width(Length::Fill)
                .height(Length::Fill)
                .into()
        }
    }

    iced::application(title, SimpleIcedApp::update, SimpleIcedApp::view)
        .antialiasing(true)
        .run_with(|| (SimpleIcedApp::new(m_chart), iced::Task::none()))
}
