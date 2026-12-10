# **tiny_plot_lib**

A lightweight, cache-friendly **multi-chart widget** built on top of [`iced`](https://github.com/iced-rs/iced?utm_source=chatgpt.com) + [`plotters-iced`](https://github.com/plotters-rs/plotters-iced?utm_source=chatgpt.com).

It gives you:

* **`SeriesStyle`** – pick **lines** or **points** per series.

* **`Line`** – a single time/xy series with a **sliding window**.

* **`SingleChart`** – a titled panel with multiple lines.

* **`MultiChart`** – a grid of `SingleChart`s that plugs straight into `iced` via `ChartWidget`.

* An internal **`iced::widget::canvas::Cache`** so redraws are fast; any mutation clears the cache to refresh next frame.

This repository contains a small self-contained module (see the source snippet in the question) and a minimal `Cargo.toml`. You can paste the module into your project or keep it as a crate.

---

## **✨ Highlights**

* **Zero boilerplate view**: `MultiChart::to_element()` returns an `Element` you can drop into your `view`.

* **Auto-layout**: charts arranged in a near-square **rows×cols** grid.

* **Auto-bounds with padding**: axes computed from data with a ~5% breathing room (or ±1.0 when span ≈ 0).

* **Legends per chart**: line sample for `Line`, marker sample for `Points`.

* **Deterministic look**: per-series colors from `Palette99`.

---

## **📦 Install**

Add dependencies (versions match the provided `Cargo.toml`):
```Toml
 [dependencies]   
 iced = "0.13.1"   
 plotters = "0.3.7"   
 plotters-iced = "0.11.0"   
 rand = "0.9.2"`
```

If you’re using this module as a separate crate, add:

`tiny_plot_lib = { git = "ssh://git@github.com/AlfredWeirich/tiny_plot_lib.git", branch = "master" }
`

The code targets **Rust edition 2024**.

---

## **🧭 Quick start (Iced app)**

Minimal example showing three charts with each two series (a line + points) that update every tick.
```Rust

use iced::widget::container;  
use iced::{Element, Length};

use std::collections::VecDeque;  
use std::f32::consts::TAU;

use iced::time;  
use tiny_plot_lib::{Line, MultiChart, SeriesStyle, SingleChart};  
use tiny_spline_approx::CubicSmoothingSpline;  
fn main() -> iced::Result {  
 let app = iced::application("Multi-Charts", App::update, App::view)  
   .subscription(|_x| {  
     time::every(time::Duration::from_millis(1000))  
       .map(|_x| MultiChartsMessage::Tick)  
   })  
   .antialiasing(true);  
 app.run()  
}

// ===== App =====

struct App {  
 multi_chart: MultiChart,  
}

impl Default for App {  
 fn default() -> Self {  
   let mut charts = Vec::new();  
   // Build spline demo first so it's chart #0  
   charts.push(spline_demo_chart(0.7).0);  
   // Some extras  
   charts.push(sample_trig_chart("Trig f=1.0", 1.0));  
   charts.push(sample_trig_chart("Trig f=3.0", 3.0));  
   charts.push(sample_poly_chart("Polynoms"));

   Self {  
     multi_chart: MultiChart::new(charts),  
   }  
 }  
}

#[derive(Debug, Clone, Copy)]  
enum MultiChartsMessage {  
 Tick, // Update spline chart periodically  
}

impl App {  
 fn update(&mut self, message: MultiChartsMessage) {  
   match message {  
     MultiChartsMessage::Tick => {  
       // Update the spline demo chart with new random points  
       let (spline_chart, _smoothed_idx) = spline_demo_chart(rand::random());  
       self.multi_chart.rem_line(0, _smoothed_idx);  
       self  
         .multi_chart  
         .add_line(0, spline_chart.lines[_smoothed_idx].clone());  
       self.multi_chart.charts[0].title = spline_chart.title;  
     }  
   }  
 }

 fn view(&self) -> Element<'_, MultiChartsMessage> {  
   let charts_el = self.multi_chart.to_element();  
   container(charts_el)  
     .padding(10)  
     .width(Length::Fill)  
     .height(Length::Fill)  
     .into()  
 }  
}

// ===== Sample data & helpers =====

fn sample_trig_chart(title: &str, freq: f32) -> SingleChart {  
 let mk = |label: &str, f: fn(f32) -> f32| -> Line {  
   let points = (0..=400)  
     .map(|i| {  
       let x = i as f32 / 400.0 * TAU * freq;  
       (x, f(x))  
     })  
     .collect::<VecDeque<_>>();  
   Line {  
     label: label.into(),  
     points,  
     window_len: 401,  
     dx_step: TAU / 400.0,  
     y_jitter: 0.05,  
     style: SeriesStyle::Line { width: 2 },  
   }  
 };

 SingleChart {  
   title: title.into(),  
   lines: vec![mk("sin", f32::sin), mk("cos", f32::cos)],  
 }  
}

fn sample_poly_chart(title: &str) -> SingleChart {  
 let s1 = {  
   let points = (-150..=150)  
     .map(|i| {  
       let x = i as f32 / 100.0;  
       (x, x * x)  
     })  
     .collect::<VecDeque<_>>();  
   Line {  
     label: "x^2".into(),  
     points,  
     window_len: 301,  
     dx_step: 0.01,  
     y_jitter: 0.05,  
     style: SeriesStyle::Line { width: 2 },  
   }  
 };

 let s2 = {  
   let points = (-150..=150)  
     .map(|i| {  
       let x = i as f32 / 100.0;  
       (x, x * x * x)  
     })  
     .collect::<VecDeque<_>>();  
   Line {  
     label: "x^3".into(),  
     points,  
     window_len: 301,  
     dx_step: 0.01,  
     y_jitter: 0.05,  
     style: SeriesStyle::Line { width: 2 },  
   }  
 };

 SingleChart {  
   title: title.into(),  
   lines: vec![s1, s2],  
 }  
}

/// Build the spline demo chart:  
/// - raw samples as markers only  
/// - smoothed curve as a line (initial smoothing factor provided)  
fn spline_demo_chart(  
 smooth: f64,  
) -> (SingleChart, usize /* smoothed line idx */) {  
 // Original sample data  
 let x = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 6.5, 7.0, 8.0, 9.0];  
 let y = vec![2.3, 3.5, 3.3, 1.2, 4.5, 6.2, 1.1, 5.6, 7.2, 1.5];

 // Raw points (scatter only)  
 let raw_points = x  
   .iter()  
   .zip(y.iter())  
   .map(|(xx, yy)| (*xx as f32, *yy as f32))  
   .collect::<VecDeque<_>>();

 let raw = Line {  
   label: "raw points".into(),  
   points: raw_points,  
   window_len: 10,  
   dx_step: 0.0,  
   y_jitter: 0.0,  
   style: SeriesStyle::Points { radius: 3 },  
 };

 // Smoothed curve  
 let xi = linspace_f64(1.0, 9.0, 160);  
 let yi = CubicSmoothingSpline::new(&x, &y)  
   .with_smooth(smooth.clamp(0.0, 1.0))  
   .build()  
   .and_then(|s| s.approximate(&xi))  
   .unwrap();

 let smooth_pts: VecDeque<(f32, f32)> = xi  
   .iter()  
   .zip(yi.iter())  
   .map(|(xx, yy)| (*xx as f32, *yy as f32))  
   .collect();

 let smoothed = Line {  
   label: "spline".into(),  
   points: smooth_pts,  
   window_len: 160,  
   dx_step: 0.0,  
   y_jitter: 0.0,  
   style: SeriesStyle::Line { width: 3 },  
 };

 let chart = SingleChart {  
   title: format!("Spline demo (smooth={:.2})", smooth),  
   lines: vec![raw, smoothed],  
 };

 // Smoothed line index is 1  
 (chart, 1)  
}

// Small utility: evenly spaced values in [start, end], inclusive.  
fn linspace_f64(start: f64, end: f64, n: usize) -> Vec<f64> {  
 if n <= 1 {  
   return vec![start];  
 }  
 let step = (end - start) / (n as f64 - 1.0);  
 (0..n).map(|i| start + step * (i as f64)).collect()  
}  
```
---

## **🧱 Data model**

```Rust
  #[derive(Clone, Copy, Debug)]    
  pub enum SeriesStyle {    
      Line   { width: u32 },    
      Points { radius: i32 },    
  }  

  #[derive(Clone, Debug)]    
  pub struct Line {    
      pub label: String,    
      pub points: VecDeque<(f32, f32)>,    
      pub window_len: usize,    
      pub style: SeriesStyle,    
  }  

  pub struct SingleChart {    
      pub title: String,    
      pub lines: Vec<Line>,    
  }  

  pub struct MultiChart {    
      // owns an iced::widget::canvas::Cache internally    
      pub charts: Vec<SingleChart>,    
      // ...    
  }  
```
* **Sliding window**: pushing samples maintains `window_len` by popping older points.

* **Random ticking**: `shift_line_random` advances `x` by `dx_step` and jitters `y` by ±`y_jitter` (handy for demos).

---

## **🛠️ API at a glance**

### **Construction & embedding**

```Rust
  let mc = MultiChart::new(vec![/* SingleChart {...}, ... */]);    
  let el: iced::Element<Message> = mc.to_element::<Message>();  
```

### **Mutations (clear the cache automatically)**

Most mutations return `bool` to signal success; some are `()` (no-op on invalid indices). All successful mutations **clear the internal cache** so the next frame redraws.

```Rust
  // Per-sample updates    
  mc.shift_line_exact(chart_idx, line_idx, (x, y));     // bool    
  mc.shift_line_random(chart_idx, line_idx);            // bool  

  // Bulk rewrites    
  mc.rewrite_line_y_from_x(chart_idx, line_idx, |x| x.sin()); // bool    
  mc.set_line_y_exact(chart_idx, line_idx, &ys);               // bool (len must match)    
  mc.set_line_points_exact(chart_idx, line_idx, pts_vec);      // bool (replaces points & window_len)  

  // Managing charts/lines    
  mc.add_chart(SingleChart { /* .. */ });               // ()    
  mc.add_line(chart_idx, Line { /* .. */ });            // ()  

  // ⚠️ These use Vec::remove(...) and will panic if the index is out of bounds:    
  mc.rem_chart(chart_idx);                               // ()    
  mc.rem_line(chart_idx, line_idx);                      // ()  
  ```

### **Layout & bounds**

* `MultiChart` auto-computes a compact `(rows, cols)` grid using `rows = floor(sqrt(n))` and `cols = ceil(n / rows)`.

* Each `SingleChart` scans its lines to compute `(xmin..xmax, ymin..ymax)` with 5% padding (or ±1.0 if span ≈ 0).

---

## **🧩 Rendering details**

* Built with `plotters::ChartBuilder` on each tile.

* Axes + a light grid (`WHITE.mix(0.2)`).

* Series colored via `Palette99::pick(k)`.

* Legends included when there’s at least one series; line sample for `SeriesStyle::Line`, filled circle for `SeriesStyle::Points`.

---

## **🧪 Common patterns**

**Initialize from existing data**

```Rust
  let pts: Vec<(f32, f32)> = (0..200).map(|i| {    
      let x = i as f32 * 0.1;    
      (x, x.sin())    
  }).collect();  

  let mut mc = MultiChart::new(vec![SingleChart {    
      title: "Sine".into(),    
      lines: vec![Line {    
          label: "sin(x)".into(),    
          points: pts.clone().into_iter().collect(), // Vec<(f32,f32)> -> VecDeque    
          window_len: pts.len(),    
          dx_step: 0.1,    
          y_jitter: 0.0,    
          style: SeriesStyle::Line { width: 2 },    
      }],    
  }]);  
```

**Replace only the Y values**
```Rust
  let ys: Vec<f32> = /* same length as current points */;    
  let _ok = mc.set_line_y_exact(0, 0, &ys);  
```
**Compute Y from X in-place**
```Rust
  let _ok = mc.rewrite_line_y_from_x(0, 0, |x| x.cos());  
```
---

## **⚙️ Performance & caching**

* The widget draws through
```Rust
   plotters_iced::Renderer::draw_cache(...)  .
```
* Any mutation clears the cache; otherwise, cached GPU geometry is reused.

* An internal `redraw_count: Cell<usize>` tracks how often a real redraw happened (useful for instrumentation).

---

## **❓ FAQ**

* **Why do my charts not update after pushing data?**  
   All mutation helpers already clear the cache. If you mutate the `lines` or their `points` directly, **call `cache.clear()`** (not exposed publicly here) or, better, use the provided methods.

* **Do I need to send messages from the chart?**  
   No. The chart widget is **purely visual** and does not emit `Message`s. Drive it from your app’s own timers/subscriptions.

* **How are bounds chosen?**  
   Per chart, across all its lines, with safety padding to avoid hugging the edges.

---

## **🔁 Roadmap ideas**

* Optional per-axis labels & tick formatters.

* Pan/zoom interactions (mouse/trackpad) via `iced` events.

* Horizontal/vertical reference lines and thresholds.

---

## **🤝 Contributing**

Issues and PRs welcome! Please keep additions dependency-light and aligned with the library’s goals: **fast, simple, cache-aware charting for `iced`.**

---

## **📄 License**

Add your license of choice here (e.g., MIT or Apache-2.0). If you intend to publish on crates.io, include a `LICENSE` file and update this section accordingly.

---

## **🧾 Cargo reference (from this repo)**

```Rust
  [package]    
  name = "tiny_plot_lib"    
  version = "0.1.0"    
  edition = "2024"  

  [dependencies]    
  iced = "0.13.1"    
  plotters = "0.3.7"    
  plotters-iced = "0.11.0"    
  rand = "0.9.2"  
```
---

Happy plotting!

