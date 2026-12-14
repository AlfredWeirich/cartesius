//! Non-modal multi-window native `iced` session example (`cartesius::run_session`).
//!
//! Demonstrates how to open **multiple independent, non-modal native `iced` plot windows** from a
//! background worker closure while computation continues in parallel and streams live measurement
//! points (with `±1σ` error bars) into an open window.
//!
//! Run with:
//! ```bash
//! cargo run --example nonmodal_session
//! ```

use std::thread;
use std::time::Duration;

use cartesius::{
    Chart3D, ChartTheme, GridItem, MultiChart, Point3D, PointData, Series, Series3D, SeriesStyle,
    SingleChart, run_session,
};

/// Launches a non-modal `iced::daemon` session on the main thread and runs the scientific workflow
/// concurrently on the session worker thread.
fn main() -> iced::Result {
    run_session(|session| {
        println!("[worker] Opening Window 1 (2D live decay fit) without blocking...");
        let win1 = match session.show("Window 1 – Live Measurements (Non-Modal)", make_live_2d_grid()) {
            Ok(id) => id,
            Err(err) => {
                eprintln!("[worker] session closed early: {err}");
                return;
            }
        };

        println!("[worker] Immediately opening Window 2 (interactive 3D) side-by-side...");
        if let Err(err) = session.show("Window 2 – 3D Phase Space (Non-Modal)", make_3d_grid()) {
            eprintln!("[worker] session closed early: {err}");
            return;
        }

        println!("[worker] Both windows are open and interactive! Streaming 30 live samples into Window 1...");
        for step in 0..=30 {
            thread::sleep(Duration::from_millis(80));
            let t = step as f32 * 2.0;
            let exact = 500.0 * (-t / 18.0).exp() + 15.0;
            let jitter = ((step as f32 * 1.7).sin()) * exact.sqrt();
            let counts = (exact + jitter).max(2.0);
            let sigma = counts.sqrt() * 1.3;
            let sample = PointData::new(t, counts).with_y_err(sigma);

            if session
                .update(win1, move |grid| {
                    let _ = grid.push_to_series(0, 1, sample);
                })
                .is_err()
            {
                println!("[worker] UI session closed by user; stopping worker.");
                return;
            }
        }

        println!("[worker] Computation finished! Close both plot windows whenever you are done.");
    })
}

/// Initial 2D chart grid containing the reference decay curve and an empty measurement series
/// that will be populated live from the worker thread.
fn make_live_2d_grid() -> MultiChart {
    let reference = Series::new(
        "Model N(t)",
        SeriesStyle::Line {
            width: 2,
            color: Some([30, 136, 229]),
        },
    )
    .with_points((0..=120).map(|i| {
        let t = i as f32 * 0.5;
        PointData::new(t, 500.0 * (-t / 18.0).exp() + 15.0)
    }));

    let live_samples = Series::new(
        "Streamed Samples (±1σ)",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: Some([235, 125, 20]),
        },
    );

    let chart = SingleChart::new("Non-Modal Live Fit Stream")
        .add_series(reference)
        .add_series(live_samples)
        .x_label("Time (min)")
        .y_label("Counts")
        .with_y_label_area_size(70)
        .try_with_x_range(-2.0, 62.0)
        .unwrap_or_else(|_| SingleChart::new("Fallback"));

    MultiChart::new(vec![GridItem::from(chart)]).with_theme(ChartTheme::light())
}

/// Builds a standalone interactive 3D Lorenz-like spiral grid for Window 2.
fn make_3d_grid() -> MultiChart {
    let spiral = Series3D::new(
        "Phase Trajectory",
        SeriesStyle::Scatter {
            radius: 4,
            filled: true,
            color: Some([102, 187, 106]),
        },
    )
    .with_points((0..120).map(|i| {
        let t = i as f32 * 0.15;
        let r = 1.0 + 0.3 * (t * 0.5).sin();
        Point3D::new(r * t.cos(), r * t.sin(), t * 0.4)
    }));

    let chart = Chart3D::new("Interactive 3D Window (Independent)")
        .add_series(spiral)
        .labels("X", "Y", "Z");

    MultiChart::new(vec![GridItem::from(chart)]).with_theme(ChartTheme::dark())
}
