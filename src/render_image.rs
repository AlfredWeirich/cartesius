//! Raw RGB8 image rendering inside a chart grid tile.

use plotters::coord::Shift;
use plotters::prelude::*;

use crate::model::RawImage;

/// Renders a [`RawImage`] into `area` without cloning the source buffer or panicking.
pub(crate) fn draw_grid_image<DB: DrawingBackend>(
    raw_img: &RawImage,
    area: &DrawingArea<DB, Shift>,
) {
    if raw_img.width() == 0 || raw_img.height() == 0 || raw_img.pixels().is_empty() {
        return;
    }

    let (area_w, area_h) = area.dim_in_pixel();
    if area_w == 0 || area_h == 0 {
        return;
    }

    // Never upscale past the source resolution to avoid zero-width rectangles and wasted tessellation.
    let target_w = area_w.clamp(1, 300).min(raw_img.width());
    let target_h = area_h.clamp(1, 300).min(raw_img.height());

    let mut cb = ChartBuilder::on(area);
    if !raw_img.title.is_empty() {
        cb.caption(&raw_img.title, ("sans-serif", 18));
    }

    let mut chart = match cb.build_cartesian_2d(0..(target_w as i32), 0..(target_h as i32)) {
        Ok(ctx) => ctx,
        Err(err) => {
            tracing::warn!(?err, "failed to build 2D image chart context");
            return;
        }
    };

    let Some(img_view) = image::ImageBuffer::<image::Rgb<u8>, &[u8]>::from_raw(
        raw_img.width(),
        raw_img.height(),
        raw_img.pixels(),
    ) else {
        tracing::warn!(
            width = raw_img.width(),
            height = raw_img.height(),
            actual_len = raw_img.pixels().len(),
            "image buffer dimensions did not match pixel slice length"
        );
        return;
    };

    let resized = image::imageops::resize(
        &img_view,
        target_w,
        target_h,
        image::imageops::FilterType::Nearest,
    );

    let th = target_h as i32;
    let rects = resized.enumerate_pixels().map(|(x, y, pixel)| {
        let x0 = x as i32;
        let x1 = x0 + 1;
        let y1 = th - y as i32;
        let y0 = y1 - 1;
        let color = RGBColor(pixel[0], pixel[1], pixel[2]);
        Rectangle::new([(x0, y0), (x1, y1)], color.filled())
    });

    if let Err(err) = chart.draw_series(rects) {
        tracing::warn!(?err, "failed to draw image pixel rectangles");
    }
}
