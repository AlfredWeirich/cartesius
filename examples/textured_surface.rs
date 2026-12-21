//! Interactive 3D GPU-textured surface example draping `assets/pic_small.png` onto a smooth
//! 3D wave height-field rendered via `iced`'s `wgpu` shader pipeline with hardware Z-buffering.
//!
//! Run with:
//! ```bash
//! cargo run --example textured_surface
//! ```

use std::fs::File;
use std::io::BufReader;
use std::path::Path;

use cartesius::{
    Chart3D, ChartTheme, GridItem, LegendPosition, MultiChart, RawImage, Surface3D, run_static,
};

/// Decodes an RGB8/RGBA8 PNG file into a [`RawImage`].
fn load_png_as_raw_image(path: impl AsRef<Path>, title: &str) -> Result<RawImage, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let mut decoder = png::Decoder::new(BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0_u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    let bytes = &buf[..info.buffer_size()];

    let rgb: Vec<u8> = match info.color_type {
        png::ColorType::Rgb => bytes.to_vec(),
        png::ColorType::Rgba => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|&[r, g, b, _]| [r, g, b])
            .collect(),
        png::ColorType::Grayscale => bytes.iter().flat_map(|&g| [g, g, g]).collect(),
        png::ColorType::GrayscaleAlpha => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[g, _]| [g, g, g])
            .collect(),
        other => {
            return Err(format!("unsupported PNG color type: {other:?}").into());
        }
    };

    Ok(RawImage::try_new(title, info.width, info.height, rgb)?)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let img = load_png_as_raw_image("assets/pic_small.png", "pic_small.png")?;

    // Match the image's aspect ratio (600x384 ≈ 1.56:1) on the X/Y plane and add a smooth 3D wave.
    let aspect = img.width() as f32 / img.height().max(1) as f32;
    let surface = Surface3D::from_fn(
        "Textured Surface",
        (-aspect, aspect),
        (-1.0, 1.0),
        64,
        48,
        |x, y| {
            let r = (x * x + y * y).sqrt();
            0.35 * (r * 3.2).cos() * (-0.35 * r * r).exp() + 0.12 * (x * 1.8).sin() * (y * 2.2).cos()
        },
    )
    .with_texture(img)
    .with_alpha(1.0);

    let chart_3d = Chart3D::new("GPU-Textured 3D Surface (Drag to Rotate / Scroll to Zoom)")
        .add_surface(surface)
        .view_orientation(0.55, 0.55)
        .labels("X", "Y", "Height")
        .with_legend_position(LegendPosition::Hidden)
        .with_minor_grid(false);

    let grid = MultiChart::new(vec![GridItem::from(chart_3d)]).with_theme(ChartTheme::dark());
    run_static("Cartesius — GPU Textured 3D Surface", grid)?;
    Ok(())
}
