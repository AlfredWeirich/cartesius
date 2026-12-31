# Changelog

All notable changes to `cartesius` will be documented in this file.



## [0.3.11] - 2026-12-31

### Added
- Scientific 2D scalar heatmaps (`Heatmap2D`), vertical 2D/3D numerical colorbars (`Colorbar`), Marching-Squares iso-contour lines, and expanded scientific color palettes (`ColorMap`):
  - `Heatmap2D` (`from_fn`, `try_from_grid`, `flip_y`, `set_z_values`, zero-allocation `push_column` for scrolling waterfall spectrograms, `with_interpolate`, `with_z_range` / `try_with_z_range`, `with_log_z`, `with_alpha`, `with_contours`, `with_contour_levels`, `with_contour_color`, `with_contour_alpha`, and `sample_value`) attached to `SingleChart` via `with_heatmap` / `set_heatmap` / `heatmap` / `heatmap_mut`.
  - Synchronous, flicker-free `wgpu` 2D heatmap shader (`src/shader_heatmap.rs`) with per-tile in-place `wgpu::Texture` reuse, per-pixel linear/logarithmic X/Y viewport warping, crisp discrete cell lookup or `NaN`-safe bilinear interpolation, overlaid 2D series & Marching-Squares contours, and live `(x, y, z)` hover tooltips.
  - Shared vertical `Colorbar` (`Colorbar::new`, `Colorbar::labeled`, `with_label`, `with_tick_format`, `with_ticks`) across both 2D `SingleChart` (`with_colorbar`, `with_colorbar_config`, `z_label`, `with_z_tick_format`) and 3D `Chart3D` (`with_colorbar`, `with_colorbar_label`, `with_colorbar_config`, plus `Surface3D::with_z_range` / `try_with_z_range`).
  - Expanded `ColorMap` with `Inferno` (spectrograms/intensity), `Coolwarm` (diverging zero-centered potentials/correlations), and `Cividis` (colorblind-safe perceptual ramp).
  - Full export parity across headless `SVG`, `PNG`, `GIF`, `AnimatedGif` (`MultiChart::export`) and standalone interactive HTML5/SVG browser exports (`to_html`, `save_html`, `show_in_browser`, including live browser `(x, y, z)` heatmap hover tooltips and 2D/3D colorbars).
- Two new runnable scientific examples:
  - `examples/heatmap_science.rs` (2×2 showcase: STFT chirp spectrogram + overlaid ridge, electrostatic dipole potential + Marching-Squares equipotential contours, discrete `6 × 6` sensor correlation matrix with categorical ticks, and 3D Laguerre–Gauss optical vortex mode with 3D colorbar).
  - `examples/live_spectrogram.rs` (~30 FPS live linked oscilloscope and scrolling waterfall spectrogram with interactive palette, bilinear/discrete filter, contour, theme, and HTML snapshot controls).

## [0.3.10] - 2026-12-23

### Fixed
- Eliminated blank-frame flicker on rapid or high-resolution (>2 MB) `RawImage` updates (`set_image_data`, `replace_image_data`, `set_image_rgba_data`, `replace_image_rgba_data`):
  - Replaced `iced::widget::image` (whose `iced_wgpu` raster cache offloads textures >= 2 MB to an async worker thread and skips rendering for one frame during upload) with a dedicated synchronous 2D `wgpu` textured-quad shader (`src/shader_image.rs`).
  - Uploads RGBA8 buffers synchronously in `prepare()` right before `render()` and reuses the existing per-tile `wgpu::Texture` in-place via `queue.write_texture(...)` whenever dimensions remain unchanged (zero GPU texture allocation churn during 30–60 FPS animations).
  - Automatically matches the render target's sRGB/linear color space (`Rgba8UnormSrgb` vs `Rgba8Unorm`), supports all `ImageFit` modes (`Contain`, `Fill`, `Cover`, `ScaleDown`) with exact pixel alignment to `TileImageOverlay`, and bounds GPU cache memory with LRU eviction.

## [0.3.9] - 2026-12-23

### Fixed
- Fixed GPU texture and 3D mesh cache desynchronization (allocator pointer ABA collisions) in `shader_3d` when dynamically replacing `Chart3D` / `Surface3D::with_texture` tiles:
  - `RawImage` and `Surface3D` now carry monotonic `AtomicU64` cache identifiers (`content_id` / `surface_id`, ignored by `PartialEq` and preserved across `Clone`) instead of raw `Arc::as_ptr` addresses or partial endpoint hashes.
  - Added bounded LRU-style eviction to `TexturedSurface3DPipeline` (`meshes`, `textures`, and `prepared` draw lists) so rapid live updates and zooms cannot leak GPU memory.

## [0.3.8] - 2026-12-22

### Added
- Interactive `RawImage` tiles, dynamic image resizing, and zero-copy RGBA8 buffers for `iced 0.14` applications:
  - `RawImage::try_replace(width, height, pixels)` and `MultiChart::replace_image_data(idx, width, height, pixels)` to atomically resize and re-upload RGB8 image buffers while preserving title and display options.
  - Zero-copy RGBA8 buffer support (`expected_rgba_len`, `RawImage::try_new_rgba`, `RawImage::set_rgba_pixels`, `RawImage::try_replace_rgba`, `RawImage::is_rgba`, `RawImage::rgba_bytes`, `RawImage::to_rgba_bytes`, `RawImage::to_rgb_bytes`, `MultiChart::set_image_rgba_data`, `MultiChart::replace_image_rgba_data`) passing `bytes::Bytes` directly to `iced` and `wgpu` textures via O(1) ref-counted cloning without per-frame RGB→RGBA conversion, while keeping headless SVG/PNG/GIF and HTML exports fully compatible.
  - `ImageFit` (`Contain`, `Fill`, `Cover`, `ScaleDown`) with `RawImage::with_fit` / `fit`, configurable inner tile padding (`RawImage::with_padding` / `padding`, defaulting to `6`), and optional left-drag box selection (`RawImage::with_box_select` / `box_select`, defaulting to `false`).
  - `MultiChart::to_element_with_image_events(on_image_event)` emitting typed `ImageEvent` variants (`Click`, `BoxSelect`, `Scroll`, `Hover`, `HoverLeft`, `ViewportResized`) with `ImageMouseButton` (`Left`, `Right`, `Middle`), exact source-pixel and normalized UV `(0.0..=1.0)` coordinates accounting for `ImageFit` scaling/letterboxing, and a lightweight selection-box overlay that never re-uploads GPU textures while dragging.
- New interactive example `examples/interactive_image.rs` demonstrating box-select zoom, cursor-centered scroll zoom, right-click reset, live hover coordinates, and dynamic buffer resizing on a Mandelbrot image tile.

## [0.3.6] - 2026-12-21

### Added
- Hardware-accelerated `wgpu` image texture draping on 3D height-field surfaces (`Surface3D::with_texture(RawImage)`, `Surface3D::with_shared_texture(Arc<RawImage>)`, `Surface3D::texture()`):
  - Native `iced 0.14` windows render textured `Surface3D` meshes via a WGSL shader pipeline (`iced::widget::shader`) with bilinear texture sampling, two-sided directional shading, hardware `Depth32Float` Z-buffering, 3D bounding-box clipping, and live interactive rotation/pan/zoom.
  - Headless vector/raster exports (`SVG`, `PNG`, `GIF`) and interactive HTML browser exports fall back to per-quad RGB texture sampling.
- New interactive example `examples/textured_surface.rs` draping `assets/pic_small.png` onto a 3D wave surface.

## [0.3.5] - 2026-12-16

### Added
- Reusable `GridConfig` struct (`enabled`, `minor_grid`, `x_labels`, `y_labels`) composed into both `SingleChart` and `Chart3D` via `with_grid_config(GridConfig)` / `grid_config()`, while keeping all existing individual builder methods 100% backwards-compatible.
- Ergonomic `const fn` constructors and color helpers on `SeriesStyle` (`line`, `scatter`, `scatter_outlined`, `bars`, `bars_with_width`, `with_color`, `with_auto_color`, and public `color()`).
- Fine-grained minor grid-line count controls on `SingleChart` and `Chart3D`:
  - `SingleChart::with_x_minor_lines(usize)` / `x_minor_lines()`, `SingleChart::with_y_minor_lines(usize)` / `y_minor_lines()`, and `SingleChart::with_minor_lines(usize)` to cap the maximum number of intermediate minor grid lines between consecutive major ticks.
  - `Chart3D::with_minor_lines(usize)` / `minor_lines()` to override the maximum number of intermediate 3D minor grid lines per major interval (defaults to `3`).

## [0.3.4] - 2026-12-16

### Added
- Additive, 100% backwards-compatible 2D and 3D grid and tick-density controls on `SingleChart` and `Chart3D`:
  - `with_grid(bool)` / `grid()` (default `true`) to enable or disable background grid lines while keeping axes and tick labels visible.
  - `with_minor_grid(bool)` / `minor_grid()` (default `true`) to toggle intermediate (light) grid lines independently of major grid lines.
  - `with_x_labels(usize)` / `x_labels()`, `with_y_labels(usize)` / `y_labels()`, and (for `Chart3D`) `with_z_labels(usize)` / `z_labels()` (default `None`) to control target axis tick label and major grid-line counts.
- `SingleChart` grid visibility and X/Y tick label counts are also respected in interactive HTML/SVG browser exports (`to_html`, `save_html`, `show_in_browser`).

### Fixed
- Removed doc-comment attributes (`///`) on crate-root `pub use` re-exports in `src/lib.rs` so `rustdoc` / docs.rs no longer prepends or triplicates module-summary text on re-exported types (such as `Series` and `SessionHandle`).

## [0.3.3] - 2026-12-15

### Added
- Secondary right Y-axis support (`YAxis::Secondary`, `Series::on_secondary_y_axis()`, `y2_label`, `with_log_y2`, `try_with_y2_range`, `with_y2_label_area_size`, and `with_y2_tick_format`).
- Custom 2D (`X`, `Y`, `Y2`) and 3D (`X`, `Y`, `Z`) tick & tooltip formatters (`TickFormat`, `TimeFormat`).
- Bar charts (`SeriesStyle::Bars`) and automatic histogram binning (`Series::histogram`).
- Manual grid layout (`MultiChart::with_columns`, `MultiChart::with_grid`) and per-chart legend positioning (`LegendPosition`).
- Colormapped 3D height-field surfaces (`Surface3D`, `ColorMap`).
- Direct headless export to SVG, PNG, static GIF, and turntable-animated GIF (`MultiChart::export`, `ExportFormat`).

## [0.3.2] - 2026-12-14

### Added
- Non-blocking interactive HTML5/SVG browser export (`MultiChart::to_html`, `save_html`, `show_in_browser`).
- Non-modal multi-window native `iced` plot session (`run_session`, `SessionHandle`, `SessionWindowId`, `SessionClosedError`).

## [0.3.1] - 2026-12-13

### Added
- Vertical error bars (`PointData::with_y_err`) with viewport clipping, log-safe auto-scaling, and `y ± err` hover tooltips.
- Rotated −90° 2D Y-axis labels and configurable axis label area sizes (`with_x_label_area_size`, `with_y_label_area_size`).
