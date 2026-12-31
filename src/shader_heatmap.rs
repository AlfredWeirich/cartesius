//! Synchronous, flicker-free `wgpu` 2D [`crate::Heatmap2D`] shader renderer for `iced 0.14`.
//!
//! Uploads 16-bit normalized scalar grids (`nx × ny`, capped to `4096 × 4096`, stored in linear
//! `Rgba8Unorm` as `(hi_u8, lo_u8, 0, alpha_u8)`) synchronously in `prepare()` right before
//! `render()`, reusing the per-tile `wgpu::Texture` in-place via `queue.write_texture(...)`
//! whenever dimensions remain unchanged (e.g. live scrolling waterfall spectrograms via
//! [`crate::Heatmap2D::push_column`]).
//!
//! Unlike naive pre-colormapped RGB texture filtering (which blends `Inferno` black+yellow into
//! muddy gray or `Turbo` blue+red into brown), this WGSL fragment shader interpolates the **true
//! 16-bit scalar value `t ∈ [0, 1]`** across neighboring cell centers when `interpolate == true`
//! and evaluates the active [`crate::ColorMap`] ramp per physical screen pixel.

use std::collections::HashMap;

use bytes::Bytes;
use iced::wgpu;
use iced::wgpu::util::DeviceExt;
use iced::widget::shader::{self, Viewport};
use iced::{Rectangle, mouse};

use crate::model::ColorMap;

/// Maximum GPU texture width/height uploaded for a [`crate::Heatmap2D`].
pub(crate) const MAX_HEATMAP_TEXTURE_DIM: u32 = 4096;
/// Maximum number of per-tile heatmap GPU textures retained in [`Heatmap2DShaderPipeline`].
const MAX_HEATMAP_TEXTURES: usize = 64;
/// Maximum number of prepared per-frame draw records retained before pruning stale entries.
const MAX_PREPARED_DRAWS: usize = 128;

/// Flag bit indicating logarithmic X-axis coordinate mapping (`log_x`).
const FLAG_LOG_X: u32 = 1;
/// Flag bit indicating logarithmic Y-axis coordinate mapping (`log_y`).
const FLAG_LOG_Y: u32 = 2;
/// Flag bit indicating smooth bilinear scalar interpolation across cell centers (`interpolate`).
const FLAG_INTERPOLATE: u32 = 4;
/// Flag bit indicating that the render target uses hardware sRGB encoding (`*Srgb`).
const FLAG_TARGET_SRGB: u32 = 8;

/// WGSL shader mapping 2D plot-area pixels (linear or logarithmic X/Y) into a 16-bit scalar
/// [`crate::Heatmap2D`] texture and evaluating the [`ColorMap`] per pixel.
const HEATMAP_2D_WGSL: &str = r#"
struct Uniforms {
    rect_ndc: vec4<f32>,
    vis_bounds: vec4<f32>,
    hm_bounds: vec4<f32>,
    grid_info: vec4<u32>,
    stops: array<vec4<f32>, 5>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@group(1) @binding(0)
var heatmap_tex: texture_2d<f32>;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) frac: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOut {
    let x0 = uniforms.rect_ndc.x;
    let y_top = uniforms.rect_ndc.y;
    let x1 = uniforms.rect_ndc.z;
    let y_bot = uniforms.rect_ndc.w;

    var pos: vec2<f32>;
    var frac: vec2<f32>;
    switch idx {
        case 0u: { pos = vec2<f32>(x0, y_top); frac = vec2<f32>(0.0, 1.0); }
        case 1u: { pos = vec2<f32>(x1, y_top); frac = vec2<f32>(1.0, 1.0); }
        case 2u: { pos = vec2<f32>(x1, y_bot); frac = vec2<f32>(1.0, 0.0); }
        case 3u: { pos = vec2<f32>(x0, y_top); frac = vec2<f32>(0.0, 1.0); }
        case 4u: { pos = vec2<f32>(x1, y_bot); frac = vec2<f32>(1.0, 0.0); }
        default: { pos = vec2<f32>(x0, y_bot); frac = vec2<f32>(0.0, 0.0); }
    }

    var out: VertexOut;
    out.clip_pos = vec4<f32>(pos, 0.0, 1.0);
    out.frac = frac;
    return out;
}

fn decode_scalar_16(texel: vec4<f32>) -> f32 {
    return clamp((texel.r * 65280.0 + texel.g * 255.0) / 65535.0, 0.0, 1.0);
}

fn sample_colormap(t_raw: f32, stop_count: u32) -> vec3<f32> {
    let t_clamped = clamp(t_raw, 0.0, 1.0);
    let last = max(stop_count, 2u) - 1u;
    let scaled = t_clamped * f32(last);
    let seg_idx = min(u32(floor(scaled)), last - 1u);
    let seg_frac = clamp(scaled - f32(seg_idx), 0.0, 1.0);
    return mix(uniforms.stops[seg_idx].xyz, uniforms.stops[seg_idx + 1u].xyz, seg_frac);
}

fn srgb_to_linear_chan(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let flags = uniforms.grid_info.z;
    let stop_count = uniforms.grid_info.w;

    var data_x: f32;
    if ((flags & 1u) != 0u) {
        let lx0 = log(max(uniforms.vis_bounds.x, 1e-37));
        let lx1 = log(max(uniforms.vis_bounds.y, 1e-37));
        data_x = exp(lx0 + in.frac.x * (lx1 - lx0));
    } else {
        data_x = uniforms.vis_bounds.x + in.frac.x * (uniforms.vis_bounds.y - uniforms.vis_bounds.x);
    }

    var data_y: f32;
    if ((flags & 2u) != 0u) {
        let ly0 = log(max(uniforms.vis_bounds.z, 1e-37));
        let ly1 = log(max(uniforms.vis_bounds.w, 1e-37));
        data_y = exp(ly0 + in.frac.y * (ly1 - ly0));
    } else {
        data_y = uniforms.vis_bounds.z + in.frac.y * (uniforms.vis_bounds.w - uniforms.vis_bounds.z);
    }

    let u = (data_x - uniforms.hm_bounds.x) / (uniforms.hm_bounds.y - uniforms.hm_bounds.x);
    let v = (data_y - uniforms.hm_bounds.z) / (uniforms.hm_bounds.w - uniforms.hm_bounds.z);
    if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) {
        discard;
    }

    let nx = i32(uniforms.grid_info.x);
    let ny = i32(uniforms.grid_info.y);

    var t_scalar: f32;
    var alpha_out: f32;

    if ((flags & 4u) == 0u || (nx == 1 && ny == 1)) {
        let ix = clamp(i32(floor(u * f32(nx))), 0, nx - 1);
        let iy = clamp(i32(floor(v * f32(ny))), 0, ny - 1);
        let texel = textureLoad(heatmap_tex, vec2<i32>(ix, iy), 0);
        if (texel.a <= 0.0) {
            discard;
        }
        t_scalar = decode_scalar_16(texel);
        alpha_out = texel.a;
    } else {
        let gx = clamp(u * f32(nx) - 0.5, 0.0, f32(max(nx - 1, 0)));
        let gy = clamp(v * f32(ny) - 0.5, 0.0, f32(max(ny - 1, 0)));
        let ix0 = clamp(i32(floor(gx)), 0, nx - 1);
        let iy0 = clamp(i32(floor(gy)), 0, ny - 1);
        let ix1 = min(ix0 + 1, nx - 1);
        let iy1 = min(iy0 + 1, ny - 1);
        let tx = gx - f32(ix0);
        let ty = gy - f32(iy0);

        let c00 = textureLoad(heatmap_tex, vec2<i32>(ix0, iy0), 0);
        let c10 = textureLoad(heatmap_tex, vec2<i32>(ix1, iy0), 0);
        let c01 = textureLoad(heatmap_tex, vec2<i32>(ix0, iy1), 0);
        let c11 = textureLoad(heatmap_tex, vec2<i32>(ix1, iy1), 0);

        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;

        var t_sum = 0.0;
        var a_sum = 0.0;
        var w_sum = 0.0;
        if (c00.a > 0.0) { t_sum += decode_scalar_16(c00) * w00; a_sum += c00.a * w00; w_sum += w00; }
        if (c10.a > 0.0) { t_sum += decode_scalar_16(c10) * w10; a_sum += c10.a * w10; w_sum += w10; }
        if (c01.a > 0.0) { t_sum += decode_scalar_16(c01) * w01; a_sum += c01.a * w01; w_sum += w01; }
        if (c11.a > 0.0) { t_sum += decode_scalar_16(c11) * w11; a_sum += c11.a * w11; w_sum += w11; }

        if (w_sum <= 0.0) {
            discard;
        }
        t_scalar = t_sum / w_sum;
        alpha_out = a_sum / w_sum;
    }

    var rgb = sample_colormap(t_scalar, stop_count);
    if ((flags & 8u) != 0u) {
        rgb = vec3<f32>(
            srgb_to_linear_chan(rgb.r),
            srgb_to_linear_chan(rgb.g),
            srgb_to_linear_chan(rgb.b)
        );
    }
    return vec4<f32>(rgb, alpha_out);
}
"#;

/// `iced::widget::shader::Program` rendering a [`crate::Heatmap2D`] clipped to a 2D chart's
/// inner plotting area.
pub(crate) struct Heatmap2DShaderProgram<F>
where
    F: Fn() -> (f32, f32, f32, f32),
{
    pub tile_gpu_id: u64,
    pub heatmap_id: u64,
    pub tex_width: u32,
    pub tex_height: u32,
    pub scalar_rgba: Bytes,
    pub colormap: ColorMap,
    /// `(left, right, top, bottom)` logical pixel margins around the 2D plot area.
    pub margins: (u32, u32, u32, u32),
    /// Evaluates the live visible `(xmin, xmax, ymin, ymax)` data bounds on every draw pass so
    /// interactive mouse pan/zoom/reset moves the GPU heatmap in exact lockstep with `plotters`
    /// axes and contours without needing a `MultiChart::view` rebuild.
    pub vis_bounds_fn: F,
    /// Heatmap `(x0, x1, y0, y1)` data domain.
    pub hm_bounds: (f32, f32, f32, f32),
    pub log_x: bool,
    pub log_y: bool,
    pub interpolate: bool,
}

impl<Message, F> shader::Program<Message> for Heatmap2DShaderProgram<F>
where
    F: Fn() -> (f32, f32, f32, f32),
{
    type State = ();
    type Primitive = Heatmap2DPrimitive;

    fn draw(
        &self,
        _state: &Self::State,
        _cursor: mouse::Cursor,
        _bounds: Rectangle,
    ) -> Self::Primitive {
        Heatmap2DPrimitive {
            tile_gpu_id: self.tile_gpu_id,
            heatmap_id: self.heatmap_id,
            tex_width: self.tex_width,
            tex_height: self.tex_height,
            scalar_rgba: self.scalar_rgba.clone(),
            colormap: self.colormap,
            margins: self.margins,
            vis_bounds: (self.vis_bounds_fn)(),
            hm_bounds: self.hm_bounds,
            log_x: self.log_x,
            log_y: self.log_y,
            interpolate: self.interpolate,
        }
    }
}

/// Custom `iced::widget::shader::Primitive` for a single 2D heatmap backdrop.
#[derive(Debug)]
pub(crate) struct Heatmap2DPrimitive {
    tile_gpu_id: u64,
    heatmap_id: u64,
    tex_width: u32,
    tex_height: u32,
    scalar_rgba: Bytes,
    colormap: ColorMap,
    margins: (u32, u32, u32, u32),
    vis_bounds: (f32, f32, f32, f32),
    hm_bounds: (f32, f32, f32, f32),
    log_x: bool,
    log_y: bool,
    interpolate: bool,
}

/// Persistent GPU texture slot reused in-place across updates of the same 2D heatmap tile.
struct CachedHeatmapTexture {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
    heatmap_id: u64,
    last_used_seq: u64,
}

/// Prepared per-frame draw state for `Heatmap2DPrimitive::render`.
struct PreparedHeatmapDraw {
    tile_gpu_id: u64,
    uniform_bind_group: wgpu::BindGroup,
}

/// Shared `wgpu` pipeline and per-tile reusable texture cache for 2D [`crate::Heatmap2D`] backdrops.
pub(crate) struct Heatmap2DShaderPipeline {
    render_pipeline: wgpu::RenderPipeline,
    uniform_bind_group_layout: wgpu::BindGroupLayout,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    target_is_srgb: bool,
    prepare_seq: u64,
    textures: HashMap<u64, CachedHeatmapTexture>,
    prepared: HashMap<usize, (u64, PreparedHeatmapDraw)>,
}

impl shader::Pipeline for Heatmap2DShaderPipeline {
    fn new(device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cartesius_heatmap_2d_wgsl"),
            source: wgpu::ShaderSource::Wgsl(HEATMAP_2D_WGSL.into()),
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cartesius_heatmap_2d_uniform_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let texture_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cartesius_heatmap_2d_texture_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        multisampled: false,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    },
                    count: None,
                }],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cartesius_heatmap_2d_pipeline_layout"),
            bind_group_layouts: &[&uniform_bind_group_layout, &texture_bind_group_layout],
            push_constant_ranges: &[],
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cartesius_heatmap_2d_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader_module,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Cw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            render_pipeline,
            uniform_bind_group_layout,
            texture_bind_group_layout,
            target_is_srgb: format.is_srgb(),
            prepare_seq: 0,
            textures: HashMap::new(),
            prepared: HashMap::new(),
        }
    }

    fn trim(&mut self) {
        self.prepared.clear();
        self.evict_stale_textures();
    }
}

impl Heatmap2DShaderPipeline {
    #[allow(clippy::too_many_arguments)]
    fn sync_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tile_gpu_id: u64,
        heatmap_id: u64,
        width: u32,
        height: u32,
        scalar_rgba: &[u8],
        seq: u64,
    ) {
        let w = width.max(1);
        let h = height.max(1);
        let expected = (w as usize).saturating_mul(h as usize).saturating_mul(4);

        if let Some(existing) = self.textures.get_mut(&tile_gpu_id)
            && existing.width == w
            && existing.height == h
        {
            existing.last_used_seq = seq;
            if existing.heatmap_id == heatmap_id {
                return;
            }
            if scalar_rgba.len() == expected {
                write_rgba_texture(queue, &existing.texture, w, h, scalar_rgba);
                existing.heatmap_id = heatmap_id;
            }
            return;
        }

        let fallback;
        let pixels: &[u8] = if scalar_rgba.len() == expected {
            scalar_rgba
        } else {
            let mut padded = scalar_rgba.to_vec();
            padded.resize(expected, 0);
            fallback = padded;
            &fallback
        };

        // Always use linear Rgba8Unorm for the 16-bit scalar texture so high/low bytes are never
        // distorted by sRGB gamma decoding on `textureLoad`.
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cartesius_heatmap_2d_scalar_texture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        write_rgba_texture(queue, &texture, w, h, pixels);

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cartesius_heatmap_2d_tex_bg"),
            layout: &self.texture_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });

        self.textures.insert(
            tile_gpu_id,
            CachedHeatmapTexture {
                texture,
                bind_group,
                width: w,
                height: h,
                heatmap_id,
                last_used_seq: seq,
            },
        );
    }

    fn evict_stale_textures(&mut self) {
        if self.textures.len() <= MAX_HEATMAP_TEXTURES {
            return;
        }
        let seq = self.prepare_seq;
        let keep = (MAX_HEATMAP_TEXTURES / 2).max(1);
        let mut seqs: Vec<u64> = self.textures.values().map(|t| t.last_used_seq).collect();
        seqs.sort_unstable();
        let cutoff = seqs[seqs.len().saturating_sub(keep)];
        self.textures
            .retain(|_, t| t.last_used_seq >= seq || t.last_used_seq >= cutoff);
    }
}

fn write_rgba_texture(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    rgba: &[u8],
) {
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
}

/// Computes the 2D inner plotting quad in full-target NDC `[x0, y_top, x1, y_bottom]` from
/// `bounds` (logical tile pixels), `(left, right, top, bottom)` plot margins, and target size.
#[must_use]
pub(crate) fn compute_plot_rect_ndc(
    bounds: Rectangle,
    margins: (u32, u32, u32, u32),
    scale_factor: f32,
    target_width: u32,
    target_height: u32,
) -> Option<[f32; 4]> {
    if target_width == 0 || target_height == 0 || !scale_factor.is_finite() || scale_factor <= 0.0 {
        return None;
    }
    let (m_left, m_right, m_top, m_bot) = margins;
    let plot_w = bounds.width - m_left as f32 - m_right as f32;
    let plot_h = bounds.height - m_top as f32 - m_bot as f32;
    if plot_w < 1.0 || plot_h < 1.0 {
        return None;
    }

    let tw = target_width as f32;
    let th = target_height as f32;
    let px0 = (bounds.x + m_left as f32) * scale_factor;
    let py0 = (bounds.y + m_top as f32) * scale_factor;
    let px1 = (bounds.x + m_left as f32 + plot_w) * scale_factor;
    let py1 = (bounds.y + m_top as f32 + plot_h) * scale_factor;

    let ndc_x0 = (px0 / tw) * 2.0 - 1.0;
    let ndc_x1 = (px1 / tw) * 2.0 - 1.0;
    let ndc_y_top = 1.0 - (py0 / th) * 2.0;
    let ndc_y_bot = 1.0 - (py1 / th) * 2.0;
    Some([ndc_x0, ndc_y_top, ndc_x1, ndc_y_bot])
}

impl shader::Primitive for Heatmap2DPrimitive {
    type Pipeline = Heatmap2DShaderPipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        if bounds.width < 1.0
            || bounds.height < 1.0
            || self.tex_width == 0
            || self.tex_height == 0
        {
            return;
        }

        let phys = viewport.physical_size();
        let Some(rect_ndc) = compute_plot_rect_ndc(
            *bounds,
            self.margins,
            viewport.scale_factor(),
            phys.width,
            phys.height,
        ) else {
            return;
        };

        pipeline.prepare_seq = pipeline.prepare_seq.saturating_add(1);
        let seq = pipeline.prepare_seq;

        pipeline.sync_texture(
            device,
            queue,
            self.tile_gpu_id,
            self.heatmap_id,
            self.tex_width,
            self.tex_height,
            self.scalar_rgba.as_ref(),
            seq,
        );

        let mut flags = 0_u32;
        if self.log_x {
            flags |= FLAG_LOG_X;
        }
        if self.log_y {
            flags |= FLAG_LOG_Y;
        }
        if self.interpolate {
            flags |= FLAG_INTERPOLATE;
        }
        if pipeline.target_is_srgb {
            flags |= FLAG_TARGET_SRGB;
        }

        let stops = self.colormap.stops();
        let stop_count = stops.len().min(5) as u32;

        // 144-byte uniform buffer: 3 vec4<f32> (48 B) + 1 vec4<u32> (16 B) + 5 vec4<f32> (80 B).
        let mut uniform_bytes = [0u8; 144];
        let header_floats = [
            rect_ndc[0],
            rect_ndc[1],
            rect_ndc[2],
            rect_ndc[3],
            self.vis_bounds.0,
            self.vis_bounds.1,
            self.vis_bounds.2,
            self.vis_bounds.3,
            self.hm_bounds.0,
            self.hm_bounds.1,
            self.hm_bounds.2,
            self.hm_bounds.3,
        ];
        for (idx, val) in header_floats.iter().enumerate() {
            uniform_bytes[idx * 4..(idx + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }

        let uints = [self.tex_width, self.tex_height, flags, stop_count];
        for (idx, val) in uints.iter().enumerate() {
            let off = 48 + idx * 4;
            uniform_bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
        }

        for (si, &[r, g, b]) in stops.iter().take(5).enumerate() {
            let base = 64 + si * 16;
            let rf = f32::from(r) / 255.0;
            let gf = f32::from(g) / 255.0;
            let bf = f32::from(b) / 255.0;
            uniform_bytes[base..base + 4].copy_from_slice(&rf.to_le_bytes());
            uniform_bytes[base + 4..base + 8].copy_from_slice(&gf.to_le_bytes());
            uniform_bytes[base + 8..base + 12].copy_from_slice(&bf.to_le_bytes());
            uniform_bytes[base + 12..base + 16].copy_from_slice(&1.0_f32.to_le_bytes());
        }

        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cartesius_heatmap_2d_uniforms"),
            contents: &uniform_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cartesius_heatmap_2d_uniform_bg"),
            layout: &pipeline.uniform_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let prim_key = (self as *const Self) as usize;
        if pipeline.prepared.len() > MAX_PREPARED_DRAWS {
            pipeline.prepared.retain(|_, (s, _)| *s >= seq);
        }
        pipeline.prepared.insert(
            prim_key,
            (
                seq,
                PreparedHeatmapDraw {
                    tile_gpu_id: self.tile_gpu_id,
                    uniform_bind_group,
                },
            ),
        );
        pipeline.evict_stale_textures();
    }

    fn render(
        &self,
        pipeline: &Self::Pipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip_bounds: &Rectangle<u32>,
    ) {
        if clip_bounds.width == 0 || clip_bounds.height == 0 {
            return;
        }
        let prim_key = (self as *const Self) as usize;
        let Some((_, draw)) = pipeline.prepared.get(&prim_key) else {
            return;
        };
        let Some(tex) = pipeline.textures.get(&draw.tile_gpu_id) else {
            return;
        };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cartesius_heatmap_2d_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        pass.set_pipeline(&pipeline.render_pipeline);
        pass.set_scissor_rect(
            clip_bounds.x,
            clip_bounds.y,
            clip_bounds.width,
            clip_bounds.height,
        );
        pass.set_bind_group(0, &draw.uniform_bind_group, &[]);
        pass.set_bind_group(1, &tex.bind_group, &[]);
        pass.draw(0..6, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_plot_rect_ndc_aligns_margins_and_rejects_collapsed_plots() {
        let ndc = compute_plot_rect_ndc(
            Rectangle {
                x: 0.0,
                y: 0.0,
                width: 500.0,
                height: 400.0,
            },
            (50, 100, 20, 60),
            2.0,
            1000,
            800,
        )
        .expect("valid plot ndc");
        assert!((ndc[0] - (-0.8)).abs() < 1e-6);
        assert!((ndc[2] - 0.6).abs() < 1e-6);
        assert!((ndc[1] - 0.9).abs() < 1e-6);
        assert!((ndc[3] - (-0.7)).abs() < 1e-6);

        assert!(
            compute_plot_rect_ndc(
                Rectangle {
                    x: 0.0,
                    y: 0.0,
                    width: 80.0,
                    height: 80.0,
                },
                (50, 50, 20, 20),
                1.0,
                80,
                80,
            )
            .is_none()
        );
    }

    /// Minimal zero-dependency future runner for headless `wgpu` adapter/device requests in unit tests.
    fn block_on_simple<F: std::future::Future>(fut: F) -> F::Output {
        use std::pin::pin;
        use std::sync::Arc;
        use std::task::{Context, Poll, Wake, Waker};

        struct ThreadWaker(std::thread::Thread);
        impl Wake for ThreadWaker {
            fn wake(self: Arc<Self>) {
                self.0.unpark();
            }
        }

        let waker = Waker::from(Arc::new(ThreadWaker(std::thread::current())));
        let mut ctx = Context::from_waker(&waker);
        let mut fut = pin!(fut);
        loop {
            match fut.as_mut().poll(&mut ctx) {
                Poll::Ready(val) => return val,
                Poll::Pending => std::thread::park(),
            }
        }
    }

    #[test]
    fn wgsl_heatmap_pipeline_distinguishes_discrete_and_bilinear_scalar_colormap_interpolation() {
        use iced::widget::shader::{Pipeline as _, Primitive as _};

        let instance = wgpu::Instance::default();
        let Ok(adapter) = block_on_simple(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            force_fallback_adapter: false,
            compatible_surface: None,
        })) else {
            return;
        };
        let Ok((device, queue)) =
            block_on_simple(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };

        let target_format = wgpu::TextureFormat::Rgba8UnormSrgb;
        let mut pipeline = Heatmap2DShaderPipeline::new(&device, &queue, target_format);

        // 2x1 scalar grid: left cell t = 0.0 ([0, 0]), right cell t = 1.0 ([255, 255])
        let scalar_tex = Bytes::from_static(&[0, 0, 0, 255, 255, 255, 0, 255]);

        let render_row = |pipeline: &mut Heatmap2DShaderPipeline, interpolate: bool| -> Vec<[u8; 4]> {
            let target_tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("test_heatmap_offscreen_target"),
                size: wgpu::Extent3d {
                    width: 64,
                    height: 16,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let prim = Heatmap2DPrimitive {
                tile_gpu_id: 1,
                heatmap_id: 1,
                tex_width: 2,
                tex_height: 1,
                scalar_rgba: scalar_tex.clone(),
                colormap: ColorMap::Turbo,
                margins: (0, 0, 0, 0),
                vis_bounds: (0.0, 2.0, 0.0, 1.0),
                hm_bounds: (0.0, 2.0, 0.0, 1.0),
                log_x: false,
                log_y: false,
                interpolate,
            };
            let bounds = Rectangle {
                x: 0.0,
                y: 0.0,
                width: 64.0,
                height: 16.0,
            };
            let viewport = Viewport::with_physical_size(iced::Size::new(64, 16), 1.0);
            prim.prepare(pipeline, &device, &queue, &bounds, &viewport);

            let readback = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("test_heatmap_readback"),
                size: 256 * 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("test_heatmap_encoder"),
            });
            prim.render(
                pipeline,
                &mut encoder,
                &target_view,
                &Rectangle {
                    x: 0,
                    y: 0,
                    width: 64,
                    height: 16,
                },
            );
            encoder.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture: &target_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &readback,
                    layout: wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(256),
                        rows_per_image: Some(16),
                    },
                },
                wgpu::Extent3d {
                    width: 64,
                    height: 16,
                    depth_or_array_layers: 1,
                },
            );
            queue.submit(std::iter::once(encoder.finish()));

            let slice = readback.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            let pixels = {
                let mapped = slice.get_mapped_range();
                let row8 = &mapped[8 * 256..8 * 256 + 64 * 4];
                row8.as_chunks::<4>().0.to_vec()
            };
            readback.unmap();
            pixels
        };

        let discrete_row = render_row(&mut pipeline, false);
        let bilinear_row = render_row(&mut pipeline, true);

        // Near x = 31 (just left of the cell boundary): discrete is still pure Turbo(0.0) [48, 18, 59],
        // whereas bilinear is near Turbo(0.5) bright green [164, 252, 60]!
        let d_mid = discrete_row[31];
        let b_mid = bilinear_row[31];
        assert!(
            d_mid[1] < 35,
            "expected discrete midpoint pixel to remain dark Turbo(0.0), got {d_mid:?}"
        );
        assert!(
            b_mid[1] > 220,
            "expected bilinear scalar midpoint pixel to evaluate bright-green Turbo(~0.5), got {b_mid:?}"
        );
    }

    #[test]
    fn shader_program_reads_live_vis_bounds_across_pan_updates() {
        use std::cell::Cell;

        let live_bounds = Cell::new((-2.0_f32, 2.0_f32, -1.5_f32, 1.5_f32));
        let program = Heatmap2DShaderProgram {
            tile_gpu_id: 7,
            heatmap_id: 1,
            tex_width: 2,
            tex_height: 2,
            scalar_rgba: Bytes::from_static(&[0; 16]),
            colormap: ColorMap::Coolwarm,
            margins: (50, 72, 24, 38),
            vis_bounds_fn: || live_bounds.get(),
            hm_bounds: (-2.0, 2.0, -1.5, 1.5),
            log_x: false,
            log_y: false,
            interpolate: true,
        };

        let bounds = Rectangle {
            x: 0.0,
            y: 0.0,
            width: 400.0,
            height: 300.0,
        };
        let p0 = <Heatmap2DShaderProgram<_> as shader::Program<()>>::draw(
            &program,
            &(),
            mouse::Cursor::Unavailable,
            bounds,
        );
        assert_eq!(p0.vis_bounds, (-2.0, 2.0, -1.5, 1.5));

        // Simulate interactive mouse pan inside Tile2DOverlay without rebuilding MultiChart::view.
        live_bounds.set((-1.0, 3.0, -0.5, 2.5));
        let p1 = <Heatmap2DShaderProgram<_> as shader::Program<()>>::draw(
            &program,
            &(),
            mouse::Cursor::Unavailable,
            bounds,
        );
        assert_eq!(p1.vis_bounds, (-1.0, 3.0, -0.5, 2.5));
    }
}
