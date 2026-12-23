//! Synchronous, flicker-free `wgpu` 2D [`RawImage`] shader renderer for `iced 0.14`.
//!
//! Unlike `iced::widget::image` — which offloads raster uploads larger than 2 MB to a background
//! worker thread and displays a blank frame in between — this shader uploads RGBA8 textures
//! synchronously in `prepare()` right before `render()` and reuses the existing `wgpu::Texture`
//! in-place whenever a tile's pixel dimensions remain unchanged.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use iced::wgpu;
use iced::wgpu::util::DeviceExt;
use iced::widget::shader::{self, Viewport};
use iced::{Rectangle, mouse};

use crate::model::ImageFit;
use crate::multi_chart::rendered_image_rect;

/// Maximum number of per-tile GPU textures retained in [`RawImageShaderPipeline`].
const MAX_IMAGE_TEXTURES: usize = 64;
/// Maximum number of prepared per-frame draw records retained before pruning stale entries.
const MAX_PREPARED_DRAWS: usize = 128;

/// Monotonic generator assigning a stable GPU texture slot ID to each image [`GridTile`].
static NEXT_TILE_GPU_ID: AtomicU64 = AtomicU64::new(1);

/// Returns a new globally unique GPU texture slot identifier for a [`GridTile`].
#[must_use]
pub(crate) fn next_tile_gpu_id() -> u64 {
    NEXT_TILE_GPU_ID.fetch_add(1, Ordering::Relaxed)
}

/// WGSL shader drawing a fitted textured quad from a single 16-byte NDC rectangle uniform
/// (`rect_ndc = (x0, y_top, x1, y_bottom)`), without requiring any vertex or index buffers.
const RAW_IMAGE_WGSL: &str = r#"
struct Uniforms {
    rect_ndc: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@group(1) @binding(0)
var image_tex: texture_2d<f32>;

@group(1) @binding(1)
var image_sampler: sampler;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VertexOut {
    let x0 = uniforms.rect_ndc.x;
    let y_top = uniforms.rect_ndc.y;
    let x1 = uniforms.rect_ndc.z;
    let y_bot = uniforms.rect_ndc.w;

    var pos: vec2<f32>;
    var uv: vec2<f32>;
    switch idx {
        case 0u: { pos = vec2<f32>(x0, y_top); uv = vec2<f32>(0.0, 0.0); }
        case 1u: { pos = vec2<f32>(x1, y_top); uv = vec2<f32>(1.0, 0.0); }
        case 2u: { pos = vec2<f32>(x1, y_bot); uv = vec2<f32>(1.0, 1.0); }
        case 3u: { pos = vec2<f32>(x0, y_top); uv = vec2<f32>(0.0, 0.0); }
        case 4u: { pos = vec2<f32>(x1, y_bot); uv = vec2<f32>(1.0, 1.0); }
        default: { pos = vec2<f32>(x0, y_bot); uv = vec2<f32>(0.0, 1.0); }
    }

    var out: VertexOut;
    out.clip_pos = vec4<f32>(pos, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    return textureSample(image_tex, image_sampler, in.uv);
}
"#;

/// `iced::widget::shader::Program` presenting a [`crate::RawImage`] with synchronous,
/// zero-flicker GPU texture uploads and in-place texture reuse across animation frames.
#[derive(Clone, Debug)]
pub(crate) struct RawImageShaderProgram {
    pub tile_gpu_id: u64,
    pub content_id: u64,
    pub width: u32,
    pub height: u32,
    pub rgba: Bytes,
    pub fit: ImageFit,
}

impl<Message> shader::Program<Message> for RawImageShaderProgram {
    type State = ();
    type Primitive = RawImagePrimitive;

    fn draw(
        &self,
        _state: &Self::State,
        _cursor: mouse::Cursor,
        _bounds: Rectangle,
    ) -> Self::Primitive {
        RawImagePrimitive {
            tile_gpu_id: self.tile_gpu_id,
            content_id: self.content_id,
            width: self.width,
            height: self.height,
            rgba: self.rgba.clone(),
            fit: self.fit,
        }
    }
}

/// Custom `iced::widget::shader::Primitive` for a single 2D RGBA8 image tile.
#[derive(Debug)]
pub(crate) struct RawImagePrimitive {
    tile_gpu_id: u64,
    content_id: u64,
    width: u32,
    height: u32,
    rgba: Bytes,
    fit: ImageFit,
}

/// Persistent GPU texture slot reused in-place across frame updates of the same tile.
struct CachedImageTexture {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
    content_id: u64,
    last_used_seq: u64,
}

/// Prepared draw call ready for `Primitive::render`.
struct PreparedImageDraw {
    tile_gpu_id: u64,
    uniform_bind_group: wgpu::BindGroup,
}

/// Shared `wgpu` pipeline and per-tile reusable texture cache for 2D [`crate::RawImage`] tiles.
pub(crate) struct RawImageShaderPipeline {
    render_pipeline: wgpu::RenderPipeline,
    uniform_bind_group_layout: wgpu::BindGroupLayout,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    tex_format: wgpu::TextureFormat,
    prepare_seq: u64,
    textures: HashMap<u64, CachedImageTexture>,
    prepared: HashMap<usize, (u64, PreparedImageDraw)>,
}

impl shader::Pipeline for RawImageShaderPipeline {
    fn new(device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cartesius_raw_image_wgsl"),
            source: wgpu::ShaderSource::Wgsl(RAW_IMAGE_WGSL.into()),
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cartesius_raw_image_uniform_layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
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
                label: Some("cartesius_raw_image_texture_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            multisampled: false,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cartesius_raw_image_pipeline_layout"),
            bind_group_layouts: &[&uniform_bind_group_layout, &texture_bind_group_layout],
            push_constant_ranges: &[],
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cartesius_raw_image_pipeline"),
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

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cartesius_raw_image_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        // Match the surface's color space so sRGB pixel data renders with identical gamma
        // regardless of whether the target swapchain is sRGB or linear.
        let tex_format = if format.is_srgb() {
            wgpu::TextureFormat::Rgba8UnormSrgb
        } else {
            wgpu::TextureFormat::Rgba8Unorm
        };

        Self {
            render_pipeline,
            uniform_bind_group_layout,
            texture_bind_group_layout,
            sampler,
            tex_format,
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

impl RawImageShaderPipeline {
    /// Ensures `tile_gpu_id` has an up-to-date GPU texture, reusing the existing `wgpu::Texture`
    /// via `queue.write_texture` whenever `(width, height)` matches.
    #[allow(clippy::too_many_arguments)]
    fn sync_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tile_gpu_id: u64,
        content_id: u64,
        width: u32,
        height: u32,
        rgba: &[u8],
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
            if existing.content_id == content_id {
                return;
            }
            if rgba.len() == expected {
                write_rgba_texture(queue, &existing.texture, w, h, rgba);
                existing.content_id = content_id;
            }
            return;
        }

        let fallback;
        let pixels: &[u8] = if rgba.len() == expected {
            rgba
        } else {
            let mut padded = rgba.to_vec();
            padded.resize(expected, 255);
            fallback = padded;
            &fallback
        };

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cartesius_raw_image_texture"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.tex_format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        write_rgba_texture(queue, &texture, w, h, pixels);

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cartesius_raw_image_tex_bind_group"),
            layout: &self.texture_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        self.textures.insert(
            tile_gpu_id,
            CachedImageTexture {
                texture,
                bind_group,
                width: w,
                height: h,
                content_id,
                last_used_seq: seq,
            },
        );
    }

    fn evict_stale_textures(&mut self) {
        if self.textures.len() <= MAX_IMAGE_TEXTURES {
            return;
        }
        let seq = self.prepare_seq;
        let keep = (MAX_IMAGE_TEXTURES / 2).max(1);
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

/// Computes the destination quad in full-target NDC `[x0, y_top, x1, y_bottom]` for an image
/// fitted inside `bounds` (logical pixels) on a physical render target of size `(target_w, target_h)`.
#[must_use]
pub(crate) fn compute_image_rect_ndc(
    bounds: Rectangle,
    img_width: u32,
    img_height: u32,
    fit: ImageFit,
    scale_factor: f32,
    target_width: u32,
    target_height: u32,
) -> Option<[f32; 4]> {
    if target_width == 0 || target_height == 0 || !scale_factor.is_finite() || scale_factor <= 0.0 {
        return None;
    }
    let rect = rendered_image_rect(bounds.size(), img_width, img_height, fit)?;
    let tw = target_width as f32;
    let th = target_height as f32;

    let px0 = (bounds.x + rect.x) * scale_factor;
    let py0 = (bounds.y + rect.y) * scale_factor;
    let px1 = (bounds.x + rect.x + rect.width) * scale_factor;
    let py1 = (bounds.y + rect.y + rect.height) * scale_factor;

    let ndc_x0 = (px0 / tw) * 2.0 - 1.0;
    let ndc_x1 = (px1 / tw) * 2.0 - 1.0;
    let ndc_y_top = 1.0 - (py0 / th) * 2.0;
    let ndc_y_bot = 1.0 - (py1 / th) * 2.0;
    Some([ndc_x0, ndc_y_top, ndc_x1, ndc_y_bot])
}

impl shader::Primitive for RawImagePrimitive {
    type Pipeline = RawImageShaderPipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        if bounds.width < 1.0 || bounds.height < 1.0 || self.width == 0 || self.height == 0 {
            return;
        }

        let phys = viewport.physical_size();
        let Some(rect_ndc) = compute_image_rect_ndc(
            *bounds,
            self.width,
            self.height,
            self.fit,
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
            self.content_id,
            self.width,
            self.height,
            self.rgba.as_ref(),
            seq,
        );

        let mut uniform_bytes = [0u8; 16];
        for (idx, val) in rect_ndc.iter().enumerate() {
            uniform_bytes[idx * 4..(idx + 1) * 4].copy_from_slice(&val.to_le_bytes());
        }
        let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cartesius_raw_image_uniforms"),
            contents: &uniform_bytes,
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cartesius_raw_image_uniform_bg"),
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
                PreparedImageDraw {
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
            label: Some("cartesius_raw_image_pass"),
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
    fn compute_image_rect_ndc_maps_fullscreen_and_letterboxed_bounds() {
        // Fullscreen fill: covers [-1, 1] x [1, -1]
        let full = compute_image_rect_ndc(
            Rectangle {
                x: 0.0,
                y: 0.0,
                width: 1000.0,
                height: 500.0,
            },
            1000,
            500,
            ImageFit::Fill,
            2.0,
            2000,
            1000,
        )
        .expect("valid rect");
        assert!((full[0] - (-1.0)).abs() < 1e-6);
        assert!((full[1] - 1.0).abs() < 1e-6);
        assert!((full[2] - 1.0).abs() < 1e-6);
        assert!((full[3] - (-1.0)).abs() < 1e-6);

        // Square image inside 2:1 viewport with Contain -> centered horizontally [x: -0.5..0.5]
        let contain = compute_image_rect_ndc(
            Rectangle {
                x: 0.0,
                y: 0.0,
                width: 1000.0,
                height: 500.0,
            },
            500,
            500,
            ImageFit::Contain,
            1.0,
            1000,
            500,
        )
        .expect("valid contain rect");
        assert!((contain[0] - (-0.5)).abs() < 1e-6);
        assert!((contain[1] - 1.0).abs() < 1e-6);
        assert!((contain[2] - 0.5).abs() < 1e-6);
        assert!((contain[3] - (-1.0)).abs() < 1e-6);
    }
}
