//! Hardware-accelerated `wgpu` 3D textured surface renderer for `iced 0.14`.
//!
//! Renders [`Surface3D`] meshes that carry a [`RawImage`] texture via [`iced::widget::shader`]
//! using a WGSL pipeline with bilinear texture sampling, subtle directional shading, hardware
//! `Depth32Float` Z-buffering, and exact alignment with `plotters`' 3D projection matrix.

use std::cell::Cell;
use std::collections::HashMap;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

use iced::wgpu;
use iced::wgpu::util::DeviceExt;
use iced::widget::shader::{self, Viewport};
use iced::{Rectangle, mouse};
use plotters::coord::ranged3d::ProjectionMatrixBuilder;

use crate::layout::{bounds_for_chart_3d, transform_bounds_3d};
use crate::model::{Chart3D, RawImage, Surface3D};
use crate::render_3d::{
    Camera3DView, MARGIN_3D_BOTTOM, MARGIN_3D_LEFT, MARGIN_3D_RIGHT, MARGIN_3D_TOP,
    safe_projection_scale,
};

/// WGSL shader rendering textured 3D height-field meshes with subtle directional shading and
/// 3D bounding-box fragment clipping.
const TEXTURED_SURFACE_WGSL: &str = r#"
struct Uniforms {
    mvp: mat4x4<f32>,
    bounds_min: vec4<f32>,
    bounds_inv_span: vec4<f32>,
    alpha: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@group(1) @binding(0)
var surface_tex: texture_2d<f32>;

@group(1) @binding(1)
var surface_sampler: sampler;

struct VertexIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) norm_pos: vec3<f32>,
};

@vertex
fn vs_main(in: VertexIn) -> VertexOut {
    var out: VertexOut;
    let norm = (in.pos - uniforms.bounds_min.xyz) * uniforms.bounds_inv_span.xyz;
    out.clip_pos = uniforms.mvp * vec4<f32>(norm, 1.0);
    out.normal = in.normal;
    out.uv = in.uv;
    out.norm_pos = norm;
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    if (in.norm_pos.x < -0.001 || in.norm_pos.x > 1.001
        || in.norm_pos.y < -0.001 || in.norm_pos.y > 1.001
        || in.norm_pos.z < -0.001 || in.norm_pos.z > 1.001) {
        discard;
    }

    let tex_color = textureSample(surface_tex, surface_sampler, in.uv);
    let n = normalize(in.normal);
    let light_dir = normalize(vec3<f32>(0.35, -0.45, 0.82));
    // Two-sided diffuse lighting so undersides remain legible when rotated.
    let ndotl = abs(dot(n, light_dir));
    let shade = 0.68 + 0.32 * ndotl;
    return vec4<f32>(tex_color.rgb * shade, tex_color.a * uniforms.alpha);
}
"#;

/// Shared plotting-area pixel range `((x0, x1), (y0, y1))` recorded by `Tile3DView` so the GPU
/// shader aligns pixel-for-pixel with `plotters`' 3D coordinate cube.
pub(crate) type PlotArea3DCell = Rc<Cell<Option<((i32, i32), (i32, i32))>>>;

/// One textured surface payload passed from [`TexturedSurface3DProgram`] to the GPU primitive.
#[derive(Clone, Debug)]
struct TexturedSurfacePayload {
    /// Stable cache key derived from the surface geometry + texture identity.
    mesh_key: u64,
    /// Stable cache key derived from the [`RawImage`] pointer & dimensions.
    tex_key: u64,
    /// Shared RGB8/RGBA8 texture image.
    texture: Arc<RawImage>,
    /// Surface opacity (`0.05..=1.0`).
    alpha: f32,
    /// Interleaved vertex bytes (`[x, y, z, nx, ny, nz, u, v]` per vertex, `f32` LE).
    vertex_bytes: Arc<[u8]>,
    /// Triangle index bytes (`u32` LE).
    index_bytes: Arc<[u8]>,
    /// Total number of indices to draw.
    index_count: u32,
}

/// Built vertex and index byte buffers for a [`Surface3D`] mesh.
struct SurfaceMeshData {
    vertex_bytes: Arc<[u8]>,
    index_bytes: Arc<[u8]>,
    index_count: u32,
}

/// Builds interleaved vertex and triangle-index buffers for a [`Surface3D`].
fn build_surface_mesh(surface: &Surface3D) -> Option<SurfaceMeshData> {
    let xs = surface.x_coords();
    let ys = surface.y_coords();
    let zs = surface.z_values();
    let nx = xs.len();
    let ny = ys.len();
    if nx < 2 || ny < 2 || zs.len() < nx * ny {
        return None;
    }

    let mut vertices = Vec::with_capacity(nx * ny * 8 * 4);
    for iy in 0..ny {
        let v = iy as f32 / (ny - 1) as f32;
        let iy_prev = iy.saturating_sub(1);
        let iy_next = (iy + 1).min(ny - 1);
        let dy = (ys[iy_next] - ys[iy_prev]).max(1e-6);

        for ix in 0..nx {
            let u = ix as f32 / (nx - 1) as f32;
            let ix_prev = ix.saturating_sub(1);
            let ix_next = (ix + 1).min(nx - 1);
            let dx = (xs[ix_next] - xs[ix_prev]).max(1e-6);

            let z_here = zs[iy * nx + ix];
            let z_safe = if z_here.is_finite() { z_here } else { 0.0 };

            let zl = zs[iy * nx + ix_prev];
            let zr = zs[iy * nx + ix_next];
            let zd = zs[iy_prev * nx + ix];
            let zu = zs[iy_next * nx + ix];

            let dz_dx = if zl.is_finite() && zr.is_finite() {
                (zr - zl) / dx
            } else {
                0.0
            };
            let dz_dy = if zd.is_finite() && zu.is_finite() {
                (zu - zd) / dy
            } else {
                0.0
            };

            let n_len = (dz_dx * dz_dx + dz_dy * dz_dy + 1.0).sqrt();
            let norm_x = -dz_dx / n_len;
            let norm_y = -dz_dy / n_len;
            let norm_z = 1.0 / n_len;

            for val in [xs[ix], ys[iy], z_safe, norm_x, norm_y, norm_z, u, v] {
                vertices.extend_from_slice(&val.to_le_bytes());
            }
        }
    }

    let mut indices = Vec::with_capacity((nx - 1) * (ny - 1) * 6 * 4);
    let mut index_count = 0_u32;
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let i00 = iy * nx + ix;
            let i10 = iy * nx + (ix + 1);
            let i11 = (iy + 1) * nx + (ix + 1);
            let i01 = (iy + 1) * nx + ix;
            if !zs[i00].is_finite()
                || !zs[i10].is_finite()
                || !zs[i11].is_finite()
                || !zs[i01].is_finite()
            {
                continue;
            }
            for idx in [i00, i10, i11, i00, i11, i01] {
                indices.extend_from_slice(&(idx as u32).to_le_bytes());
            }
            index_count = index_count.saturating_add(6);
        }
    }

    if index_count == 0 {
        return None;
    }

    Some(SurfaceMeshData {
        vertex_bytes: Arc::from(vertices),
        index_bytes: Arc::from(indices),
        index_count,
    })
}

/// Maximum cached GPU meshes / textures retained before evicting stale entries from prior frames.
const MAX_GPU_CACHE_ENTRIES: usize = 32;
/// Maximum retained prepared primitive draw lists before evicting entries from prior frames.
const MAX_PREPARED_ENTRIES: usize = 64;

/// `iced::widget::shader::Program` layered between `Tile3DView` (axes/grid/title) and
/// `Tile3DOverlay` (mouse interaction) to draw GPU-textured [`Surface3D`] meshes.
///
/// Reads the effective 3D camera dynamically on every `draw()` call via `camera_fn` so interactive
/// rotation, pan, zoom, and double-click reset update immediately on `Action::request_redraw()`.
pub(crate) struct TexturedSurface3DProgram<'a, F>
where
    F: Fn() -> Option<Camera3DView>,
{
    pub chart: &'a Chart3D,
    pub camera_fn: F,
    pub plot_area: PlotArea3DCell,
}

impl<Message, F> shader::Program<Message> for TexturedSurface3DProgram<'_, F>
where
    F: Fn() -> Option<Camera3DView>,
{
    type State = ();
    type Primitive = TexturedSurface3DPrimitive;

    fn draw(
        &self,
        _state: &Self::State,
        _cursor: mouse::Cursor,
        _bounds: Rectangle,
    ) -> Self::Primitive {
        let camera = (self.camera_fn)().unwrap_or(Camera3DView {
            pitch: self.chart.pitch,
            yaw: self.chart.yaw,
            base_scale: self.chart.scale,
            zoom: 1.0,
            pan: (0.0, 0.0, 0.0),
        });
        let bounds_3d =
            transform_bounds_3d(bounds_for_chart_3d(self.chart), camera.zoom, camera.pan);
        let mut surfaces = Vec::new();
        for surface in self.chart.surfaces() {
            if let Some(tex) = surface.texture()
                && let Some(mesh) = build_surface_mesh(surface)
            {
                surfaces.push(TexturedSurfacePayload {
                    mesh_key: surface.surface_id(),
                    tex_key: tex.content_id(),
                    texture: Arc::clone(tex),
                    alpha: surface.alpha() as f32,
                    vertex_bytes: mesh.vertex_bytes,
                    index_bytes: mesh.index_bytes,
                    index_count: mesh.index_count,
                });
            }
        }

        TexturedSurface3DPrimitive {
            camera,
            bounds_3d,
            has_title: !self.chart.title.is_empty(),
            recorded_plot_area: self.plot_area.get(),
            surfaces,
        }
    }
}

/// Custom `iced::widget::shader::Primitive` for rendering textured 3D surfaces with a hardware
/// `Depth32Float` depth buffer.
#[derive(Debug)]
pub(crate) struct TexturedSurface3DPrimitive {
    camera: Camera3DView,
    bounds_3d: ((f32, f32), (f32, f32), (f32, f32)),
    has_title: bool,
    recorded_plot_area: Option<((i32, i32), (i32, i32))>,
    surfaces: Vec<TexturedSurfacePayload>,
}

/// Cached GPU mesh buffers for a single [`Surface3D`].
struct GpuMesh {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    last_used_seq: u64,
}

/// Cached GPU texture bind group for a single [`RawImage`].
struct GpuTexture {
    bind_group: wgpu::BindGroup,
    last_used_seq: u64,
}

/// Prepared draw call ready for `Primitive::render`.
struct PreparedDraw {
    mesh_key: u64,
    tex_key: u64,
    uniform_bind_group: wgpu::BindGroup,
    viewport_phys: [f32; 4],
}

/// Shared `wgpu` pipeline, depth texture, and mesh/texture caches for textured 3D surfaces.
pub(crate) struct TexturedSurface3DPipeline {
    render_pipeline: wgpu::RenderPipeline,
    uniform_bind_group_layout: wgpu::BindGroupLayout,
    texture_bind_group_layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    depth_texture_size: (u32, u32),
    depth_view: Option<wgpu::TextureView>,
    prepare_seq: u64,
    meshes: HashMap<u64, GpuMesh>,
    textures: HashMap<u64, GpuTexture>,
    prepared: HashMap<usize, (u64, Vec<PreparedDraw>)>,
}

impl shader::Pipeline for TexturedSurface3DPipeline {
    fn new(device: &wgpu::Device, _queue: &wgpu::Queue, format: wgpu::TextureFormat) -> Self {
        let shader_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cartesius_textured_surface_3d_wgsl"),
            source: wgpu::ShaderSource::Wgsl(TEXTURED_SURFACE_WGSL.into()),
        });

        let uniform_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("cartesius_surface_3d_uniform_layout"),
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
                label: Some("cartesius_surface_3d_texture_layout"),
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
            label: Some("cartesius_surface_3d_pipeline_layout"),
            bind_group_layouts: &[&uniform_bind_group_layout, &texture_bind_group_layout],
            push_constant_ranges: &[],
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: (8 * std::mem::size_of::<f32>()) as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                // position (vec3<f32>)
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                // normal (vec3<f32>)
                wgpu::VertexAttribute {
                    offset: (3 * std::mem::size_of::<f32>()) as wgpu::BufferAddress,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                // uv (vec2<f32>)
                wgpu::VertexAttribute {
                    offset: (6 * std::mem::size_of::<f32>()) as wgpu::BufferAddress,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        };

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("cartesius_textured_surface_3d_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader_module,
                entry_point: Some("vs_main"),
                buffers: &[vertex_layout],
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
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("cartesius_surface_3d_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        Self {
            render_pipeline,
            uniform_bind_group_layout,
            texture_bind_group_layout,
            sampler,
            depth_texture_size: (0, 0),
            depth_view: None,
            prepare_seq: 0,
            meshes: HashMap::new(),
            textures: HashMap::new(),
            prepared: HashMap::new(),
        }
    }

    fn trim(&mut self) {
        self.prepared.clear();
        self.evict_stale_gpu_entries();
    }
}

/// Evicts the oldest entries (smallest `last_used_seq`) from `map` when it exceeds `max_entries`,
/// always preserving entries touched at `current_seq`.
fn evict_oldest_by_seq<V>(
    map: &mut HashMap<u64, V>,
    max_entries: usize,
    current_seq: u64,
    seq_of: impl Fn(&V) -> u64,
) {
    if map.len() <= max_entries {
        return;
    }
    let keep = (max_entries / 2).max(1);
    let mut seqs: Vec<u64> = map.values().map(&seq_of).collect();
    seqs.sort_unstable();
    let cutoff_idx = seqs.len().saturating_sub(keep);
    let cutoff = seqs[cutoff_idx];
    map.retain(|_, v| {
        let s = seq_of(v);
        s >= current_seq || s >= cutoff
    });
}

impl TexturedSurface3DPipeline {
    /// Trims cached GPU meshes and textures when their counts exceed [`MAX_GPU_CACHE_ENTRIES`].
    fn evict_stale_gpu_entries(&mut self) {
        let seq = self.prepare_seq;
        evict_oldest_by_seq(&mut self.meshes, MAX_GPU_CACHE_ENTRIES, seq, |m| {
            m.last_used_seq
        });
        evict_oldest_by_seq(&mut self.textures, MAX_GPU_CACHE_ENTRIES, seq, |t| {
            t.last_used_seq
        });
    }
    /// Ensures the shared `Depth32Float` depth buffer matches the physical render target size.
    fn ensure_depth_texture(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(1);
        let h = height.max(1);
        if self.depth_texture_size == (w, h) && self.depth_view.is_some() {
            return;
        }
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cartesius_surface_3d_depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        self.depth_view = Some(tex.create_view(&wgpu::TextureViewDescriptor::default()));
        self.depth_texture_size = (w, h);
    }

    /// Uploads a [`RawImage`] (RGB8 or zero-copy RGBA8) into an `Rgba8UnormSrgb` GPU texture if not already cached.
    fn ensure_texture(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        tex_key: u64,
        img: &RawImage,
        seq: u64,
    ) {
        if let Some(existing) = self.textures.get_mut(&tex_key) {
            existing.last_used_seq = seq;
            return;
        }
        let w = img.width().max(1);
        let h = img.height().max(1);
        let expected = (w as usize) * (h as usize) * 4;
        let rgba_bytes = img.to_rgba_bytes();
        let fallback;
        let rgba: &[u8] = if rgba_bytes.len() == expected {
            rgba_bytes.as_ref()
        } else {
            let mut padded = rgba_bytes.to_vec();
            padded.resize(expected, 255);
            fallback = padded;
            &fallback
        };

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cartesius_surface_3d_albedo"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );

        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cartesius_surface_3d_tex_bind_group"),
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
            tex_key,
            GpuTexture {
                bind_group,
                last_used_seq: seq,
            },
        );
    }
}

/// Builds the column-major 4×4 matrix mapping normalized 3D box coordinates `[0, 1]³` into WGSL
/// clip-space NDC (`[-1, 1] × [-1, 1] × [0, 1]`), matching `plotters`' `Cartesian3d` projection.
fn build_plotters_ndc_matrix(
    tile_w: f64,
    tile_h: f64,
    actual_x: Range<i32>,
    actual_y: Range<i32>,
    camera: Camera3DView,
) -> [[f32; 4]; 4] {
    let plot_w = (actual_x.end - actual_x.start).max(1);
    let plot_h = (actual_y.end - actual_y.start).max(1);
    let coord_size = plot_w.min(plot_h) * 4 / 5;
    let safe_scale = safe_projection_scale(camera.base_scale, plot_w as u32, plot_h as u32);

    let center_3d = (coord_size / 2, coord_size / 2, coord_size / 2);
    let center_2d = (
        (actual_x.start + actual_x.end) / 2,
        (actual_y.start + actual_y.end) / 2,
    );

    let mut pb = ProjectionMatrixBuilder::new();
    pb.set_pivot(center_3d, center_2d);
    pb.yaw = camera.yaw;
    pb.pitch = camera.pitch;
    pb.scale = safe_scale;
    let m = pb.into_matrix();
    let mat = m.as_ref();

    let cs = f64::from(coord_size);
    let sx = 2.0 / tile_w.max(1.0);
    let sy = -2.0 / tile_h.max(1.0);
    let depth_span = (cs * 4.0).max(1.0);
    let sz = 1.0 / depth_span;

    // Row-major entries for NDC = M_ndc * (u_x, u_y, u_z, 1):
    let r0 = [
        (sx * mat[0][0] * cs) as f32,
        (sx * mat[0][1] * cs) as f32,
        (sx * mat[0][2] * cs) as f32,
        (sx * mat[0][3] - 1.0) as f32,
    ];
    let r1 = [
        (sy * mat[1][0] * cs) as f32,
        (sy * mat[1][1] * cs) as f32,
        (sy * mat[1][2] * cs) as f32,
        (1.0 + sy * mat[1][3]) as f32,
    ];
    let r2 = [
        (sz * mat[2][0] * cs) as f32,
        (sz * mat[2][1] * cs) as f32,
        (sz * mat[2][2] * cs) as f32,
        (0.5 + sz * mat[2][3]) as f32,
    ];
    let r3 = [0.0_f32, 0.0_f32, 0.0_f32, 1.0_f32];

    // Convert to column-major for WGSL mat4x4<f32>.
    [
        [r0[0], r1[0], r2[0], r3[0]],
        [r0[1], r1[1], r2[1], r3[1]],
        [r0[2], r1[2], r2[2], r3[2]],
        [r0[3], r1[3], r2[3], r3[3]],
    ]
}

/// Packs the WGSL `Uniforms` struct into raw little-endian bytes (112 bytes).
fn pack_uniforms(
    mvp_cols: &[[f32; 4]; 4],
    bounds_3d: ((f32, f32), (f32, f32), (f32, f32)),
    alpha: f32,
) -> [u8; 112] {
    let ((x_min, x_max), (y_min, y_max), (z_min, z_max)) = bounds_3d;
    let inv = |lo: f32, hi: f32| {
        let span = hi - lo;
        if span.abs() > 1e-12 { 1.0 / span } else { 1.0 }
    };

    let mut out = [0_u8; 112];
    let mut offset = 0;
    let mut push = |v: f32| {
        out[offset..offset + 4].copy_from_slice(&v.to_le_bytes());
        offset += 4;
    };
    for col in mvp_cols {
        for &v in col {
            push(v);
        }
    }
    for v in [x_min, y_min, z_min, 0.0] {
        push(v);
    }
    for v in [inv(x_min, x_max), inv(y_min, y_max), inv(z_min, z_max), 0.0] {
        push(v);
    }
    for v in [alpha, 0.0, 0.0, 0.0] {
        push(v);
    }
    out
}

impl shader::Primitive for TexturedSurface3DPrimitive {
    type Pipeline = TexturedSurface3DPipeline;

    fn prepare(
        &self,
        pipeline: &mut Self::Pipeline,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bounds: &Rectangle,
        viewport: &Viewport,
    ) {
        if self.surfaces.is_empty() || bounds.width < 1.0 || bounds.height < 1.0 {
            return;
        }

        let phys = viewport.physical_size();
        pipeline.ensure_depth_texture(device, phys.width, phys.height);

        let scale = viewport.scale_factor();
        let viewport_phys = [
            bounds.x * scale,
            bounds.y * scale,
            (bounds.width * scale).max(1.0),
            (bounds.height * scale).max(1.0),
        ];

        let (actual_x, actual_y) = self
            .recorded_plot_area
            .map(|((x0, x1), (y0, y1))| (x0..x1, y0..y1))
            .unwrap_or_else(|| {
                let title_h = if self.has_title { 24_i32 } else { 0_i32 };
                let x0 = MARGIN_3D_LEFT as i32;
                let x1 = (bounds.width as i32 - MARGIN_3D_RIGHT as i32).max(x0 + 1);
                let y0 = title_h + MARGIN_3D_TOP as i32;
                let y1 = (bounds.height as i32 - MARGIN_3D_BOTTOM as i32).max(y0 + 1);
                (x0..x1, y0..y1)
            });

        let mvp_cols = build_plotters_ndc_matrix(
            f64::from(bounds.width),
            f64::from(bounds.height),
            actual_x,
            actual_y,
            self.camera,
        );

        pipeline.prepare_seq = pipeline.prepare_seq.saturating_add(1);
        let seq = pipeline.prepare_seq;
        let prim_key = (self as *const Self) as usize;
        let mut draws = Vec::with_capacity(self.surfaces.len());

        for surf in &self.surfaces {
            let mesh_entry = pipeline.meshes.entry(surf.mesh_key).or_insert_with(|| {
                let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cartesius_surface_3d_vb"),
                    contents: &surf.vertex_bytes,
                    usage: wgpu::BufferUsages::VERTEX,
                });
                let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("cartesius_surface_3d_ib"),
                    contents: &surf.index_bytes,
                    usage: wgpu::BufferUsages::INDEX,
                });
                GpuMesh {
                    vertex_buffer,
                    index_buffer,
                    index_count: surf.index_count,
                    last_used_seq: seq,
                }
            });
            mesh_entry.last_used_seq = seq;

            pipeline.ensure_texture(device, queue, surf.tex_key, &surf.texture, seq);

            let uniform_bytes = pack_uniforms(&mvp_cols, self.bounds_3d, surf.alpha);
            let uniform_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("cartesius_surface_3d_uniforms"),
                contents: &uniform_bytes,
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cartesius_surface_3d_uniform_bg"),
                layout: &pipeline.uniform_bind_group_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                }],
            });

            draws.push(PreparedDraw {
                mesh_key: surf.mesh_key,
                tex_key: surf.tex_key,
                uniform_bind_group,
                viewport_phys,
            });
        }

        if pipeline.prepared.len() > MAX_PREPARED_ENTRIES {
            pipeline.prepared.retain(|_, (s, _)| *s >= seq);
        }
        pipeline.prepared.insert(prim_key, (seq, draws));
        pipeline.evict_stale_gpu_entries();
    }

    fn render(
        &self,
        pipeline: &Self::Pipeline,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        clip_bounds: &Rectangle<u32>,
    ) {
        let prim_key = (self as *const Self) as usize;
        let Some((_, draws)) = pipeline.prepared.get(&prim_key) else {
            return;
        };
        let Some(depth_view) = &pipeline.depth_view else {
            return;
        };
        if draws.is_empty() || clip_bounds.width == 0 || clip_bounds.height == 0 {
            return;
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("cartesius_textured_surface_3d_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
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

        for draw in draws {
            let Some(mesh) = pipeline.meshes.get(&draw.mesh_key) else {
                continue;
            };
            let Some(tex) = pipeline.textures.get(&draw.tex_key) else {
                continue;
            };
            pass.set_viewport(
                draw.viewport_phys[0],
                draw.viewport_phys[1],
                draw.viewport_phys[2],
                draw.viewport_phys[3],
                0.0,
                1.0,
            );
            pass.set_bind_group(0, &draw.uniform_bind_group, &[]);
            pass.set_bind_group(1, &tex.bind_group, &[]);
            pass.set_vertex_buffer(0, mesh.vertex_buffer.slice(..));
            pass.set_index_buffer(mesh.index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..mesh.index_count, 0, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_surface_mesh_generates_expected_counts_and_skips_nan_quads() {
        let surface = Surface3D::from_fn("Wave", (-1.0, 1.0), (-1.0, 1.0), 4, 3, |x, y| x + y);
        let mesh = build_surface_mesh(&surface).expect("valid 4x3 mesh");
        // 4 * 3 = 12 vertices * 8 floats * 4 bytes = 384 bytes
        assert_eq!(mesh.vertex_bytes.len(), 12 * 8 * 4);
        // (4 - 1) * (3 - 1) = 6 quads * 6 indices = 36 indices
        assert_eq!(mesh.index_count, 36);
        assert_eq!(mesh.index_bytes.len(), 36 * 4);

        // Surface with a single NaN height skips all quads touching that vertex
        let surface_nan = Surface3D::try_from_grid(
            "Hole",
            vec![0.0, 1.0, 2.0],
            vec![0.0, 1.0, 2.0],
            vec![0.0, 0.0, 0.0, 0.0, f32::NAN, 0.0, 0.0, 0.0, 0.0],
        )
        .expect("grid");
        assert!(build_surface_mesh(&surface_nan).is_none());
    }

    #[test]
    fn plotters_ndc_matrix_and_uniform_packing_produce_finite_values() {
        let cam = Camera3DView {
            pitch: 0.5,
            yaw: 0.5,
            base_scale: 0.7,
            zoom: 1.0,
            pan: (0.0, 0.0, 0.0),
        };
        let m = build_plotters_ndc_matrix(640.0, 480.0, 10..630, 30..466, cam);
        for col in &m {
            for &v in col {
                assert!(v.is_finite(), "expected finite matrix entry, got {v}");
            }
        }
        let packed = pack_uniforms(&m, ((-1.0, 1.0), (-1.0, 1.0), (-0.5, 0.5)), 0.9);
        assert_eq!(packed.len(), 112);
    }

    #[test]
    fn evict_oldest_by_seq_bounds_cache_and_preserves_current_frame() {
        let mut cache: HashMap<u64, u64> = (1..=40).map(|i| (i, i)).collect();
        evict_oldest_by_seq(&mut cache, 8, 40, |&seq| seq);
        assert!(cache.len() <= 8);
        assert!(cache.contains_key(&40));
        assert!(cache.contains_key(&39));
        assert!(!cache.contains_key(&1));
    }

    #[test]
    fn textured_surface_keys_never_collide_after_drop_and_reallocation() {
        let mut seen_tex = std::collections::HashSet::new();
        let mut seen_mesh = std::collections::HashSet::new();

        for i in 0..64_u8 {
            let img = RawImage::try_new("Frame", 2, 2, vec![i; 12]).expect("img");
            let surf = Surface3D::from_fn("S", (-1.0, 1.0), (-1.0, 1.0), 3, 3, |x, y| x + y)
                .with_texture(img);
            let tex = surf.texture().expect("tex");
            assert!(seen_tex.insert(tex.content_id()));
            assert!(seen_mesh.insert(surf.surface_id()));
            // `surf` and its `Arc<RawImage>` drop here, inviting allocator address reuse on the next iteration.
        }
    }
}
