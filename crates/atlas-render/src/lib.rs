//! Renderer.
//!
//! Fixed internal resolution (chosen at startup) → every render target is
//! allocated once. Per frame:
//!
//! 1. staged uploads (meshes, textures) are copied,
//! 2. draws are frustum-culled, sorted and turned into instanced draws,
//! 3. shadow pass (one sun cascade around the camera),
//! 4. scene pass (HDR, reverse-Z depth): meshes, then sky,
//! 5. composite pass into the swapchain: tonemap + letterbox, then UI.
//!
//! All geometry lives in one vertex and one index buffer, sub-allocated per
//! mesh, so streaming the open world in and out never creates buffers.
//! Textures are bindless (one descriptor array indexed by material).
//! World positions are f64; everything sent to the GPU is camera-relative.

mod alloc;
mod environment;
mod font;
mod gpu_types;
mod model;
mod ui;

use std::collections::HashMap;

use atlas_asset::{MATERIAL_UNLIT, ModelData, Vertex};
use atlas_core::info;
use atlas_core::math::{DVec3, Mat4, Vec3, Vec4};
use atlas_gpu::{
    Blend, Buffer, Gpu, GpuError, GraphicsPipelineDesc, Image, ImageDesc, MemoryKind, Result, Swapchain, VkResultExt, as_bytes,
    create_graphics_pipeline, create_shader_module, subresource_range, vk,
};

use alloc::RangeAllocator;
pub use environment::{Camera, Environment};
use gpu_types::*;
pub use model::{MaterialId, MeshId, Model, Pose, Trs};
pub use ui::{Color, UiList};

pub const FRAMES_IN_FLIGHT: usize = 2;

const SCENE_COLOR_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
const DEPTH_FORMAT: vk::Format = vk::Format::D32_SFLOAT;
const SHADOW_RES: u32 = 2048;
/// Half-size in meters of the square shadow region around the camera.
const SHADOW_HALF_EXTENT: f32 = 60.0;
const SHADOW_DEPTH: f32 = 600.0;

const MAX_TEXTURES: u32 = 1024;
const MAX_MATERIALS: u32 = 4096;
const MAX_INSTANCES: u64 = 262_144;
const MAX_UI_VERTICES: u64 = 131072;
const VERTEX_CAPACITY: u32 = 4_000_000;
const INDEX_CAPACITY: u32 = 12_000_000;
const STAGING_BYTES: u64 = 32 << 20;

mod shaders {
    macro_rules! spv {
        ($name:literal) => {
            include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))
        };
    }
    pub const MESH_VERT: &[u8] = spv!("mesh.vert");
    pub const MESH_FRAG: &[u8] = spv!("mesh.frag");
    pub const SHADOW_VERT: &[u8] = spv!("shadow.vert");
    pub const FULLSCREEN_VERT: &[u8] = spv!("fullscreen.vert");
    pub const SKY_FRAG: &[u8] = spv!("sky.frag");
    pub const COMPOSITE_FRAG: &[u8] = spv!("composite.frag");
    pub const UI_VERT: &[u8] = spv!("ui.vert");
    pub const UI_FRAG: &[u8] = spv!("ui.frag");
}

#[derive(Clone, Copy, Debug)]
pub struct RendererDesc {
    pub render_width: u32,
    pub render_height: u32,
    pub vsync: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureId(pub u32);

#[derive(Clone, Copy, Debug)]
pub struct MaterialDesc {
    /// Linear RGBA.
    pub color: [f32; 4],
    pub texture: Option<TextureId>,
    pub unlit: bool,
}

/// Per-draw options.
#[derive(Clone, Copy, Debug)]
pub struct DrawParams {
    /// Linear RGBA multiplier.
    pub tint: [f32; 4],
    pub cast_shadow: bool,
    /// Cull when the camera is farther than this from the mesh center
    /// (0 = never).
    pub max_distance: f32,
    /// Cull when the camera is closer than this to the mesh center. With
    /// `max_distance` on a detailed version, this switches LODs.
    pub min_distance: f32,
}

impl Default for DrawParams {
    fn default() -> Self {
        Self { tint: [1.0; 4], cast_shadow: true, max_distance: 0.0, min_distance: 0.0 }
    }
}

/// A prebuilt list of static draws, e.g. everything in one streamed world
/// cell. Node matrices are resolved once at build time and the batch is
/// culled by its bounds each frame, so thousands of props cost little.
#[derive(Default)]
pub struct StaticBatch {
    items: Vec<DrawItem>,
    center: DVec3,
    radius: f32,
    max_distance: f32,
    casts_shadow: bool,
}

impl StaticBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn add_mesh(&mut self, mesh: MeshId, material: MaterialId, origin: DVec3, matrix: Mat4, params: DrawParams) {
        self.items.push(DrawItem { mesh, material, origin, matrix, params });
    }

    /// Adds every mesh of `model` in its bind pose.
    pub fn add_model(&mut self, model: &Model, origin: DVec3, matrix: Mat4, params: DrawParams) {
        for (i, node) in model.nodes.iter().enumerate() {
            for &mi in &node.meshes {
                let (mesh, material) = model.parts[mi as usize];
                self.items.push(DrawItem { mesh, material, origin, matrix: matrix * model.bind_world[i], params });
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub submitted: u32,
    pub visible: u32,
    pub draw_calls: u32,
    pub shadow_instances: u32,
    pub triangles: u64,
}

struct MeshSlot {
    first_vertex: u32,
    vertex_count: u32,
    first_index: u32,
    index_count: u32,
    center: Vec3,
    radius: f32,
}

#[derive(Clone, Copy)]
struct DrawItem {
    mesh: MeshId,
    material: MaterialId,
    origin: DVec3,
    matrix: Mat4,
    params: DrawParams,
}

struct Frame {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    image_available: vk::Semaphore,
    in_flight: vk::Fence,
    staging: Buffer,
    staging_used: u64,
}

struct PendingImage {
    image: vk::Image,
    staging_offset: u64,
    width: u32,
    height: u32,
}

struct Pipelines {
    mesh: vk::Pipeline,
    shadow: vk::Pipeline,
    sky: vk::Pipeline,
    composite: vk::Pipeline,
    ui: vk::Pipeline,
    /// Swapchain format the composite/UI pipelines were built for.
    output_format: vk::Format,
}

struct Shaders {
    mesh_vert: vk::ShaderModule,
    mesh_frag: vk::ShaderModule,
    shadow_vert: vk::ShaderModule,
    fullscreen_vert: vk::ShaderModule,
    sky_frag: vk::ShaderModule,
    composite_frag: vk::ShaderModule,
    ui_vert: vk::ShaderModule,
    ui_frag: vk::ShaderModule,
}

pub struct Renderer {
    frames: Vec<Frame>,
    frame_index: usize,
    frame_count: u64,
    frame_begun: bool,

    swapchain: Option<Swapchain>,
    present_ready: Vec<vk::Semaphore>,
    swapchain_dirty: bool,
    surface_size: (u32, u32),
    vsync: bool,

    render_extent: vk::Extent2D,
    scene_color: Image,
    depth: Image,
    shadow_map: Image,

    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,
    sampler_linear_repeat: vk::Sampler,
    sampler_linear_clamp: vk::Sampler,
    sampler_nearest: vk::Sampler,
    sampler_shadow: vk::Sampler,
    shaders: Shaders,
    pipelines: Option<Pipelines>,

    vertex_buffer: Buffer,
    index_buffer: Buffer,
    vertex_alloc: RangeAllocator,
    index_alloc: RangeAllocator,
    meshes: Vec<Option<MeshSlot>>,
    free_mesh_ids: Vec<u32>,
    pending_mesh_frees: Vec<(u64, MeshId)>,

    instance_buffer: Buffer,
    globals_buffer: Buffer,
    material_buffer: Buffer,
    ui_buffer: Buffer,
    material_count: u32,
    material_dedup: HashMap<[u32; 6], u32>,
    textures: Vec<Image>,
    texture_dedup: HashMap<u64, u32>,

    pending_buffer_copies: Vec<(vk::Buffer, vk::BufferCopy)>,
    pending_images: Vec<PendingImage>,

    draws: Vec<DrawItem>,
    camera: Camera,
    environment: Environment,
    ui: UiList,
    elapsed: f32,
    stats: FrameStats,

    // Dropped after `Drop::drop` released everything above.
    gpu: Gpu,
}

impl Renderer {
    pub fn new(gpu: Gpu, desc: &RendererDesc, surface_size: (u32, u32)) -> Result<Self> {
        if desc.render_width == 0 || desc.render_height == 0 {
            return Err(GpuError::Msg("render resolution must be non-zero".into()));
        }
        let needed = vk::FormatFeatureFlags::COLOR_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        if !gpu.format_features(SCENE_COLOR_FORMAT).contains(needed) {
            return Err(GpuError::Msg(format!("{SCENE_COLOR_FORMAT:?} lacks {needed:?}")));
        }
        let render_extent = vk::Extent2D { width: desc.render_width, height: desc.render_height };

        // Everything below is created into `Renderer` field by field; on
        // error, values created so far are dropped without GPU cleanup —
        // acceptable because a failure here aborts the game.
        let image = |extent, format, usage, aspect, name| {
            Image::new_2d(&gpu, &ImageDesc { format, extent, usage, aspect }, name)
        };
        let scene_color = image(
            render_extent,
            SCENE_COLOR_FORMAT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::ImageAspectFlags::COLOR,
            "scene_color",
        )?;
        let depth = image(render_extent, DEPTH_FORMAT, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT, vk::ImageAspectFlags::DEPTH, "depth")?;
        let shadow_map = image(
            vk::Extent2D { width: SHADOW_RES, height: SHADOW_RES },
            DEPTH_FORMAT,
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED,
            vk::ImageAspectFlags::DEPTH,
            "shadow_map",
        )?;

        let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
        let vertex_buffer = Buffer::new(
            &gpu,
            VERTEX_CAPACITY as u64 * size_of::<Vertex>() as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryKind::DeviceLocal,
            "vertices",
        )?;
        let index_buffer = Buffer::new(
            &gpu,
            INDEX_CAPACITY as u64 * 4,
            vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryKind::DeviceLocal,
            "indices",
        )?;
        let frames_n = FRAMES_IN_FLIGHT as u64;
        let instance_buffer =
            Buffer::new(&gpu, frames_n * MAX_INSTANCES * size_of::<GpuInstance>() as u64, storage, MemoryKind::Upload, "instances")?;
        let globals_buffer = Buffer::new(&gpu, frames_n * size_of::<GpuGlobals>() as u64, storage, MemoryKind::Upload, "globals")?;
        let material_buffer =
            Buffer::new(&gpu, MAX_MATERIALS as u64 * size_of::<GpuMaterial>() as u64, storage, MemoryKind::Upload, "materials")?;
        let ui_buffer = Buffer::new(
            &gpu,
            frames_n * MAX_UI_VERTICES * size_of::<UiVertex>() as u64,
            vk::BufferUsageFlags::VERTEX_BUFFER,
            MemoryKind::Upload,
            "ui_vertices",
        )?;

        let dev = gpu.device();
        let sampler = |filter: vk::Filter, mode: vk::SamplerAddressMode, compare: bool| {
            let mut info = vk::SamplerCreateInfo::default()
                .mag_filter(filter)
                .min_filter(filter)
                .mipmap_mode(vk::SamplerMipmapMode::NEAREST)
                .address_mode_u(mode)
                .address_mode_v(mode)
                .address_mode_w(mode)
                .max_lod(vk::LOD_CLAMP_NONE);
            if compare {
                info = info.compare_enable(true).compare_op(vk::CompareOp::LESS_OR_EQUAL);
            }
            unsafe { dev.create_sampler(&info, None) }.ctx("vkCreateSampler")
        };
        let sampler_linear_repeat = sampler(vk::Filter::LINEAR, vk::SamplerAddressMode::REPEAT, false)?;
        let sampler_linear_clamp = sampler(vk::Filter::LINEAR, vk::SamplerAddressMode::CLAMP_TO_EDGE, false)?;
        let sampler_nearest = sampler(vk::Filter::NEAREST, vk::SamplerAddressMode::CLAMP_TO_EDGE, false)?;
        let sampler_shadow = sampler(vk::Filter::LINEAR, vk::SamplerAddressMode::CLAMP_TO_EDGE, true)?;

        // Descriptor set: bindless textures + storage buffers + render targets.
        let graphics = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(MAX_TEXTURES)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(graphics),
            vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(graphics),
            vk::DescriptorSetLayoutBinding::default().binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(graphics),
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(5)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let binding_flags = [
            vk::DescriptorBindingFlags::UPDATE_AFTER_BIND | vk::DescriptorBindingFlags::PARTIALLY_BOUND,
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::empty(),
            vk::DescriptorBindingFlags::empty(),
        ];
        let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings)
            .push_next(&mut flags_info);
        let set_layout = unsafe { dev.create_descriptor_set_layout(&layout_info, None) }.ctx("vkCreateDescriptorSetLayout")?;
        let push_range = [vk::PushConstantRange::default().stage_flags(graphics).offset(0).size(size_of::<PushConstants>() as u32)];
        let set_layouts = [set_layout];
        let pipeline_layout = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts).push_constant_ranges(&push_range),
                None,
            )
        }
        .ctx("vkCreatePipelineLayout")?;
        let pool_sizes = [
            vk::DescriptorPoolSize { ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER, descriptor_count: MAX_TEXTURES + 2 },
            vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 3 },
        ];
        let descriptor_pool = unsafe {
            dev.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
                    .max_sets(1)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .ctx("vkCreateDescriptorPool")?;
        let descriptor_set = unsafe {
            dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(descriptor_pool).set_layouts(&set_layouts))
        }
        .ctx("vkAllocateDescriptorSets")?[0];

        let buf_info = |b: &Buffer| [vk::DescriptorBufferInfo { buffer: b.buffer, offset: 0, range: vk::WHOLE_SIZE }];
        let (mats, insts, globs) = (buf_info(&material_buffer), buf_info(&instance_buffer), buf_info(&globals_buffer));
        let img_info = |view, sampler| [vk::DescriptorImageInfo { sampler, image_view: view, image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }];
        let (shadow_info, scene_info) = (img_info(shadow_map.view, sampler_shadow), img_info(scene_color.view, sampler_linear_clamp));
        let write = |binding, ty| vk::WriteDescriptorSet::default().dst_set(descriptor_set).dst_binding(binding).descriptor_type(ty);
        let writes = [
            write(1, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&mats),
            write(2, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&insts),
            write(3, vk::DescriptorType::STORAGE_BUFFER).buffer_info(&globs),
            write(4, vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&shadow_info),
            write(5, vk::DescriptorType::COMBINED_IMAGE_SAMPLER).image_info(&scene_info),
        ];
        unsafe { dev.update_descriptor_sets(&writes, &[]) };

        let shaders = Shaders {
            mesh_vert: create_shader_module(&gpu, shaders::MESH_VERT, "mesh.vert")?,
            mesh_frag: create_shader_module(&gpu, shaders::MESH_FRAG, "mesh.frag")?,
            shadow_vert: create_shader_module(&gpu, shaders::SHADOW_VERT, "shadow.vert")?,
            fullscreen_vert: create_shader_module(&gpu, shaders::FULLSCREEN_VERT, "fullscreen.vert")?,
            sky_frag: create_shader_module(&gpu, shaders::SKY_FRAG, "sky.frag")?,
            composite_frag: create_shader_module(&gpu, shaders::COMPOSITE_FRAG, "composite.frag")?,
            ui_vert: create_shader_module(&gpu, shaders::UI_VERT, "ui.vert")?,
            ui_frag: create_shader_module(&gpu, shaders::UI_FRAG, "ui.frag")?,
        };

        let mut this = Self {
            frames: Vec::with_capacity(FRAMES_IN_FLIGHT),
            frame_index: 0,
            frame_count: 0,
            frame_begun: false,
            swapchain: None,
            present_ready: Vec::new(),
            swapchain_dirty: true,
            surface_size,
            vsync: desc.vsync,
            render_extent,
            scene_color,
            depth,
            shadow_map,
            set_layout,
            pipeline_layout,
            descriptor_pool,
            descriptor_set,
            sampler_linear_repeat,
            sampler_linear_clamp,
            sampler_nearest,
            sampler_shadow,
            shaders,
            pipelines: None,
            vertex_buffer,
            index_buffer,
            vertex_alloc: RangeAllocator::new(VERTEX_CAPACITY),
            index_alloc: RangeAllocator::new(INDEX_CAPACITY),
            meshes: Vec::new(),
            free_mesh_ids: Vec::new(),
            pending_mesh_frees: Vec::new(),
            instance_buffer,
            globals_buffer,
            material_buffer,
            ui_buffer,
            material_count: 0,
            material_dedup: HashMap::new(),
            textures: Vec::new(),
            texture_dedup: HashMap::new(),
            pending_buffer_copies: Vec::new(),
            pending_images: Vec::new(),
            draws: Vec::new(),
            camera: Camera::default(),
            environment: Environment::default(),
            ui: UiList::new(render_extent.width as f32, render_extent.height as f32, 0),
            elapsed: 0.0,
            stats: FrameStats::default(),
            gpu,
        };
        for i in 0..FRAMES_IN_FLIGHT {
            let frame = this.create_frame(i)?;
            this.frames.push(frame);
        }
        this.recreate_swapchain()?;

        // Texture 0: the built-in font, sampled with nearest filtering.
        let font = this.create_texture_with(font::ATLAS_W, font::ATLAS_H, &font::build_atlas(), "font", vk::Format::R8G8B8A8_UNORM, this.sampler_nearest)?;
        this.ui.font_texture = font.0;

        info!("renderer: internal resolution {}x{} (fixed)", render_extent.width, render_extent.height);
        Ok(this)
    }

    // ------------------------------------------------------------------
    // Public API
    // ------------------------------------------------------------------

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }
    pub fn render_extent(&self) -> (u32, u32) {
        (self.render_extent.width, self.render_extent.height)
    }
    pub fn frame_count(&self) -> u64 {
        self.frame_count
    }
    /// Stats of the last rendered frame.
    pub fn stats(&self) -> FrameStats {
        self.stats
    }
    pub fn set_camera(&mut self, camera: Camera) {
        self.camera = camera;
    }
    pub fn camera(&self) -> &Camera {
        &self.camera
    }
    pub fn set_environment(&mut self, env: Environment) {
        self.environment = env;
    }
    pub fn ui(&mut self) -> &mut UiList {
        &mut self.ui
    }

    /// The window's presentation surface changed size. Only the swapchain is
    /// rebuilt; the render resolution stays the same.
    pub fn surface_resized(&mut self, width: u32, height: u32) {
        self.surface_size = (width, height);
        self.swapchain_dirty = true;
    }

    /// Uploads an sRGB RGBA8 texture. Identical pixel data is shared.
    pub fn create_texture(&mut self, width: u32, height: u32, rgba: &[u8], name: &str) -> Result<TextureId> {
        self.create_texture_with(width, height, rgba, name, vk::Format::R8G8B8A8_SRGB, self.sampler_linear_repeat)
    }

    pub fn create_material(&mut self, desc: &MaterialDesc) -> Result<MaterialId> {
        let gpu_mat = GpuMaterial {
            color: desc.color,
            texture: desc.texture.map_or(u32::MAX, |t| t.0),
            flags: if desc.unlit { MATERIAL_UNLIT } else { 0 },
            pad: [0; 2],
        };
        let key = [
            gpu_mat.color[0].to_bits(),
            gpu_mat.color[1].to_bits(),
            gpu_mat.color[2].to_bits(),
            gpu_mat.color[3].to_bits(),
            gpu_mat.texture,
            gpu_mat.flags,
        ];
        if let Some(&id) = self.material_dedup.get(&key) {
            return Ok(MaterialId(id));
        }
        if self.material_count >= MAX_MATERIALS {
            return Err(GpuError::Msg("too many materials".into()));
        }
        let id = self.material_count;
        self.material_count += 1;
        // New slot: never read by frames in flight, so a direct write is safe.
        self.material_buffer.write(id as u64 * size_of::<GpuMaterial>() as u64, &[gpu_mat]);
        self.material_dedup.insert(key, id);
        Ok(MaterialId(id))
    }

    pub fn create_mesh(&mut self, vertices: &[Vertex], indices: &[u32]) -> Result<MeshId> {
        if vertices.is_empty() || indices.is_empty() {
            return Err(GpuError::Msg("empty mesh".into()));
        }
        let first_vertex = self
            .vertex_alloc
            .alloc(vertices.len() as u32)
            .ok_or_else(|| GpuError::Msg(format!("vertex pool full ({} free)", self.vertex_alloc.free_total())))?;
        let Some(first_index) = self.index_alloc.alloc(indices.len() as u32) else {
            self.vertex_alloc.free(first_vertex, vertices.len() as u32);
            return Err(GpuError::Msg(format!("index pool full ({} free)", self.index_alloc.free_total())));
        };
        let vb = self.vertex_buffer.buffer;
        let ib = self.index_buffer.buffer;
        self.upload_buffer(vb, first_vertex as u64 * size_of::<Vertex>() as u64, as_bytes(vertices))?;
        self.upload_buffer(ib, first_index as u64 * 4, as_bytes(indices))?;

        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for v in vertices {
            let p = Vec3::from_slice(&v.position);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let slot = MeshSlot {
            first_vertex,
            vertex_count: vertices.len() as u32,
            first_index,
            index_count: indices.len() as u32,
            center: (lo + hi) * 0.5,
            radius: (hi - lo).length() * 0.5,
        };
        let id = match self.free_mesh_ids.pop() {
            Some(i) => {
                self.meshes[i as usize] = Some(slot);
                i
            }
            None => {
                self.meshes.push(Some(slot));
                self.meshes.len() as u32 - 1
            }
        };
        Ok(MeshId(id))
    }

    /// Frees a mesh once no frame in flight can still be drawing it.
    pub fn destroy_mesh(&mut self, mesh: MeshId) {
        self.pending_mesh_frees.push((self.frame_count + FRAMES_IN_FLIGHT as u64 + 1, mesh));
    }

    pub fn load_model(&mut self, data: &ModelData, name: &str) -> Result<Model> {
        let textures = data
            .textures
            .iter()
            .map(|t| self.create_texture(t.width, t.height, &t.rgba, &format!("{name}:{}", t.name)))
            .collect::<Result<Vec<_>>>()?;
        let materials = data
            .materials
            .iter()
            .map(|m| {
                self.create_material(&MaterialDesc {
                    color: m.base_color,
                    texture: m.texture.map(|t| textures[t as usize]),
                    unlit: m.flags & MATERIAL_UNLIT != 0,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut parts = Vec::with_capacity(data.meshes.len());
        for m in &data.meshes {
            parts.push((self.create_mesh(&m.vertices, &m.indices)?, materials[m.material as usize]));
        }
        Ok(Model {
            name: name.to_owned(),
            parts,
            bind_world: Model::compute_bind_world(&data.nodes),
            nodes: data.nodes.clone(),
            animations: data.animations.clone(),
            bounds_min: data.bounds_min,
            bounds_max: data.bounds_max,
        })
    }

    /// Draws one mesh. `matrix` is relative to the world-space `origin`.
    pub fn draw_mesh(&mut self, mesh: MeshId, material: MaterialId, origin: DVec3, matrix: Mat4, params: DrawParams) {
        self.draws.push(DrawItem { mesh, material, origin, matrix, params });
    }

    /// Draws every mesh of a model, using `pose` (or the bind pose).
    pub fn draw_model(&mut self, model: &Model, pose: Option<&Pose>, origin: DVec3, matrix: Mat4, params: DrawParams) {
        let world = pose.map_or(&model.bind_world, |p| &p.world);
        for (i, node) in model.nodes.iter().enumerate() {
            for &mi in &node.meshes {
                let (mesh, material) = model.parts[mi as usize];
                self.draws.push(DrawItem { mesh, material, origin, matrix: matrix * world[i], params });
            }
        }
    }

    /// Computes the bounds of a [`StaticBatch`]. Call once after filling it
    /// (the meshes it references must already exist).
    pub fn seal_batch(&self, batch: &mut StaticBatch) {
        let Some(first) = batch.items.first() else { return };
        let base = first.origin;
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        let mut max_distance = 0.0f32;
        let mut limited = true;
        batch.casts_shadow = false;
        for d in &batch.items {
            let Some(Some(slot)) = self.meshes.get(d.mesh.0 as usize) else { continue };
            let c = (d.origin - base) + d.matrix.transform_point3(slot.center);
            let scale = (0..3).map(|i| d.matrix.cols[i].xyz().length()).fold(0.0f32, f32::max);
            let r = slot.radius * scale;
            lo = lo.min(c - Vec3::splat(r));
            hi = hi.max(c + Vec3::splat(r));
            if d.params.max_distance > 0.0 {
                max_distance = max_distance.max(d.params.max_distance);
            } else {
                limited = false;
            }
            batch.casts_shadow |= d.params.cast_shadow;
        }
        let center = (lo + hi) * 0.5;
        batch.center = base + center;
        batch.radius = (hi - lo).length() * 0.5;
        batch.max_distance = if limited { max_distance } else { 0.0 };
    }

    /// Submits a sealed [`StaticBatch`], culling it as a whole first.
    pub fn draw_batch(&mut self, batch: &StaticBatch) {
        if batch.items.is_empty() {
            return;
        }
        let rel = batch.center - self.camera.position;
        if batch.max_distance > 0.0 && rel.length() - batch.radius > batch.max_distance {
            return;
        }
        let visible = sphere_visible(&frustum_planes(&self.camera_view_proj(), false), rel, batch.radius);
        let shadow = batch.casts_shadow
            && self.environment.shadows
            && sphere_visible(&frustum_planes(&self.light_view_proj(), true), rel, batch.radius);
        if visible || shadow {
            self.draws.extend_from_slice(&batch.items);
        }
    }

    /// Waits until this frame's resources are free. Call before issuing
    /// draws/uploads for the frame.
    pub fn begin_frame(&mut self, dt: f32) -> Result<()> {
        let f = &mut self.frames[self.frame_index];
        unsafe { self.gpu.device().wait_for_fences(&[f.in_flight], true, u64::MAX) }.ctx("vkWaitForFences")?;
        if self.pending_buffer_copies.is_empty() && self.pending_images.is_empty() {
            f.staging_used = 0;
        }
        let now = self.frame_count;
        let mut i = 0;
        while i < self.pending_mesh_frees.len() {
            if self.pending_mesh_frees[i].0 <= now {
                let (_, id) = self.pending_mesh_frees.swap_remove(i);
                if let Some(slot) = self.meshes[id.0 as usize].take() {
                    self.vertex_alloc.free(slot.first_vertex, slot.vertex_count);
                    self.index_alloc.free(slot.first_index, slot.index_count);
                    self.free_mesh_ids.push(id.0);
                }
            } else {
                i += 1;
            }
        }
        self.draws.clear();
        self.ui.vertices.clear();
        self.elapsed += dt;
        self.frame_begun = true;
        Ok(())
    }

    /// Records and submits the frame, then presents it.
    pub fn end_frame(&mut self) -> Result<()> {
        self.frame_begun = false;
        if self.swapchain_dirty {
            self.recreate_swapchain()?;
        }
        let Some(sc) = &self.swapchain else {
            std::thread::sleep(std::time::Duration::from_millis(16));
            self.swapchain_dirty = true;
            return Ok(());
        };
        let (sc_handle, sc_extent) = (sc.handle, sc.extent);
        let frame = &self.frames[self.frame_index];
        let (cmd, image_available, in_flight) = (frame.cmd, frame.image_available, frame.in_flight);

        let acquired =
            unsafe { self.gpu.swapchain_fn().acquire_next_image(sc_handle, u64::MAX, image_available, vk::Fence::null()) };
        let image_index = match acquired {
            Ok((index, suboptimal)) => {
                self.swapchain_dirty |= suboptimal;
                index
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.swapchain_dirty = true;
                return Ok(());
            }
            Err(e) => return Err(GpuError::Vk { what: "vkAcquireNextImageKHR", result: e }),
        };
        let sc = self.swapchain.as_ref().unwrap();
        let (swap_image, swap_view) = (sc.images[image_index as usize], sc.views[image_index as usize]);

        let dev = self.gpu.device().clone();
        unsafe {
            dev.reset_fences(&[in_flight]).ctx("vkResetFences")?;
            dev.reset_command_pool(self.frames[self.frame_index].pool, vk::CommandPoolResetFlags::empty())
                .ctx("vkResetCommandPool")?;
            dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .ctx("vkBeginCommandBuffer")?;
        }
        self.record_uploads(cmd);
        let batches = self.prepare_instances();
        self.write_globals();
        self.record_shadow_pass(cmd, &batches.shadow);
        self.record_scene_pass(cmd, &batches.main);
        self.record_composite_pass(cmd, swap_image, swap_view, sc_extent);
        unsafe { dev.end_command_buffer(cmd) }.ctx("vkEndCommandBuffer")?;

        let present_ready = self.present_ready[image_index as usize];
        let wait = [vk::SemaphoreSubmitInfo::default()
            .semaphore(image_available)
            .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)];
        let signal = [vk::SemaphoreSubmitInfo::default().semaphore(present_ready).stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
        let submit = vk::SubmitInfo2::default().wait_semaphore_infos(&wait).command_buffer_infos(&cmds).signal_semaphore_infos(&signal);
        unsafe { dev.queue_submit2(self.gpu.queue(), &[submit], in_flight) }.ctx("vkQueueSubmit2")?;

        let (wait_sems, swapchains, indices) = ([present_ready], [sc_handle], [image_index]);
        let present = vk::PresentInfoKHR::default().wait_semaphores(&wait_sems).swapchains(&swapchains).image_indices(&indices);
        match unsafe { self.gpu.swapchain_fn().queue_present(self.gpu.queue(), &present) } {
            Ok(suboptimal) => self.swapchain_dirty |= suboptimal,
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => self.swapchain_dirty = true,
            Err(e) => return Err(GpuError::Vk { what: "vkQueuePresentKHR", result: e }),
        }

        self.frame_index = (self.frame_index + 1) % FRAMES_IN_FLIGHT;
        self.frame_count += 1;
        Ok(())
    }

    // ------------------------------------------------------------------
    // Uploads
    // ------------------------------------------------------------------

    fn create_texture_with(&mut self, width: u32, height: u32, rgba: &[u8], name: &str, format: vk::Format, sampler: vk::Sampler) -> Result<TextureId> {
        if rgba.len() != width as usize * height as usize * 4 {
            return Err(GpuError::Msg(format!("{name}: texture data size mismatch")));
        }
        let hash = rgba.iter().fold(0xcbf2_9ce4_8422_2325u64 ^ format.as_raw() as u64 ^ ((width as u64) << 32 | height as u64), |h, &b| {
            (h ^ b as u64).wrapping_mul(0x0100_0000_01b3)
        });
        if let Some(&id) = self.texture_dedup.get(&hash) {
            return Ok(TextureId(id));
        }
        if self.textures.len() as u32 >= MAX_TEXTURES {
            return Err(GpuError::Msg("too many textures".into()));
        }
        let image = Image::new_2d(
            &self.gpu,
            &ImageDesc {
                format,
                extent: vk::Extent2D { width, height },
                usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST,
                aspect: vk::ImageAspectFlags::COLOR,
            },
            name,
        )?;
        let (img, view) = (image.image, image.view);
        let id = self.textures.len() as u32;
        self.textures.push(image);
        self.upload_image(img, width, height, rgba)?;

        let info = [vk::DescriptorImageInfo { sampler, image_view: view, image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL }];
        let write = vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(0)
            .dst_array_element(id)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .image_info(&info);
        unsafe { self.gpu.device().update_descriptor_sets(&[write], &[]) };
        self.texture_dedup.insert(hash, id);
        Ok(TextureId(id))
    }

    /// Copies into this frame's staging buffer. `None` if it doesn't fit or
    /// staging is not safe to touch right now.
    fn stage(&mut self, bytes: &[u8]) -> Option<u64> {
        if !self.frame_begun && self.frame_count > 0 {
            return None;
        }
        let f = &mut self.frames[self.frame_index];
        let offset = f.staging_used.next_multiple_of(16);
        if offset + bytes.len() as u64 > f.staging.size {
            return None;
        }
        f.staging.write(offset, bytes);
        f.staging_used = offset + bytes.len() as u64;
        Some(offset)
    }

    fn upload_buffer(&mut self, dst: vk::Buffer, dst_offset: u64, bytes: &[u8]) -> Result<()> {
        if let Some(src_offset) = self.stage(bytes) {
            self.pending_buffer_copies.push((dst, vk::BufferCopy { src_offset, dst_offset, size: bytes.len() as u64 }));
            return Ok(());
        }
        // Too big or outside a frame: blocking upload through a temporary buffer.
        let mut tmp = Buffer::new(&self.gpu, bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, MemoryKind::Upload, "upload_tmp")?;
        tmp.write(0, bytes);
        let dev = self.gpu.device().clone();
        let r = self.gpu.immediate_submit(|cmd| unsafe {
            dev.cmd_copy_buffer(cmd, tmp.buffer, dst, &[vk::BufferCopy { src_offset: 0, dst_offset, size: bytes.len() as u64 }]);
        });
        unsafe { tmp.destroy(&self.gpu) };
        r
    }

    fn upload_image(&mut self, image: vk::Image, width: u32, height: u32, rgba: &[u8]) -> Result<()> {
        if let Some(staging_offset) = self.stage(rgba) {
            self.pending_images.push(PendingImage { image, staging_offset, width, height });
            return Ok(());
        }
        let mut tmp = Buffer::new(&self.gpu, rgba.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, MemoryKind::Upload, "upload_tmp")?;
        tmp.write(0, rgba);
        let dev = self.gpu.device().clone();
        let r = self.gpu.immediate_submit(|cmd| record_image_upload(&dev, cmd, tmp.buffer, &PendingImage { image, staging_offset: 0, width, height }));
        unsafe { tmp.destroy(&self.gpu) };
        r
    }

    fn record_uploads(&mut self, cmd: vk::CommandBuffer) {
        if self.pending_buffer_copies.is_empty() && self.pending_images.is_empty() {
            return;
        }
        let dev = self.gpu.device();
        let staging = self.frames[self.frame_index].staging.buffer;
        unsafe {
            for (dst, region) in self.pending_buffer_copies.drain(..) {
                dev.cmd_copy_buffer(cmd, staging, dst, &[region]);
            }
            let barrier = [vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COPY)
                .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::VERTEX_INPUT)
                .dst_access_mask(vk::AccessFlags2::VERTEX_ATTRIBUTE_READ | vk::AccessFlags2::INDEX_READ)];
            dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&barrier));
        }
        for p in self.pending_images.drain(..) {
            record_image_upload(dev, cmd, staging, &p);
        }
    }

    // ------------------------------------------------------------------
    // Frame building
    // ------------------------------------------------------------------

    fn light_view_proj(&self) -> Mat4 {
        let cam = self.camera.position;
        let f = (-self.environment.sun_dir).normalize_or_zero();
        let up = if f.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
        let s = f.cross(up).normalize_or_zero();
        let u = s.cross(f);
        // Center the cascade a bit ahead of the camera.
        let fwd = Vec3::new(self.camera.forward.x, 0.0, self.camera.forward.z).normalize_or_zero();
        let center = fwd * (SHADOW_HALF_EXTENT * 0.4);
        // Snap to whole shadow texels in world space so shadows don't shimmer
        // as the camera moves (done in f64: world coordinates are large).
        let texel = (2.0 * SHADOW_HALF_EXTENT / SHADOW_RES as f32) as f64;
        let world = |v: Vec3| (v.x as f64, v.y as f64, v.z as f64);
        let (sx, sy, sz) = world(s);
        let (ux, uy, uz) = world(u);
        let (cx, cy, cz) = (cam.x + center.x as f64, cam.y + center.y as f64, cam.z + center.z as f64);
        let ds = cx * sx + cy * sy + cz * sz;
        let du = cx * ux + cy * uy + cz * uz;
        let snap = |v: f64| (v / texel).round() * texel - v;
        let center = center + s * snap(ds) as f32 + u * snap(du) as f32;
        let eye = center - f * (SHADOW_DEPTH * 0.5);
        let view = Mat4::look_to_rh(eye, f, up);
        let h = SHADOW_HALF_EXTENT;
        Mat4::orthographic_rh(-h, h, -h, h, 0.0, SHADOW_DEPTH) * view
    }

    fn camera_view_proj(&self) -> Mat4 {
        let aspect = self.render_extent.width as f32 / self.render_extent.height as f32;
        let proj = Mat4::perspective_infinite_reverse_z(self.camera.fov_y, aspect, self.camera.near);
        // Camera-relative: the eye is at the origin.
        proj * Mat4::look_to_rh(Vec3::ZERO, self.camera.forward, Vec3::Y)
    }

    fn write_globals(&mut self) {
        let e = &self.environment;
        let view_proj = self.camera_view_proj();
        let g = GpuGlobals {
            view_proj,
            inv_view_proj: view_proj.inverse(),
            light_view_proj: self.light_view_proj(),
            sun_dir: e.sun_dir.extend(0.0),
            sun_color: e.sun_color.extend(0.0),
            sky_zenith: e.sky_zenith.extend(0.0),
            sky_horizon: e.sky_horizon.extend(0.0),
            ambient_sky: e.ambient_sky.extend(0.0),
            ambient_ground: e.ambient_ground.extend(0.0),
            fog: e.fog_color.extend(e.fog_density),
            params: Vec4::new(self.elapsed, e.exposure, 1.0 / SHADOW_RES as f32, if e.shadows { 1.0 } else { 0.0 }),
        };
        self.globals_buffer.write(self.frame_index as u64 * size_of::<GpuGlobals>() as u64, &[g]);
    }

    /// Culls, sorts and batches draws; writes instance data for this frame.
    fn prepare_instances(&mut self) -> Batches {
        let cam = self.camera.position;
        let main_planes = frustum_planes(&self.camera_view_proj(), false);
        let light_planes = frustum_planes(&self.light_view_proj(), true);
        let shadows = self.environment.shadows && self.environment.sun_dir.y > 0.02;

        let mut main: Vec<(u64, u32)> = Vec::with_capacity(self.draws.len());
        let mut shadow: Vec<(u64, u32)> = Vec::new();
        for (i, d) in self.draws.iter().enumerate() {
            let Some(Some(slot)) = self.meshes.get(d.mesh.0 as usize) else { continue };
            let rel = (d.origin - cam) + d.matrix.transform_point3(slot.center);
            let scale = (0..3).map(|c| d.matrix.cols[c].xyz().length()).fold(0.0f32, f32::max);
            let radius = slot.radius * scale;
            let dist = rel.length();
            if (d.params.max_distance > 0.0 && dist > d.params.max_distance) || dist < d.params.min_distance {
                continue;
            }
            let key = ((d.mesh.0 as u64) << 32) | d.material.0 as u64;
            if sphere_visible(&main_planes, rel, radius) {
                main.push((key, i as u32));
            }
            if shadows && d.params.cast_shadow && sphere_visible(&light_planes, rel, radius) {
                shadow.push((key, i as u32));
            }
        }
        main.sort_unstable_by_key(|e| e.0);
        // Shadows ignore materials: batch by mesh only.
        for e in &mut shadow {
            e.0 &= !0xFFFF_FFFF;
        }
        shadow.sort_unstable_by_key(|e| e.0);

        let mut instances: Vec<GpuInstance> = Vec::with_capacity(main.len() + shadow.len());
        let base = self.frame_index as u32 * MAX_INSTANCES as u32;
        let mut stats = FrameStats { submitted: self.draws.len() as u32, visible: main.len() as u32, shadow_instances: shadow.len() as u32, ..Default::default() };
        let mut build = |list: &[(u64, u32)], instances: &mut Vec<GpuInstance>, draws: &[DrawItem], meshes: &[Option<MeshSlot>], count_tris: bool| {
            let mut batches = Vec::new();
            let mut i = 0;
            while i < list.len() && instances.len() < MAX_INSTANCES as usize {
                let first = instances.len() as u32;
                let key = list[i].0;
                while i < list.len() && list[i].0 == key && instances.len() < MAX_INSTANCES as usize {
                    let d = &draws[list[i].1 as usize];
                    let m = Mat4::from_translation(d.origin - cam) * d.matrix;
                    let t = m.transpose(); // rows of m
                    instances.push(GpuInstance {
                        rows: [t.cols[0], t.cols[1], t.cols[2]],
                        tint: Vec4::new(d.params.tint[0], d.params.tint[1], d.params.tint[2], d.params.tint[3]),
                        info: [d.material.0, 0, 0, 0],
                    });
                    i += 1;
                }
                let slot = meshes[(key >> 32) as usize].as_ref().unwrap();
                let count = instances.len() as u32 - first;
                if count_tris {
                    stats.triangles += slot.index_count as u64 / 3 * count as u64;
                }
                batches.push(Batch {
                    first_index: slot.first_index,
                    index_count: slot.index_count,
                    vertex_offset: slot.first_vertex as i32,
                    first_instance: base + first,
                    instance_count: count,
                });
            }
            batches
        };
        let main_batches = build(&main, &mut instances, &self.draws, &self.meshes, true);
        let shadow_batches = build(&shadow, &mut instances, &self.draws, &self.meshes, false);
        stats.draw_calls = (main_batches.len() + shadow_batches.len()) as u32;
        self.instance_buffer.write(base as u64 * size_of::<GpuInstance>() as u64, &instances);
        self.stats = stats;
        Batches { main: main_batches, shadow: shadow_batches }
    }

    fn push_constants(&self, cmd: vk::CommandBuffer) {
        let swap_unorm = self.swapchain.as_ref().is_some_and(|s| !is_srgb(s.format)) as u32;
        let pc = PushConstants {
            frame: self.frame_index as u32,
            swap_unorm,
            screen: [self.render_extent.width as f32, self.render_extent.height as f32],
        };
        unsafe {
            self.gpu.device().cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                as_bytes(&[pc]),
            );
        }
    }

    fn bind_common(&self, cmd: vk::CommandBuffer) {
        let dev = self.gpu.device();
        unsafe {
            dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipeline_layout, 0, &[self.descriptor_set], &[]);
        }
        self.push_constants(cmd);
    }

    fn draw_batches(&self, cmd: vk::CommandBuffer, batches: &[Batch]) {
        let dev = self.gpu.device();
        unsafe {
            dev.cmd_bind_vertex_buffers(cmd, 0, &[self.vertex_buffer.buffer], &[0]);
            dev.cmd_bind_index_buffer(cmd, self.index_buffer.buffer, 0, vk::IndexType::UINT32);
            for b in batches {
                dev.cmd_draw_indexed(cmd, b.index_count, b.instance_count, b.first_index, b.vertex_offset, b.first_instance);
            }
        }
    }

    fn record_shadow_pass(&self, cmd: vk::CommandBuffer, batches: &[Batch]) {
        let dev = self.gpu.device();
        let p = self.pipelines.as_ref().unwrap();
        let depth_range = subresource_range(vk::ImageAspectFlags::DEPTH);
        image_barrier(
            dev,
            cmd,
            self.shadow_map.image,
            depth_range,
            (vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL),
            (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::NONE),
            (
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
            ),
        );
        let extent = vk::Extent2D { width: SHADOW_RES, height: SHADOW_RES };
        let depth = vk::RenderingAttachmentInfo::default()
            .image_view(self.shadow_map.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } });
        let rendering = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent })
            .layer_count(1)
            .depth_attachment(&depth);
        unsafe {
            dev.cmd_begin_rendering(cmd, &rendering);
            if !batches.is_empty() {
                set_viewport(dev, cmd, vk::Rect2D { offset: vk::Offset2D::default(), extent });
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, p.shadow);
                self.bind_common(cmd);
                self.draw_batches(cmd, batches);
            }
            dev.cmd_end_rendering(cmd);
        }
        image_barrier(
            dev,
            cmd,
            self.shadow_map.image,
            depth_range,
            (vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            (vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS, vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE),
            (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
        );
    }

    fn record_scene_pass(&self, cmd: vk::CommandBuffer, batches: &[Batch]) {
        let dev = self.gpu.device();
        let p = self.pipelines.as_ref().unwrap();
        image_barrier(
            dev,
            cmd,
            self.scene_color.image,
            subresource_range(vk::ImageAspectFlags::COLOR),
            (vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::NONE),
            (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
        );
        image_barrier(
            dev,
            cmd,
            self.depth.image,
            subresource_range(vk::ImageAspectFlags::DEPTH),
            (vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL),
            (vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS, vk::AccessFlags2::NONE),
            (
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
            ),
        );
        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(self.scene_color.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::DONT_CARE) // the sky covers every uncovered pixel
            .store_op(vk::AttachmentStoreOp::STORE)];
        let depth = vk::RenderingAttachmentInfo::default()
            .image_view(self.depth.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } });
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: self.render_extent };
        let rendering = vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&color).depth_attachment(&depth);
        unsafe {
            dev.cmd_begin_rendering(cmd, &rendering);
            set_viewport(dev, cmd, area);
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, p.mesh);
            self.bind_common(cmd);
            self.draw_batches(cmd, batches);
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, p.sky);
            dev.cmd_draw(cmd, 3, 1, 0, 0);
            dev.cmd_end_rendering(cmd);
        }
        image_barrier(
            dev,
            cmd,
            self.scene_color.image,
            subresource_range(vk::ImageAspectFlags::COLOR),
            (vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
            (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
            (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
        );
    }

    fn record_composite_pass(&mut self, cmd: vk::CommandBuffer, swap_image: vk::Image, swap_view: vk::ImageView, swap_extent: vk::Extent2D) {
        // UI vertices for this frame.
        let ui_count = self.ui.vertices.len().min(MAX_UI_VERTICES as usize);
        let ui_offset = self.frame_index as u64 * MAX_UI_VERTICES * size_of::<UiVertex>() as u64;
        if ui_count > 0 {
            let verts = std::mem::take(&mut self.ui.vertices);
            self.ui_buffer.write(ui_offset, &verts[..ui_count]);
            self.ui.vertices = verts;
        }

        let dev = self.gpu.device();
        let p = self.pipelines.as_ref().unwrap();
        let color_range = subresource_range(vk::ImageAspectFlags::COLOR);
        image_barrier(
            dev,
            cmd,
            swap_image,
            color_range,
            (vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL),
            (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::NONE),
            (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
        );
        let color = [vk::RenderingAttachmentInfo::default()
            .image_view(swap_view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR) // black letterbox bars
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } })];
        let full = vk::Rect2D { offset: vk::Offset2D::default(), extent: swap_extent };
        let rendering = vk::RenderingInfo::default().render_area(full).layer_count(1).color_attachments(&color);
        let fit = fit_rect(self.render_extent, swap_extent);
        unsafe {
            dev.cmd_begin_rendering(cmd, &rendering);
            set_viewport(dev, cmd, fit);
            dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, p.composite);
            self.bind_common(cmd);
            dev.cmd_draw(cmd, 3, 1, 0, 0);
            if ui_count > 0 {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, p.ui);
                dev.cmd_bind_vertex_buffers(cmd, 0, &[self.ui_buffer.buffer], &[ui_offset]);
                dev.cmd_draw(cmd, ui_count as u32, 1, 0, 0);
            }
            dev.cmd_end_rendering(cmd);
        }
        image_barrier(
            dev,
            cmd,
            swap_image,
            color_range,
            (vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, vk::ImageLayout::PRESENT_SRC_KHR),
            (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE),
            (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
        );
    }

    // ------------------------------------------------------------------
    // Setup helpers
    // ------------------------------------------------------------------

    fn create_pipelines(&self, output_format: vk::Format) -> Result<Pipelines> {
        let s = &self.shaders;
        let vertex_binding = [vk::VertexInputBindingDescription { binding: 0, stride: size_of::<Vertex>() as u32, input_rate: vk::VertexInputRate::VERTEX }];
        let attr = |location, format, offset| vk::VertexInputAttributeDescription { location, binding: 0, format, offset };
        let mesh_attrs = [
            attr(0, vk::Format::R32G32B32_SFLOAT, 0),
            attr(1, vk::Format::R32G32B32_SFLOAT, 12),
            attr(2, vk::Format::R32G32_SFLOAT, 24),
            attr(3, vk::Format::R8G8B8A8_UNORM, 32),
        ];
        let ui_binding = [vk::VertexInputBindingDescription { binding: 0, stride: size_of::<UiVertex>() as u32, input_rate: vk::VertexInputRate::VERTEX }];
        let ui_attrs = [
            attr(0, vk::Format::R32G32_SFLOAT, 0),
            attr(1, vk::Format::R32G32_SFLOAT, 8),
            attr(2, vk::Format::R8G8B8A8_UNORM, 16),
            attr(3, vk::Format::R32_UINT, 20),
        ];
        let base = GraphicsPipelineDesc {
            name: "",
            layout: self.pipeline_layout,
            vertex: s.mesh_vert,
            fragment: None,
            vertex_bindings: &[],
            vertex_attributes: &[],
            color_formats: &[],
            depth_format: vk::Format::UNDEFINED,
            depth_test: false,
            depth_write: false,
            depth_compare: vk::CompareOp::ALWAYS,
            depth_bias: None,
            cull: vk::CullModeFlags::NONE,
            blend: Blend::Opaque,
        };
        let scene_formats = [SCENE_COLOR_FORMAT];
        let out_formats = [output_format];
        let gpu = &self.gpu;
        Ok(Pipelines {
            mesh: create_graphics_pipeline(gpu, &GraphicsPipelineDesc {
                name: "mesh",
                fragment: Some(s.mesh_frag),
                vertex_bindings: &vertex_binding,
                vertex_attributes: &mesh_attrs,
                color_formats: &scene_formats,
                depth_format: DEPTH_FORMAT,
                depth_test: true,
                depth_write: true,
                depth_compare: vk::CompareOp::GREATER, // reverse-Z
                cull: vk::CullModeFlags::BACK,
                ..base
            })?,
            shadow: create_graphics_pipeline(gpu, &GraphicsPipelineDesc {
                name: "shadow",
                vertex: s.shadow_vert,
                vertex_bindings: &vertex_binding,
                vertex_attributes: &mesh_attrs[..1],
                depth_format: DEPTH_FORMAT,
                depth_test: true,
                depth_write: true,
                depth_compare: vk::CompareOp::LESS,
                depth_bias: Some((1.25, 1.75)),
                ..base
            })?,
            sky: create_graphics_pipeline(gpu, &GraphicsPipelineDesc {
                name: "sky",
                vertex: s.fullscreen_vert,
                fragment: Some(s.sky_frag),
                color_formats: &scene_formats,
                depth_format: DEPTH_FORMAT,
                depth_test: true,
                depth_compare: vk::CompareOp::GREATER_OR_EQUAL, // only where nothing was drawn
                ..base
            })?,
            composite: create_graphics_pipeline(gpu, &GraphicsPipelineDesc {
                name: "composite",
                vertex: s.fullscreen_vert,
                fragment: Some(s.composite_frag),
                color_formats: &out_formats,
                ..base
            })?,
            ui: create_graphics_pipeline(gpu, &GraphicsPipelineDesc {
                name: "ui",
                vertex: s.ui_vert,
                fragment: Some(s.ui_frag),
                vertex_bindings: &ui_binding,
                vertex_attributes: &ui_attrs,
                color_formats: &out_formats,
                blend: Blend::Alpha,
                ..base
            })?,
            output_format,
        })
    }

    fn destroy_pipelines(&mut self) {
        if let Some(p) = self.pipelines.take() {
            let dev = self.gpu.device();
            unsafe {
                for pl in [p.mesh, p.shadow, p.sky, p.composite, p.ui] {
                    dev.destroy_pipeline(pl, None);
                }
            }
        }
    }

    fn recreate_swapchain(&mut self) -> Result<()> {
        self.gpu.wait_idle();
        let old = self.swapchain.take();
        let old_handle = old.as_ref().map_or(vk::SwapchainKHR::null(), |s| s.handle);
        let new = Swapchain::new(&self.gpu, self.surface_size, self.vsync, old_handle);
        if let Some(mut old) = old {
            unsafe { old.destroy(&self.gpu) };
        }
        for s in self.present_ready.drain(..) {
            unsafe { self.gpu.device().destroy_semaphore(s, None) };
        }
        self.swapchain = new?;
        self.swapchain_dirty = self.swapchain.is_none();

        let Some(format) = self.swapchain.as_ref().map(|s| s.format) else { return Ok(()) };
        if self.pipelines.as_ref().is_none_or(|p| p.output_format != format) {
            self.destroy_pipelines();
            self.pipelines = Some(self.create_pipelines(format)?);
        }
        let image_count = self.swapchain.as_ref().map_or(0, |sc| sc.images.len());
        for i in 0..image_count {
            let s = unsafe { self.gpu.device().create_semaphore(&vk::SemaphoreCreateInfo::default(), None) }.ctx("vkCreateSemaphore")?;
            self.gpu.set_name(s, &format!("present_ready[{i}]"));
            self.present_ready.push(s);
        }
        Ok(())
    }

    fn create_frame(&self, i: usize) -> Result<Frame> {
        let dev = self.gpu.device();
        let staging = Buffer::new(&self.gpu, STAGING_BYTES, vk::BufferUsageFlags::TRANSFER_SRC, MemoryKind::Upload, &format!("staging[{i}]"))?;
        unsafe {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(self.gpu.queue_family())
                .flags(vk::CommandPoolCreateFlags::TRANSIENT);
            let pool = dev.create_command_pool(&pool_info, None).ctx("vkCreateCommandPool")?;
            let alloc = vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(1);
            let cmd = dev.allocate_command_buffers(&alloc).ctx("vkAllocateCommandBuffers")?[0];
            let image_available = dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None).ctx("vkCreateSemaphore")?;
            let in_flight = dev
                .create_fence(&vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED), None)
                .ctx("vkCreateFence")?;
            self.gpu.set_name(cmd, &format!("frame[{i}].cmd"));
            Ok(Frame { pool, cmd, image_available, in_flight, staging, staging_used: 0 })
        }
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        self.gpu.wait_idle();
        self.destroy_pipelines();
        let gpu = &self.gpu;
        let dev = gpu.device();
        unsafe {
            for mut f in self.frames.drain(..) {
                dev.destroy_fence(f.in_flight, None);
                dev.destroy_semaphore(f.image_available, None);
                dev.destroy_command_pool(f.pool, None);
                f.staging.destroy(gpu);
            }
            for s in self.present_ready.drain(..) {
                dev.destroy_semaphore(s, None);
            }
            if let Some(mut sc) = self.swapchain.take() {
                sc.destroy(gpu);
            }
            for mut t in self.textures.drain(..) {
                t.destroy(gpu);
            }
            for b in [&mut self.vertex_buffer, &mut self.index_buffer, &mut self.instance_buffer, &mut self.globals_buffer, &mut self.material_buffer, &mut self.ui_buffer] {
                b.destroy(gpu);
            }
            let s = &self.shaders;
            for m in [s.mesh_vert, s.mesh_frag, s.shadow_vert, s.fullscreen_vert, s.sky_frag, s.composite_frag, s.ui_vert, s.ui_frag] {
                dev.destroy_shader_module(m, None);
            }
            dev.destroy_descriptor_pool(self.descriptor_pool, None);
            dev.destroy_pipeline_layout(self.pipeline_layout, None);
            dev.destroy_descriptor_set_layout(self.set_layout, None);
            for s in [self.sampler_linear_repeat, self.sampler_linear_clamp, self.sampler_nearest, self.sampler_shadow] {
                dev.destroy_sampler(s, None);
            }
            self.scene_color.destroy(gpu);
            self.depth.destroy(gpu);
            self.shadow_map.destroy(gpu);
        }
    }
}

struct Batch {
    first_index: u32,
    index_count: u32,
    vertex_offset: i32,
    first_instance: u32,
    instance_count: u32,
}

struct Batches {
    main: Vec<Batch>,
    shadow: Vec<Batch>,
}

fn is_srgb(f: vk::Format) -> bool {
    matches!(f, vk::Format::B8G8R8A8_SRGB | vk::Format::R8G8B8A8_SRGB | vk::Format::A8B8G8R8_SRGB_PACK32)
}

fn record_image_upload(dev: &ash::Device, cmd: vk::CommandBuffer, staging: vk::Buffer, p: &PendingImage) {
    let range = subresource_range(vk::ImageAspectFlags::COLOR);
    image_barrier(
        dev,
        cmd,
        p.image,
        range,
        (vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL),
        (vk::PipelineStageFlags2::NONE, vk::AccessFlags2::NONE),
        (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE),
    );
    let region = vk::BufferImageCopy {
        buffer_offset: p.staging_offset,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
        image_offset: vk::Offset3D::default(),
        image_extent: vk::Extent3D { width: p.width, height: p.height, depth: 1 },
    };
    unsafe { dev.cmd_copy_buffer_to_image(cmd, staging, p.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]) };
    image_barrier(
        dev,
        cmd,
        p.image,
        range,
        (vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL),
        (vk::PipelineStageFlags2::COPY, vk::AccessFlags2::TRANSFER_WRITE),
        (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ),
    );
}

fn image_barrier(
    dev: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    layouts: (vk::ImageLayout, vk::ImageLayout),
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let b = [vk::ImageMemoryBarrier2::default()
        .image(image)
        .subresource_range(range)
        .old_layout(layouts.0)
        .new_layout(layouts.1)
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)];
    unsafe { dev.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

fn set_viewport(dev: &ash::Device, cmd: vk::CommandBuffer, r: vk::Rect2D) {
    let vp = vk::Viewport {
        x: r.offset.x as f32,
        y: r.offset.y as f32,
        width: r.extent.width as f32,
        height: r.extent.height as f32,
        min_depth: 0.0,
        max_depth: 1.0,
    };
    unsafe {
        dev.cmd_set_viewport(cmd, 0, &[vp]);
        dev.cmd_set_scissor(cmd, 0, &[r]);
    }
}

/// Normalized clip planes (inside: dot(n, p) + d >= 0). The camera has an
/// infinite far plane; `with_far` adds near/far for orthographic volumes.
fn frustum_planes(m: &Mat4, with_far: bool) -> Vec<Vec4> {
    let t = m.transpose(); // t.cols[i] = row i of m
    let (r0, r1, r2, r3) = (t.cols[0], t.cols[1], t.cols[2], t.cols[3]);
    let mut planes = vec![r3 + r0, r3 - r0, r3 + r1, r3 - r1];
    if with_far {
        planes.push(r2); // z >= 0
        planes.push(r3 - r2); // z <= w
    } else {
        planes.push(r3 - r2); // reverse-Z near plane: z <= w
    }
    planes.into_iter().map(|p| p / p.xyz().length().max(1e-12)).collect()
}

fn sphere_visible(planes: &[Vec4], c: Vec3, r: f32) -> bool {
    planes.iter().all(|p| p.xyz().dot(c) + p.w >= -r)
}

/// Largest rectangle with `src`'s aspect ratio that fits in `dst`, centered.
fn fit_rect(src: vk::Extent2D, dst: vk::Extent2D) -> vk::Rect2D {
    let (sw, sh) = (src.width as u64, src.height as u64);
    let (dw, dh) = (dst.width as u64, dst.height as u64);
    let (w, h) = if sw * dh > dw * sh { (dw, (dw * sh / sw).max(1)) } else { ((dh * sw / sh).max(1), dh) };
    vk::Rect2D {
        offset: vk::Offset2D { x: ((dw - w) / 2) as i32, y: ((dh - h) / 2) as i32 },
        extent: vk::Extent2D { width: w as u32, height: h as u32 },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(width: u32, height: u32) -> vk::Extent2D {
        vk::Extent2D { width, height }
    }

    #[test]
    fn fit_rect_letterbox_and_pillarbox() {
        let r = fit_rect(e(1920, 1080), e(2560, 1440));
        assert_eq!((r.offset.x, r.offset.y, r.extent), (0, 0, e(2560, 1440)));
        let r = fit_rect(e(1920, 1080), e(1920, 1200));
        assert_eq!((r.offset.x, r.offset.y, r.extent), (0, 60, e(1920, 1080)));
        let r = fit_rect(e(1024, 768), e(1920, 1080));
        assert_eq!((r.offset.x, r.offset.y, r.extent), (240, 0, e(1440, 1080)));
    }

    #[test]
    fn frustum_culls_behind_camera() {
        let vp = Mat4::perspective_infinite_reverse_z(1.0, 1.0, 0.1) * Mat4::look_to_rh(Vec3::ZERO, -Vec3::Z, Vec3::Y);
        let planes = frustum_planes(&vp, false);
        assert!(sphere_visible(&planes, Vec3::new(0.0, 0.0, -10.0), 1.0));
        assert!(!sphere_visible(&planes, Vec3::new(0.0, 0.0, 10.0), 1.0));
        assert!(!sphere_visible(&planes, Vec3::new(100.0, 0.0, -10.0), 1.0));
        assert!(sphere_visible(&planes, Vec3::new(0.0, 0.0, -100000.0), 1.0)); // infinite far
    }
}
