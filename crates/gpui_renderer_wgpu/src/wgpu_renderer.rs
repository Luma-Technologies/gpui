#[cfg(all(target_os = "linux", target_env = "gnu"))]
mod compiler_memory;
mod sources;
mod strokes;

use crate::{CompositorGpuHint, DeviceErrorState, WgpuAtlas, WgpuContext};
use anyhow::{Context as _, Result};
use bytemuck::{Pod, Zeroable};
use gpui::{
    AtlasTextureId, BlendMode, Bounds, CompositeTargets, DevicePixels, GpuSpecs, PaintComposite,
    PaintedPath, PrimitiveBatch, ScaledPixels, Scene, Size, get_gamma_correction_ratios,
    quad_depth, quad_depth_scale,
};
use gpui_util::collections::FxHashMap;
use log::warn;
#[cfg(not(target_family = "wasm"))]
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use smallvec::SmallVec;
use std::cell::RefCell;
use std::num::NonZeroU64;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

const INITIAL_INSTANCE_DATA_SIZE: u64 = 2 * 1024 * 1024;

pub(crate) const MAX_INSTANCE_BUFFER_SIZE: u64 = 256 * 1024 * 1024;

const INSTANCE_TEXTURE_TEXEL_SIZE: u64 = 16;

/// Shader variant for backends with storage buffer support.
const STORAGE_BUFFER_SHADERS: &str = concat!(
    include_str!("shaders_common.wgsl"),
    include_str!("shaders.wgsl"),
    include_str!("shaders_storage.wgsl"),
);

/// Shader variant for adapters without storage buffers (WebGL2 and some OpenGL ES drivers).
const WEBGL_SHADERS: &str = concat!(
    include_str!("shaders_common.wgsl"),
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
);

const SUBPIXEL_WEBGL_SHADERS: &str = concat!(
    "enable dual_source_blending;\n",
    include_str!("shaders_common.wgsl"),
    include_str!("shaders.wgsl"),
    include_str!("shaders_webgl.wgsl"),
    include_str!("shaders_subpixel.wgsl"),
);

fn least_common_multiple(left: u64, right: u64) -> u64 {
    let mut first = left;
    let mut second = right;
    while second != 0 {
        let remainder = first % second;
        first = second;
        second = remainder;
    }
    left / first * right
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlobalParams {
    viewport_size: [f32; 2],
    path_paint_base: u32,
    path_curve_base: u32,
    depth_scale: f32,
    quad_count: u32,
    premultiplied_alpha: u32,
    quad_base: u32,
}

// The four-step gaps in Scene::write_stroke_points allow for rounding
// on both D24 and D32F attachments. Other backends keep their depth format.
fn depth_format(adapter: &wgpu::AdapterInfo) -> wgpu::TextureFormat {
    if cfg!(target_os = "linux") && adapter.backend == wgpu::Backend::Vulkan {
        wgpu::TextureFormat::Depth24PlusStencil8
    } else {
        wgpu::TextureFormat::Depth32Float
    }
}

/// The buffer for what the shaders of one render pass share.
struct PassGlobals {
    buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
}

/// The textures that a composite is drawn into before it is drawn into its scene.
#[derive(Clone)]
struct CompositeTarget {
    view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    /// Binds the texture for drawing it.
    bind_group: wgpu::BindGroup,
}

struct DepthTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PodBounds {
    origin: [f32; 2],
    size: [f32; 2],
}

impl From<Bounds<ScaledPixels>> for PodBounds {
    fn from(bounds: Bounds<ScaledPixels>) -> Self {
        Self {
            origin: [bounds.origin.x.0, bounds.origin.y.0],
            size: [bounds.size.width.0, bounds.size.height.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CompositeInstance {
    bounds: PodBounds,
    opacity: f32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GammaParams {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    _pad: u32,
}

pub struct WgpuSurfaceConfig {
    pub size: Size<DevicePixels>,
    pub transparent: bool,
    /// Preferred presentation mode. When `Some`, the renderer will use this
    /// mode if supported by the surface, falling back to `Fifo`.
    /// When `None`, defaults to `Fifo` (VSync).
    ///
    /// Mobile platforms may prefer `Mailbox` (triple-buffering) to avoid
    /// blocking in `get_current_texture()` during lifecycle transitions.
    pub preferred_present_mode: Option<wgpu::PresentMode>,
}

struct WgpuPipelines {
    strokes: Option<strokes::Pipelines>,
    quads: wgpu::RenderPipeline,
    opaque_quads: wgpu::RenderPipeline,
    shadows: wgpu::RenderPipeline,
    path_tiles: wgpu::RenderPipeline,
    shaped_path_tiles: wgpu::RenderPipeline,
    underlines: wgpu::RenderPipeline,
    mono_sprites: wgpu::RenderPipeline,
    subpixel_sprites: Option<wgpu::RenderPipeline>,
    poly_sprites: wgpu::RenderPipeline,
    composites: wgpu::RenderPipeline,
    /// See `MULTIPLY_BLEND_STATES`.
    multiplied_composites: [wgpu::RenderPipeline; 2],
    premultiplied_alpha: bool,
}

/// One frame allocation of instance data, ready to bind.
struct InstanceBinding {
    bind_group: wgpu::BindGroup,
    /// Index of the allocation's first instance within the bound data. Always
    /// zero on the storage-buffer path, where the binding offset already
    /// positions the array; on the texture path the shader indexes the
    /// shared instance texture absolutely, so draws must offset their
    /// instance (or vertex) ranges by this value.
    first_instance: u32,
}

struct PathTileBinding {
    tiles: InstanceBinding,
    paint_base: u32,
    curve_base: u32,
}

/// Where one array of instance data was written this frame.
struct InstanceAllocation {
    offset: u64,
    size: u64,
    first_instance: u32,
}

struct InstanceBindings {
    strokes: Option<strokes::Bindings>,
    quads: InstanceBinding,
    shadows: InstanceBinding,
    path_tiles: PathTileBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    subpixel_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    composites: InstanceBinding,
}

/// Multiplying `source` with `destination`, both premultiplied, gives
///
/// ```text
/// source * destination
///     + destination * (1 - source.a)
///     + source * (1 - destination.a)
/// ```
///
/// Drawing with the first of these adds up the first two terms. It has to leave the alpha alone,
/// because the second one needs it to add the last term. That one has no effect on an opaque
/// destination.
const MULTIPLY_BLEND_STATES: [wgpu::BlendState; 2] = [
    wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::Dst,
            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent::OVER,
    },
    wgpu::BlendState {
        color: wgpu::BlendComponent {
            src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
            dst_factor: wgpu::BlendFactor::One,
            operation: wgpu::BlendOperation::Add,
        },
        alpha: wgpu::BlendComponent::OVER,
    },
];

struct WgpuBindGroupLayouts {
    globals: wgpu::BindGroupLayout,
    instances: wgpu::BindGroupLayout,
    path_tiles: wgpu::BindGroupLayout,
    texture: wgpu::BindGroupLayout,
}

/// Windows on a device share immutable pipelines and their exact bind group
/// layouts. The context holds a weak reference so closing the last window
/// releases them. A replacement device always starts with an empty cache.
pub(crate) struct PipelineCache {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    compiler_memory: Arc<compiler_memory::CompilerMemory>,
    device: Arc<wgpu::Device>,
    generation: u64,
    errors: Arc<DeviceErrorState>,
    layouts: WgpuBindGroupLayouts,
    dual_source_blending: bool,
    uses_texture_instance_data: bool,
    depth_format: wgpu::TextureFormat,
    sets: parking_lot::Mutex<FxHashMap<(wgpu::TextureFormat, bool), Arc<WgpuPipelines>>>,
}

#[cfg(prepared_shaders)]
include!(concat!(env!("OUT_DIR"), "/prepared.rs"));

/// On Vulkan, wgpu specializes a multi-entry module for each pipeline stage.
/// Give it a single entry point at a time and reuse its validated module
/// across pipelines that share that stage.
enum ShaderModules {
    Wgsl(wgpu::ShaderModule),
    #[cfg(prepared_shaders)]
    Prepared(FxHashMap<&'static str, wgpu::ShaderModule>),
}

impl ShaderModules {
    fn storage(device: &wgpu::Device, label: &str, source: &'static str) -> Self {
        #[cfg(prepared_shaders)]
        // Keep the WGSL source and spans for diagnostics in debug builds.
        if !cfg!(debug_assertions) && device.adapter_info().backend == wgpu::Backend::Vulkan {
            return Self::Prepared(Default::default());
        }
        Self::wgsl(device, label, source)
    }

    fn wgsl(device: &wgpu::Device, label: &str, source: &'static str) -> Self {
        Self::Wgsl(device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        }))
    }

    fn entry(&mut self, _device: &wgpu::Device, _name: &'static str) -> wgpu::ShaderModule {
        match self {
            Self::Wgsl(module) => module.clone(),
            #[cfg(prepared_shaders)]
            Self::Prepared(modules) => modules
                .entry(_name)
                .or_insert_with(|| {
                    let stage: naga::Module = postcard::from_bytes(prepared_bytes(_name))
                        .expect("shader embedded by the build script");
                    _device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some(_name),
                        source: wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(stage)),
                    })
                })
                .clone(),
        }
    }
}

struct Pipeline {
    device: wgpu::Device,
    label: &'static str,
    layout: wgpu::PipelineLayout,
    vertex: (&'static str, wgpu::ShaderModule),
    fragment: (&'static str, wgpu::ShaderModule),
    target: wgpu::ColorTargetState,
    topology: wgpu::PrimitiveTopology,
    depth: wgpu::DepthStencilState,
}

impl Pipeline {
    fn build(self) -> wgpu::RenderPipeline {
        self.device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(self.label),
                layout: Some(&self.layout),
                vertex: wgpu::VertexState {
                    module: &self.vertex.1,
                    entry_point: Some(self.vertex.0),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &self.fragment.1,
                    entry_point: Some(self.fragment.0),
                    targets: &[Some(self.target)],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: self.topology,
                    ..Default::default()
                },
                depth_stencil: Some(self.depth),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
    }

    fn queue(self, batch: &mut PipelineBatch) -> impl FnOnce() -> wgpu::RenderPipeline + use<> {
        #[cfg(target_os = "linux")]
        {
            batch.queue(move || self.build())
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = batch;
            let pipeline = self.build();
            move || pipeline
        }
    }
}

/// Compile the expensive, independent tile and edge shaders while the caller
/// creates the remaining pipelines. Every job is joined during construction.
/// Keep variants sharing shader stages together on the caller so the driver
/// can reuse them even with an empty disk cache.
#[derive(Default)]
struct PipelineBatch {
    #[cfg(target_os = "linux")]
    jobs: Vec<Box<dyn FnOnce() + Send>>,
}

impl PipelineBatch {
    #[cfg(target_os = "linux")]
    fn queue<T: Clone + Send + Sync + 'static, F: FnOnce() -> T + Send + Sync + 'static>(
        &mut self,
        build: F,
    ) -> impl FnOnce() -> T + use<T, F> {
        // The cache lock is held until all pipelines are ready. Always let
        // the caller claim queued work in case every worker is busy, even
        // waiting on this very cache. Late helpers need not retain a device.
        let job = Arc::new(std::sync::LazyLock::new(build));
        let pending = Arc::downgrade(&job);
        self.jobs.push(Box::new(move || {
            if let Some(job) = pending.upgrade() {
                std::sync::LazyLock::force(&job);
            }
        }));
        move || std::sync::LazyLock::force(&job).clone()
    }

    fn start(self, cache: &PipelineCache) {
        #[cfg(target_os = "linux")]
        if cache.device.adapter_info().backend == wgpu::Backend::Vulkan {
            // No application dispatcher exists for standalone headless
            // renderers. Use the native blocking pool shared with GPUI's
            // PlatformDispatcher. Bound concurrent driver memory use.
            let workers = std::thread::available_parallelism()
                .map_or(0, |n| n.get() - 1)
                .min(5)
                .min(self.jobs.len());
            let jobs = Arc::new(parking_lot::Mutex::new(self.jobs.into_iter()));
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            let memory =
                (cache.device.adapter_info().driver == "radv").then_some(&cache.compiler_memory);
            for _ in 0..workers {
                let jobs = jobs.clone();
                #[cfg(all(target_os = "linux", target_env = "gnu"))]
                let memory = memory.cloned();
                blocking::unblock(move || {
                    let compile = || {
                        loop {
                            let Some(job) = jobs.lock().next() else { break };
                            job();
                        }
                    };
                    #[cfg(all(target_os = "linux", target_env = "gnu"))]
                    if let Some(memory) = memory {
                        return memory.measure(compile);
                    }
                    compile();
                })
                .detach();
            }
        }
        #[cfg(not(target_os = "linux"))]
        let _ = cache;
    }
}

impl PipelineCache {
    fn for_context(context: &WgpuContext, adapter: &wgpu::AdapterInfo) -> Arc<Self> {
        let mut shared = context.pipelines.lock();
        let generation = context.errors().current_generation();
        if let Some(cache) = shared.upgrade()
            && Arc::ptr_eq(&cache.device, &context.device)
            && generation == cache.generation
        {
            return cache;
        }
        let uses_texture_instance_data = context.uses_texture_instance_data();
        let cache = Arc::new(Self {
            #[cfg(all(target_os = "linux", target_env = "gnu"))]
            compiler_memory: Default::default(),
            device: context.device.clone(),
            generation,
            errors: context.errors().clone(),
            layouts: WgpuRendererCore::create_bind_group_layouts(
                &context.device,
                uses_texture_instance_data,
            ),
            dual_source_blending: context.supports_dual_source_blending(),
            uses_texture_instance_data,
            depth_format: depth_format(adapter),
            sets: Default::default(),
        });
        *shared = Arc::downgrade(&cache);
        cache
    }

    fn get(
        &self,
        format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) -> Arc<WgpuPipelines> {
        let premultiplied = alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied;
        let key = (format, premultiplied);
        let mut sets = self.sets.lock();
        if let Some(pipelines) = sets.get(&key) {
            return pipelines.clone();
        }
        let generation = self.errors.current_generation();
        let pipelines = Arc::new(WgpuRendererCore::create_pipelines(self, format, alpha_mode));
        // Worker errors go to the device-wide handler before the jobs
        // finish. A thread-local wgpu error scope here would miss them.
        // A failed creation can still return handles. Let a later rebuild
        // retry it instead of sharing them with another window.
        if self.errors.current_generation() == generation {
            sets.insert(key, pipelines.clone());
        }
        pipelines
    }
}

/// Shared GPU context reference, used to coordinate device recovery across multiple windows.
pub type GpuContext = Rc<RefCell<Option<WgpuContext>>>;

enum InstanceData {
    Storage(wgpu::Buffer),
    // Used when storage buffers are unavailable. A uint texture keeps the records available to
    // both shader stages while preserving integer and floating-point bit patterns exactly.
    Texture {
        texture: wgpu::Texture,
        view: wgpu::TextureView,
        width: u32,
        height: u32,
    },
}

/// GPU resources that must be dropped together during device recovery.
struct WgpuResources {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipelines: Arc<WgpuPipelines>,
    /// For drawing into the textures of composites, if those have another format than the target.
    composite_pipelines: Option<Arc<WgpuPipelines>>,
    pipeline_cache: Arc<PipelineCache>,
    atlas_sampler: wgpu::Sampler,
    atlas_texture_bind_groups: FxHashMap<AtlasTextureId, CachedTextureBindGroup>,
    gamma_buffer: wgpu::Buffer,
    /// One for each render pass of a frame, because all of them are written before the frame is
    /// submitted.
    pass_globals: Vec<PassGlobals>,
    instance_data: InstanceData,
}

/// What a scene is drawn into.
struct PassTarget<'a> {
    view: &'a wgpu::TextureView,
    depth_view: &'a wgpu::TextureView,
    size: Size<DevicePixels>,
    clear_color: wgpu::Color,
    /// Whether this is the texture of a composite, whose format can be another one.
    is_composite: bool,
}

struct CachedTextureBindGroup {
    texture_generation: u64,
    bind_group: wgpu::BindGroup,
}

struct WgpuRendererCore {
    resources: WgpuResources,
    atlas: Rc<WgpuAtlas>,
    instance_data_capacity: u64,
    max_instance_data_size: u64,
    instance_data_alignment: u64,
    uses_texture_instance_data: bool,
    rendering_params: RenderingParameters,
    is_bgr: bool,
    dual_source_blending: bool,
    transient_attachments: bool,
    adapter_info: wgpu::AdapterInfo,
    depth_texture: Option<DepthTexture>,
    composite_targets: CompositeTargets<CompositeTarget>,
    /// The format the pipelines draw into, for creating offscreen render targets.
    target_format: wgpu::TextureFormat,
    max_texture_size: u32,
}

/// GPU resources of a windowed renderer. A surface is only ever configured against the
/// device that owns `core`, so it cannot outlive it: there is no surface-only state.
enum RendererState {
    /// Frames can be drawn.
    Ready {
        surface: wgpu::Surface<'static>,
        core: WgpuRendererCore,
    },
    /// The native surface is gone (Android `TerminateWindow`, browser context loss) but
    /// the device, pipelines, and atlas remain so `replace_surface` can resume without
    /// re-uploading cached textures.
    Unconfigured { core: WgpuRendererCore },
    /// Released by `destroy`, or dropped for a device recovery that has not succeeded yet.
    Released,
}

pub struct WgpuRenderer {
    /// Shared GPU context for device recovery coordination (unused on WASM).
    #[allow(dead_code)]
    context: Option<GpuContext>,
    /// Compositor GPU hint for adapter selection (unused on WASM).
    #[allow(dead_code)]
    compositor_gpu: Option<CompositorGpuHint>,
    state: RendererState,
    surface_config: wgpu::SurfaceConfiguration,
    atlas: Rc<WgpuAtlas>,
    transparent_alpha_mode: wgpu::CompositeAlphaMode,
    opaque_alpha_mode: wgpu::CompositeAlphaMode,
    max_texture_size: u32,
    is_bgr: bool,
    /// See [`Self::set_opaque`].
    is_opaque: bool,
    failed_frame_count: u32,
    device_errors: Arc<DeviceErrorState>,
    observed_error_generation: u64,
    last_surface_error: Option<String>,
    needs_redraw: bool,
}

/// The format of a surface's textures, and the format GPUI draws into them with.
///
/// The shaders write sRGB-encoded colors, so they draw through a non-sRGB view, which stores
/// them unchanged. An sRGB view would encode them a second time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SurfaceFormats {
    texture: wgpu::TextureFormat,
    view: wgpu::TextureFormat,
}

/// The format for the textures of composites, if they can't have the same one as the target. They
/// need as many bits for alpha as for colors, even if a window doesn't.
fn separate_composite_format(target_format: wgpu::TextureFormat) -> Option<wgpu::TextureFormat> {
    (target_format == wgpu::TextureFormat::Rgb10a2Unorm).then_some(wgpu::TextureFormat::Rgba8Unorm)
}

impl SurfaceFormats {
    /// Picks the formats for a surface that supports `available` texture formats, preferring
    /// 8-bit non-sRGB formats. When the surface supports only sRGB formats, the view is their
    /// non-sRGB counterpart, if `view_formats_supported`.
    fn choose(available: &[wgpu::TextureFormat], view_formats_supported: bool) -> Option<Self> {
        let preferred = [
            wgpu::TextureFormat::Bgra8Unorm,
            wgpu::TextureFormat::Rgba8Unorm,
        ];
        let non_srgb = preferred
            .into_iter()
            .find(|format| available.contains(format))
            .or_else(|| {
                available
                    .iter()
                    .copied()
                    .find(|format| !format.has_srgb_suffix())
            });
        if let Some(format) = non_srgb {
            return Some(Self {
                texture: format,
                view: format,
            });
        }
        let texture = *available.first()?;
        let view = if view_formats_supported {
            texture.remove_srgb_suffix()
        } else {
            texture
        };
        Some(Self { texture, view })
    }

    fn of(config: &wgpu::SurfaceConfiguration) -> Self {
        Self {
            texture: config.format,
            view: config
                .view_formats
                .first()
                .copied()
                .unwrap_or(config.format),
        }
    }

    fn view_formats(self) -> Vec<wgpu::TextureFormat> {
        if self.view == self.texture {
            Vec::new()
        } else {
            vec![self.view]
        }
    }
}

impl WgpuRenderer {
    fn core(&self) -> Option<&WgpuRendererCore> {
        match &self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    fn core_mut(&mut self) -> Option<&mut WgpuRendererCore> {
        match &mut self.state {
            RendererState::Ready { core, .. } | RendererState::Unconfigured { core } => Some(core),
            RendererState::Released => None,
        }
    }

    /// Creates a new WgpuRenderer from raw window handles.
    ///
    /// The `gpu_context` is a shared reference that coordinates GPU context across
    /// multiple windows. The first window to create a renderer will initialize the
    /// context; subsequent windows will share it.
    ///
    /// # Safety
    /// The caller must ensure that the window handle remains valid for the lifetime
    /// of the returned renderer.
    #[cfg(not(target_family = "wasm"))]
    pub fn new<W>(
        gpu_context: GpuContext,
        window: &W,
        config: WgpuSurfaceConfig,
        compositor_gpu: Option<CompositorGpuHint>,
    ) -> anyhow::Result<Self>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let raw_window_handle = window_handle.as_raw();

        // An existing context's instance must create the surface, since the surface has to come
        // from the instance that selects the adapter, or wgpu panics. Without a context, the
        // first window's surface and the context come out of one call: which instance they
        // come from is decided there.
        let existing_instance = gpu_context
            .borrow()
            .as_ref()
            .map(|ctx| ctx.instance.clone());
        let (surface, new_context) = match existing_instance {
            Some(instance) => (create_surface(&instance, raw_window_handle)?, None),
            None => {
                let (surface, context) = WgpuContext::new_with_surface(
                    window,
                    |instance| create_surface(instance, raw_window_handle),
                    &config,
                    compositor_gpu,
                    false,
                )?;
                (surface, Some(context))
            }
        };

        let mut ctx_ref = gpu_context.borrow_mut();
        let surface_configured = new_context.is_some();
        let context = match new_context {
            Some(new_context) => ctx_ref.insert(new_context),
            None => {
                let context = ctx_ref.as_mut().expect("the context existed above");
                context.check_compatible_with_surface(&surface)?;
                context
            }
        };

        let atlas = Rc::new(WgpuAtlas::from_context(context));

        Self::new_internal(
            Some(Rc::clone(&gpu_context)),
            context,
            surface,
            config,
            surface_configured,
            compositor_gpu,
            atlas,
        )
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_canvas(
        context: &WgpuContext,
        canvas: &web_sys::HtmlCanvasElement,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let surface = context
            .instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas.clone()))
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))?;
        Self::new_from_surface(context, surface, config)
    }

    #[cfg(target_family = "wasm")]
    pub fn new_from_surface(
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
    ) -> anyhow::Result<Self> {
        let atlas = Rc::new(WgpuAtlas::from_context(context));
        Self::new_internal(None, context, surface, config, false, None, atlas)
    }

    /// Returns the surface configuration for `config`, along with the transparent and
    /// opaque alpha modes that the surface supports.
    pub(crate) fn surface_configuration(
        surface: &wgpu::Surface<'_>,
        adapter: &wgpu::Adapter,
        device: &wgpu::Device,
        config: &WgpuSurfaceConfig,
    ) -> anyhow::Result<(
        wgpu::SurfaceConfiguration,
        wgpu::CompositeAlphaMode,
        wgpu::CompositeAlphaMode,
    )> {
        let surface_caps = surface.get_capabilities(adapter);
        let view_formats_supported = adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::SURFACE_VIEW_FORMATS);
        let formats = SurfaceFormats::choose(&surface_caps.formats, view_formats_supported)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Surface reports no supported texture formats for adapter {:?}",
                    adapter.get_info().name
                )
            })?;
        if formats.view.has_srgb_suffix() {
            warn!(
                "Surface only supports sRGB formats and can't be drawn through a non-sRGB view; \
                 colors will be too light"
            );
        }

        let pick_alpha_mode =
            |preferences: &[wgpu::CompositeAlphaMode]| -> anyhow::Result<wgpu::CompositeAlphaMode> {
                preferences
                    .iter()
                    .find(|p| surface_caps.alpha_modes.contains(p))
                    .copied()
                    .or_else(|| surface_caps.alpha_modes.first().copied())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "Surface reports no supported alpha modes for adapter {:?}",
                            adapter.get_info().name
                        )
                    })
            };

        let transparent_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::PreMultiplied,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let opaque_alpha_mode = pick_alpha_mode(&[
            wgpu::CompositeAlphaMode::Opaque,
            wgpu::CompositeAlphaMode::Inherit,
        ])?;

        let alpha_mode = if config.transparent {
            transparent_alpha_mode
        } else {
            opaque_alpha_mode
        };

        let max_texture_size = device.limits().max_texture_dimension_2d;

        let requested_width = config.size.width.0 as u32;
        let requested_height = config.size.height.0 as u32;
        let clamped_width = requested_width.min(max_texture_size);
        let clamped_height = requested_height.min(max_texture_size);

        if clamped_width != requested_width || clamped_height != requested_height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                requested_width, requested_height, max_texture_size, clamped_width, clamped_height
            );
        }

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: formats.texture,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: clamped_width.max(1),
            height: clamped_height.max(1),
            present_mode: config
                .preferred_present_mode
                .filter(|mode| surface_caps.present_modes.contains(mode))
                .unwrap_or(wgpu::PresentMode::Fifo),
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: formats.view_formats(),
        };

        Ok((surface_config, transparent_alpha_mode, opaque_alpha_mode))
    }

    fn new_internal(
        gpu_context: Option<GpuContext>,
        context: &WgpuContext,
        surface: wgpu::Surface<'static>,
        config: WgpuSurfaceConfig,
        surface_configured: bool,
        compositor_gpu: Option<CompositorGpuHint>,
        atlas: Rc<WgpuAtlas>,
    ) -> anyhow::Result<Self> {
        let (surface_config, transparent_alpha_mode, opaque_alpha_mode) =
            Self::surface_configuration(&surface, &context.adapter, &context.device, &config)?;
        // Adapter selection configures the surface with this same configuration when it
        // creates the context, so only configure it here when that did not happen.
        if !surface_configured {
            surface.configure(&context.device, &surface_config);
        }

        let surface_format = SurfaceFormats::of(&surface_config).view;
        let alpha_mode = surface_config.alpha_mode;
        let max_texture_size = context.device.limits().max_texture_dimension_2d;
        let core = WgpuRendererCore::new(context, atlas.clone(), surface_format, alpha_mode);

        Ok(Self {
            context: gpu_context,
            compositor_gpu,
            state: RendererState::Ready { surface, core },
            surface_config,
            atlas,
            transparent_alpha_mode,
            opaque_alpha_mode,
            max_texture_size,
            is_bgr: false,
            is_opaque: !config.transparent,
            failed_frame_count: 0,
            device_errors: Arc::clone(context.errors()),
            observed_error_generation: 0,
            last_surface_error: None,
            needs_redraw: false,
        })
    }
}

impl WgpuRendererCore {
    fn create_bind_group_layouts(
        device: &wgpu::Device,
        uses_texture_instance_data: bool,
    ) -> WgpuBindGroupLayouts {
        let globals =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("globals_layout"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GlobalParams>() as u64
                            ),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(
                                std::mem::size_of::<GammaParams>() as u64
                            ),
                        },
                        count: None,
                    },
                ],
            });

        let instance_data_entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: if uses_texture_instance_data {
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                }
            } else {
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                }
            },
            count: None,
        };

        let instances = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("instances_layout"),
            entries: &[instance_data_entry],
        });

        // Path tiles read their curves and paints too. The texture transport
        // reads all three from the one instance texture.
        let path_tiles = if uses_texture_instance_data {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path_tiles_layout"),
                entries: &[instance_data_entry],
            })
        } else {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("path_tiles_layout"),
                entries: &[
                    instance_data_entry,
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        ..instance_data_entry
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        ..instance_data_entry
                    },
                ],
            })
        };

        let texture = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("texture_layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        WgpuBindGroupLayouts {
            globals,
            instances,
            path_tiles,
            texture,
        }
    }

    /// Returns the actual capacity too, which can differ from the requested one.
    fn create_instance_data(
        device: &wgpu::Device,
        uses_texture_instance_data: bool,
        capacity: u64,
    ) -> (InstanceData, u64) {
        if uses_texture_instance_data {
            let max_texture_dimension = device.limits().max_texture_dimension_2d;
            return Self::create_instance_texture(device, capacity, max_texture_dimension);
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instance_buffer"),
            size: capacity,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        (InstanceData::Storage(buffer), capacity)
    }

    fn create_instance_texture(
        device: &wgpu::Device,
        requested_capacity: u64,
        max_texture_dimension: u32,
    ) -> (InstanceData, u64) {
        let texel_count = requested_capacity.div_ceil(INSTANCE_TEXTURE_TEXEL_SIZE);
        let width = texel_count.min(u64::from(max_texture_dimension)).max(1) as u32;
        let height = texel_count
            .div_ceil(u64::from(width))
            .min(u64::from(max_texture_dimension))
            .max(1) as u32;
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("instance_texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let capacity = u64::from(width) * u64::from(height) * INSTANCE_TEXTURE_TEXEL_SIZE;
        (
            InstanceData::Texture {
                texture,
                view,
                width,
                height,
            },
            capacity,
        )
    }

    fn create_pipelines(
        cache: &PipelineCache,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) -> WgpuPipelines {
        let device = &*cache.device;
        let layouts = &cache.layouts;
        let dual_source_blending = cache.dual_source_blending;
        let uses_texture_instance_data = cache.uses_texture_instance_data;
        let depth_format = cache.depth_format;
        // Diagnostic guard: verify the device actually has
        // DUAL_SOURCE_BLENDING. We have a crash report (ZED-5G1) where a
        // feature mismatch caused a wgpu-hal abort, but we haven't
        // identified the code path that produces the mismatch. This
        // guard prevents the crash and logs more evidence.
        // Remove this check once:
        // a) We find and fix the root cause, or
        // b) There are no reports of this warning appearing for some time.
        let device_has_feature = device
            .features()
            .contains(wgpu::Features::DUAL_SOURCE_BLENDING);
        if dual_source_blending && !device_has_feature {
            log::error!(
                "BUG: dual_source_blending flag is true but device does not \
                 have DUAL_SOURCE_BLENDING enabled (device features: {:?}). \
                 Falling back to mono text rendering. Please report this at \
                 https://github.com/zed-industries/gpui/issues",
                device.features(),
            );
        }
        let dual_source_blending = dual_source_blending && device_has_feature;

        // The dual-source variants also contain every ordinary entry point.
        // Parse and validate just one module, even when drawing subpixel text.
        let shader_source = match (uses_texture_instance_data, dual_source_blending) {
            (false, false) => STORAGE_BUFFER_SHADERS,
            (false, true) => sources::SUBPIXEL_STORAGE,
            (true, false) => WEBGL_SHADERS,
            (true, true) => SUBPIXEL_WEBGL_SHADERS,
        };
        let mut shaders = if uses_texture_instance_data {
            ShaderModules::wgsl(device, "gpui_shaders", shader_source)
        } else {
            ShaderModules::storage(device, "gpui_shaders", shader_source)
        };

        let premultiplied_alpha = alpha_mode == wgpu::CompositeAlphaMode::PreMultiplied;
        let blend_mode = if premultiplied_alpha {
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
        } else {
            wgpu::BlendState::ALPHA_BLENDING
        };

        let color_target = wgpu::ColorTargetState {
            format: surface_format,
            blend: Some(blend_mode),
            write_mask: wgpu::ColorWrites::ALL,
        };

        let mut create_pipeline = |name: &'static str,
                                   vs_entry: &'static str,
                                   fs_entry: &'static str,
                                   globals_layout: &wgpu::BindGroupLayout,
                                   data_layout: &wgpu::BindGroupLayout,
                                   texture_layout: Option<&wgpu::BindGroupLayout>,
                                   topology: wgpu::PrimitiveTopology,
                                   target: wgpu::ColorTargetState,
                                   depth_write_enabled: bool| {
            let mut bind_group_layouts = vec![Some(globals_layout), Some(data_layout)];
            bind_group_layouts.extend(texture_layout.map(Some));
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&format!("{name}_layout")),
                bind_group_layouts: &bind_group_layouts,
                immediate_size: 0,
            });

            Pipeline {
                device: device.clone(),
                label: name,
                layout: pipeline_layout,
                vertex: (vs_entry, shaders.entry(device, vs_entry)),
                fragment: (fs_entry, shaders.entry(device, fs_entry)),
                topology,
                target,
                depth: wgpu::DepthStencilState {
                    format: depth_format,
                    depth_write_enabled: Some(depth_write_enabled),
                    depth_compare: Some(wgpu::CompareFunction::Greater),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                },
            }
        };

        let mut batch = PipelineBatch::default();
        let shaped_path_tiles = create_pipeline(
            "shaped_path_tiles",
            "vs_path_tile",
            "fs_shaped_path_tile",
            &layouts.globals,
            &layouts.path_tiles,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            color_target.clone(),
            false,
        )
        .queue(&mut batch);

        let path_tiles = create_pipeline(
            "path_tiles",
            "vs_path_tile",
            "fs_path_tile",
            &layouts.globals,
            &layouts.path_tiles,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            color_target.clone(),
            false,
        )
        .queue(&mut batch);

        let strokes = depth_format
            .has_stencil_aspect()
            .then(|| strokes::Pipelines::prepare(device, layouts, &color_target, &mut batch));
        batch.start(cache);

        let quads = create_pipeline(
            "quads",
            "vs_quad",
            "fs_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            color_target.clone(),
            false,
        )
        .build();

        let opaque_quads = create_pipeline(
            "opaque_quads",
            "vs_opaque_quad",
            "fs_opaque_quad",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            wgpu::ColorTargetState {
                format: surface_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            },
            true,
        )
        .build();

        let shadows = create_pipeline(
            "shadows",
            "vs_shadow",
            "fs_shadow",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            color_target.clone(),
            false,
        )
        .build();

        let underlines = create_pipeline(
            "underlines",
            "vs_underline",
            "fs_underline",
            &layouts.globals,
            &layouts.instances,
            None,
            wgpu::PrimitiveTopology::TriangleStrip,
            color_target.clone(),
            false,
        )
        .build();

        let mono_sprites = create_pipeline(
            "mono_sprites",
            "vs_mono_sprite",
            "fs_mono_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            color_target.clone(),
            false,
        )
        .build();

        let subpixel_sprites = if dual_source_blending {
            let subpixel_blend = wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Src1,
                    dst_factor: wgpu::BlendFactor::OneMinusSrc1,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                },
            };

            Some(
                create_pipeline(
                    "subpixel_sprites",
                    "vs_mono_sprite",
                    "fs_subpixel_sprite",
                    &layouts.globals,
                    &layouts.instances,
                    Some(&layouts.texture),
                    wgpu::PrimitiveTopology::TriangleStrip,
                    wgpu::ColorTargetState {
                        format: surface_format,
                        blend: Some(subpixel_blend),
                        write_mask: wgpu::ColorWrites::COLOR,
                    },
                    false,
                )
                .build(),
            )
        } else {
            None
        };

        let poly_sprites = create_pipeline(
            "poly_sprites",
            "vs_poly_sprite",
            "fs_poly_sprite",
            &layouts.globals,
            &layouts.instances,
            Some(&layouts.texture),
            wgpu::PrimitiveTopology::TriangleStrip,
            color_target.clone(),
            false,
        )
        .build();

        let mut create_composite_pipeline = |name, blend, write_mask| {
            create_pipeline(
                name,
                "vs_composite",
                "fs_composite",
                &layouts.globals,
                &layouts.instances,
                Some(&layouts.texture),
                wgpu::PrimitiveTopology::TriangleStrip,
                wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(blend),
                    write_mask,
                },
                false,
            )
            .build()
        };
        let composites = create_composite_pipeline(
            "composites",
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING,
            wgpu::ColorWrites::ALL,
        );
        let [multiplied, unmultiplied] = MULTIPLY_BLEND_STATES;
        let multiplied_composites = [
            create_composite_pipeline(
                "multiplied_composites",
                multiplied,
                wgpu::ColorWrites::COLOR,
            ),
            create_composite_pipeline(
                "unmultiplied_composites",
                unmultiplied,
                wgpu::ColorWrites::ALL,
            ),
        ];

        WgpuPipelines {
            strokes: strokes.map(|finish| finish()),
            quads,
            opaque_quads,
            shadows,
            path_tiles: path_tiles(),
            shaped_path_tiles: shaped_path_tiles(),
            underlines,
            mono_sprites,
            subpixel_sprites,
            poly_sprites,
            composites,
            multiplied_composites,
            premultiplied_alpha,
        }
    }
}

fn clear_color(is_opaque: bool) -> wgpu::Color {
    if is_opaque {
        wgpu::Color::BLACK
    } else {
        wgpu::Color::TRANSPARENT
    }
}

impl WgpuRenderer {
    /// Records the new drawable size and reconfigures the surface when one is present.
    /// The size is kept even without GPU resources so that recovery restores it.
    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;

        if width == self.surface_config.width && height == self.surface_config.height {
            return;
        }

        let clamped_width = width.min(self.max_texture_size);
        let clamped_height = height.min(self.max_texture_size);
        if clamped_width != width || clamped_height != height {
            warn!(
                "Requested surface size ({}, {}) exceeds maximum texture dimension {}. \
                 Clamping to ({}, {}). Window content may not fill the entire window.",
                width, height, self.max_texture_size, clamped_width, clamped_height
            );
        }
        self.surface_config.width = clamped_width.max(1);
        self.surface_config.height = clamped_height.max(1);

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    pub fn set_subpixel_layout(&mut self, is_bgr: bool) {
        self.is_bgr = is_bgr;
        if let Some(core) = self.core_mut() {
            core.is_bgr = is_bgr;
        }
    }

    /// Sets whether the window hides what is behind it, even where nothing is drawn. Those pixels
    /// are black then, and transparent otherwise.
    ///
    /// [`Self::update_transparency`] sets this as well. Only call it after that, for windows that
    /// can be seen through although their surface is meant to be opaque.
    pub fn set_opaque(&mut self, opaque: bool) {
        self.is_opaque = opaque;
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        self.is_opaque = !transparent;
        let new_alpha_mode = if transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        if new_alpha_mode == self.surface_config.alpha_mode {
            return;
        }
        self.surface_config.alpha_mode = new_alpha_mode;
        let format = SurfaceFormats::of(&self.surface_config).view;

        let Some(core) = self.core_mut() else {
            return;
        };
        core.rebuild_pipelines(format, new_alpha_mode);

        if let RendererState::Ready { surface, core } = &self.state {
            surface.configure(&core.resources.device, &self.surface_config);
        }
    }

    #[allow(dead_code)]
    pub fn viewport_size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.surface_config.width as i32),
            height: DevicePixels(self.surface_config.height as i32),
        }
    }

    pub fn sprite_atlas(&self) -> &Rc<WgpuAtlas> {
        &self.atlas
    }

    pub fn supports_dual_source_blending(&self) -> bool {
        self.core().is_some_and(|core| core.dual_source_blending)
    }

    /// Whether this renderer can consume center-line stroke batches.
    pub fn draws_stroke_segments(&self) -> bool {
        self.core()
            .is_some_and(|core| core.resources.pipelines.strokes.is_some())
    }

    /// Returns `None` once GPU resources have been released by `destroy` or a pending
    /// device recovery.
    pub fn gpu_specs(&self) -> Option<GpuSpecs> {
        let adapter_info = &self.core()?.adapter_info;
        Some(GpuSpecs {
            is_software_emulated: adapter_info.device_type == wgpu::DeviceType::Cpu,
            device_name: adapter_info.name.clone(),
            driver_name: adapter_info.driver.clone(),
            driver_info: adapter_info.driver_info.clone(),
        })
    }

    pub fn max_texture_size(&self) -> u32 {
        self.max_texture_size
    }

    /// Renders `scene` at the window's drawable size into an offscreen texture and reads it
    /// back, without presenting anything.
    #[cfg(all(not(target_family = "wasm"), any(test, feature = "test-support")))]
    pub fn render_to_image(
        &mut self,
        scene: &Scene,
        background: gpui::WindowBackgroundAppearance,
    ) -> Result<gpui::BgraImage> {
        anyhow::ensure!(
            !self.device_lost(),
            "render_to_image unavailable while recovering from a lost device"
        );
        let opaque = background == gpui::WindowBackgroundAppearance::Opaque;
        let clear_color = clear_color(opaque);
        let size = self.viewport_size();
        let core = self
            .core_mut()
            .context("render_to_image unavailable without GPU resources")?;
        let target = core.create_render_target(size);
        let pixels = core
            .render_frame(scene, &target.view, size, clear_color, None)
            .and_then(|()| core.read_render_target(&target));
        // A GPU error explains a failed readback, so report it first.
        if let Some(error) = self
            .device_errors
            .observe_error(&mut self.observed_error_generation)
        {
            if let Some(core) = self.core_mut() {
                core.discard_reused_resources();
            }
            anyhow::bail!("GPU error while rendering to an image: {error}");
        }
        let pixels = pixels?;
        if opaque {
            gpui::BgraImage::from_bgra(pixels.width, pixels.height, pixels.bytes)
        } else {
            gpui::BgraImage::from_premultiplied_bgra(pixels.width, pixels.height, pixels.bytes)
        }
    }

    pub fn draw(&mut self, scene: &Scene) -> bool {
        #[cfg(target_family = "wasm")]
        if self.device_lost() {
            if matches!(self.state, RendererState::Ready { .. }) {
                log::error!(
                    "Browser graphics context was lost; rendering has stopped. Reload the page to recover."
                );
                self.unconfigure_surface();
            }
            return false;
        }

        // Bail out early if the surface has been unconfigured (e.g. during
        // Android background/rotation transitions).  Attempting to acquire
        // a texture from an unconfigured surface can block indefinitely on
        // some drivers (Adreno).
        let RendererState::Ready { surface, core } = &mut self.state else {
            return false;
        };

        if let Some(error) = self.last_surface_error.take().or_else(|| {
            self.device_errors
                .observe_error(&mut self.observed_error_generation)
        }) {
            self.failed_frame_count += 1;
            log::error!(
                "GPU error during frame (failure {} of 10): {error}",
                self.failed_frame_count
            );
            core.discard_reused_resources();

            // TBD. Does retrying more actually help?
            if self.failed_frame_count > 10 {
                panic!("Too many consecutive GPU errors. Last error: {error}");
            } else if self.failed_frame_count > 5 {
                self.atlas.clear();
                self.needs_redraw = true;
                self.failed_frame_count = 0;
                return false;
            }
        } else {
            self.failed_frame_count = 0;
        }

        let frame = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame) => frame,
            wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                // Textures must be destroyed before the surface can be reconfigured.
                drop(frame);
                surface.configure(&core.resources.device, &self.surface_config);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                surface.configure(&core.resources.device, &self.surface_config);
                return false;
            }
            wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => {
                return false;
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                self.last_surface_error = Some("Surface texture validation error".to_string());
                return false;
            }
        };

        // The acquired texture is the authority on frame dimensions; the surface
        // configuration is only a request.
        let size = Size {
            width: DevicePixels(frame.texture.width() as i32),
            height: DevicePixels(frame.texture.height() as i32),
        };
        let frame_view = frame.texture.create_view(&wgpu::TextureViewDescriptor {
            format: Some(SurfaceFormats::of(&self.surface_config).view),
            ..Default::default()
        });
        let clear_color = clear_color(self.is_opaque);
        if let Err(error) = core.render_frame(scene, &frame_view, size, clear_color, None) {
            log::error!("{error:#}");
            return false;
        }

        core.resources.queue.present(frame);
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        core.resources.pipeline_cache.compiler_memory.after_draw();
        #[cfg(not(target_family = "wasm"))]
        if core.atlas.take_dropped_textures() {
            core.atlas.schedule_reclaim_poll();
        }
        true
    }
}

impl WgpuRendererCore {
    fn new(
        context: &WgpuContext,
        atlas: Rc<WgpuAtlas>,
        target_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) -> Self {
        let device = Arc::clone(&context.device);
        let queue = Arc::clone(&context.queue);
        let rendering_params = RenderingParameters::new();
        let adapter_info = context.adapter.get_info();
        let pipeline_cache = PipelineCache::for_context(context, &adapter_info);
        let uses_texture_instance_data = pipeline_cache.uses_texture_instance_data;
        let dual_source_blending = pipeline_cache.dual_source_blending;
        let create_pipelines = |format| pipeline_cache.get(format, alpha_mode);
        let pipelines = create_pipelines(target_format);
        let composite_pipelines = separate_composite_format(target_format).map(create_pipelines);
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atlas_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let gamma_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gamma_buffer"),
            size: std::mem::size_of::<GammaParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (max_instance_data_size, instance_data_alignment) = if uses_texture_instance_data {
            let max_texture_dimension = device.limits().max_texture_dimension_2d;
            let max_instance_data_size = (u64::from(max_texture_dimension).pow(2)
                * INSTANCE_TEXTURE_TEXEL_SIZE)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            (max_instance_data_size, INSTANCE_TEXTURE_TEXEL_SIZE)
        } else {
            let max_buffer_size = device
                .limits()
                .max_buffer_size
                .min(device.limits().max_storage_buffer_binding_size)
                .min(MAX_INSTANCE_BUFFER_SIZE);
            (
                max_buffer_size,
                device.limits().min_storage_buffer_offset_alignment as u64,
            )
        };
        let (instance_data, instance_data_capacity) = Self::create_instance_data(
            &device,
            uses_texture_instance_data,
            INITIAL_INSTANCE_DATA_SIZE.min(max_instance_data_size),
        );
        let max_texture_size = device.limits().max_texture_dimension_2d;

        Self {
            resources: WgpuResources {
                device,
                queue,
                pipelines,
                composite_pipelines,
                pipeline_cache,
                atlas_sampler,
                atlas_texture_bind_groups: FxHashMap::default(),
                gamma_buffer,
                pass_globals: Vec::new(),
                instance_data,
            },
            atlas,
            instance_data_capacity,
            max_instance_data_size,
            instance_data_alignment,
            uses_texture_instance_data,
            rendering_params,
            is_bgr: false,
            dual_source_blending,
            transient_attachments: context.supports_transient_attachments(),
            adapter_info,
            depth_texture: None,
            composite_targets: CompositeTargets::default(),
            target_format,
            max_texture_size,
        }
    }

    fn resources(&self) -> &WgpuResources {
        &self.resources
    }

    fn rebuild_pipelines(
        &mut self,
        surface_format: wgpu::TextureFormat,
        alpha_mode: wgpu::CompositeAlphaMode,
    ) {
        if self.target_format != surface_format {
            self.target_format = surface_format;
            self.composite_targets.clear();
        }
        let create_pipelines = |format| self.resources.pipeline_cache.get(format, alpha_mode);
        let pipelines = create_pipelines(surface_format);
        let composite_pipelines = separate_composite_format(surface_format).map(create_pipelines);
        self.resources.pipelines = pipelines;
        self.resources.composite_pipelines = composite_pipelines;
    }

    /// Drops what is reused between frames and can be created again by the next one.
    ///
    /// Call this when the GPU reported an error, because some of it may not have been created, such
    /// as when out of memory. Reusing that would fail every frame after this one.
    fn discard_reused_resources(&mut self) {
        self.depth_texture = None;
        self.composite_targets.clear();
        self.resources.pass_globals.clear();
        self.resources.atlas_texture_bind_groups.clear();
        self.replace_instance_data(INITIAL_INSTANCE_DATA_SIZE.min(self.max_instance_data_size));
    }

    fn pipelines(&self, for_composite: bool) -> &WgpuPipelines {
        let resources = self.resources();
        match &resources.composite_pipelines {
            Some(pipelines) if for_composite => pipelines,
            _ => &resources.pipelines,
        }
    }

    fn resources_mut(&mut self) -> &mut WgpuResources {
        &mut self.resources
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        target_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.max_texture_size
                && size.height.0 as u32 <= self.max_texture_size,
            "render target size {size:?} exceeds maximum texture dimension {}",
            self.max_texture_size
        );

        self.atlas.before_frame();

        let gamma_params = GammaParams {
            gamma_ratios: self.rendering_params.gamma_ratios,
            grayscale_enhanced_contrast: self.rendering_params.grayscale_enhanced_contrast,
            subpixel_enhanced_contrast: self.rendering_params.subpixel_enhanced_contrast,
            is_bgr: self.is_bgr as u32,
            _pad: 0,
        };
        self.resources.queue.write_buffer(
            &self.resources.gamma_buffer,
            0,
            bytemuck::bytes_of(&gamma_params),
        );

        self.record_frame(scene, target_view, size, clear_color, queries)
            .inspect_err(|_| {
                // Queue writes are staged before encoding; flush them even if the frame fails.
                self.resources.queue.submit(std::iter::empty());
            })
    }

    fn record_frame(
        &mut self,
        scene: &Scene,
        frame_view: &wgpu::TextureView,
        size: Size<DevicePixels>,
        clear_color: wgpu::Color,
        queries: Option<&mut (dyn FrameQueries + 'static)>,
    ) -> Result<()> {
        self.prepare_texture_bind_groups(scene);
        let depth_view = self.ensure_depth_texture(size);
        let mut frame = FrameEncoder {
            encoder: self.resources.device.create_command_encoder(
                &wgpu::CommandEncoderDescriptor {
                    label: Some("main_encoder"),
                },
            ),
            instance_offset: 0,
            pass_count: 0,
            queries,
        };
        let result = self.record_scene(
            scene,
            &mut frame,
            PassTarget {
                view: frame_view,
                depth_view: &depth_view,
                size,
                clear_color,
                is_composite: false,
            },
        );
        self.composite_targets.finish_frame();
        self.resources.pass_globals.truncate(frame.pass_count);
        result?;

        self.resources
            .queue
            .submit(std::iter::once(frame.encoder.finish()));
        Ok(())
    }

    /// Draws what the scene composites into textures first, then the scene itself.
    fn record_scene(
        &mut self,
        scene: &Scene,
        frame: &mut FrameEncoder<'_>,
        target: PassTarget<'_>,
    ) -> Result<()> {
        let PassTarget {
            view: target_view,
            depth_view,
            size,
            clear_color,
            is_composite,
        } = target;
        let mut composite_targets = Vec::with_capacity(scene.composites().len());
        for (index, composite) in scene.composites().iter().enumerate() {
            let mut targets = std::mem::take(&mut self.composite_targets);
            let acquired = targets.acquire(composite, size, |size| {
                anyhow::Ok(self.create_composite_target(size))
            });
            self.composite_targets = targets;
            let Some((size, target)) = acquired? else {
                composite_targets.push(None);
                continue;
            };
            self.record_scene(
                scene.composited_scene(index),
                frame,
                PassTarget {
                    view: &target.view,
                    depth_view: &target.depth_view,
                    size,
                    clear_color: wgpu::Color::TRANSPARENT,
                    is_composite: true,
                },
            )?;
            composite_targets.push(Some(target));
        }

        let instance_bindings = self
            .write_instances(scene, &mut frame.instance_offset)
            .with_context(|| {
                format!(
                    "scene too large: {} paths, {} strokes, {} shadows, {} quads, {} underlines, {} monochrome sprites, {} subpixel sprites, {} polychrome sprites, {} composites",
                    scene.paths.len(),
                    scene.strokes.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.subpixel_sprites.len(),
                    scene.polychrome_sprites.len(),
                    scene.composites().len(),
                )
            })?;
        let depth_scale = quad_depth_scale(scene.quads.len());
        let globals = GlobalParams {
            viewport_size: [size.width.0 as f32, size.height.0 as f32],
            path_paint_base: instance_bindings.path_tiles.paint_base,
            path_curve_base: instance_bindings.path_tiles.curve_base,
            depth_scale,
            quad_count: scene.quads.len() as u32,
            premultiplied_alpha: self.pipelines(is_composite).premultiplied_alpha as u32,
            quad_base: instance_bindings.quads.first_instance,
        };
        if self.resources.pass_globals.len() == frame.pass_count {
            let pass_globals = self.create_pass_globals();
            self.resources.pass_globals.push(pass_globals);
        }
        let pass_globals = &self.resources.pass_globals[frame.pass_count];
        frame.pass_count += 1;
        self.resources
            .queue
            .write_buffer(&pass_globals.buffer, 0, bytemuck::bytes_of(&globals));

        {
            let queries = &mut frame.queries;
            let mut pass = frame
                .encoder
                .begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("scene_pass"),
                    timestamp_writes: queries
                        .as_deref_mut()
                        .and_then(|queries| queries.timestamp_writes()),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: target_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(clear_color),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(0.0),
                            store: wgpu::StoreOp::Discard,
                        }),
                        stencil_ops: self.resources.pipelines.strokes.is_some().then_some(
                            wgpu::Operations {
                                load: wgpu::LoadOp::Clear(0),
                                store: wgpu::StoreOp::Discard,
                            },
                        ),
                    }),
                    ..Default::default()
                });
            if let Some(queries) = queries.as_deref_mut() {
                queries.pass_began(&mut pass);
            }
            pass.set_bind_group(0, &pass_globals.bind_group, &[]);
            let pipelines = self.pipelines(is_composite);

            // The texture of a composite can be larger than this.
            let viewport_width = size.width.0 as f32;
            let viewport_height = size.height.0 as f32;
            pass.set_viewport(0.0, 0.0, viewport_width, viewport_height, 0.0, 1.0);
            self.draw_instances(
                &instance_bindings.quads,
                &pipelines.opaque_quads,
                instance_range(0..scene.quads.len()),
                &mut pass,
            );

            let mut stroke_group_cursor = 0;
            let mut quad_cursor: u32 = 0;
            let mut path_tile_cursor = 0;
            for batch in scene.batches() {
                // Quad and stroke shaders assign their own depths.
                // In every other batch type, the depth is fixed to the position of the quad cursor.
                let (minimum_depth, maximum_depth) = if matches!(
                    &batch,
                    PrimitiveBatch::Quads(_) | PrimitiveBatch::Strokes(_)
                ) {
                    (0.0, 1.0)
                } else {
                    let depth = quad_depth(quad_cursor, depth_scale);
                    (depth, depth)
                };
                pass.set_viewport(
                    0.0,
                    0.0,
                    viewport_width,
                    viewport_height,
                    minimum_depth,
                    maximum_depth,
                );

                match batch {
                    PrimitiveBatch::Quads(range) => {
                        quad_cursor += range.len() as u32;
                        self.draw_instances(
                            &instance_bindings.quads,
                            &pipelines.quads,
                            instance_range(range),
                            &mut pass,
                        )
                    }
                    PrimitiveBatch::Shadows(range) => self.draw_instances(
                        &instance_bindings.shadows,
                        &pipelines.shadows,
                        instance_range(range),
                        &mut pass,
                    ),
                    PrimitiveBatch::Strokes(range) => {
                        let strokes = pipelines
                            .strokes
                            .as_ref()
                            .context("missing stroke pipelines")?;
                        let bindings = instance_bindings
                            .strokes
                            .as_ref()
                            .context("missing stroke data")?;
                        let start = stroke_group_cursor;
                        while bindings
                            .groups
                            .get(stroke_group_cursor)
                            .is_some_and(|group| group.strokes.start < range.end)
                        {
                            stroke_group_cursor += 1;
                        }
                        strokes.draw(
                            &mut pass,
                            bindings,
                            start..stroke_group_cursor,
                            size,
                            self.adapter_info.device_type,
                        );
                    }
                    PrimitiveBatch::Paths(range) => {
                        let tiles_start = path_tile_cursor;
                        let paths = &scene.paths[range];
                        path_tile_cursor +=
                            paths.iter().map(PaintedPath::tile_count).sum::<usize>();
                        let pipeline = if paths.iter().any(PaintedPath::is_shaped) {
                            &pipelines.shaped_path_tiles
                        } else {
                            &pipelines.path_tiles
                        };
                        self.draw_instances(
                            &instance_bindings.path_tiles.tiles,
                            pipeline,
                            instance_range(tiles_start..path_tile_cursor),
                            &mut pass,
                        )
                    }
                    PrimitiveBatch::Underlines(range) => self.draw_instances(
                        &instance_bindings.underlines,
                        &pipelines.underlines,
                        instance_range(range),
                        &mut pass,
                    ),
                    PrimitiveBatch::MonochromeSprites { texture_id, range } => {
                        self.draw_sprites(
                            &instance_bindings.monochrome_sprites,
                            texture_id,
                            &pipelines.mono_sprites,
                            instance_range(range),
                            &mut pass,
                        )?;
                    }
                    PrimitiveBatch::SubpixelSprites { texture_id, range } => {
                        self.draw_sprites(
                            &instance_bindings.subpixel_sprites,
                            texture_id,
                            pipelines
                                .subpixel_sprites
                                .as_ref()
                                .unwrap_or(&pipelines.mono_sprites),
                            instance_range(range),
                            &mut pass,
                        )?;
                    }
                    PrimitiveBatch::PolychromeSprites { texture_id, range } => {
                        self.draw_sprites(
                            &instance_bindings.polychrome_sprites,
                            texture_id,
                            &pipelines.poly_sprites,
                            instance_range(range),
                            &mut pass,
                        )?;
                    }
                    // Surfaces are macOS-only for video playback and are not
                    // implemented by the WGPU renderer.
                    PrimitiveBatch::Surfaces(_surfaces) => {}
                    // Native views are only composited by the Metal renderer.
                    PrimitiveBatch::NativeViews(_) => {}
                    PrimitiveBatch::Composites(range) => {
                        for index in range {
                            // Nothing of it is visible.
                            let Some(target) = &composite_targets[index] else {
                                continue;
                            };
                            Self::draw_composite(
                                pipelines,
                                &scene.composites()[index],
                                target,
                                &instance_bindings.composites,
                                index as u32,
                                &mut pass,
                            );
                        }
                    }
                }
            }
            if let Some(queries) = queries.as_deref_mut() {
                queries.pass_ending(&mut pass);
            }
        }
        Ok(())
    }

    fn draw_composite(
        pipelines: &WgpuPipelines,
        composite: &PaintComposite,
        target: &CompositeTarget,
        instances: &InstanceBinding,
        index: u32,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        let pipelines = match composite.blend_mode {
            BlendMode::Normal => std::slice::from_ref(&pipelines.composites),
            BlendMode::Multiply => &pipelines.multiplied_composites,
        };
        let instance = instances.first_instance + index;
        for pipeline in pipelines {
            pass.set_pipeline(pipeline);
            pass.set_bind_group(1, &instances.bind_group, &[]);
            pass.set_bind_group(2, &target.bind_group, &[]);
            pass.draw(0..4, instance..instance + 1);
        }
    }

    fn create_pass_globals(&self) -> PassGlobals {
        let resources = self.resources();
        let buffer = resources.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("globals_buffer"),
            size: std::mem::size_of::<GlobalParams>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind_group = resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("globals_bind_group"),
                layout: &resources.pipeline_cache.layouts.globals,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: resources.gamma_buffer.as_entire_binding(),
                    },
                ],
            });
        PassGlobals { buffer, bind_group }
    }

    fn create_composite_target(&self, size: Size<DevicePixels>) -> CompositeTarget {
        // The size is rounded up, but no pass is larger than the frame, which fits.
        let size = size.map(|length| length.min(DevicePixels(self.max_texture_size as i32)));
        let texture = self
            .resources()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("composite_texture"),
                size: wgpu::Extent3d {
                    width: size.width.0 as u32,
                    height: size.height.0 as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: separate_composite_format(self.target_format).unwrap_or(self.target_format),
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        CompositeTarget {
            bind_group: self.create_texture_bind_group("composite_texture_bind_group", &view),
            depth_view: self.create_depth_texture(size).view,
            view,
        }
    }

    /// Returns the depth texture for the frame's own render target.
    fn ensure_depth_texture(&mut self, size: Size<DevicePixels>) -> wgpu::TextureView {
        let width = size.width.0 as u32;
        let height = size.height.0 as u32;
        if let Some(depth_texture) = &self.depth_texture
            && depth_texture.texture.width() == width
            && depth_texture.texture.height() == height
        {
            return depth_texture.view.clone();
        }
        let depth_texture = self.create_depth_texture(size);
        let view = depth_texture.view.clone();
        self.depth_texture = Some(depth_texture);
        view
    }

    fn create_depth_texture(&self, size: Size<DevicePixels>) -> DepthTexture {
        let usage = if self.transient_attachments {
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TRANSIENT_ATTACHMENT
        } else {
            wgpu::TextureUsages::RENDER_ATTACHMENT
        };
        let texture = self
            .resources()
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("depth_texture"),
                size: wgpu::Extent3d {
                    width: size.width.0 as u32,
                    height: size.height.0 as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: depth_format(&self.adapter_info),
                usage,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        DepthTexture { texture, view }
    }

    fn write_instances(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<InstanceBindings> {
        let composites = scene
            .composites()
            .iter()
            .map(|composite| CompositeInstance {
                bounds: composite.content_mask.bounds.into(),
                opacity: composite.opacity,
                pad: 0,
            })
            .collect::<Vec<_>>();
        Ok(InstanceBindings {
            strokes: self.write_strokes(scene, instance_offset)?,
            quads: self.write_instance_binding(
                "quads_bind_group",
                instance_offset,
                &scene.quads,
            )?,
            shadows: self.write_instance_binding(
                "shadows_bind_group",
                instance_offset,
                &scene.shadows,
            )?,
            path_tiles: self.write_path_tiles(scene, instance_offset)?,
            underlines: self.write_instance_binding(
                "underlines_bind_group",
                instance_offset,
                &scene.underlines,
            )?,
            monochrome_sprites: self.write_instance_binding(
                "monochrome_sprites_bind_group",
                instance_offset,
                &scene.monochrome_sprites,
            )?,
            subpixel_sprites: self.write_instance_binding(
                "subpixel_sprites_bind_group",
                instance_offset,
                &scene.subpixel_sprites,
            )?,
            polychrome_sprites: self.write_instance_binding(
                "polychrome_sprites_bind_group",
                instance_offset,
                &scene.polychrome_sprites,
            )?,
            composites: self.write_instance_binding(
                "composites_bind_group",
                instance_offset,
                &composites,
            )?,
        })
    }

    fn create_texture_bind_group(
        &self,
        label: &str,
        texture_view: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        let resources = self.resources();
        resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.pipeline_cache.layouts.texture,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(texture_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&resources.atlas_sampler),
                    },
                ],
            })
    }

    fn prepare_texture_bind_groups(&mut self, scene: &Scene) {
        let mut texture_ids = SmallVec::<[AtlasTextureId; 8]>::new();
        scene.for_each_scene(&mut |scene| {
            for batch in scene.batches() {
                let texture_id = match batch {
                    PrimitiveBatch::MonochromeSprites { texture_id, .. }
                    | PrimitiveBatch::SubpixelSprites { texture_id, .. }
                    | PrimitiveBatch::PolychromeSprites { texture_id, .. } => texture_id,
                    _ => continue,
                };
                if !texture_ids.contains(&texture_id) {
                    texture_ids.push(texture_id);
                }
            }
        });

        self.resources_mut()
            .atlas_texture_bind_groups
            .retain(|texture_id, _| texture_ids.contains(texture_id));

        for texture_id in texture_ids {
            let Some(texture_info) = self.atlas.get_texture_info(texture_id) else {
                self.resources_mut()
                    .atlas_texture_bind_groups
                    .remove(&texture_id);
                continue;
            };
            let is_current = self
                .resources()
                .atlas_texture_bind_groups
                .get(&texture_id)
                .is_some_and(|cached| cached.texture_generation == texture_info.generation);
            if is_current {
                continue;
            }

            let bind_group =
                self.create_texture_bind_group("atlas_texture_bind_group", &texture_info.view);
            self.resources_mut().atlas_texture_bind_groups.insert(
                texture_id,
                CachedTextureBindGroup {
                    texture_generation: texture_info.generation,
                    bind_group,
                },
            );
        }
    }

    fn draw_instances(
        &self,
        instances: &InstanceBinding,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        pass: &mut wgpu::RenderPass<'_>,
    ) {
        if range.is_empty() {
            return;
        }
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, &instances.bind_group, &[]);
        pass.draw(
            0..4,
            instances.first_instance + range.start..instances.first_instance + range.end,
        );
    }

    fn draw_sprites(
        &self,
        sprite_instances: &InstanceBinding,
        texture_id: AtlasTextureId,
        pipeline: &wgpu::RenderPipeline,
        range: Range<u32>,
        pass: &mut wgpu::RenderPass<'_>,
    ) -> Result<()> {
        if range.is_empty() {
            return Ok(());
        }
        let resources = self.resources();
        // The atlas has released this texture; the batch belongs to a stale
        // paint that will be replaced once its view re-renders.
        let Some(texture) = resources.atlas_texture_bind_groups.get(&texture_id) else {
            return Ok(());
        };
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, &sprite_instances.bind_group, &[]);
        pass.set_bind_group(2, &texture.bind_group, &[]);
        pass.draw(
            0..4,
            sprite_instances.first_instance + range.start
                ..sprite_instances.first_instance + range.end,
        );
        Ok(())
    }

    unsafe fn instance_bytes<T>(instances: &[T]) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(
                instances.as_ptr() as *const u8,
                std::mem::size_of_val(instances),
            )
        }
    }

    /// The alignment of an allocation of `byte_len` bytes of `stride`-sized
    /// records, and the bytes it takes up from that aligned offset.
    fn instance_allocation_layout(&self, stride: u64, byte_len: u64) -> (u64, u64) {
        // wgpu rejects zero-sized bindings, so empty primitive arrays still
        // reserve the 16-byte minimum.
        let size = byte_len.max(16);
        if self.uses_texture_instance_data {
            // The texture transport has no binding offset: the shader indexes
            // the instance texture absolutely, so each allocation must start on
            // a whole instance (a stride multiple) and a whole texel, and must
            // end on a texel boundary so the zero padding of its final partial
            // texel cannot overlap the next allocation.
            (
                least_common_multiple(self.instance_data_alignment, stride),
                size.next_multiple_of(INSTANCE_TEXTURE_TEXEL_SIZE),
            )
        } else {
            (self.instance_data_alignment.max(1), size)
        }
    }

    /// The most space `instances` can take up, including alignment padding.
    fn instance_allocation_bound<T>(&self, instances: &[T]) -> u64 {
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let (alignment, allocation_size) =
            self.instance_allocation_layout(stride, std::mem::size_of_val(instances) as u64);
        alignment + allocation_size
    }

    /// Grows the instance data up front if `size` more bytes won't fit, so the
    /// allocations that follow land in the same buffer or texture.
    fn reserve_instance_data(&mut self, instance_offset: &mut u64, size: u64) -> Result<()> {
        if *instance_offset + size > self.instance_data_capacity {
            self.grow_instance_data(size)?;
            *instance_offset = 0;
        }
        Ok(())
    }

    fn write_instance_data<T>(
        &mut self,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceAllocation> {
        let data = unsafe { Self::instance_bytes(instances) };
        let stride = (std::mem::size_of::<T>() as u64).max(1);
        let (alignment, allocation_size) =
            self.instance_allocation_layout(stride, data.len() as u64);
        let mut offset = (*instance_offset).next_multiple_of(alignment);
        if offset + allocation_size > self.instance_data_capacity {
            self.grow_instance_data(allocation_size)?;
            offset = 0;
        }
        *instance_offset = offset + allocation_size;

        let first_instance = if self.uses_texture_instance_data {
            u32::try_from(offset / stride).context("instance index exceeds u32 range")?
        } else {
            0
        };

        let resources = self.resources();
        if !data.is_empty() {
            match &resources.instance_data {
                InstanceData::Storage(buffer) => resources.queue.write_buffer(buffer, offset, data),
                InstanceData::Texture { .. } => {
                    Self::write_instance_texture(resources, offset, data)
                }
            }
        }
        Ok(InstanceAllocation {
            offset,
            size: (data.len() as u64).max(16),
            first_instance,
        })
    }

    fn instance_binding_resource(
        &self,
        allocation: &InstanceAllocation,
    ) -> wgpu::BindingResource<'_> {
        match &self.resources().instance_data {
            InstanceData::Storage(buffer) => wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer,
                offset: allocation.offset,
                size: NonZeroU64::new(allocation.size),
            }),
            InstanceData::Texture { view, .. } => wgpu::BindingResource::TextureView(view),
        }
    }

    fn write_instance_binding<T>(
        &mut self,
        label: &str,
        instance_offset: &mut u64,
        instances: &[T],
    ) -> Result<InstanceBinding> {
        let allocation = self.write_instance_data(instance_offset, instances)?;
        let resources = self.resources();
        let bind_group = resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &resources.pipeline_cache.layouts.instances,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.instance_binding_resource(&allocation),
                }],
            });
        Ok(InstanceBinding {
            bind_group,
            first_instance: allocation.first_instance,
        })
    }

    fn write_path_tiles(
        &mut self,
        scene: &Scene,
        instance_offset: &mut u64,
    ) -> Result<PathTileBinding> {
        let mut paint_data = Vec::with_capacity(scene.paths.len());
        let mut curve_data = Vec::new();
        let mut tile_data = Vec::new();
        for path in &scene.paths {
            path.append_to(&mut paint_data, &mut curve_data, &mut tile_data);
        }

        // All three arrays are bound together, so they must not be split by a
        // grow partway through.
        let reserved = self.instance_allocation_bound(&paint_data)
            + self.instance_allocation_bound(&curve_data)
            + self.instance_allocation_bound(&tile_data);
        self.reserve_instance_data(instance_offset, reserved)?;

        let paints = self.write_instance_data(instance_offset, &paint_data)?;
        let curves = self.write_instance_data(instance_offset, &curve_data)?;
        let tiles = self.write_instance_data(instance_offset, &tile_data)?;

        let resources = self.resources();
        let bind_group = if self.uses_texture_instance_data {
            resources
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("path_tiles_bind_group"),
                    layout: &resources.pipeline_cache.layouts.path_tiles,
                    entries: &[wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.instance_binding_resource(&tiles),
                    }],
                })
        } else {
            resources
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("path_tiles_bind_group"),
                    layout: &resources.pipeline_cache.layouts.path_tiles,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: self.instance_binding_resource(&tiles),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: self.instance_binding_resource(&curves),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: self.instance_binding_resource(&paints),
                        },
                    ],
                })
        };
        Ok(PathTileBinding {
            tiles: InstanceBinding {
                bind_group,
                first_instance: tiles.first_instance,
            },
            paint_base: paints.first_instance,
            curve_base: curves.first_instance,
        })
    }

    fn write_instance_texture(resources: &WgpuResources, offset: u64, data: &[u8]) {
        let InstanceData::Texture {
            texture,
            width,
            height,
            ..
        } = &resources.instance_data
        else {
            return;
        };
        let mut byte_offset = 0usize;
        let mut texel_offset = offset / INSTANCE_TEXTURE_TEXEL_SIZE;
        while byte_offset < data.len() {
            let x = (texel_offset % u64::from(*width)) as u32;
            let y = (texel_offset / u64::from(*width)) as u32;
            if y >= *height {
                // The capacity check in write_instance_binding should make this
                // unreachable. Truncating silently would leave stale bytes in the
                // texture and draw garbage for the remaining instances.
                debug_assert!(
                    false,
                    "instance texture write out of bounds: row {y} >= height {}",
                    *height
                );
                log::error!(
                    "instance texture write out of bounds; dropping {} bytes of instance data",
                    data.len() - byte_offset
                );
                return;
            }
            let available_texels = u64::from(*width - x);
            let remaining_bytes = data.len() - byte_offset;
            let complete_texels = remaining_bytes as u64 / INSTANCE_TEXTURE_TEXEL_SIZE;
            let texels = complete_texels.min(available_texels);
            if texels > 0 {
                let byte_count = (texels * INSTANCE_TEXTURE_TEXEL_SIZE) as usize;
                resources.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d { x, y, z: 0 },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &data[byte_offset..byte_offset + byte_count],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(byte_count as u32),
                        rows_per_image: None,
                    },
                    wgpu::Extent3d {
                        width: texels as u32,
                        height: 1,
                        depth_or_array_layers: 1,
                    },
                );
                byte_offset += byte_count;
                texel_offset += texels;
                continue;
            }

            let mut final_texel = [0; INSTANCE_TEXTURE_TEXEL_SIZE as usize];
            final_texel[..remaining_bytes].copy_from_slice(&data[byte_offset..]);
            resources.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d { x, y, z: 0 },
                    aspect: wgpu::TextureAspect::All,
                },
                &final_texel,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(INSTANCE_TEXTURE_TEXEL_SIZE as u32),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            break;
        }
    }

    fn replace_instance_data(&mut self, capacity: u64) {
        let (instance_data, capacity) = Self::create_instance_data(
            &self.resources.device,
            self.uses_texture_instance_data,
            capacity,
        );
        self.resources.instance_data = instance_data;
        self.instance_data_capacity = capacity;
    }

    fn grow_instance_data(&mut self, required: u64) -> Result<()> {
        let capacity = (self.instance_data_capacity * 2)
            .max(required.next_power_of_two())
            .min(self.max_instance_data_size);
        anyhow::ensure!(
            capacity >= required,
            "instance data needs {required} bytes, above the maximum of {}",
            self.max_instance_data_size
        );
        // Even if the capacity can't grow, this makes room, because the new buffer is empty.
        log::debug!(
            "instance data grown from {} to {capacity}",
            self.instance_data_capacity
        );
        // Bind groups created earlier in the frame keep the previous buffer or
        // texture alive, so allocations written before the grow remain valid;
        // only subsequent writes land in the new allocation.
        self.replace_instance_data(capacity);
        Ok(())
    }
}

impl WgpuRenderer {
    /// Mark the surface as unconfigured so rendering is skipped until a new
    /// surface is provided via [`replace_surface`](Self::replace_surface).
    ///
    /// This does **not** drop the renderer — the device, queue, atlas, and
    /// pipelines stay alive.  Use this when the native window is destroyed
    /// (e.g. Android `TerminateWindow`) but you intend to re-create the
    /// surface later without losing cached atlas textures.
    pub fn unconfigure_surface(&mut self) {
        self.state = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready { core, surface } => {
                drop(surface);
                RendererState::Unconfigured { core }
            }
            state @ (RendererState::Unconfigured { .. } | RendererState::Released) => state,
        };
    }

    /// Replace the wgpu surface with a new one (e.g. after Android destroys
    /// and recreates the native window).  Keeps the device, queue, atlas, and
    /// all pipelines intact so cached `AtlasTextureId`s remain valid.
    ///
    /// The `instance` **must** be the same [`wgpu::Instance`] that was used to
    /// create the adapter and device (i.e. from the [`WgpuContext`]).  Using a
    /// different instance will cause a "Device does not exist" panic because
    /// the wgpu device is bound to its originating instance.
    #[cfg(not(target_family = "wasm"))]
    pub fn replace_surface<W: HasWindowHandle>(
        &mut self,
        window: &W,
        config: WgpuSurfaceConfig,
        instance: &wgpu::Instance,
    ) -> anyhow::Result<()> {
        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let surface = create_surface(instance, window_handle.as_raw())?;

        let width = (config.size.width.0 as u32).max(1);
        let height = (config.size.height.0 as u32).max(1);

        let alpha_mode = if config.transparent {
            self.transparent_alpha_mode
        } else {
            self.opaque_alpha_mode
        };
        let alpha_mode_changed = alpha_mode != self.surface_config.alpha_mode;

        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface_config.alpha_mode = alpha_mode;
        self.is_opaque = !config.transparent;
        if let Some(mode) = config.preferred_present_mode {
            self.surface_config.present_mode = mode;
        }

        let mut core = match std::mem::replace(&mut self.state, RendererState::Released) {
            RendererState::Ready {
                core,
                surface: old_surface,
            } => {
                drop(old_surface);
                core
            }
            RendererState::Unconfigured { core } => core,
            RendererState::Released => {
                anyhow::bail!("Cannot replace the surface: GPU resources have been released")
            }
        };
        if alpha_mode_changed {
            core.rebuild_pipelines(SurfaceFormats::of(&self.surface_config).view, alpha_mode);
        }
        surface.configure(&core.resources.device, &self.surface_config);
        self.state = RendererState::Ready { surface, core };

        Ok(())
    }

    pub fn destroy(&mut self) {
        // Release surface-bound GPU resources eagerly so the underlying native
        // window can be destroyed before the renderer itself is dropped.
        self.state = RendererState::Released;
    }

    /// Returns true if the GPU device was lost and recovery is needed.
    pub fn device_lost(&self) -> bool {
        self.device_errors.device_lost()
    }

    /// Returns true if a redraw is needed because GPU state was cleared.
    /// Calling this method clears the flag.
    pub fn needs_redraw(&mut self) -> bool {
        std::mem::take(&mut self.needs_redraw)
    }

    /// Recovers from a lost GPU device by recreating the renderer with a new context.
    ///
    /// Call this after detecting `device_lost()` returns true.
    ///
    /// This method coordinates recovery across multiple windows:
    /// - The first window to call this will recreate the shared context
    /// - Subsequent windows will adopt the already-recovered context
    #[cfg(not(target_family = "wasm"))]
    pub fn recover<W>(&mut self, window: &W) -> anyhow::Result<()>
    where
        W: HasWindowHandle + HasDisplayHandle + std::fmt::Debug + Send + Sync + Clone + 'static,
    {
        let gpu_context = self.context.as_ref().expect("recover requires gpu_context");

        // Check if another window already recovered the context
        let needs_new_context = gpu_context
            .borrow()
            .as_ref()
            .is_none_or(|ctx| ctx.device_lost());

        let window_handle = window
            .window_handle()
            .map_err(|e| anyhow::anyhow!("Failed to get window handle: {e}"))?;

        let config = WgpuSurfaceConfig {
            size: gpui::Size {
                width: gpui::DevicePixels(self.surface_config.width as i32),
                height: gpui::DevicePixels(self.surface_config.height as i32),
            },
            transparent: self.surface_config.alpha_mode != wgpu::CompositeAlphaMode::Opaque,
            preferred_present_mode: Some(self.surface_config.present_mode),
        };

        let surface = if needs_new_context {
            log::warn!("GPU device lost, recreating context...");

            // Drop old resources to release Arc<Device>/Arc<Queue> and GPU resources
            self.state = RendererState::Released;
            *gpu_context.borrow_mut() = None;

            // Wait briefly for the GPU driver to stabilize, then try to
            // recreate the context without software renderers. If this fails
            // the caller should request another frame and retry — the real GPU
            // may need more time to come back (e.g. after suspend/resume).
            std::thread::sleep(std::time::Duration::from_millis(350));

            let (surface, new_context) = WgpuContext::new_with_surface(
                window,
                |instance| create_surface(instance, window_handle.as_raw()),
                &config,
                self.compositor_gpu,
                true,
            )?;
            *gpu_context.borrow_mut() = Some(new_context);
            surface
        } else {
            let ctx_ref = gpu_context.borrow();
            let instance = &ctx_ref.as_ref().unwrap().instance;
            create_surface(instance, window_handle.as_raw())?
        };

        let gpu_context = Rc::clone(gpu_context);
        let ctx_ref = gpu_context.borrow();
        let context = ctx_ref.as_ref().expect("context should exist");

        self.state = RendererState::Released;
        self.atlas.handle_device_lost(context);

        let is_bgr = self.is_bgr;
        let is_opaque = self.is_opaque;
        *self = Self::new_internal(
            Some(gpu_context.clone()),
            context,
            surface,
            config,
            needs_new_context,
            self.compositor_gpu,
            self.atlas.clone(),
        )?;
        self.set_subpixel_layout(is_bgr);
        self.set_opaque(is_opaque);

        log::info!("GPU recovery complete");
        Ok(())
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
struct OffscreenRenderTarget {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl OffscreenRenderTarget {
    fn size(&self) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(self.texture.width() as i32),
            height: DevicePixels(self.texture.height() as i32),
        }
    }
}

/// Pixels copied out of an [`OffscreenRenderTarget`], in BGRA order without row padding.
#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
struct BgraPixels {
    width: u32,
    height: u32,
    bytes: Vec<u8>,
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl WgpuRendererCore {
    /// Creates a texture that this renderer's pipelines can draw into and
    /// [`Self::read_render_target`] can read.
    fn create_render_target(&self, size: Size<DevicePixels>) -> OffscreenRenderTarget {
        let texture = self
            .resources
            .device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("offscreen_render_target"),
                size: wgpu::Extent3d {
                    width: size.width.0 as u32,
                    height: size.height.0 as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: self.target_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        OffscreenRenderTarget { texture, view }
    }

    /// Copies `target` back to the CPU, blocking until the GPU has drawn it. Dimensions come
    /// from the texture itself, so the copy can never disagree with what was rendered.
    fn read_render_target(&self, target: &OffscreenRenderTarget) -> anyhow::Result<BgraPixels> {
        let swap_red_and_blue = match target.texture.format() {
            wgpu::TextureFormat::Bgra8Unorm => false,
            wgpu::TextureFormat::Rgba8Unorm => true,
            format => anyhow::bail!("reading back {format:?} render targets is not supported"),
        };
        let device = &self.resources.device;
        let width = target.texture.width();
        let height = target.texture.height();
        let bytes_per_row = width
            .checked_mul(4)
            .context("render target row size overflowed")?;
        let padded_bytes_per_row = bytes_per_row
            .checked_next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
            .context("padded render target row size overflowed")?;
        let buffer_size = u64::from(padded_bytes_per_row)
            .checked_mul(u64::from(height))
            .context("readback buffer size overflowed")?;
        anyhow::ensure!(
            buffer_size <= device.limits().max_buffer_size,
            "readback buffer size {buffer_size} exceeds maximum buffer size {}",
            device.limits().max_buffer_size
        );
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback_buffer"),
            size: buffer_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("readback_encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target.texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let submission = self
            .resources
            .queue
            .submit(std::iter::once(encoder.finish()))
            .context("readback submission did not start")?;
        let (sender, receiver) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                if sender.send(result).is_err() {
                    log::error!("Readback receiver was dropped before mapping completed");
                }
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .context("waiting for offscreen rendering")?;
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .context("receiving the readback mapping result")?
            .context("mapping the readback buffer")?;

        let mapped_data = readback_buffer.slice(..).get_mapped_range()?;
        let pixel_capacity = usize::try_from(u64::from(bytes_per_row) * u64::from(height))
            .context("image size exceeds addressable memory")?;
        let mut bytes = Vec::with_capacity(pixel_capacity);
        for row in mapped_data
            .chunks_exact(padded_bytes_per_row as usize)
            .take(height as usize)
        {
            bytes.extend_from_slice(&row[..bytes_per_row as usize]);
        }
        drop(mapped_data);
        readback_buffer.unmap();

        if swap_red_and_blue {
            for pixel in bytes.chunks_exact_mut(4) {
                pixel.swap(0, 2);
            }
        }
        Ok(BgraPixels {
            width,
            height,
            bytes,
        })
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
pub struct WgpuHeadlessRenderer {
    context: WgpuContext,
    core: WgpuRendererCore,
    render_target: Option<OffscreenRenderTarget>,
    observed_error_generation: u64,
    /// `None` when the device supports neither timestamp nor pipeline statistics queries.
    #[cfg(feature = "bench-support")]
    gpu_frame_profiler: Option<GpuFrameProfiler>,
}

/// Measures frames submitted by `render_scene` with GPU queries: a start and end
/// timestamp and the vertex and fragment shader invocations of each render pass,
/// summed per frame.
///
/// Query sets are added as frames are submitted, so rendering never waits on the
/// GPU; all pending queries are resolved and read back when stats are taken.
#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
struct GpuFrameProfiler {
    device: wgpu::Device,
    nanoseconds_per_tick: f64,
    /// `None` when the device doesn't support timestamp queries.
    timestamps: Option<QueryPool>,
    /// `None` when the device doesn't support pipeline statistics queries.
    pass_statistics: Option<QueryPool>,
    /// How many render passes each pending frame recorded.
    passes_per_frame: Vec<u32>,
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl GpuFrameProfiler {
    /// Results are written in flag declaration order: vertex, then fragment.
    const PASS_STATISTICS: wgpu::PipelineStatisticsTypes =
        wgpu::PipelineStatisticsTypes::VERTEX_SHADER_INVOCATIONS
            .union(wgpu::PipelineStatisticsTypes::FRAGMENT_SHADER_INVOCATIONS);

    fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        let features = device.features();
        let nanoseconds_per_tick = f64::from(queue.get_timestamp_period());
        let timestamps = (features.contains(wgpu::Features::TIMESTAMP_QUERY)
            && nanoseconds_per_tick > 0.0
            && nanoseconds_per_tick.is_finite())
        .then(|| QueryPool::new(wgpu::QueryType::Timestamp));
        let pass_statistics = features
            .contains(wgpu::Features::PIPELINE_STATISTICS_QUERY)
            .then(|| QueryPool::new(wgpu::QueryType::PipelineStatistics(Self::PASS_STATISTICS)));
        if timestamps.is_none() && pass_statistics.is_none() {
            return None;
        }
        Some(Self {
            device: device.clone(),
            nanoseconds_per_tick,
            timestamps,
            pass_statistics,
            passes_per_frame: Vec::new(),
        })
    }

    /// Makes room again for the queries of a frame that failed, and so was never submitted.
    fn discard_last_frame(&mut self) {
        let passes = self.passes_per_frame.pop().unwrap_or_default();
        if let Some(timestamps) = &mut self.timestamps {
            timestamps.reserved -= passes * 2;
        }
        if let Some(pass_statistics) = &mut self.pass_statistics {
            pass_statistics.reserved -= passes;
        }
    }

    fn take_stats(&mut self, queue: &wgpu::Queue) -> anyhow::Result<gpui::GpuStats> {
        self.take_stats_with_intervals(queue, None)
    }

    fn take_stats_with_intervals(
        &mut self,
        queue: &wgpu::Queue,
        mut intervals: Option<&mut Vec<std::time::Duration>>,
    ) -> anyhow::Result<gpui::GpuStats> {
        let mut stats = gpui::GpuStats::default();
        let passes_per_frame = std::mem::take(&mut self.passes_per_frame);
        if let Some(timestamps) = &mut self.timestamps {
            let values = timestamps.read(&self.device, queue)?;
            let mut passes = values.chunks_exact(2);
            let mut previous_end = None;
            for pass_count in &passes_per_frame {
                let mut end = None;
                let ticks: u64 = passes
                    .by_ref()
                    .take(*pass_count as usize)
                    .map(|pass| {
                        end = Some(pass[1]);
                        pass[1].saturating_sub(pass[0])
                    })
                    .sum();
                if let (Some(intervals), Some(previous), Some(current)) =
                    (intervals.as_deref_mut(), previous_end, end)
                {
                    let elapsed = current.saturating_sub(previous);
                    intervals.push(std::time::Duration::from_nanos(
                        (elapsed as f64 * self.nanoseconds_per_tick) as u64,
                    ));
                }
                previous_end = end;
                stats.frame_times.push(std::time::Duration::from_nanos(
                    (ticks as f64 * self.nanoseconds_per_tick) as u64,
                ));
            }
        }
        if let Some(pass_statistics) = &mut self.pass_statistics {
            let values = pass_statistics.read(&self.device, queue)?;
            let mut passes = values.chunks_exact(2);
            for pass_count in &passes_per_frame {
                let (vertex, fragment) = passes
                    .by_ref()
                    .take(*pass_count as usize)
                    .fold((0, 0), |(vertex, fragment), pass| {
                        (vertex + pass[0], fragment + pass[1])
                    });
                stats.vertex_shader_invocations.push(vertex);
                stats.fragment_shader_invocations.push(fragment);
            }
        }
        Ok(stats)
    }
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl FrameQueries for GpuFrameProfiler {
    fn timestamp_writes(&mut self) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        if let Some(passes) = self.passes_per_frame.last_mut() {
            *passes += 1;
        }
        let timestamps = self.timestamps.as_mut()?;
        let (query_set, start_index) = timestamps.reserve(&self.device, 2);
        Some(wgpu::RenderPassTimestampWrites {
            query_set,
            beginning_of_pass_write_index: Some(start_index),
            end_of_pass_write_index: Some(start_index + 1),
        })
    }

    fn pass_began(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        if let Some(pass_statistics) = &mut self.pass_statistics {
            let (query_set, query_index) = pass_statistics.reserve(&self.device, 1);
            pass.begin_pipeline_statistics_query(query_set, query_index);
        }
    }

    fn pass_ending(&mut self, pass: &mut wgpu::RenderPass<'_>) {
        if self.pass_statistics.is_some() {
            pass.end_pipeline_statistics_query();
        }
    }
}

/// Query sets of one type, filled in order and read back all at once.
#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
struct QueryPool {
    ty: wgpu::QueryType,
    sets: Vec<wgpu::QuerySet>,
    reserved: u32,
}

#[cfg(all(not(target_family = "wasm"), feature = "bench-support"))]
impl QueryPool {
    const QUERIES_PER_SET: u32 = wgpu::QUERY_SET_MAX_QUERIES;

    fn new(ty: wgpu::QueryType) -> Self {
        Self {
            ty,
            sets: Vec::new(),
            reserved: 0,
        }
    }

    /// Reserves `count` consecutive queries in one query set, returning the set and
    /// the first query's index. `count` must divide `QUERIES_PER_SET`.
    fn reserve(&mut self, device: &wgpu::Device, count: u32) -> (&wgpu::QuerySet, u32) {
        debug_assert_eq!(Self::QUERIES_PER_SET % count, 0);
        let set_index = (self.reserved / Self::QUERIES_PER_SET) as usize;
        if set_index == self.sets.len() {
            self.sets
                .push(device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("gpu_frame_profiler_queries"),
                    ty: self.ty,
                    count: Self::QUERIES_PER_SET,
                }));
        }
        let query_index = self.reserved % Self::QUERIES_PER_SET;
        self.reserved += count;
        (&self.sets[set_index], query_index)
    }

    /// Waits for every query reserved since the last call and returns their
    /// values in reservation order.
    fn read(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> anyhow::Result<Vec<u64>> {
        let reserved = std::mem::take(&mut self.reserved);
        if reserved == 0 {
            return Ok(Vec::new());
        }
        let values_per_query = match self.ty {
            wgpu::QueryType::PipelineStatistics(types) => types.bits().count_ones(),
            _ => 1,
        };
        let bytes_per_query = u64::from(values_per_query) * std::mem::size_of::<u64>() as u64;
        let size = u64::from(reserved) * bytes_per_query;
        let resolve_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_frame_profiler_resolve"),
            size,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_frame_profiler_readback"),
            size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("gpu_frame_profiler_encoder"),
        });
        let mut remaining = reserved;
        for (index, query_set) in self.sets.iter().enumerate() {
            if remaining == 0 {
                break;
            }
            let queries = remaining.min(Self::QUERIES_PER_SET);
            let offset = index as u64 * u64::from(Self::QUERIES_PER_SET) * bytes_per_query;
            encoder.resolve_query_set(query_set, 0..queries, &resolve_buffer, offset);
            remaining -= queries;
        }
        encoder.copy_buffer_to_buffer(&resolve_buffer, 0, &readback_buffer, 0, size);
        let submission = queue
            .submit(std::iter::once(encoder.finish()))
            .context("GPU frame query submission did not start")?;
        let (sender, receiver) = std::sync::mpsc::channel();
        readback_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                sender.send(result).ok();
            });
        device
            .poll(wgpu::PollType::Wait {
                submission_index: Some(submission),
                timeout: Some(std::time::Duration::from_secs(30)),
            })
            .context("waiting for GPU frame queries")?;
        receiver
            .recv_timeout(std::time::Duration::from_secs(30))
            .context("receiving GPU frame queries")?
            .context("mapping GPU frame queries")?;
        let mapped = readback_buffer.slice(..).get_mapped_range()?;
        Ok(bytemuck::cast_slice(&mapped).to_vec())
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl WgpuHeadlessRenderer {
    /// Take the same GPU stats as `take_gpu_stats`, plus intervals between
    /// consecutive frames' last pass timestamps. Includes GPU idle time.
    #[cfg(feature = "bench-support")]
    pub fn take_gpu_stats_with_intervals(
        &mut self,
    ) -> anyhow::Result<(gpui::GpuStats, Vec<std::time::Duration>)> {
        let Some(profiler) = &mut self.gpu_frame_profiler else {
            return Err(gpui::GpuStatsUnsupported.into());
        };
        let mut intervals = Vec::new();
        let stats =
            profiler.take_stats_with_intervals(&self.context.queue, Some(&mut intervals))?;
        self.check_gpu_errors()?;
        Ok((stats, intervals))
    }

    /// Measure pass timestamps without counting shader invocations.
    #[cfg(feature = "bench-support")]
    pub fn timestamps_only(&mut self) {
        if let Some(profiler) = &mut self.gpu_frame_profiler {
            assert!(profiler.passes_per_frame.is_empty());
            profiler.pass_statistics = None;
        }
    }

    /// Identifies the adapter that actually submitted benchmark frames.
    #[cfg(feature = "bench-support")]
    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.core.adapter_info
    }

    pub fn new() -> anyhow::Result<Self> {
        let (context, target_format) = WgpuContext::new_headless()?;
        // The device may be shared with earlier renderers; observe only errors raised from
        // here on, including any while this renderer builds its pipelines.
        let observed_error_generation = context.errors().current_generation();
        #[cfg(feature = "bench-support")]
        let gpu_frame_profiler = GpuFrameProfiler::new(&context.device, &context.queue);
        let atlas = Rc::new(WgpuAtlas::from_context(&context));
        let core = WgpuRendererCore::new(
            &context,
            atlas,
            target_format,
            wgpu::CompositeAlphaMode::Opaque,
        );

        Ok(Self {
            context,
            core,
            render_target: None,
            observed_error_generation,
            #[cfg(feature = "bench-support")]
            gpu_frame_profiler,
        })
    }

    fn ensure_render_target(&mut self, size: Size<DevicePixels>) -> anyhow::Result<()> {
        anyhow::ensure!(
            size.width.0 > 0 && size.height.0 > 0,
            "invalid headless render target size: {size:?}"
        );
        anyhow::ensure!(
            size.width.0 as u32 <= self.core.max_texture_size
                && size.height.0 as u32 <= self.core.max_texture_size,
            "headless render target size {size:?} exceeds maximum texture dimension {}",
            self.core.max_texture_size
        );
        if self
            .render_target
            .as_ref()
            .is_some_and(|target| target.size() == size)
        {
            return Ok(());
        }

        self.render_target = Some(self.core.create_render_target(size));
        Ok(())
    }

    fn check_gpu_errors(&mut self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.context.device_lost(),
            "GPU device was lost during headless rendering"
        );
        if let Some(error) = self
            .context
            .errors()
            .observe_error(&mut self.observed_error_generation)
        {
            self.core.discard_reused_resources();
            self.render_target = None;
            anyhow::bail!("GPU error during headless rendering: {error}");
        }
        Ok(())
    }

    fn render(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
        time_on_gpu: bool,
    ) -> anyhow::Result<()> {
        self.check_gpu_errors()?;
        self.ensure_render_target(size)?;
        let view = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?
            .view
            .clone();
        #[cfg(feature = "bench-support")]
        let recorded_frame = self.gpu_frame_profiler.is_some() && time_on_gpu;
        #[cfg(feature = "bench-support")]
        let queries = self
            .gpu_frame_profiler
            .as_mut()
            .filter(|_| time_on_gpu)
            .map(|profiler| {
                profiler.passes_per_frame.push(0);
                profiler as &mut (dyn FrameQueries + 'static)
            });
        #[cfg(not(feature = "bench-support"))]
        let queries = {
            _ = time_on_gpu;
            None
        };
        let result = self
            .core
            .render_frame(scene, &view, size, wgpu::Color::BLACK, queries);
        #[cfg(feature = "bench-support")]
        if result.is_err() && recorded_frame {
            if let Some(profiler) = &mut self.gpu_frame_profiler {
                profiler.discard_last_frame();
            }
        }
        result?;
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        self.core
            .resources
            .pipeline_cache
            .compiler_memory
            .after_draw();
        Ok(())
    }

    fn read_image(&mut self) -> anyhow::Result<gpui::BgraImage> {
        let target = self
            .render_target
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("Headless render target was not created"))?;
        let pixels = self.core.read_render_target(target);
        // A GPU error explains a failed readback, so report it first.
        self.check_gpu_errors()?;
        let pixels = pixels?;
        gpui::BgraImage::from_bgra(pixels.width, pixels.height, pixels.bytes)
    }
}

#[cfg(all(not(target_family = "wasm"), any(test, feature = "headless-renderer")))]
impl gpui::PlatformHeadlessRenderer for WgpuHeadlessRenderer {
    fn draws_stroke_segments(&self) -> bool {
        self.core.resources.pipelines.strokes.is_some()
    }

    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<gpui::BgraImage> {
        self.render(scene, size, false)?;
        self.read_image()
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        self.render(scene, size, true)
    }

    fn sprite_atlas(&self) -> Rc<dyn gpui::PlatformAtlas> {
        self.core.atlas.clone()
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> anyhow::Result<gpui::GpuStats> {
        let Some(profiler) = &mut self.gpu_frame_profiler else {
            return Err(gpui::GpuStatsUnsupported.into());
        };
        let stats = profiler.take_stats(&self.context.queue)?;
        self.check_gpu_errors()?;
        Ok(stats)
    }
}

/// What recording the scenes of one frame adds to.
struct FrameEncoder<'a> {
    encoder: wgpu::CommandEncoder,
    instance_offset: u64,
    pass_count: usize,
    queries: Option<&'a mut (dyn FrameQueries + 'static)>,
}

/// GPU queries a benchmark records around each render pass of a frame.
trait FrameQueries {
    /// Called before each render pass begins, for the pass's timestamp writes.
    fn timestamp_writes(&mut self) -> Option<wgpu::RenderPassTimestampWrites<'_>>;

    /// Called right after each of the frame's render passes begins.
    fn pass_began(&mut self, pass: &mut wgpu::RenderPass<'_>);

    /// Called right before each of the frame's render passes ends.
    fn pass_ending(&mut self, pass: &mut wgpu::RenderPass<'_>);
}

fn instance_range(range: Range<usize>) -> Range<u32> {
    range.start as u32..range.end as u32
}

#[cfg(not(target_family = "wasm"))]
fn create_surface(
    instance: &wgpu::Instance,
    raw_window_handle: raw_window_handle::RawWindowHandle,
) -> anyhow::Result<wgpu::Surface<'static>> {
    unsafe {
        instance
            .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                // Fall back to the display handle already provided via InstanceDescriptor::display.
                raw_display_handle: None,
                raw_window_handle,
            })
            .map_err(|e| anyhow::anyhow!("Failed to create surface: {e}"))
    }
}

struct RenderingParameters {
    gamma_ratios: [f32; 4],
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
}

impl RenderingParameters {
    fn new() -> Self {
        use std::env;

        let gamma = env::var("GPUI_FONTS_GAMMA")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.8_f32)
            .clamp(1.0, 2.2);
        let gamma_ratios = get_gamma_correction_ratios(gamma);

        let grayscale_enhanced_contrast = env::var("GPUI_FONTS_GRAYSCALE_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0_f32)
            .max(0.0);

        let subpixel_enhanced_contrast = env::var("GPUI_FONTS_SUBPIXEL_ENHANCED_CONTRAST")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.5_f32)
            .max(0.0);

        Self {
            gamma_ratios,
            grayscale_enhanced_contrast,
            subpixel_enhanced_contrast,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::{
        BorderStyle, ColorSpace, ContentMask, Corners, Edges, Hsla, MonochromeSprite, PathCurve,
        PathPaint, PathTile, Point, PolychromeSprite, Quad, Shadow, Size, SubpixelSprite,
        Underline, linear_color_stop, linear_gradient,
    };
    #[cfg(target_os = "linux")]
    use gpui::{DevicePixels, PlatformHeadlessRenderer, Scene};

    #[cfg(target_os = "linux")]
    fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
        Size {
            width: DevicePixels(width),
            height: DevicePixels(height),
        }
    }

    #[cfg(all(target_os = "linux", feature = "bench-support"))]
    fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
        let bounds = Bounds {
            origin: Point {
                x: x.into(),
                y: y.into(),
            },
            size: Size {
                width: width.into(),
                height: height.into(),
            },
        };
        Quad {
            order: 0,
            border_style: BorderStyle::Solid,
            bounds,
            content_mask: ContentMask { bounds },
            background: color.into(),
            border_color: color,
            corner_radii: Corners::default(),
            border_widths: Edges::default(),
        }
    }

    #[cfg(all(target_os = "linux", feature = "bench-support"))]
    #[test]
    fn headless_renderer_measures_each_rendered_frame_on_the_gpu() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let Some(profiler) = &renderer.gpu_frame_profiler else {
            assert!(renderer.take_gpu_stats().is_err());
            return Ok(());
        };
        let has_timestamps = profiler.timestamps.is_some();
        let has_pass_statistics = profiler.pass_statistics.is_some();

        let mut quad_scene = Scene::default();
        quad_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        quad_scene.finish();

        let mut builder = gpui::PathBuilder::fill();
        builder.move_to(gpui::point(gpui::px(0.), gpui::px(0.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(0.)));
        builder.line_to(gpui::point(gpui::px(16.), gpui::px(16.)));
        builder.close();
        let path = builder.build()?;
        let content_mask = ContentMask {
            bounds: gpui::Bounds {
                origin: gpui::point(gpui::px(0.), gpui::px(0.)),
                size: gpui::size(gpui::px(32.), gpui::px(32.)),
            },
        };
        let mut path_scene = Scene::default();
        path_scene.insert_primitive(solid_quad(0.0, 0.0, 32.0, 32.0, gpui::red()));
        path_scene.insert_primitive(PaintedPath::new(
            path,
            1.,
            content_mask,
            gpui::blue().into(),
        ));
        path_scene.finish();

        // More frames than one query set holds, to cover adding query sets.
        let frame_count = QueryPool::QUERIES_PER_SET as usize + 3;
        for frame in 0..frame_count {
            let scene = if frame % 2 == 0 {
                &quad_scene
            } else {
                &path_scene
            };
            renderer.render_scene(scene, device_size(32, 32))?;
        }
        renderer.render_scene_to_image(&quad_scene, device_size(32, 32))?;

        let stats = renderer.take_gpu_stats()?;
        let expected_frames = |supported: bool| if supported { frame_count } else { 0 };
        assert_eq!(stats.frame_times.len(), expected_frames(has_timestamps));
        assert_eq!(
            stats.fragment_shader_invocations.len(),
            expected_frames(has_pass_statistics)
        );
        // Invocations are deterministic, and adding a path draws more fragments.
        for (frame, invocations) in stats.fragment_shader_invocations.iter().enumerate() {
            assert_eq!(invocations, &stats.fragment_shader_invocations[frame % 2]);
        }
        if let [quad_frame, path_frame, ..] = stats.fragment_shader_invocations.as_slice() {
            assert!(path_frame > quad_frame && *quad_frame > 0);
        }

        assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn headless_renderer_reuses_target_for_same_size() -> anyhow::Result<()> {
        let mut renderer = WgpuHeadlessRenderer::new()?;
        let target_texture = |renderer: &WgpuHeadlessRenderer| {
            renderer
                .render_target
                .as_ref()
                .map(|target| target.texture.clone())
        };

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        let first = target_texture(&renderer);
        assert!(first.is_some());

        renderer.render_scene(&Scene::default(), device_size(16, 16))?;
        assert_eq!(target_texture(&renderer), first);

        renderer.render_scene(&Scene::default(), device_size(16, 17))?;
        assert_ne!(target_texture(&renderer), first);
        Ok(())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pipeline_jobs_can_finish_on_the_worker_or_the_caller() {
        let mut batch = PipelineBatch::default();
        let helper = batch.queue(|| std::thread::current().id());
        let caller = batch.queue(|| Arc::new(()));
        let mut jobs = batch.jobs.into_iter();
        let first = jobs.next().unwrap();
        let worker = gpui::block_on(blocking::unblock(move || {
            first();
            std::thread::current().id()
        }));
        assert_eq!(helper(), worker);

        // No worker has taken the second job. The caller must be able
        // to finish it before the queue drains and release its result.
        let result = caller();
        assert_eq!(Arc::strong_count(&result), 1);
        jobs.next().unwrap()();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn invalid_targets_are_not_shared_with_later_renderers() -> anyhow::Result<()> {
        // Use a private device so the intentional validation errors never
        // reach renderers under test on the shared headless context.
        let (context, format) = WgpuContext::create_headless()?;
        let cache = PipelineCache::for_context(&context, &context.adapter.get_info());
        let mut generation = context.errors().current_generation();
        // Isolate a worker error from the invalid target below, which also
        // causes validation errors on the caller. A caller-side error scope
        // should not swallow a worker's device-wide diagnostic.
        let mut batch = PipelineBatch::default();
        let device = context.device.clone();
        let finish = batch.queue(move || {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("invalid worker shader"),
                source: wgpu::ShaderSource::Wgsl("invalid".into()),
            })
        });
        let scope = context
            .device
            .push_error_scope(wgpu::ErrorFilter::Validation);
        let job = batch.jobs.pop().unwrap();
        gpui::block_on(blocking::unblock(job));
        drop(finish());
        assert!(gpui::block_on(scope.pop()).is_none());
        assert!(context.errors().observe_error(&mut generation).is_some());

        cache.get(
            wgpu::TextureFormat::Depth32Float,
            wgpu::CompositeAlphaMode::Opaque,
        );
        assert!(context.errors().observe_error(&mut generation).is_some());
        assert!(cache.sets.lock().is_empty());
        cache.get(format, wgpu::CompositeAlphaMode::Opaque);
        assert_eq!(context.errors().observe_error(&mut generation), None);
        assert_eq!(cache.sets.lock().len(), 1);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn windows_share_pipelines_only_for_compatible_targets() -> anyhow::Result<()> {
        let mut first = WgpuHeadlessRenderer::new()?;
        let mut second = WgpuHeadlessRenderer::new()?;
        let same = |other: &WgpuHeadlessRenderer| {
            std::ptr::eq(first.core.pipelines(false), other.core.pipelines(false))
        };
        assert!(same(&second));
        let format = second.core.target_format;
        second
            .core
            .rebuild_pipelines(format, wgpu::CompositeAlphaMode::PreMultiplied);
        assert!(!same(&second));
        assert!(second.core.pipelines(false).premultiplied_alpha);
        second
            .core
            .rebuild_pipelines(format, wgpu::CompositeAlphaMode::Opaque);
        assert!(same(&second));
        first.check_gpu_errors()?;
        second.check_gpu_errors()?;
        Ok(())
    }

    #[test]
    fn webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(WEBGL_SHADERS, naga::valid::Capabilities::empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn stroke_coverage_is_premultiplied_once_on_transparent_surfaces() -> anyhow::Result<()> {
        use gpui::{point, px, size};
        let mut renderer = WgpuHeadlessRenderer::new()?;
        if !renderer.draws_stroke_segments() {
            return Ok(());
        }
        let mut path = gpui::PathBuilder::stroke(px(6.));
        path.move_to(point(px(4.), px(8.25)));
        path.line_to(point(px(28.), px(8.25)));
        let mut scene = Scene::default();
        scene.insert_primitive(PaintedPath::with_stroke_segments(
            path.build()?,
            1.,
            ContentMask {
                bounds: Bounds::new(Point::default(), size(px(32.), px(16.))),
            },
            gpui::red().opacity(0.5).into(),
        ));
        scene.finish();
        let size = device_size(32, 16);
        renderer.ensure_render_target(size)?;
        let view = renderer.render_target.as_ref().unwrap().view.clone();
        renderer
            .core
            .render_frame(&scene, &view, size, wgpu::Color::TRANSPARENT, None)?;
        let expected = renderer.read_image()?;
        renderer.core.rebuild_pipelines(
            renderer.core.target_format,
            wgpu::CompositeAlphaMode::PreMultiplied,
        );
        renderer
            .core
            .render_frame(&scene, &view, size, wgpu::Color::TRANSPARENT, None)?;
        let actual = renderer.read_image()?;
        // Include both the solid middle and partially covered edge pixels.
        assert!(expected.pixels().iter().any(|p| (1..120).contains(&p[3])));
        assert!(
            expected
                .pixels()
                .iter()
                .any(|p| (127..=128).contains(&p[3]))
        );
        for (a, b) in actual.as_bytes().iter().zip(expected.as_bytes()) {
            assert!(a.abs_diff(*b) <= 1, "{a} vs {b}");
        }
        Ok(())
    }

    #[test]
    fn stroke_shader_is_valid_wgsl() {
        validate_wgsl(sources::STROKES, naga::valid::Capabilities::empty());
        let module = naga::front::wgsl::parse_str(sources::STROKES).unwrap();
        for (name, size) in [
            ("points", size_of::<gpui::StrokePoint>()),
            ("paints", size_of::<gpui::StrokePaint>()),
        ] {
            let (_, global) = module
                .global_variables
                .iter()
                .find(|(_, global)| global.name.as_deref() == Some(name))
                .unwrap();
            let naga::TypeInner::Array { stride, .. } = module.types[global.ty].inner else {
                panic!("{name} should be a storage array");
            };
            assert_eq!(stride as usize, size, "{name}");
        }
    }

    #[cfg(prepared_shaders)]
    #[test]
    fn prepared_stages_match_wgsl() {
        use naga::{
            back::{pipeline_constants, spv},
            valid::{Capabilities, ValidationFlags, Validator},
        };
        for (source, capabilities) in [
            (STORAGE_BUFFER_SHADERS, Capabilities::empty()),
            (
                sources::SUBPIXEL_STORAGE,
                Capabilities::DUAL_SOURCE_BLENDING,
            ),
            (sources::STROKES, Capabilities::empty()),
        ] {
            let mut validator = Validator::new(ValidationFlags::all(), capabilities);
            let module = naga::front::wgsl::parse_str(source).unwrap();
            let info = validator.validate(&module).unwrap();
            for entry in &module.entry_points {
                let stage: naga::Module =
                    postcard::from_bytes(prepared_bytes(&entry.name)).unwrap();
                assert_eq!(stage.entry_points.len(), 1);
                assert_eq!(stage.entry_points[0].name, entry.name);
                let stage_info = validator.validate(&stage).unwrap();
                // Compare with wgpu's normal per-pipeline specialization.
                let (expected, expected_info) = pipeline_constants::process_overrides(
                    &module,
                    &info,
                    Some((entry.stage, &entry.name)),
                    &Default::default(),
                )
                .unwrap();
                let options = spv::Options::default();
                let actual = spv::write_vec(&stage, &stage_info, &options, None).unwrap();
                let reference = spv::write_vec(&expected, &expected_info, &options, None).unwrap();
                assert!(actual == reference, "SPIR-V differs for {}", entry.name);
            }
        }
    }

    #[test]
    fn storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(STORAGE_BUFFER_SHADERS, naga::valid::Capabilities::empty());
    }

    #[test]
    fn subpixel_storage_buffer_shader_is_valid_wgsl() {
        validate_wgsl(
            sources::SUBPIXEL_STORAGE,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    #[test]
    fn subpixel_webgl_shader_is_valid_wgsl_without_storage_buffers() {
        assert!(!SUBPIXEL_WEBGL_SHADERS.contains("var<storage"));
        validate_wgsl(
            SUBPIXEL_WEBGL_SHADERS,
            naga::valid::Capabilities::DUAL_SOURCE_BLENDING,
        );
    }

    fn validate_wgsl(source: &str, capabilities: naga::valid::Capabilities) {
        let module = naga::front::wgsl::parse_str(source).expect("shader should parse");
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), capabilities)
            .validate(&module)
            .expect("shader should validate");
    }

    #[test]
    fn webgl_record_sizes_match_shader_word_strides() {
        assert_eq!(std::mem::size_of::<Quad>(), 40 * 4);
        assert_eq!(std::mem::size_of::<Shadow>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PathTile>(), 14 * 4);
        assert_eq!(std::mem::size_of::<PathCurve>(), 10 * 4);
        assert_eq!(std::mem::size_of::<PathPaint>(), 28 * 4);
        assert_eq!(std::mem::size_of::<Underline>(), 16 * 4);
        assert_eq!(std::mem::size_of::<MonochromeSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<SubpixelSprite>(), 28 * 4);
        assert_eq!(std::mem::size_of::<PolychromeSprite>(), 24 * 4);
        assert_eq!(std::mem::size_of::<CompositeInstance>(), 6 * 4);
    }

    #[test]
    fn webgl_quad_layout_matches_fixed_decoder() {
        let quad = Quad {
            order: 41,
            border_style: BorderStyle::Dashed,
            bounds: Bounds {
                origin: Point {
                    x: 1.0.into(),
                    y: 2.0.into(),
                },
                size: Size {
                    width: 3.0.into(),
                    height: 4.0.into(),
                },
            },
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: Point {
                        x: 5.0.into(),
                        y: 6.0.into(),
                    },
                    size: Size {
                        width: 7.0.into(),
                        height: 8.0.into(),
                    },
                },
            },
            background: linear_gradient(
                11.0,
                linear_color_stop(
                    Hsla {
                        h: 12.0,
                        s: 13.0,
                        l: 14.0,
                        a: 15.0,
                    },
                    16.0,
                ),
                linear_color_stop(
                    Hsla {
                        h: 17.0,
                        s: 18.0,
                        l: 19.0,
                        a: 20.0,
                    },
                    21.0,
                ),
            )
            .color_space(ColorSpace::Oklab),
            border_color: Hsla {
                h: 22.0,
                s: 23.0,
                l: 24.0,
                a: 25.0,
            },
            corner_radii: Corners {
                top_left: 26.0.into(),
                top_right: 27.0.into(),
                bottom_right: 28.0.into(),
                bottom_left: 29.0.into(),
            },
            border_widths: Edges {
                top: 30.0.into(),
                right: 31.0.into(),
                bottom: 32.0.into(),
                left: 33.0.into(),
            },
        };

        let bytes = unsafe { WgpuRendererCore::instance_bytes(std::slice::from_ref(&quad)) };
        let words: &[u32] = bytemuck::cast_slice(bytes);
        assert_eq!(
            words,
            &[
                41,
                1,
                1.0_f32.to_bits(),
                2.0_f32.to_bits(),
                3.0_f32.to_bits(),
                4.0_f32.to_bits(),
                5.0_f32.to_bits(),
                6.0_f32.to_bits(),
                7.0_f32.to_bits(),
                8.0_f32.to_bits(),
                1,
                1,
                0,
                0,
                0,
                0,
                11.0_f32.to_bits(),
                12.0_f32.to_bits(),
                13.0_f32.to_bits(),
                14.0_f32.to_bits(),
                15.0_f32.to_bits(),
                16.0_f32.to_bits(),
                17.0_f32.to_bits(),
                18.0_f32.to_bits(),
                19.0_f32.to_bits(),
                20.0_f32.to_bits(),
                21.0_f32.to_bits(),
                0,
                22.0_f32.to_bits(),
                23.0_f32.to_bits(),
                24.0_f32.to_bits(),
                25.0_f32.to_bits(),
                26.0_f32.to_bits(),
                27.0_f32.to_bits(),
                28.0_f32.to_bits(),
                29.0_f32.to_bits(),
                30.0_f32.to_bits(),
                31.0_f32.to_bits(),
                32.0_f32.to_bits(),
                33.0_f32.to_bits(),
            ]
        );
    }

    #[test]
    fn surface_formats_prefer_8_bit_non_srgb_formats() {
        use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgb10a2Unorm, Rgba8Unorm};

        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgb10a2Unorm, Rgba8Unorm], true);
        assert_eq!(
            chosen,
            Some(SurfaceFormats {
                texture: Rgba8Unorm,
                view: Rgba8Unorm,
            })
        );
        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgb10a2Unorm], true);
        assert_eq!(
            chosen,
            Some(SurfaceFormats {
                texture: Rgb10a2Unorm,
                view: Rgb10a2Unorm,
            })
        );
        let chosen = SurfaceFormats::choose(&[Bgra8Unorm], false);
        assert_eq!(chosen.map(SurfaceFormats::view_formats), Some(Vec::new()));
        assert_eq!(SurfaceFormats::choose(&[], true), None);
    }

    #[test]
    fn composites_have_as_many_bits_for_alpha_as_for_colors() {
        use wgpu::TextureFormat::{Bgra8Unorm, Rgb10a2Unorm, Rgba8Unorm, Rgba16Float};

        assert_eq!(separate_composite_format(Rgb10a2Unorm), Some(Rgba8Unorm));
        for format in [Bgra8Unorm, Rgba8Unorm, Rgba16Float] {
            assert_eq!(separate_composite_format(format), None);
        }
    }

    #[test]
    fn surface_formats_draw_to_srgb_only_surfaces_through_a_non_srgb_view() {
        use wgpu::TextureFormat::{Bgra8Unorm, Bgra8UnormSrgb, Rgba8UnormSrgb};

        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb, Rgba8UnormSrgb], true);
        let expected = SurfaceFormats {
            texture: Bgra8UnormSrgb,
            view: Bgra8Unorm,
        };
        assert_eq!(chosen, Some(expected));

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: expected.texture,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: 1,
            height: 1,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Opaque,
            view_formats: expected.view_formats(),
        };
        assert_eq!(SurfaceFormats::of(&config), expected);

        let chosen = SurfaceFormats::choose(&[Bgra8UnormSrgb], false);
        assert_eq!(
            chosen,
            Some(SurfaceFormats {
                texture: Bgra8UnormSrgb,
                view: Bgra8UnormSrgb,
            })
        );
    }
}
