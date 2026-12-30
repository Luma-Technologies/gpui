use crate::metal_atlas::MetalAtlas;
use anyhow::{Context as _, Result};
use block2::RcBlock;
#[cfg(any(test, feature = "headless-renderer"))]
use gpui::BgraImage;
use gpui::{
    AtlasTextureId, BlendMode, Bounds, CompositeTargets, ContentMask, DevicePixels, PaintComposite,
    PaintSurface, PaintedPath, PrimitiveBatch, ScaledPixels, Scene, Size, StrokeGroup,
    StrokeGroupKind, quad_depth, quad_depth_scale, size,
};
use objc2::{Message, rc::Retained, runtime::ProtocolObject};
use objc2_core_foundation::{CFRetained, CGSize};
use objc2_core_graphics::{CGColorSpace, kCGColorSpaceDisplayP3};
use objc2_core_video::{
    CVMetalTexture, CVMetalTextureCache, CVMetalTextureGetTexture, CVPixelBufferGetHeight,
    CVPixelBufferGetHeightOfPlane, CVPixelBufferGetPixelFormatType, CVPixelBufferGetWidth,
    CVPixelBufferGetWidthOfPlane, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, kCVReturnSuccess,
};
use objc2_foundation::{NSProcessInfo, NSRange, NSString};
#[cfg(any(test, feature = "bench-support"))]
use objc2_metal::MTLCommandBufferStatus;
#[cfg(target_os = "macos")]
use objc2_metal::MTLCopyAllDevices;
use objc2_metal::{
    MTLBlendFactor, MTLBlendOperation, MTLBuffer, MTLClearColor, MTLColorWriteMask,
    MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLCompareFunction,
    MTLCreateSystemDefaultDevice, MTLDepthStencilDescriptor, MTLDepthStencilState, MTLDevice,
    MTLDrawable, MTLGPUFamily, MTLIndexType, MTLLibrary, MTLLoadAction, MTLPixelFormat,
    MTLPrimitiveType, MTLRenderCommandEncoder, MTLRenderPassDescriptor,
    MTLRenderPipelineDescriptor, MTLRenderPipelineState, MTLResourceOptions, MTLScissorRect,
    MTLStencilDescriptor, MTLStencilOperation, MTLStorageMode, MTLStoreAction, MTLTexture,
    MTLTextureDescriptor, MTLTextureUsage, MTLViewport,
};
#[cfg(any(test, feature = "headless-renderer"))]
use objc2_metal::{MTLBlitCommandEncoder, MTLOrigin, MTLRegion, MTLSize};
use objc2_quartz_core::{CAMetalDrawable, CAMetalLayer};
use parking_lot::Mutex;

#[cfg(feature = "bench-support")]
use std::collections::VecDeque;
use std::{cell::Cell, mem, mem::MaybeUninit, ops::Range, ptr, rc::Rc, slice, sync::Arc};

#[cfg(not(feature = "runtime_shaders"))]
const SHADERS_METALLIB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/shaders.metallib"));
#[cfg(feature = "runtime_shaders")]
const SHADERS_SOURCE_FILE: &str = include_str!(concat!(env!("OUT_DIR"), "/stitched_shaders.metal"));
/// Metal requires the offset a buffer is bound at to be 256-byte aligned.
const INSTANCE_BUFFER_ALIGNMENT: usize = 256;
const MAX_INSTANCE_BUFFER_SIZE: usize = 256 * 1024 * 1024;
/// How many segments of strokes or parts of their fans one draw call takes: as many as 16-bit
/// indices can tell apart, with eight vertices each.
const STROKE_SEGMENTS_PER_DRAW: usize = 1 << 13;

pub type Context = Arc<Mutex<InstanceBufferPool>>;
pub type Renderer = MetalRenderer;

pub fn new_renderer(
    context: self::Context,
    transparent: bool,
    use_display_p3: bool,
) -> Result<Renderer> {
    MetalRenderer::new(context, transparent, use_display_p3)
}

pub struct InstanceBufferPool {
    buffer_size: usize,
    buffers: Vec<InstanceBuffer>,
}

impl Default for InstanceBufferPool {
    fn default() -> Self {
        Self {
            buffer_size: 2 * 1024 * 1024,
            buffers: Vec::new(),
        }
    }
}

struct InstanceBuffer {
    metal_buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    size: usize,
}

// SAFETY: Each buffer has one CPU writer and returns to the mutex-protected pool only after GPU completion.
unsafe impl Send for InstanceBuffer {}

impl InstanceBufferPool {
    pub(crate) fn reset(&mut self, buffer_size: usize) {
        self.buffer_size = buffer_size;
        self.buffers.clear();
    }

    fn acquire(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        unified_memory: bool,
    ) -> Result<InstanceBuffer> {
        if let Some(buffer) = self.buffers.pop() {
            return Ok(buffer);
        }
        let options = if unified_memory {
            MTLResourceOptions::StorageModeShared
                // Buffers are write only which can benefit from the combined cache
                // https://developer.apple.com/documentation/metal/mtlresourceoptions/cpucachemodewritecombined
                | MTLResourceOptions::CPUCacheModeWriteCombined
        } else {
            MTLResourceOptions::StorageModeManaged
        };
        let buffer = device
            .newBufferWithLength_options(self.buffer_size, options)
            .with_context(|| format!("allocating {}-byte instance buffer", self.buffer_size))?;
        Ok(InstanceBuffer {
            metal_buffer: buffer,
            size: self.buffer_size,
        })
    }

    fn release(&mut self, buffer: InstanceBuffer) {
        if buffer.size == self.buffer_size {
            self.buffers.push(buffer)
        }
    }
}

pub struct MetalRenderer {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    layer: Option<Retained<CAMetalLayer>>,
    is_apple_gpu: bool,
    is_unified_memory: bool,
    presents_with_transaction: bool,
    /// For headless rendering, tracks whether output should be opaque
    opaque: bool,
    /// Whether the last scene drawn to the layer let native views show through it.
    shows_native_views: bool,
    command_queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    path_tiles_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    shaped_path_tiles_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// What strokes cover entirely, without and with blending, the depths of their edges, and
    /// their edges. Each for segments and for the fans at caps and joins.
    stroke_opaque_middles_pipeline_states: StrokePipelineStates,
    stroke_middles_pipeline_states: StrokePipelineStates,
    stroke_edge_depths_pipeline_states: StrokePipelineStates,
    stroke_edges_pipeline_states: StrokePipelineStates,
    stroke_alone_edges_pipeline_states: StrokePipelineStates,
    stroke_wide_edges_pipeline_states: StrokePipelineStates,
    stroke_simple_opaque_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    stroke_simple_pipeline_states: StrokePipelineStates,
    stroke_simple_wide_pipeline_states: StrokePipelineStates,
    stroke_wide_opaque_pipeline_states: StrokePipelineStates,
    /// Sets depths back: see [`StrokeGroup::resets`].
    stroke_resets_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    /// The corners of the middles of [`STROKE_SEGMENTS_PER_DRAW`] segments as two triangles each,
    /// and those of their edges as four each.
    stroke_middle_indices: Retained<ProtocolObject<dyn MTLBuffer>>,
    stroke_edge_indices: Retained<ProtocolObject<dyn MTLBuffer>>,
    stroke_narrow_indices: Retained<ProtocolObject<dyn MTLBuffer>>,
    stroke_side_indices: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// The same for one part of a fan: a triangle in the middle, and two for its edge.
    stroke_fan_middle_indices: Retained<ProtocolObject<dyn MTLBuffer>>,
    stroke_fan_edge_indices: Retained<ProtocolObject<dyn MTLBuffer>>,
    shadows_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    quads_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    opaque_quads_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    underlines_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    monochrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    polychrome_sprites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    surfaces_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    native_views_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    composites_pipeline_state: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    multiply_pipeline_states: [Retained<ProtocolObject<dyn MTLRenderPipelineState>>; 2],
    depth_write_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    /// Writes greater depths, and clears the stencil where it does.
    stroke_edge_depths_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    /// Draws only at the depth that is there, where the stencil is clear, and sets it.
    stroke_edges_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    /// Writes greater depths, and marks the stencil where it does.
    stroke_middles_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    /// Writes its depth wherever the stencil is marked, and clears it.
    stroke_resets_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    depth_test_state: Retained<ProtocolObject<dyn MTLDepthStencilState>>,
    depth_texture: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
    composite_targets: CompositeTargets<CompositeTarget>,
    instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    sprite_atlas: Rc<MetalAtlas>,
    core_video_texture_cache: CFRetained<CVMetalTextureCache>,
    /// Offscreen render target reused across `render_scene` calls when
    /// rendering headlessly without reading pixels back.
    #[cfg(any(test, feature = "headless-renderer"))]
    headless_render_target: Option<Retained<ProtocolObject<dyn MTLTexture>>>,
}

/// The textures that a composite is drawn into before it is drawn into its scene.
#[derive(Clone)]
struct CompositeTarget {
    color: Retained<ProtocolObject<dyn MTLTexture>>,
    depth: Retained<ProtocolObject<dyn MTLTexture>>,
}

/// What drawing the scenes of one frame adds to.
struct FrameEncoder {
    command_buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    instances: InstanceBufferWriter,
    /// Kept until the GPU has read them.
    surface_textures: Vec<CFRetained<CVMetalTexture>>,
}

impl MetalRenderer {
    /// Creates a new MetalRenderer with a CAMetalLayer for window-based rendering.
    pub fn new(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        transparent: bool,
        use_display_p3: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = CAMetalLayer::new();
        Self::configure_layer(&layer, &device, transparent, use_display_p3);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    /// Creates a renderer for a CAMetalLayer owned by a platform view, such as
    /// the backing layer UIKit creates for a view whose `layerClass` is
    /// `CAMetalLayer`. The renderer retains the layer.
    pub fn from_layer(
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
        layer: &CAMetalLayer,
        transparent: bool,
    ) -> Result<Self> {
        let device = Self::create_device()?;
        let layer = layer.retain();
        Self::configure_layer(&layer, &device, transparent, false);
        Self::new_internal(device, Some(layer), !transparent, instance_buffer_pool)
    }

    fn configure_layer(
        layer: &CAMetalLayer,
        device: &ProtocolObject<dyn MTLDevice>,
        transparent: bool,
        use_display_p3: bool,
    ) {
        layer.setDevice(Some(device));
        layer.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        if use_display_p3 {
            // SAFETY: The constant is extern, from Core Graphics
            let display_p3_name = unsafe { kCGColorSpaceDisplayP3 };
            if let Some(display_p3_color_space) = CGColorSpace::with_name(Some(display_p3_name)) {
                layer.setColorspace(Some(&display_p3_color_space));
            } else {
                log::error!("unable to create the Display P3 color space");
            }
        }
        // Support direct-to-display rendering if the window is not transparent
        // https://developer.apple.com/documentation/metal/managing-your-game-window-for-metal-in-macos
        layer.setOpaque(!transparent);
        layer.setMaximumDrawableCount(3);
        layer.setNeedsDisplayOnBoundsChange(true);
        // UIKit sizes a view's backing layer itself; only AppKit-hosted
        // layers need to track their superlayer's bounds.
        #[cfg(target_os = "macos")]
        layer.setAutoresizingMask(
            objc2_quartz_core::CAAutoresizingMask::LayerWidthSizable
                | objc2_quartz_core::CAAutoresizingMask::LayerHeightSizable,
        );
    }

    /// Creates a new headless MetalRenderer for offscreen rendering without a window.
    ///
    /// This renderer can render scenes to images without requiring a CAMetalLayer,
    /// window, or AppKit. Use `render_scene_to_image()` to render scenes.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn new_headless(instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>) -> Result<Self> {
        let device = Self::create_device()?;
        Self::new_internal(device, None, true, instance_buffer_pool)
    }

    #[cfg(target_os = "macos")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        // Prefer low‐power integrated GPUs on Intel Mac. On Apple
        // Silicon, there is only ever one GPU, so this is equivalent to
        // `metal::Device::system_default()`.
        if let Some(device) = MTLCopyAllDevices()
            .iter()
            .min_by_key(|device| (device.isRemovable(), !device.isLowPower()))
        {
            Ok(device)
        } else {
            // For some reason `all()` can return an empty list, see https://github.com/zed-industries/zed/issues/37689
            // In that case, we fall back to the system default device.
            log::error!(
                "Unable to enumerate Metal devices; attempting to use system default device"
            );
            Self::system_default_device()
        }
    }

    #[cfg(target_os = "ios")]
    fn create_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        Self::system_default_device()
    }

    fn system_default_device() -> Result<Retained<ProtocolObject<dyn MTLDevice>>> {
        MTLCreateSystemDefaultDevice().context("accessing a compatible Metal device")
    }

    fn new_internal(
        device: Retained<ProtocolObject<dyn MTLDevice>>,
        layer: Option<Retained<CAMetalLayer>>,
        opaque: bool,
        instance_buffer_pool: Arc<Mutex<InstanceBufferPool>>,
    ) -> Result<Self> {
        #[cfg(feature = "runtime_shaders")]
        let library = {
            // The edges of strokes are drawn twice, at exactly the same depths.
            let options = objc2_metal::MTLCompileOptions::new();
            options.setPreserveInvariance(true);
            device
                .newLibraryWithSource_options_error(
                    &NSString::from_str(SHADERS_SOURCE_FILE),
                    Some(&options),
                )
                .context("building Metal library")?
        };
        #[cfg(not(feature = "runtime_shaders"))]
        let library = device
            .newLibraryWithData_error(&dispatch2::DispatchData::from_static_bytes(
                SHADERS_METALLIB,
            ))
            .context("loading Metal library")?;

        // Shared memory can be used only if CPU and GPU share the same memory space.
        // https://developer.apple.com/documentation/metal/setting-resource-storage-modes
        // iOS does not support managed resources. Its simulator may report a
        // non-unified host GPU even though resources must still use shared storage.
        let is_unified_memory = cfg!(target_os = "ios") || device.hasUnifiedMemory();
        // Only Apple GPUs can create shared-storage textures on macOS.
        // https://developer.apple.com/documentation/metal/mtlgpufamily
        let is_apple_gpu = device.supportsFamily(MTLGPUFamily::Apple1);

        let path_tiles_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "path_tiles",
            "path_tile_vertex",
            "path_tile_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let shaped_path_tiles_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "shaped_path_tiles",
            "path_tile_vertex",
            "shaped_path_tile_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let build_stroke_pipeline_states = |label: &str, middle: &str, fragment, blending| {
            anyhow::Ok(StrokePipelineStates {
                segments: build_pipeline_state(
                    &device,
                    &library,
                    &format!("stroke_segment_{label}"),
                    &format!("stroke_segment_{middle}vertex"),
                    fragment,
                    blending,
                )?,
                fans: build_pipeline_state(
                    &device,
                    &library,
                    &format!("stroke_fan_{label}"),
                    &format!("stroke_fan_{middle}vertex"),
                    fragment,
                    blending,
                )?,
            })
        };
        let stroke_opaque_middles_pipeline_states = build_stroke_pipeline_states(
            "opaque_middles",
            "middle_",
            "stroke_middle_fragment",
            None,
        )?;
        let stroke_middles_pipeline_states = build_stroke_pipeline_states(
            "middles",
            "middle_",
            "stroke_middle_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        // Without a pixel shader, so that the GPU only has the triangles to go through.
        let stroke_edge_depths_pipeline_states =
            build_stroke_pipeline_states("edge_depths", "depth_", "", Some(Blending::DEPTH_ONLY))?;
        let stroke_resets_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "stroke_resets",
            "stroke_reset_vertex",
            "",
            Some(Blending::DEPTH_ONLY),
        )?;
        let stroke_alone_edges_pipeline_states = build_stroke_pipeline_states(
            "alone_edges",
            "",
            "stroke_alone_edge_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let stroke_wide_edges_pipeline_states = build_stroke_pipeline_states(
            "wide_edges",
            "",
            "stroke_wide_edge_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let stroke_simple_opaque_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "stroke_segment_simple_opaque_edges",
            "stroke_segment_vertex",
            "stroke_simple_opaque_edge_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let stroke_simple_pipeline_states = build_stroke_pipeline_states(
            "simple_edges",
            "",
            "stroke_simple_edge_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let stroke_simple_wide_pipeline_states = build_stroke_pipeline_states(
            "simple_wide_edges",
            "",
            "stroke_simple_wide_edge_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let stroke_wide_opaque_pipeline_states = build_stroke_pipeline_states(
            "wide_opaque_edges",
            "",
            "stroke_wide_opaque_edge_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let stroke_edges_pipeline_states = build_stroke_pipeline_states(
            "edges",
            "",
            "stroke_edge_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let build_indices = |indices: Vec<u16>| {
            // SAFETY: Metal copies the given bytes, which are all of the indices.
            unsafe {
                device.newBufferWithBytes_length_options(
                    ptr::NonNull::from(indices.as_slice()).cast(),
                    mem::size_of_val(indices.as_slice()),
                    MTLResourceOptions::StorageModeShared,
                )
            }
            .context("allocating the indices of stroke triangles")
        };
        // Eight vertex indices for each segment and for each part of a fan.
        let build_stroke_indices = |corners: &[u16]| {
            build_indices(
                (0..STROKE_SEGMENTS_PER_DRAW as u16)
                    .flat_map(|piece| corners.iter().map(move |corner| piece * 8 + corner))
                    .collect(),
            )
        };
        // Four vertices across the start of each segment, and four across its end.
        let stroke_middle_indices = build_stroke_indices(&[1, 2, 5, 5, 2, 6])?;
        // Around what is covered entirely: along both sides, and across both ends.
        let stroke_edge_indices = build_stroke_indices(&[
            0, 1, 4, 4, 1, 5, 2, 3, 6, 6, 3, 7, 0, 3, 1, 1, 3, 2, 4, 5, 7, 5, 6, 7,
        ])?;
        // Without a middle or a clipped join the inner vertices coincide
        // (1 with 2, 5 with 6). Omit the two degenerate triangles.
        let stroke_narrow_indices =
            build_stroke_indices(&[0, 1, 4, 4, 1, 5, 1, 3, 5, 5, 3, 7, 0, 3, 1, 4, 5, 7])?;
        // Along both sides only, for strokes whose ends are all drawn as fans.
        let stroke_side_indices = build_stroke_indices(&[0, 1, 4, 4, 1, 5, 2, 3, 6, 6, 3, 7])?;
        // The point, two vertices on the middle's side of the edge, and two outside.
        let stroke_fan_middle_indices = build_stroke_indices(&[0, 1, 2])?;
        let stroke_fan_edge_indices = build_stroke_indices(&[1, 2, 4, 1, 4, 3])?;
        let shadows_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "shadows",
            "shadow_vertex",
            "shadow_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "quads",
            "quad_vertex",
            "quad_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let opaque_quads_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "opaque_quads",
            "opaque_quad_vertex",
            "opaque_quad_fragment",
            None,
        )?;
        let underlines_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "underlines",
            "underline_vertex",
            "underline_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let monochrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "monochrome_sprites",
            "monochrome_sprite_vertex",
            "monochrome_sprite_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let polychrome_sprites_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "polychrome_sprites",
            "polychrome_sprite_vertex",
            "polychrome_sprite_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        let surfaces_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "surfaces",
            "surface_vertex",
            "surface_fragment",
            Some(Blending::STRAIGHT_ALPHA),
        )?;
        // Blending is off so that the transparent output replaces what was drawn beneath it.
        let native_views_pipeline_state = build_pipeline_state(
            &device,
            &library,
            "native_views",
            "native_view_vertex",
            "native_view_fragment",
            None,
        )?;
        let composite_pipeline_state = |label, blending| {
            build_pipeline_state(
                &device,
                &library,
                label,
                "composite_vertex",
                "composite_fragment",
                Some(blending),
            )
        };
        let composites_pipeline_state =
            composite_pipeline_state("composites", Blending::PREMULTIPLIED_ALPHA)?;
        let [multiplied, unmultiplied] = Blending::MULTIPLY;
        let multiply_pipeline_states = [
            composite_pipeline_state("multiplied_composites", multiplied)?,
            composite_pipeline_state("unmultiplied_composites", unmultiplied)?,
        ];

        let depth_write_state =
            build_depth_stencil_state(&device, MTLCompareFunction::Greater, true)?;
        // Each leaves `STROKE_DEPTH_MARK` where it writes a depth. The edges' also clears
        // `STROKE_EDGE_MARK`, which is the bit below it.
        let stroke_middles_state = build_stroke_state(
            &device,
            MTLCompareFunction::Greater,
            true,
            MTLCompareFunction::Always,
            u32::MAX,
            MTLStencilOperation::Replace,
        )?;
        let stroke_edge_depths_state = build_stroke_state(
            &device,
            MTLCompareFunction::Greater,
            true,
            MTLCompareFunction::Always,
            u32::MAX,
            MTLStencilOperation::Replace,
        )?;
        // `STROKE_DEPTH_MARK` has no `STROKE_EDGE_MARK`, and adding one sets it.
        let stroke_edges_state = build_stroke_state(
            &device,
            MTLCompareFunction::Equal,
            false,
            MTLCompareFunction::Equal,
            STROKE_EDGE_MARK,
            MTLStencilOperation::IncrementClamp,
        )?;
        let stroke_resets_state = build_stroke_state(
            &device,
            MTLCompareFunction::Always,
            true,
            MTLCompareFunction::Equal,
            STROKE_DEPTH_MARK,
            MTLStencilOperation::Zero,
        )?;
        let depth_test_state =
            build_depth_stencil_state(&device, MTLCompareFunction::Greater, false)?;

        let command_queue = device.newCommandQueue().context("creating command queue")?;
        let supports_shared_storage = cfg!(target_os = "ios") || is_apple_gpu;
        let sprite_atlas = Rc::new(MetalAtlas::new(device.clone(), supports_shared_storage));
        let mut cache = ptr::null_mut();
        // SAFETY: The output pointer is writable and both optional attribute dictionaries are absent.
        let status = unsafe {
            CVMetalTextureCache::create(None, None, &device, None, ptr::NonNull::from(&mut cache))
        };
        anyhow::ensure!(
            status == kCVReturnSuccess,
            "creating CoreVideo Metal texture cache: status {status}"
        );
        let cache = ptr::NonNull::new(cache).context("retrieving CoreVideo Metal texture cache")?;
        // SAFETY: The successful create call transfers ownership of this non-null cache.
        let core_video_texture_cache = unsafe { CFRetained::from_raw(cache) };

        Ok(Self {
            device,
            layer,
            presents_with_transaction: false,
            is_apple_gpu,
            is_unified_memory,
            opaque,
            shows_native_views: false,
            command_queue,
            path_tiles_pipeline_state,
            shaped_path_tiles_pipeline_state,
            stroke_opaque_middles_pipeline_states,
            stroke_middles_pipeline_states,
            stroke_edge_depths_pipeline_states,
            stroke_edges_pipeline_states,
            stroke_alone_edges_pipeline_states,
            stroke_wide_edges_pipeline_states,
            stroke_simple_opaque_pipeline_state,
            stroke_simple_pipeline_states,
            stroke_simple_wide_pipeline_states,
            stroke_wide_opaque_pipeline_states,
            stroke_resets_pipeline_state,
            stroke_middle_indices,
            stroke_edge_indices,
            stroke_narrow_indices,
            stroke_side_indices,
            stroke_fan_middle_indices,
            stroke_fan_edge_indices,
            shadows_pipeline_state,
            quads_pipeline_state,
            opaque_quads_pipeline_state,
            underlines_pipeline_state,
            monochrome_sprites_pipeline_state,
            polychrome_sprites_pipeline_state,
            surfaces_pipeline_state,
            native_views_pipeline_state,
            composites_pipeline_state,
            multiply_pipeline_states,
            depth_write_state,
            stroke_edge_depths_state,
            stroke_edges_state,
            stroke_middles_state,
            stroke_resets_state,
            depth_test_state,
            depth_texture: None,
            composite_targets: CompositeTargets::default(),
            instance_buffer_pool,
            sprite_atlas,
            core_video_texture_cache,
            #[cfg(any(test, feature = "headless-renderer"))]
            headless_render_target: None,
        })
    }

    pub fn layer(&self) -> Option<&CAMetalLayer> {
        self.layer.as_deref()
    }

    pub fn layer_ptr(&self) -> *mut CAMetalLayer {
        self.layer
            .as_ref()
            .map(|layer| Retained::as_ptr(layer).cast_mut())
            .unwrap_or(ptr::null_mut())
    }

    pub fn sprite_atlas(&self) -> &Rc<MetalAtlas> {
        &self.sprite_atlas
    }

    /// Reports the device selected for this renderer. Metal drivers ship with
    /// the OS, so the system version and build identify the driver release.
    pub fn gpu_specs(&self) -> gpui::GpuSpecs {
        gpui::GpuSpecs {
            is_software_emulated: false,
            device_name: self.device.name().to_string(),
            driver_name: "Metal".into(),
            driver_info: NSProcessInfo::processInfo()
                .operatingSystemVersionString()
                .to_string(),
        }
    }

    pub fn presents_with_transaction(&self) -> bool {
        self.presents_with_transaction
    }

    pub fn set_presents_with_transaction(&mut self, presents_with_transaction: bool) {
        self.presents_with_transaction = presents_with_transaction;
        if let Some(layer) = &self.layer {
            layer.setPresentsWithTransaction(presents_with_transaction);
        }
    }

    pub fn update_drawable_size(&mut self, size: Size<DevicePixels>) {
        if let Some(layer) = &self.layer {
            layer.setDrawableSize(CGSize::new(size.width.0 as f64, size.height.0 as f64));
        }
    }

    pub fn update_transparency(&mut self, transparent: bool) {
        self.opaque = !transparent;
        if let Some(layer) = &self.layer {
            layer.setOpaque(self.opaque && !self.shows_native_views);
        }
    }

    pub fn destroy(&self) {
        // nothing to do
    }

    pub fn draw(&mut self, scene: &Scene) {
        self.draw_with_drawable(scene, None);
    }

    /// Draw into a drawable acquired in advance from this renderer's layer,
    /// or acquire one synchronously when `None` is passed.
    pub fn draw_with_drawable(
        &mut self,
        scene: &Scene,
        acquired: Option<Retained<ProtocolObject<dyn CAMetalDrawable>>>,
    ) {
        let layer = match &self.layer {
            Some(l) => l.clone(),
            None => {
                log::error!(
                    "draw() called on headless renderer - use render_scene_to_image() instead"
                );
                return;
            }
        };
        // Native views sit beneath the layer, so it can only be opaque, and
        // eligible for direct-to-display presentation, while none are showing.
        let shows_native_views = !scene.native_views.is_empty();
        if shows_native_views != self.shows_native_views {
            self.shows_native_views = shows_native_views;
            layer.setOpaque(self.opaque && !shows_native_views);
        }
        // A frame presented with the window's resize transaction first waits for
        // the frames already committed, so none drawn at an older size is
        // presented after it.
        if self.presents_with_transaction
            && let Some(flush) = self.command_queue.commandBuffer()
        {
            flush.commit();
            flush.waitUntilCompleted();
        }
        debug_assert!(
            acquired
                .as_ref()
                .is_none_or(|drawable| std::ptr::eq(&*drawable.layer(), &*layer)),
            "drawable must come from this renderer's layer"
        );
        let Some(drawable) = acquired.or_else(|| layer.nextDrawable()) else {
            log::error!(
                "failed to retrieve next drawable, drawable size: {:?}",
                layer.drawableSize()
            );
            return;
        };
        // The drawable was sized when the layer handed it out, which can be
        // before a resize the layer has since taken.
        let texture = drawable.texture();
        let viewport_size: Size<DevicePixels> = size(
            (texture.width() as i32).into(),
            (texture.height() as i32).into(),
        );

        let command_buffer = match self.render_frame(scene, &drawable.texture(), viewport_size) {
            Ok(command_buffer) => command_buffer,
            Err(error) => {
                log::error!("failed to render: {error:#}");
                return;
            }
        };

        if self.presents_with_transaction {
            command_buffer.commit();
            command_buffer.waitUntilScheduled();
            drawable.present();
        } else {
            command_buffer.presentDrawable(ProtocolObject::from_ref(&*drawable));
            command_buffer.commit();
        }
    }

    fn render_frame(
        &mut self,
        scene: &Scene,
        texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        let command_buffer = self
            .command_queue
            .commandBuffer()
            .context("creating command buffer")?;
        let mut frame = FrameEncoder {
            command_buffer: command_buffer.clone(),
            instances: InstanceBufferWriter::new(
                &self.device,
                &self.instance_buffer_pool,
                self.is_unified_memory,
            )?,
            surface_textures: Vec::new(),
        };
        let depth_texture = self.depth_texture_matching(texture)?;
        let clear_alpha = if self.opaque { 1. } else { 0. };
        let result = self.draw_scene_to_texture(
            scene,
            &mut frame,
            texture,
            &depth_texture,
            viewport_size,
            clear_alpha,
        );
        self.composite_targets.finish_frame();
        result?;

        let FrameEncoder {
            command_buffer: _,
            instances,
            surface_textures,
        } = frame;
        let instance_buffer_pool = self.instance_buffer_pool.clone();
        let atlas_frame = self.sprite_atlas.begin_frame();
        let frame_resources = Cell::new(Some((instances.finish(), surface_textures, atlas_frame)));
        let block = RcBlock::new(
            move |_: ptr::NonNull<ProtocolObject<dyn MTLCommandBuffer>>| {
                if let Some((instance_buffer, _surface_textures, atlas_frame)) =
                    frame_resources.take()
                {
                    drop(atlas_frame);
                    instance_buffer_pool.lock().release(instance_buffer);
                }
            },
        );
        // SAFETY: Metal copies the live block and invokes it once after this frame completes.
        // Its captures own the frame resources and use the pool mutex when returning the buffer.
        unsafe {
            command_buffer.addCompletedHandler(RcBlock::as_ptr(&block));
        }

        Ok(command_buffer)
    }

    /// Renders the scene to a texture and returns the pixel data as a BGRA image.
    /// This does not present the frame to screen - useful for visual testing
    /// where we want to capture what would be rendered without displaying it.
    ///
    /// Note: This requires a layer-backed renderer. For headless rendering,
    /// use `render_scene_to_image()` instead.
    #[cfg(any(test, feature = "test-support"))]
    pub fn render_to_image(&mut self, scene: &Scene) -> Result<BgraImage> {
        let layer = self
            .layer
            .clone()
            .ok_or_else(|| anyhow::anyhow!("render_to_image requires a layer-backed renderer"))?;
        let viewport_size = layer.drawableSize();
        let viewport_size: Size<DevicePixels> = size(
            (viewport_size.width.ceil() as i32).into(),
            (viewport_size.height.ceil() as i32).into(),
        );
        // Taking a drawable would cost the window one of its few drawables,
        // so render into a texture we own.
        self.render_offscreen(scene, viewport_size)
    }

    /// Renders a scene to an image without requiring a window or CAMetalLayer.
    ///
    /// This is the primary method for headless rendering. It creates an offscreen
    /// texture, renders the scene to it, and returns the pixel data as a BGRA image.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<BgraImage> {
        // Headless callers do not have a Cocoa event-loop pool to release
        // autoreleased command buffers and render-pass descriptors.
        objc2::rc::autoreleasepool(|_| self.render_offscreen(scene, size))
    }

    /// Renders a scene into a new offscreen texture of `size` and reads it
    /// back, without presenting anything.
    #[cfg(any(test, feature = "headless-renderer"))]
    fn render_offscreen(&mut self, scene: &Scene, size: Size<DevicePixels>) -> Result<BgraImage> {
        check_render_target_size(size)?;

        let texture_descriptor = MTLTextureDescriptor::new();
        // SAFETY: The dimensions are positive and this descriptor creates a 2D texture.
        unsafe {
            texture_descriptor.setWidth(size.width.0 as usize);
            texture_descriptor.setHeight(size.height.0 as usize);
        }
        texture_descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        texture_descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        // Like the atlas, only Apple GPUs can create shared textures on macOS;
        // Intel Macs cannot, even with unified memory. iOS has no managed storage.
        let uses_shared_storage = cfg!(target_os = "ios") || self.is_apple_gpu;
        texture_descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = self
            .device
            .newTextureWithDescriptor(&texture_descriptor)
            .context("allocating offscreen render target")?;

        let command_buffer = self.render_frame(scene, &target_texture, size)?;

        // Managed textures require an explicit blit synchronize before the CPU
        // can read back the rendered data. Without this, get_bytes returns
        // stale zeros.
        if !uses_shared_storage {
            let blit = command_buffer
                .blitCommandEncoder()
                .context("creating blit command encoder")?;
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }

        command_buffer.commit();
        command_buffer.waitUntilCompleted();

        read_texture_to_image(&target_texture, self.opaque)
    }

    /// Renders a scene to a reused offscreen texture without reading pixels
    /// back or blocking on GPU completion.
    ///
    /// This mirrors the CPU cost of presenting a frame to a window (scene
    /// encoding, instance buffer writes, command submission) and is used by
    /// headless benchmark rendering, where the produced pixels are never
    /// inspected.
    #[cfg(any(test, feature = "headless-renderer"))]
    pub fn render_scene(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> Result<Retained<ProtocolObject<dyn MTLCommandBuffer>>> {
        check_render_target_size(size)?;

        objc2::rc::autoreleasepool(|_| {
            let needs_new_target = self.headless_render_target.as_ref().is_none_or(|texture| {
                texture.width() != size.width.0 as usize
                    || texture.height() != size.height.0 as usize
            });
            if needs_new_target {
                let texture_descriptor = MTLTextureDescriptor::new();
                unsafe {
                    texture_descriptor.setWidth(size.width.0 as usize);
                    texture_descriptor.setHeight(size.height.0 as usize);
                }
                texture_descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
                texture_descriptor
                    .setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
                texture_descriptor.setStorageMode(MTLStorageMode::Private);
                self.headless_render_target = Some(
                    self.device
                        .newTextureWithDescriptor(&texture_descriptor)
                        .context("allocating headless render target")?,
                );
            }
            let target_texture = self
                .headless_render_target
                .clone()
                .context("retrieving headless render target")?;

            let command_buffer = self.render_frame(scene, &target_texture, size)?;

            // Commit without waiting, mirroring presentation to a real window where
            // the CPU doesn't block on the GPU.
            command_buffer.commit();
            Ok(command_buffer)
        })
    }

    /// Draws what the scene composites into textures first, then the scene itself.
    fn draw_scene_to_texture(
        &mut self,
        scene: &Scene,
        frame: &mut FrameEncoder,
        texture: &ProtocolObject<dyn MTLTexture>,
        depth_texture: &ProtocolObject<dyn MTLTexture>,
        viewport_size: Size<DevicePixels>,
        clear_alpha: f64,
    ) -> Result<()> {
        let mut composited_textures = Vec::with_capacity(scene.composites().len());
        for (index, composite) in scene.composites().iter().enumerate() {
            let (device, is_apple_gpu) = (&self.device, self.is_apple_gpu);
            let Some((size, target)) =
                self.composite_targets
                    .acquire(composite, viewport_size, |size| {
                        CompositeTarget::new(device, is_apple_gpu, size)
                    })?
            else {
                composited_textures.push(None);
                continue;
            };
            self.draw_scene_to_texture(
                scene.composited_scene(index),
                frame,
                &target.color,
                &target.depth,
                size,
                0.,
            )?;
            composited_textures.push(Some(target.color));
        }

        let instance_bindings =
            &write_instances(scene, &mut frame.instances).with_context(|| {
                format!(
                    "writing instance data: {} paths, {} shadows, {} quads, {} underlines, {} mono, {} poly, {} surfaces, {} composites",
                    scene.paths.len(),
                    scene.shadows.len(),
                    scene.quads.len(),
                    scene.underlines.len(),
                    scene.monochrome_sprites.len(),
                    scene.polychrome_sprites.len(),
                    scene.surfaces.len(),
                    scene.composites().len(),
                )
            })?;
        let depth_scale = quad_depth_scale(scene.quads.len());
        let start_pass = |renderer: &Self, clear_alpha, quad_cursor: u32| {
            let encoder = new_command_encoder_for_texture(
                &frame.command_buffer,
                texture,
                depth_texture,
                viewport_size,
                depth_scale,
                clear_alpha,
            )?;
            encoder.setStencilReferenceValue(STROKE_DEPTH_MARK);
            // A fresh depth attachment needs the opaque prepass for quads still
            // above us. Replaying earlier quads would cover finished strokes.
            renderer.draw_opaque_quads(
                quad_cursor as usize..scene.quads.len(),
                instance_bindings,
                &encoder,
            );
            encoder.setDepthStencilState(Some(&renderer.depth_test_state));
            Ok::<_, anyhow::Error>(encoder)
        };
        let mut command_encoder = start_pass(self, Some(clear_alpha), 0)?;

        // Smaller passes help with wide translucent strokes. Count their
        // pieces twice, keeping the same 32-pass ceiling on large drawings.
        let weight = |group: &StrokeGroup| {
            let pieces = group.points.len() + group.joints.len();
            if group.wide_uncut && group.kind == StrokeGroupKind::Translucent {
                2 * pieces
            } else {
                pieces
            }
        };
        let pieces = instance_bindings
            .stroke_groups
            .iter()
            .map(weight)
            .sum::<usize>();
        let pieces_per_pass = pieces.div_ceil(32).max(24 * 1024);
        let mut stroke_pieces = 0;
        let mut quad_cursor: u32 = 0;
        let mut path_tile_cursor = 0;
        let mut stroke_groups = instance_bindings.stroke_groups.iter().peekable();
        for batch in scene.batches() {
            // Quad shaders assign each quad its own depth, and stroke shaders each stroke.
            // In every other batch type, the depth is fixed to the position of the quad cursor.
            let (znear, zfar) = if matches!(
                &batch,
                PrimitiveBatch::Quads(_) | PrimitiveBatch::Strokes(_)
            ) {
                (0.0, 1.0)
            } else {
                let depth = quad_depth(quad_cursor, depth_scale) as f64;
                (depth, depth)
            };
            command_encoder.setViewport(MTLViewport {
                originX: 0.0,
                originY: 0.0,
                width: i32::from(viewport_size.width) as f64,
                height: i32::from(viewport_size.height) as f64,
                znear,
                zfar,
            });

            match batch {
                PrimitiveBatch::Shadows(range) => {
                    self.draw_shadows(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::Quads(range) => {
                    quad_cursor += range.len() as u32;
                    self.draw_quads(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::Paths(range) => {
                    let tiles_start = path_tile_cursor;
                    let paths = &scene.paths[range];
                    path_tile_cursor += paths.iter().map(PaintedPath::tile_count).sum::<usize>();
                    let pipeline_state = if paths.iter().any(PaintedPath::is_shaped) {
                        &self.shaped_path_tiles_pipeline_state
                    } else {
                        &self.path_tiles_pipeline_state
                    };
                    self.draw_path_tiles(
                        tiles_start..path_tile_cursor,
                        pipeline_state,
                        instance_bindings,
                        &command_encoder,
                    )
                }
                PrimitiveBatch::Strokes(range) => {
                    while let Some(group) =
                        stroke_groups.next_if(|group| group.strokes.start < range.end)
                    {
                        // Large stroke meshes can exhaust the space an Apple GPU has for
                        // binned triangles on its first frame. Bound the work in each pass,
                        // keeping all depth and stencil operations of a group together.
                        if self.is_apple_gpu && stroke_pieces >= pieces_per_pass {
                            command_encoder.endEncoding();
                            command_encoder = start_pass(self, None, quad_cursor)?;
                            stroke_pieces = 0;
                        }
                        stroke_pieces += weight(group);
                        self.draw_strokes(
                            group,
                            instance_bindings,
                            viewport_size,
                            &command_encoder,
                        );
                    }
                }
                PrimitiveBatch::Underlines(range) => {
                    self.draw_underlines(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::MonochromeSprites { texture_id, range } => self
                    .draw_monochrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        &command_encoder,
                    ),
                PrimitiveBatch::PolychromeSprites { texture_id, range } => self
                    .draw_polychrome_sprites(
                        texture_id,
                        range,
                        instance_bindings,
                        &command_encoder,
                    ),
                PrimitiveBatch::Surfaces(range) => {
                    if let Err(error) = self.draw_surfaces(
                        &scene.surfaces[range.clone()],
                        range.start,
                        instance_bindings,
                        &command_encoder,
                        &mut frame.surface_textures,
                    ) {
                        command_encoder.endEncoding();
                        return Err(error);
                    }
                }
                PrimitiveBatch::NativeViews(range) => {
                    self.draw_native_views(range, instance_bindings, &command_encoder)
                }
                PrimitiveBatch::Composites(range) => self.draw_composites(
                    &scene.composites()[range.clone()],
                    &composited_textures[range.clone()],
                    range.start,
                    instance_bindings,
                    &command_encoder,
                ),
                PrimitiveBatch::SubpixelSprites { .. } => unreachable!(),
            }
        }

        command_encoder.endEncoding();

        Ok(())
    }

    fn depth_texture_matching(
        &mut self,
        target: &ProtocolObject<dyn MTLTexture>,
    ) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
        if let Some(depth_texture) = &self.depth_texture
            && depth_texture.width() == target.width()
            && depth_texture.height() == target.height()
        {
            return Ok(depth_texture.clone());
        }
        let depth_texture = new_depth_texture(
            &self.device,
            self.is_apple_gpu,
            target.width(),
            target.height(),
        )?;
        self.depth_texture = Some(depth_texture.clone());
        Ok(depth_texture)
    }

    fn draw_opaque_quads(
        &self,
        quads: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if quads.is_empty() {
            return;
        }
        // The vertex shader walks backward from the last quad, preserving
        // the original indices and depths even when drawing only a suffix.
        let quad_count_value = quads.end as u32;

        command_encoder.setRenderPipelineState(&self.opaque_quads_pipeline_state);
        command_encoder.setDepthStencilState(Some(&self.depth_write_state));
        // SAFETY: The scene's quads and the copied count match the shader layouts and slots.
        // Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&quad_count_value).cast(),
                mem::size_of_val(&quad_count_value),
                QuadInputIndex::QuadCount as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                quads.len(),
                0,
            );
        }
    }

    fn draw_native_views(
        &self,
        native_views: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if native_views.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.native_views_pipeline_state);
        // SAFETY: The SurfaceBounds instances match the shader layout and slot.
        // Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.native_views.buffer),
                instance_bindings.native_views.offset,
                SurfaceInputIndex::Surfaces as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                native_views.len(),
                native_views.start,
            );
        }
    }

    fn draw_composites(
        &self,
        composites: &[PaintComposite],
        textures: &[Option<Retained<ProtocolObject<dyn MTLTexture>>>],
        first_composite: usize,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        // SAFETY: The composite instances match the shader layout and slots.
        // Metal retains the buffer, and writer.finish publishes its writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.composites.buffer),
                instance_bindings.composites.offset,
                CompositeInputIndex::Composites as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.composites.buffer),
                instance_bindings.composites.offset,
                CompositeInputIndex::Composites as usize,
            );
        }
        for (index, (composite, texture)) in composites.iter().zip(textures).enumerate() {
            // Nothing of it is visible.
            let Some(texture) = texture else {
                continue;
            };
            let pipeline_states = match composite.blend_mode {
                BlendMode::Normal => slice::from_ref(&self.composites_pipeline_state),
                BlendMode::Multiply => &self.multiply_pipeline_states,
            };
            // SAFETY: The texture matches the shader slot, and Metal retains it.
            unsafe {
                command_encoder.setFragmentTexture_atIndex(
                    Some(texture),
                    CompositeInputIndex::Texture as usize,
                );
            }
            for pipeline_state in pipeline_states {
                command_encoder.setRenderPipelineState(pipeline_state);
                // SAFETY: This draws one instance within the uploaded scene's composite range.
                unsafe {
                    command_encoder
                        .drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                            MTLPrimitiveType::TriangleStrip,
                            0,
                            4,
                            1,
                            first_composite + index,
                        );
                }
            }
        }
    }

    fn draw_path_tiles(
        &self,
        tiles: Range<usize>,
        pipeline_state: &ProtocolObject<dyn MTLRenderPipelineState>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if tiles.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(pipeline_state);
        // SAFETY: The scene's tile range and its curves and paints match the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.path_tiles.buffer),
                instance_bindings.path_tiles.offset,
                PathTileInputIndex::Tiles as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.path_paints.buffer),
                instance_bindings.path_paints.offset,
                PathTileInputIndex::Paints as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_tiles.buffer),
                instance_bindings.path_tiles.offset,
                PathTileInputIndex::Tiles as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_curves.buffer),
                instance_bindings.path_curves.offset,
                PathTileInputIndex::Curves as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.path_paints.buffer),
                instance_bindings.path_paints.offset,
                PathTileInputIndex::Paints as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                tiles.len(),
                tiles.start,
            );
        }
    }

    fn draw_strokes(
        &self,
        group: &StrokeGroup,
        instance_bindings: &InstanceBindings,
        viewport_size: Size<DevicePixels>,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        // The depths are set back for all that follows, even if none of this group is in sight.
        if !group.resets.is_empty() {
            command_encoder.setRenderPipelineState(&self.stroke_resets_pipeline_state);
            command_encoder.setDepthStencilState(Some(&self.stroke_resets_state));
            // SAFETY: The uploaded bounds hold the group's range of them, and match the shader
            // layout and slot. Metal retains the buffer, and writer.finish publishes its writes.
            unsafe {
                command_encoder.setVertexBuffer_offset_atIndex(
                    Some(&instance_bindings.stroke_resets.buffer),
                    instance_bindings.stroke_resets.offset,
                    StrokeInputIndex::Resets as usize,
                );
                command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    group.resets.len(),
                    group.resets.start,
                );
            }
            command_encoder.setDepthStencilState(Some(&self.depth_test_state));
        }
        let Some([x, y, width, height]) = group.scissor(viewport_size) else {
            return;
        };
        if group.points.is_empty() {
            return;
        }
        // SAFETY: The group's point range and the paints match the uploaded shader layouts and
        // slots. Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.stroke_points.buffer),
                instance_bindings.stroke_points.offset,
                StrokeInputIndex::Points as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.stroke_paints.buffer),
                instance_bindings.stroke_paints.offset,
                StrokeInputIndex::Paints as usize,
            );
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.stroke_joints.buffer),
                instance_bindings.stroke_joints.offset,
                StrokeInputIndex::Joints as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.stroke_points.buffer),
                instance_bindings.stroke_points.offset,
                StrokeInputIndex::Points as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.stroke_paints.buffer),
                instance_bindings.stroke_paints.offset,
                StrokeInputIndex::Paints as usize,
            );
        }
        command_encoder.setScissorRect(MTLScissorRect {
            x: x as usize,
            y: y as usize,
            width: width as usize,
            height: height as usize,
        });
        // See `StrokeGroupKind` for what these do.
        let (test, write) = (&self.depth_test_state, &self.stroke_middles_state);
        let middles = (&group.middles, &group.middle_joints);
        let edges = (&group.points, &group.joints);
        let steps = match group.kind {
            StrokeGroupKind::Opaque => [
                Some((
                    &self.stroke_opaque_middles_pipeline_states,
                    write,
                    StrokePart::Middles,
                    middles,
                )),
                Some((
                    if group.wide_uncut {
                        &self.stroke_wide_opaque_pipeline_states
                    } else {
                        &self.stroke_edges_pipeline_states
                    },
                    test,
                    StrokePart::Edges,
                    edges,
                )),
                None,
            ],
            StrokeGroupKind::Translucent => [
                Some((
                    &self.stroke_middles_pipeline_states,
                    write,
                    StrokePart::Middles,
                    middles,
                )),
                Some((
                    &self.stroke_edge_depths_pipeline_states,
                    &self.stroke_edge_depths_state,
                    StrokePart::Sides,
                    edges,
                )),
                Some((
                    match (group.simple_edges, group.wide_uncut) {
                        (true, true) => &self.stroke_simple_wide_pipeline_states,
                        (true, false) => &self.stroke_simple_pipeline_states,
                        (false, true) => &self.stroke_wide_edges_pipeline_states,
                        (false, false) => &self.stroke_alone_edges_pipeline_states,
                    },
                    &self.stroke_edges_state,
                    StrokePart::Sides,
                    edges,
                )),
            ],
            StrokeGroupKind::Blended => [
                Some((
                    &self.stroke_middles_pipeline_states,
                    test,
                    StrokePart::Middles,
                    middles,
                )),
                Some((
                    &self.stroke_edges_pipeline_states,
                    test,
                    StrokePart::Edges,
                    edges,
                )),
                None,
            ],
        };
        for (pipeline_states, depth_state, part, (points, joints)) in steps.into_iter().flatten() {
            // Simple opaque strokes have neither middle triangles nor fans.
            let narrow = matches!(part, StrokePart::Edges)
                && group.kind == StrokeGroupKind::Opaque
                && group.simple_edges
                && group.middles.is_empty();
            let (indices, index_count, fan_indices, fan_index_count) = match part {
                StrokePart::Middles => (
                    &self.stroke_middle_indices,
                    6,
                    &self.stroke_fan_middle_indices,
                    3,
                ),
                StrokePart::Edges if narrow => (
                    &self.stroke_narrow_indices,
                    18,
                    &self.stroke_fan_edge_indices,
                    6,
                ),
                StrokePart::Edges => (
                    &self.stroke_edge_indices,
                    24,
                    &self.stroke_fan_edge_indices,
                    6,
                ),
                StrokePart::Sides => (
                    &self.stroke_side_indices,
                    12,
                    &self.stroke_fan_edge_indices,
                    6,
                ),
            };
            if !points.is_empty() || !joints.is_empty() {
                command_encoder.setDepthStencilState(Some(depth_state));
            }
            // Both are cheaper as indexed triangles than as instances. The shaders take the
            // segment or the part of a fan, and the corner, from the vertex index.
            let segments = if narrow {
                &self.stroke_simple_opaque_pipeline_state
            } else {
                &pipeline_states.segments
            };
            let draws = [
                (segments, indices, index_count, points),
                (&pipeline_states.fans, fan_indices, fan_index_count, joints),
            ];
            for (pipeline_state, indices, index_count, pieces) in draws {
                if pieces.is_empty() {
                    continue;
                }
                command_encoder.setRenderPipelineState(pipeline_state);
                let mut start = pieces.start;
                while start < pieces.end {
                    let count = (pieces.end - start).min(STROKE_SEGMENTS_PER_DRAW);
                    // SAFETY: The buffers bound above hold every point in the range and one
                    // after it, and every part of a fan in the range, each of a point in them.
                    // The index buffer holds `index_count` indices for each of
                    // `STROKE_SEGMENTS_PER_DRAW` pieces.
                    unsafe {
                        command_encoder.drawIndexedPrimitives_indexCount_indexType_indexBuffer_indexBufferOffset_instanceCount_baseVertex_baseInstance(
                            MTLPrimitiveType::Triangle,
                            count * index_count,
                            MTLIndexType::UInt16,
                            indices,
                            0,
                            1,
                            (start * 8) as isize,
                            0,
                        );
                    }
                    start += count;
                }
            }
        }
        command_encoder.setDepthStencilState(Some(&self.depth_test_state));
        command_encoder.setScissorRect(MTLScissorRect {
            x: 0,
            y: 0,
            width: viewport_size.width.0.max(0) as usize,
            height: viewport_size.height.0.max(0) as usize,
        });
    }

    fn draw_shadows(
        &self,
        shadows: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if shadows.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.shadows_pipeline_state);
        // SAFETY: The scene's shadow range matches the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.shadows.buffer),
                instance_bindings.shadows.offset,
                ShadowInputIndex::Shadows as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.shadows.buffer),
                instance_bindings.shadows.offset,
                ShadowInputIndex::Shadows as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                shadows.len(),
                shadows.start,
            );
        }
    }

    fn draw_quads(
        &self,
        quads: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if quads.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.quads_pipeline_state);
        // SAFETY: The scene's quad range matches the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.quads.buffer),
                instance_bindings.quads.offset,
                QuadInputIndex::Quads as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                quads.len(),
                quads.start,
            );
        }
    }

    fn draw_underlines(
        &self,
        underlines: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if underlines.is_empty() {
            return;
        }

        command_encoder.setRenderPipelineState(&self.underlines_pipeline_state);
        // SAFETY: The scene's underline range matches the uploaded shader layouts and slots.
        // Metal retains the buffers, and writer.finish publishes their writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.underlines.buffer),
                instance_bindings.underlines.offset,
                UnderlineInputIndex::Underlines as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.underlines.buffer),
                instance_bindings.underlines.offset,
                UnderlineInputIndex::Underlines as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                underlines.len(),
                underlines.start,
            );
        }
    }

    fn draw_monochrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if sprites.is_empty() {
            return;
        }

        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.setRenderPipelineState(&self.monochrome_sprites_pipeline_state);
        // SAFETY: The scene's sprite range and copied sizes match the shader layouts and slots.
        // Metal retains the buffers and texture, and writer.finish publishes the instance writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.monochrome_sprites.buffer),
                instance_bindings.monochrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&texture_size).cast(),
                mem::size_of_val(&texture_size),
                SpriteInputIndex::AtlasTextureSize as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.monochrome_sprites.buffer),
                instance_bindings.monochrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setFragmentTexture_atIndex(
                Some(&texture),
                SpriteInputIndex::AtlasTexture as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                sprites.len(),
                sprites.start,
            );
        }
    }

    fn draw_polychrome_sprites(
        &self,
        texture_id: AtlasTextureId,
        sprites: Range<usize>,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
    ) {
        if sprites.is_empty() {
            return;
        }

        let Some(texture) = self.sprite_atlas.metal_texture(texture_id) else {
            return;
        };
        let texture_size = size(
            DevicePixels(texture.width() as i32),
            DevicePixels(texture.height() as i32),
        );
        command_encoder.setRenderPipelineState(&self.polychrome_sprites_pipeline_state);
        // SAFETY: The scene's sprite range and copied sizes match the shader layouts and slots.
        // Metal retains the buffers and texture, and writer.finish publishes the instance writes.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.polychrome_sprites.buffer),
                instance_bindings.polychrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setVertexBytes_length_atIndex(
                ptr::NonNull::from(&texture_size).cast(),
                mem::size_of_val(&texture_size),
                SpriteInputIndex::AtlasTextureSize as usize,
            );
            command_encoder.setFragmentBuffer_offset_atIndex(
                Some(&instance_bindings.polychrome_sprites.buffer),
                instance_bindings.polychrome_sprites.offset,
                SpriteInputIndex::Sprites as usize,
            );
            command_encoder.setFragmentTexture_atIndex(
                Some(&texture),
                SpriteInputIndex::AtlasTexture as usize,
            );
            command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                MTLPrimitiveType::TriangleStrip,
                0,
                4,
                sprites.len(),
                sprites.start,
            );
        }
    }

    fn draw_surfaces(
        &mut self,
        surfaces: &[PaintSurface],
        first_surface: usize,
        instance_bindings: &InstanceBindings,
        command_encoder: &ProtocolObject<dyn MTLRenderCommandEncoder>,
        surface_textures: &mut Vec<CFRetained<CVMetalTexture>>,
    ) -> Result<()> {
        if surfaces.is_empty() {
            return Ok(());
        }

        command_encoder.setRenderPipelineState(&self.surfaces_pipeline_state);
        // SAFETY: The SurfaceBounds instances match the shader layout and slot.
        // Metal retains the buffers, and writer.finish publishes CPU writes before submission.
        unsafe {
            command_encoder.setVertexBuffer_offset_atIndex(
                Some(&instance_bindings.surfaces.buffer),
                instance_bindings.surfaces.offset,
                SurfaceInputIndex::Surfaces as usize,
            );
        }

        for (index, surface) in surfaces.iter().enumerate() {
            let image_buffer = &surface.image_buffer;
            let texture_size = size(
                DevicePixels::from(CVPixelBufferGetWidth(image_buffer) as i32),
                DevicePixels::from(CVPixelBufferGetHeight(image_buffer) as i32),
            );

            let pixel_format = CVPixelBufferGetPixelFormatType(image_buffer);
            anyhow::ensure!(
                pixel_format == kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                "unsupported surface pixel format: {pixel_format:#x}"
            );

            let plane_texture = |plane, format| -> Result<CFRetained<CVMetalTexture>> {
                let width = CVPixelBufferGetWidthOfPlane(image_buffer, plane);
                let height = CVPixelBufferGetHeightOfPlane(image_buffer, plane);
                let mut texture = ptr::null_mut();
                // SAFETY: The buffer has two planes matching these formats and dimensions, and the output pointer is writable.
                let status = unsafe {
                    CVMetalTextureCache::create_texture_from_image(
                        None,
                        &self.core_video_texture_cache,
                        image_buffer,
                        None,
                        format,
                        width,
                        height,
                        plane,
                        ptr::NonNull::from(&mut texture),
                    )
                };
                anyhow::ensure!(
                    status == kCVReturnSuccess,
                    "creating CoreVideo Metal texture for plane {plane}: status {status}"
                );
                let texture =
                    ptr::NonNull::new(texture).context("retrieving CoreVideo Metal texture")?;
                // SAFETY: The successful create call transfers ownership of this non-null texture.
                Ok(unsafe { CFRetained::from_raw(texture) })
            };
            let y_texture = plane_texture(0, MTLPixelFormat::R8Unorm)?;
            let cb_cr_texture = plane_texture(1, MTLPixelFormat::RG8Unorm)?;
            let y_metal_texture =
                CVMetalTextureGetTexture(&y_texture).context("retrieving luma Metal texture")?;
            let cb_cr_metal_texture = CVMetalTextureGetTexture(&cb_cr_texture)
                .context("retrieving chroma Metal texture")?;

            // SAFETY: The size is copied from a live value, and both planes match their shader texture slots.
            // The frame completion handler retains the CoreVideo wrappers until GPU reads finish.
            unsafe {
                command_encoder.setVertexBytes_length_atIndex(
                    ptr::NonNull::from(&texture_size).cast(),
                    mem::size_of_val(&texture_size),
                    SurfaceInputIndex::TextureSize as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&y_metal_texture),
                    SurfaceInputIndex::YTexture as usize,
                );
                command_encoder.setFragmentTexture_atIndex(
                    Some(&cb_cr_metal_texture),
                    SurfaceInputIndex::CbCrTexture as usize,
                );
            }
            surface_textures.extend([y_texture, cb_cr_texture]);

            // SAFETY: This draws one instance within the uploaded scene's surface range.
            unsafe {
                command_encoder.drawPrimitives_vertexStart_vertexCount_instanceCount_baseInstance(
                    MTLPrimitiveType::TriangleStrip,
                    0,
                    4,
                    1,
                    first_surface + index,
                );
            }
        }
        Ok(())
    }
}

impl CompositeTarget {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        is_apple_gpu: bool,
        size: Size<DevicePixels>,
    ) -> Result<Self> {
        let (width, height) = (size.width.0 as usize, size.height.0 as usize);
        let descriptor = MTLTextureDescriptor::new();
        // SAFETY: `CompositeTargets` keeps the size positive, and no larger than the frame's, which
        // is within the device's limit. The limit is a multiple of what the size is rounded to.
        unsafe {
            descriptor.setWidth(width);
            descriptor.setHeight(height);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setUsage(MTLTextureUsage::RenderTarget | MTLTextureUsage::ShaderRead);
        descriptor.setStorageMode(MTLStorageMode::Private);
        Ok(Self {
            color: device
                .newTextureWithDescriptor(&descriptor)
                .context("allocating composite texture")?,
            depth: new_depth_texture(device, is_apple_gpu, width, height)?,
        })
    }
}

/// Creates a depth texture for a render target of the given size, which the device supports.
fn new_depth_texture(
    device: &ProtocolObject<dyn MTLDevice>,
    is_apple_gpu: bool,
    width: usize,
    height: usize,
) -> Result<Retained<ProtocolObject<dyn MTLTexture>>> {
    let descriptor = MTLTextureDescriptor::new();
    // SAFETY: The size is that of a render target, which the device supports.
    unsafe {
        descriptor.setWidth(width);
        descriptor.setHeight(height);
    }
    // The stencil tells which pixels an edge of a stroke was drawn in already.
    descriptor.setPixelFormat(MTLPixelFormat::Depth32Float_Stencil8);
    descriptor.setUsage(MTLTextureUsage::RenderTarget);
    // The depth buffer never leaves its render pass, so Apple GPUs can keep
    // it in tile memory without allocating any backing store.
    descriptor.setStorageMode(if is_apple_gpu {
        MTLStorageMode::Memoryless
    } else {
        MTLStorageMode::Private
    });
    device
        .newTextureWithDescriptor(&descriptor)
        .context("allocating depth texture")
}

fn new_command_encoder_for_texture(
    command_buffer: &ProtocolObject<dyn MTLCommandBuffer>,
    texture: &ProtocolObject<dyn MTLTexture>,
    depth_texture: &ProtocolObject<dyn MTLTexture>,
    viewport_size: Size<DevicePixels>,
    depth_scale: f32,
    clear_alpha: Option<f64>,
) -> Result<Retained<ProtocolObject<dyn MTLRenderCommandEncoder>>> {
    let render_pass_descriptor = MTLRenderPassDescriptor::new();
    // SAFETY: Index zero is within the render pass's color attachment array.
    let color_attachment = unsafe {
        render_pass_descriptor
            .colorAttachments()
            .objectAtIndexedSubscript(0)
    };
    color_attachment.setTexture(Some(texture));
    color_attachment.setStoreAction(MTLStoreAction::Store);
    if let Some(alpha) = clear_alpha {
        color_attachment.setLoadAction(MTLLoadAction::Clear);
        color_attachment.setClearColor(MTLClearColor {
            red: 0.,
            green: 0.,
            blue: 0.,
            alpha,
        });
    } else {
        color_attachment.setLoadAction(MTLLoadAction::Load);
    }

    let depth_attachment = render_pass_descriptor.depthAttachment();
    depth_attachment.setTexture(Some(depth_texture));
    depth_attachment.setLoadAction(MTLLoadAction::Clear);
    depth_attachment.setClearDepth(0.0);
    // The depth buffer is only needed within this pass.
    depth_attachment.setStoreAction(MTLStoreAction::DontCare);
    let stencil_attachment = render_pass_descriptor.stencilAttachment();
    stencil_attachment.setTexture(Some(depth_texture));
    stencil_attachment.setLoadAction(MTLLoadAction::Clear);
    stencil_attachment.setClearStencil(0);
    stencil_attachment.setStoreAction(MTLStoreAction::DontCare);

    let command_encoder = command_buffer
        .renderCommandEncoderWithDescriptor(&render_pass_descriptor)
        .context("creating render command encoder")?;
    command_encoder.setViewport(MTLViewport {
        originX: 0.0,
        originY: 0.0,
        width: i32::from(viewport_size.width) as f64,
        height: i32::from(viewport_size.height) as f64,
        znear: 0.0,
        zfar: 1.0,
    });
    // SAFETY: Metal copies both values, which match every vertex shader's
    // `GlobalInputIndex_ViewportSize` and `GlobalInputIndex_DepthScale` arguments.
    unsafe {
        command_encoder.setVertexBytes_length_atIndex(
            ptr::NonNull::from(&viewport_size).cast(),
            mem::size_of_val(&viewport_size),
            GlobalInputIndex::ViewportSize as usize,
        );
        command_encoder.setVertexBytes_length_atIndex(
            ptr::NonNull::from(&depth_scale).cast(),
            mem::size_of_val(&depth_scale),
            GlobalInputIndex::DepthScale as usize,
        );
    }
    Ok(command_encoder)
}

#[cfg(any(test, feature = "headless-renderer"))]
fn read_texture_to_image(
    texture: &ProtocolObject<dyn MTLTexture>,
    opaque: bool,
) -> Result<BgraImage> {
    let width = texture.width() as u32;
    let height = texture.height() as u32;
    let bytes_per_row = width as usize * 4;
    let mut pixels = vec![0u8; height as usize * bytes_per_row];

    let region = MTLRegion {
        origin: MTLOrigin { x: 0, y: 0, z: 0 },
        size: MTLSize {
            width: width as usize,
            height: height as usize,
            depth: 1,
        },
    };
    unsafe {
        texture.getBytes_bytesPerRow_fromRegion_mipmapLevel(
            ptr::NonNull::from(pixels.as_mut_slice()).cast(),
            bytes_per_row,
            region,
            0,
        );
    }

    if opaque {
        BgraImage::from_bgra(width, height, pixels)
    } else {
        BgraImage::from_premultiplied_bgra(width, height, pixels)
    }
}

/// How a pipeline mixes its output with what was drawn before it.
#[derive(Clone, Copy)]
struct Blending {
    source_color: MTLBlendFactor,
    destination_color: MTLBlendFactor,
    write_mask: MTLColorWriteMask,
}

impl Blending {
    const STRAIGHT_ALPHA: Self = Self {
        source_color: MTLBlendFactor::SourceAlpha,
        destination_color: MTLBlendFactor::OneMinusSourceAlpha,
        write_mask: MTLColorWriteMask::All,
    };
    /// Leaves the colors alone.
    const DEPTH_ONLY: Self = Self {
        source_color: MTLBlendFactor::Zero,
        destination_color: MTLBlendFactor::One,
        write_mask: MTLColorWriteMask::empty(),
    };
    const PREMULTIPLIED_ALPHA: Self = Self {
        source_color: MTLBlendFactor::One,
        destination_color: MTLBlendFactor::OneMinusSourceAlpha,
        write_mask: MTLColorWriteMask::All,
    };
    /// Multiplying `source` with `destination`, both premultiplied, gives
    ///
    /// ```text
    /// source * destination
    ///     + destination * (1 - source.a)
    ///     + source * (1 - destination.a)
    /// ```
    ///
    /// The first pipeline adds up the first two terms. It leaves the alpha alone, because the
    /// second one needs it to add the last term. That one has no effect on an opaque destination.
    const MULTIPLY: [Self; 2] = [
        Self {
            source_color: MTLBlendFactor::DestinationColor,
            destination_color: MTLBlendFactor::OneMinusSourceAlpha,
            write_mask: MTLColorWriteMask::from_bits_retain(
                MTLColorWriteMask::All.bits() & !MTLColorWriteMask::Alpha.bits(),
            ),
        },
        Self {
            source_color: MTLBlendFactor::OneMinusDestinationAlpha,
            destination_color: MTLBlendFactor::One,
            write_mask: MTLColorWriteMask::All,
        },
    ];
}

fn build_pipeline_state(
    device: &ProtocolObject<dyn MTLDevice>,
    library: &ProtocolObject<dyn MTLLibrary>,
    label: &str,
    vertex_fn_name: &str,
    fragment_fn_name: &str,
    blending: Option<Blending>,
) -> Result<Retained<ProtocolObject<dyn MTLRenderPipelineState>>> {
    let vertex_fn = library
        .newFunctionWithName(&NSString::from_str(vertex_fn_name))
        .with_context(|| format!("locating vertex function {vertex_fn_name}"))?;
    let descriptor = MTLRenderPipelineDescriptor::new();
    descriptor.setLabel(Some(&NSString::from_str(label)));
    descriptor.setVertexFunction(Some(vertex_fn.as_ref()));
    // Without a pixel shader, only depths are drawn.
    if !fragment_fn_name.is_empty() {
        let fragment_fn = library
            .newFunctionWithName(&NSString::from_str(fragment_fn_name))
            .with_context(|| format!("locating fragment function {fragment_fn_name}"))?;
        descriptor.setFragmentFunction(Some(fragment_fn.as_ref()));
    }
    // SAFETY: Index zero is within the pipeline's color attachment array.
    let color_attachment = unsafe { descriptor.colorAttachments().objectAtIndexedSubscript(0) };
    color_attachment.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
    color_attachment.setBlendingEnabled(blending.is_some());
    if let Some(blending) = blending {
        color_attachment.setRgbBlendOperation(MTLBlendOperation::Add);
        color_attachment.setAlphaBlendOperation(MTLBlendOperation::Add);
        color_attachment.setSourceRGBBlendFactor(blending.source_color);
        color_attachment.setSourceAlphaBlendFactor(MTLBlendFactor::One);
        color_attachment.setDestinationRGBBlendFactor(blending.destination_color);
        color_attachment.setDestinationAlphaBlendFactor(MTLBlendFactor::OneMinusSourceAlpha);
        color_attachment.setWriteMask(blending.write_mask);
    }
    descriptor.setDepthAttachmentPixelFormat(MTLPixelFormat::Depth32Float_Stencil8);
    descriptor.setStencilAttachmentPixelFormat(MTLPixelFormat::Depth32Float_Stencil8);

    device
        .newRenderPipelineStateWithDescriptor_error(&descriptor)
        .with_context(|| format!("creating {label} render pipeline"))
}

/// The same shaders for the segments of strokes, and for the fans at their caps and joins.
struct StrokePipelineStates {
    segments: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
    fans: Retained<ProtocolObject<dyn MTLRenderPipelineState>>,
}

/// Which triangles of the segments and fans of strokes are drawn.
#[derive(Clone, Copy)]
enum StrokePart {
    /// What the strokes cover entirely.
    Middles,
    /// What they cover in part.
    Edges,
    /// The same without the ends of segments, for strokes whose ends are all drawn as fans:
    /// see [`gpui::StrokePoint::FANNED`].
    Sides,
}

/// The bit of the stencil that tells in which pixels an edge of a stroke was drawn already: see
/// [`StrokeGroupKind::Translucent`].
const STROKE_EDGE_MARK: u32 = 1;

/// The bit of the stencil that tells in which pixels a stroke wrote a depth, and the reference
/// value that every stroke is drawn with: see [`StrokeGroup::resets`].
const STROKE_DEPTH_MARK: u32 = 2;

/// For strokes: tests and writes depth like [`build_depth_stencil_state`], and only draws where
/// the bits of the stencil that are in `stencil_bits` compare to those of [`STROKE_DEPTH_MARK`]
/// as given. `operation` is what happens to the stencil where something is drawn.
fn build_stroke_state(
    device: &ProtocolObject<dyn MTLDevice>,
    compare: MTLCompareFunction,
    write_depth: bool,
    stencil_compare: MTLCompareFunction,
    stencil_bits: u32,
    operation: MTLStencilOperation,
) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
    let stencil = MTLStencilDescriptor::new();
    stencil.setStencilCompareFunction(stencil_compare);
    stencil.setReadMask(stencil_bits);
    stencil.setDepthStencilPassOperation(operation);
    let descriptor = MTLDepthStencilDescriptor::new();
    descriptor.setDepthCompareFunction(compare);
    descriptor.setDepthWriteEnabled(write_depth);
    descriptor.setFrontFaceStencil(Some(&stencil));
    descriptor.setBackFaceStencil(Some(&stencil));
    device
        .newDepthStencilStateWithDescriptor(&descriptor)
        .context("creating depth stencil state")
}

fn build_depth_stencil_state(
    device: &ProtocolObject<dyn MTLDevice>,
    compare: MTLCompareFunction,
    write_depth: bool,
) -> Result<Retained<ProtocolObject<dyn MTLDepthStencilState>>> {
    let descriptor = MTLDepthStencilDescriptor::new();
    descriptor.setDepthCompareFunction(compare);
    descriptor.setDepthWriteEnabled(write_depth);
    device
        .newDepthStencilStateWithDescriptor(&descriptor)
        .context("creating depth stencil state")
}

#[derive(Clone)]
struct InstanceBinding {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    offset: usize,
}

struct InstanceBindings {
    quads: InstanceBinding,
    path_tiles: InstanceBinding,
    path_curves: InstanceBinding,
    path_paints: InstanceBinding,
    stroke_points: InstanceBinding,
    stroke_paints: InstanceBinding,
    stroke_joints: InstanceBinding,
    stroke_resets: InstanceBinding,
    stroke_groups: Vec<StrokeGroup>,
    shadows: InstanceBinding,
    underlines: InstanceBinding,
    monochrome_sprites: InstanceBinding,
    polychrome_sprites: InstanceBinding,
    surfaces: InstanceBinding,
    native_views: InstanceBinding,
    composites: InstanceBinding,
}

fn write_instances(scene: &Scene, writer: &mut InstanceBufferWriter) -> Result<InstanceBindings> {
    let mut path_paints = Vec::with_capacity(scene.paths.len());
    let mut path_curves = Vec::new();
    let mut path_tiles = Vec::new();
    for path in &scene.paths {
        path.append_to(&mut path_paints, &mut path_curves, &mut path_tiles);
    }
    let (stroke_points, slots) = writer.allocate(scene.stroke_point_count())?;
    let mut slots = slots.iter_mut();
    let mut stroke_paints = Vec::with_capacity(scene.strokes.len());
    let mut stroke_joints = Vec::new();
    let mut stroke_resets = Vec::new();
    let stroke_groups = scene.write_stroke_points(
        &mut stroke_paints,
        0,
        |point| {
            slots
                .next()
                .expect("reserved all stroke points")
                .write(point);
        },
        &mut stroke_joints,
        &mut stroke_resets,
    );
    debug_assert_eq!(slots.len(), 0);
    Ok(InstanceBindings {
        stroke_points,
        stroke_paints: writer.write(&stroke_paints)?,
        stroke_joints: writer.write(&stroke_joints)?,
        stroke_resets: writer.write(&stroke_resets)?,
        stroke_groups,
        quads: writer.write(&scene.quads)?,
        path_tiles: writer.write(&path_tiles)?,
        path_curves: writer.write(&path_curves)?,
        path_paints: writer.write(&path_paints)?,
        shadows: writer.write(&scene.shadows)?,
        underlines: writer.write(&scene.underlines)?,
        monochrome_sprites: writer.write(&scene.monochrome_sprites)?,
        polychrome_sprites: writer.write(&scene.polychrome_sprites)?,
        surfaces: writer.write_iter(scene.surfaces.iter().map(|surface| SurfaceBounds {
            bounds: surface.bounds,
            content_mask: surface.content_mask,
        }))?,
        native_views: writer.write_iter(scene.native_views.iter().map(|native_view| {
            SurfaceBounds {
                bounds: native_view.bounds,
                content_mask: native_view.content_mask,
            }
        }))?,
        composites: writer.write_iter(scene.composites().iter().map(|composite| {
            CompositeInstance {
                bounds: composite.content_mask.bounds,
                opacity: composite.opacity,
            }
        }))?,
    })
}

struct InstanceBufferWriter {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    pool: Arc<Mutex<InstanceBufferPool>>,
    unified_memory: bool,
    filled: Vec<(InstanceBuffer, usize)>,
    current: InstanceBuffer,
    offset: usize,
}

impl InstanceBufferWriter {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        pool: &Arc<Mutex<InstanceBufferPool>>,
        unified_memory: bool,
    ) -> Result<Self> {
        let current = pool.lock().acquire(device, unified_memory)?;
        Ok(Self {
            device: device.retain(),
            pool: pool.clone(),
            unified_memory,
            filled: Vec::new(),
            current,
            offset: 0,
        })
    }

    fn allocate<T>(&mut self, count: usize) -> Result<(InstanceBinding, &mut [MaybeUninit<T>])> {
        let size = mem::size_of::<T>() * count;
        let mut offset = self.offset.next_multiple_of(INSTANCE_BUFFER_ALIGNMENT);
        if offset + size > self.current.size {
            self.grow(size)?;
            offset = 0;
        }
        self.offset = offset + size;

        let binding = InstanceBinding {
            buffer: self.current.metal_buffer.clone(),
            offset,
        };
        // SAFETY: The aligned reservation lies within this frame's exclusively owned buffer and does not overlap prior writes.
        let values = unsafe {
            let start = self
                .current
                .metal_buffer
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(offset);
            slice::from_raw_parts_mut(start.cast::<MaybeUninit<T>>(), count)
        };
        Ok((binding, values))
    }

    fn write<T>(&mut self, values: &[T]) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        // SAFETY: The disjoint source and destination hold the same number of T values, and the destination stays MaybeUninit.
        unsafe {
            ptr::copy_nonoverlapping(
                values.as_ptr(),
                destination.as_mut_ptr().cast::<T>(),
                values.len(),
            );
        }
        Ok(binding)
    }

    fn write_iter<T>(
        &mut self,
        values: impl ExactSizeIterator<Item = T>,
    ) -> Result<InstanceBinding> {
        let (binding, destination) = self.allocate::<T>(values.len())?;
        for (slot, value) in destination.iter_mut().zip(values) {
            slot.write(value);
        }
        Ok(binding)
    }

    fn grow(&mut self, required: usize) -> Result<()> {
        let mut pool = self.pool.lock();
        let buffer_size = (pool.buffer_size * 2)
            .max(required.next_power_of_two())
            .min(MAX_INSTANCE_BUFFER_SIZE);
        anyhow::ensure!(
            buffer_size >= required,
            "instance buffer needs {required} bytes, above the maximum of {MAX_INSTANCE_BUFFER_SIZE}"
        );
        anyhow::ensure!(
            buffer_size > self.current.size,
            "frame instance data exceeds the {MAX_INSTANCE_BUFFER_SIZE}-byte maximum"
        );
        if buffer_size != pool.buffer_size {
            log::info!("increased instance buffer size to {buffer_size}");
            pool.reset(buffer_size);
        }
        let buffer = pool.acquire(&self.device, self.unified_memory)?;
        drop(pool);

        let filled = mem::replace(&mut self.current, buffer);
        self.filled.push((filled, self.offset));
        self.offset = 0;
        Ok(())
    }

    fn finish(self) -> InstanceBuffer {
        let Self {
            unified_memory,
            filled,
            current,
            offset,
            ..
        } = self;

        if !unified_memory {
            for (buffer, written) in &filled {
                if *written == 0 {
                    continue;
                }
                buffer.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: *written,
                });
            }
            if offset > 0 {
                current.metal_buffer.didModifyRange(NSRange {
                    location: 0,
                    length: offset,
                });
            }
        }

        // Metal retains encoded resources until the command buffer completes.
        // Only the final, largest buffer is worth keeping in the pool.
        drop(filled);
        current
    }
}

/// Vertex buffer slots bound once per render pass and shared by every
/// pipeline. Each primitive's own slots start after these.
#[repr(C)]
enum GlobalInputIndex {
    ViewportSize = 0,
    DepthScale = 1,
}

#[repr(C)]
enum ShadowInputIndex {
    Shadows = 2,
}

#[repr(C)]
enum QuadInputIndex {
    Quads = 2,
    QuadCount = 3,
}

#[repr(C)]
enum UnderlineInputIndex {
    Underlines = 2,
}

#[repr(C)]
enum SpriteInputIndex {
    Sprites = 2,
    AtlasTextureSize = 3,
    AtlasTexture = 4,
}

#[repr(C)]
enum SurfaceInputIndex {
    Surfaces = 2,
    TextureSize = 3,
    YTexture = 4,
    CbCrTexture = 5,
}

#[repr(C)]
enum CompositeInputIndex {
    Composites = 2,
    Texture = 3,
}

#[repr(C)]
enum PathTileInputIndex {
    Tiles = 2,
    Curves = 3,
    Paints = 4,
}

#[repr(C)]
enum StrokeInputIndex {
    Points = 2,
    Paints = 3,
    Joints = 4,
    Resets = 5,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[repr(C)]
pub struct SurfaceBounds {
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
}

#[derive(Clone, Debug)]
#[repr(C)]
pub struct CompositeInstance {
    pub bounds: Bounds<ScaledPixels>,
    pub opacity: f32,
}

#[cfg(any(test, feature = "headless-renderer"))]
pub struct MetalHeadlessRenderer {
    renderer: MetalRenderer,
    /// Frames submitted by `render_scene` whose GPU time hasn't been read yet,
    /// in submission order.
    #[cfg(feature = "bench-support")]
    pending_frames: VecDeque<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    #[cfg(feature = "bench-support")]
    gpu_frame_times: Vec<std::time::Duration>,
}

#[cfg(feature = "bench-support")]
impl MetalHeadlessRenderer {
    /// Reads the GPU time of each pending frame that has finished, so the
    /// pending queue doesn't keep growing across a long measurement.
    fn collect_completed_frames(&mut self) -> Result<()> {
        while let Some(command_buffer) = self.pending_frames.front() {
            match command_buffer.status() {
                MTLCommandBufferStatus::Completed => {
                    let start = command_buffer.GPUStartTime();
                    let end = command_buffer.GPUEndTime();
                    // Metal leaves GPUStartTime at 0.0 when GPU timing data is unavailable.
                    if start > 0.0 && end >= start {
                        self.gpu_frame_times
                            .push(std::time::Duration::from_secs_f64(end - start));
                    }
                }
                MTLCommandBufferStatus::Error => {
                    let error = command_buffer
                        .error()
                        .map(|error| error.to_string())
                        .unwrap_or_default();
                    self.pending_frames.pop_front();
                    anyhow::bail!("Metal command buffer failed: {error}");
                }
                _ => break,
            }
            self.pending_frames.pop_front();
        }
        Ok(())
    }
}

/// Fails unless Metal can create a render target of `size`.
#[cfg(any(test, feature = "headless-renderer"))]
fn check_render_target_size(size: Size<DevicePixels>) -> Result<()> {
    use crate::metal_atlas::MAX_TEXTURE_SIZE;

    let Size { width, height } = size;
    anyhow::ensure!(
        width.0 > 0
            && height.0 > 0
            && width <= MAX_TEXTURE_SIZE.width
            && height <= MAX_TEXTURE_SIZE.height,
        "can't render into a {width:?} by {height:?} target, the most is {MAX_TEXTURE_SIZE:?}"
    );
    Ok(())
}

#[cfg(any(test, feature = "headless-renderer"))]
impl MetalHeadlessRenderer {
    pub fn new() -> Result<Self> {
        let instance_buffer_pool = Arc::new(Mutex::new(InstanceBufferPool::default()));
        let renderer = MetalRenderer::new_headless(instance_buffer_pool)?;
        Ok(Self {
            renderer,
            #[cfg(feature = "bench-support")]
            pending_frames: VecDeque::new(),
            #[cfg(feature = "bench-support")]
            gpu_frame_times: Vec::new(),
        })
    }
}

#[cfg(any(test, feature = "headless-renderer"))]
impl gpui::PlatformHeadlessRenderer for MetalHeadlessRenderer {
    fn render_scene_to_image(
        &mut self,
        scene: &Scene,
        size: Size<DevicePixels>,
    ) -> anyhow::Result<BgraImage> {
        self.renderer.render_scene_to_image(scene, size)
    }

    fn render_scene(&mut self, scene: &Scene, size: Size<DevicePixels>) -> anyhow::Result<()> {
        let command_buffer = self.renderer.render_scene(scene, size)?;
        #[cfg(feature = "bench-support")]
        {
            self.pending_frames.push_back(command_buffer);
            self.collect_completed_frames()?;
        }
        #[cfg(not(feature = "bench-support"))]
        drop(command_buffer);
        Ok(())
    }

    fn sprite_atlas(&self) -> Rc<dyn gpui::PlatformAtlas> {
        self.renderer.sprite_atlas().clone()
    }

    fn draws_stroke_segments(&self) -> bool {
        true
    }

    #[cfg(feature = "bench-support")]
    fn take_gpu_stats(&mut self) -> Result<gpui::GpuStats> {
        for command_buffer in &self.pending_frames {
            command_buffer.waitUntilCompleted();
        }
        self.collect_completed_frames()?;
        Ok(gpui::GpuStats {
            frame_times: mem::take(&mut self.gpu_frame_times),
            ..Default::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpui::Point;
    use objc2_core_foundation::{CFBoolean, CFDictionary, CFType};
    use objc2_core_video::{
        CVPixelBufferCreate, CVPixelBufferGetBaseAddressOfPlane,
        CVPixelBufferGetBytesPerRowOfPlane, CVPixelBufferLockBaseAddress, CVPixelBufferLockFlags,
        CVPixelBufferUnlockBaseAddress, kCVPixelBufferIOSurfacePropertiesKey,
        kCVPixelBufferMetalCompatibilityKey,
    };

    #[cfg(feature = "bench-support")]
    #[test]
    fn headless_renderer_times_each_rendered_frame_on_the_gpu() -> Result<()> {
        use gpui::PlatformHeadlessRenderer as _;

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(32.0), ScaledPixels(32.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(gpui::Quad {
            bounds,
            content_mask: ContentMask { bounds },
            background: gpui::red().into(),
            ..Default::default()
        });
        scene.finish();

        let mut renderer = MetalHeadlessRenderer::new()?;
        for _ in 0..3 {
            renderer.render_scene(&scene, size(DevicePixels(32), DevicePixels(32)))?;
        }
        renderer.render_scene_to_image(&scene, size(DevicePixels(32), DevicePixels(32)))?;

        assert_eq!(renderer.take_gpu_stats()?.frame_times.len(), 3);
        assert!(renderer.take_gpu_stats()?.frame_times.is_empty());
        Ok(())
    }

    #[test]
    fn render_to_image_rejects_zero_sized_layer() -> Result<()> {
        let mut renderer = MetalRenderer::new(Default::default(), false, false)?;
        for (width, height) in [(0, 0), (0, 64), (64, 0)] {
            renderer.update_drawable_size(size(DevicePixels(width), DevicePixels(height)));
            assert!(renderer.render_to_image(&Scene::default()).is_err());
        }
        Ok(())
    }

    #[test]
    fn render_core_video_surface() {
        // SAFETY: Both keys are immutable CoreVideo constants available on our deployment targets.
        let keys = unsafe {
            [
                kCVPixelBufferIOSurfacePropertiesKey,
                kCVPixelBufferMetalCompatibilityKey,
            ]
        };
        let attributes = CFDictionary::<_, CFType>::from_slices(
            &keys,
            &[
                &CFDictionary::<CFType, CFType>::empty(),
                CFBoolean::new(true),
            ],
        );
        let mut image_buffer = ptr::null_mut();
        assert_eq!(
            unsafe {
                CVPixelBufferCreate(
                    None,
                    16,
                    16,
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                    Some(attributes.as_opaque()),
                    ptr::NonNull::from(&mut image_buffer),
                )
            },
            kCVReturnSuccess
        );
        let image_buffer = ptr::NonNull::new(image_buffer).unwrap();
        let image_buffer = unsafe { CFRetained::from_raw(image_buffer) };
        unsafe {
            assert_eq!(
                CVPixelBufferLockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
            for plane in 0..2 {
                let bytes = CVPixelBufferGetBaseAddressOfPlane(&image_buffer, plane).cast::<u8>();
                let length = CVPixelBufferGetBytesPerRowOfPlane(&image_buffer, plane)
                    * CVPixelBufferGetHeightOfPlane(&image_buffer, plane);
                slice::from_raw_parts_mut(bytes, length).fill(128);
            }
            assert_eq!(
                CVPixelBufferUnlockBaseAddress(&image_buffer, CVPixelBufferLockFlags::empty()),
                kCVReturnSuccess
            );
        }

        let bounds = Bounds {
            origin: Point::default(),
            size: size(ScaledPixels(16.0), ScaledPixels(16.0)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(PaintSurface {
            order: 0,
            bounds,
            content_mask: ContentMask { bounds },
            image_buffer: image_buffer.clone(),
        });
        drop(image_buffer);
        scene.finish();

        let mut renderer =
            MetalRenderer::new_headless(Arc::new(Mutex::new(InstanceBufferPool::default())))
                .unwrap();
        let image = renderer
            .render_scene_to_image(&scene, size(DevicePixels(16), DevicePixels(16)))
            .unwrap();
        for [blue, green, red, alpha] in image.pixels() {
            assert!(red.abs_diff(128) <= 2);
            assert!(green.abs_diff(128) <= 2);
            assert!(blue.abs_diff(128) <= 2);
            assert_eq!(*alpha, 255);
        }

        let descriptor = MTLTextureDescriptor::new();
        unsafe {
            descriptor.setWidth(16);
            descriptor.setHeight(16);
        }
        descriptor.setPixelFormat(MTLPixelFormat::BGRA8Unorm);
        descriptor.setUsage(MTLTextureUsage::RenderTarget);
        let uses_shared_storage = cfg!(target_os = "ios") || renderer.is_apple_gpu;
        descriptor.setStorageMode(if uses_shared_storage {
            MTLStorageMode::Shared
        } else {
            MTLStorageMode::Managed
        });
        let target_texture = renderer
            .device
            .newTextureWithDescriptor(&descriptor)
            .unwrap();
        let command_buffer = renderer
            .render_frame(
                &scene,
                &target_texture,
                size(DevicePixels(16), DevicePixels(16)),
            )
            .unwrap();
        if !uses_shared_storage {
            let blit = command_buffer.blitCommandEncoder().unwrap();
            blit.synchronizeResource(ProtocolObject::from_ref(&*target_texture));
            blit.endEncoding();
        }
        drop(scene);
        let opaque = renderer.opaque;
        drop(renderer);
        command_buffer.commit();
        command_buffer.waitUntilCompleted();
        assert_eq!(
            command_buffer.status(),
            MTLCommandBufferStatus::Completed,
            "Metal failed to render after dropping the scene and renderer: {:?}",
            command_buffer.error(),
        );
        assert_eq!(
            read_texture_to_image(&target_texture, opaque).unwrap(),
            image
        );
    }
}
