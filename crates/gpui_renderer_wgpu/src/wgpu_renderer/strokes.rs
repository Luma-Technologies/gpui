//! Indexed triangles generated from the scene's center lines. See gpui::StrokeGroupKind
//! for the depth and stencil protocol shared with Metal.

use super::{
    InstanceBinding, InstanceData, WgpuBindGroupLayouts, WgpuRendererCore, instance_range,
};
use anyhow::{Context as _, Result};
use gpui::{DevicePixels, Scene, Size, StrokeGroup, StrokeGroupKind, StrokePaint, StrokePoint};
use std::ops::Range;
use wgpu::util::DeviceExt as _;

pub(super) const SHADERS: &str = concat!(
    include_str!("../shaders_common.wgsl"),
    include_str!("../strokes.wgsl"),
);

const _: () = assert!(size_of::<StrokePoint>() == 28 && size_of::<StrokePaint>() == 108);

pub(super) struct Bindings {
    data: wgpu::BindGroup,
    resets: Option<InstanceBinding>,
    pub(super) groups: Vec<StrokeGroup>,
}

impl WgpuRendererCore {
    pub(super) fn write_strokes(
        &mut self,
        scene: &Scene,
        offset: &mut u64,
    ) -> Result<Option<Bindings>> {
        if scene.strokes.is_empty() {
            return Ok(None);
        }
        anyhow::ensure!(
            self.resources.pipelines.strokes.is_some(),
            "stroke segments require a capable renderer"
        );
        // Write the largest array straight into staging memory. Keep its buffer
        // alive even if the later allocations grow the instance buffer.
        let count = scene.stroke_point_count();
        let bytes = wgpu::BufferSize::new((count * size_of::<StrokePoint>()) as u64)
            .context("empty stroke point array")?;
        let alignment = self.instance_data_alignment;
        self.reserve_instance_data(offset, bytes.get() + alignment)?;
        let start = offset.next_multiple_of(alignment);
        *offset = start + bytes.get();
        let InstanceData::Storage(buffer) = &self.resources.instance_data else {
            anyhow::bail!("stroke segments require storage buffers");
        };
        let buffer = buffer.clone();
        let mut paints = Vec::with_capacity(scene.strokes.len());
        let mut joints = Vec::new();
        let mut resets = Vec::new();
        let groups = {
            let mut staging = self
                .resources
                .queue
                .write_buffer_with(&buffer, start, bytes)
                .context("allocating stroke point upload")?;
            let (mut slots, _) = staging
                .slice(..)
                .into_chunks::<{ size_of::<StrokePoint>() }>();
            let groups = scene.write_stroke_points(
                &mut paints,
                0,
                |point| {
                    let StrokePoint {
                        position,
                        direction,
                        length,
                        kind,
                        stroke,
                    } = point;
                    let bytes = bytemuck::cast([
                        position.x.to_bits(),
                        position.y.to_bits(),
                        direction.x.to_bits(),
                        direction.y.to_bits(),
                        length.to_bits(),
                        kind,
                        stroke,
                    ]);
                    slots
                        .split_off_first()
                        .expect("stroke point count")
                        .write(bytes);
                },
                &mut joints,
                &mut resets,
            );
            anyhow::ensure!(slots.is_empty(), "stroke point count mismatch");
            groups
        };
        let reserved =
            self.instance_allocation_bound(&paints) + self.instance_allocation_bound(&joints);
        self.reserve_instance_data(offset, reserved)?;
        let paints = self.write_instance_data(offset, &paints)?;
        let joints = self.write_instance_data(offset, &joints)?;
        let data = self
            .resources
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("stroke_data"),
                // Both paths use three read-only storage buffers.
                layout: &self.resources.pipeline_cache.layouts.path_tiles,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &buffer,
                            offset: start,
                            size: Some(bytes),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.instance_binding_resource(&paints),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.instance_binding_resource(&joints),
                    },
                ],
            });
        let resets = (!resets.is_empty())
            .then(|| self.write_instance_binding("stroke_resets", offset, &resets))
            .transpose()?;
        Ok(Some(Bindings {
            data,
            resets,
            groups,
        }))
    }
}

// The two low stencil bits distinguish depths left by strokes from those of
// opaque quads, and let just one edge blend at any given winning depth.
const DEPTH_MARK: u32 = 2;
const EDGE_MARK: u32 = 1;

enum Step {
    Write,
    Test,
    Edge,
    Reset,
}

impl Step {
    fn state(self) -> wgpu::DepthStencilState {
        use wgpu::{
            CompareFunction::{Always, Equal, Greater},
            StencilOperation::{IncrementClamp, Keep, Replace, Zero},
        };
        let (depth, write, stencil, mask, pass_op) = match self {
            Self::Write => (Greater, true, Always, 0xff, Replace),
            Self::Test => (Greater, false, Always, 0, Keep),
            Self::Edge => (Equal, false, Equal, EDGE_MARK, IncrementClamp),
            Self::Reset => (Always, true, Equal, DEPTH_MARK, Zero),
        };
        let face = wgpu::StencilFaceState {
            compare: stencil,
            pass_op,
            ..Default::default()
        };
        wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth24PlusStencil8,
            depth_compare: Some(depth),
            depth_write_enabled: Some(write),
            stencil: wgpu::StencilState {
                front: face,
                back: face,
                read_mask: mask,
                write_mask: 0xff,
            },
            bias: Default::default(),
        }
    }
}

pub(super) struct Pipelines {
    reset: wgpu::RenderPipeline,
    middle: wgpu::RenderPipeline,
    blended_middle: wgpu::RenderPipeline,
    opaque_middle: wgpu::RenderPipeline,
    narrow_edge: wgpu::RenderPipeline,
    simple_alone: wgpu::RenderPipeline,
    narrow: Indices,
    edge_depth: wgpu::RenderPipeline,
    edge: wgpu::RenderPipeline,
    alone: wgpu::RenderPipeline,
    middles: Indices,
    sides: Indices,
    edges: Indices,
    fan_middles: Indices,
    fan_edges: Indices,
}

// Eight slots per segment or fan part, with a local u16 index and a base
// vertex that selects the first point or joint of this draw.
const PIECES: usize = 8192;

struct Indices {
    buffer: wgpu::Buffer,
    per_piece: u32,
}

impl Indices {
    fn new(device: &wgpu::Device, pattern: &[u16]) -> Self {
        let indices: Vec<_> = (0..PIECES as u16)
            .flat_map(|piece| pattern.iter().map(move |corner| piece * 8 + corner))
            .collect();
        Self {
            buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("stroke_indices"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            per_piece: pattern.len() as u32,
        }
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pieces: &Range<usize>, instance: u32) {
        if pieces.is_empty() {
            return;
        }
        pass.set_index_buffer(self.buffer.slice(..), wgpu::IndexFormat::Uint16);
        for start in pieces.clone().step_by(PIECES) {
            let count = (pieces.end - start).min(PIECES) as u32;
            pass.draw_indexed(
                0..count * self.per_piece,
                (start * 8) as i32,
                instance..instance + 1,
            );
        }
    }
}

impl Pipelines {
    pub(super) fn new(
        device: &wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        color: &wgpu::ColorTargetState,
    ) -> Self {
        // Keep the segment entry points out of the other pipelines. On Vulkan
        // the shader module is processed again for every pipeline stage.
        let module = &device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stroke_shaders"),
            source: wgpu::ShaderSource::Wgsl(SHADERS.into()),
        });
        let layout = |data| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("stroke_layout"),
                bind_group_layouts: &[Some(&layouts.globals), Some(data)],
                immediate_size: 0,
            })
        };
        let stroke_layout = layout(&layouts.path_tiles);
        let reset_layout = layout(&layouts.instances);
        let depth = wgpu::ColorTargetState {
            format: color.format,
            blend: None,
            write_mask: wgpu::ColorWrites::empty(),
        };
        let pipeline = |vertex, fragment, target: &wgpu::ColorTargetState, step: Step| {
            let (layout, topology) = match step {
                Step::Reset => (&reset_layout, wgpu::PrimitiveTopology::TriangleStrip),
                Step::Write | Step::Test | Step::Edge => {
                    (&stroke_layout, wgpu::PrimitiveTopology::TriangleList)
                }
            };
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(fragment),
                layout: Some(layout),
                vertex: wgpu::VertexState {
                    module,
                    entry_point: Some(vertex),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module,
                    entry_point: Some(fragment),
                    targets: &[Some(target.clone())],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: Some(step.state()),
                multisample: Default::default(),
                multiview_mask: None,
                cache: None,
            })
        };
        Self {
            reset: pipeline("vs_stroke_reset", "fs_stroke_depth", &depth, Step::Reset),
            middle: pipeline("vs_stroke_middle", "fs_stroke_middle", color, Step::Write),
            blended_middle: pipeline("vs_stroke_middle", "fs_stroke_middle", color, Step::Test),
            opaque_middle: pipeline(
                "vs_stroke_middle",
                "fs_stroke_middle",
                &wgpu::ColorTargetState {
                    blend: None,
                    ..color.clone()
                },
                Step::Write,
            ),
            narrow_edge: pipeline("vs_stroke_edge", "fs_stroke_narrow", color, Step::Test),
            simple_alone: pipeline(
                "vs_stroke_edge",
                "fs_stroke_simple_alone",
                color,
                Step::Edge,
            ),
            narrow: Indices::new(
                device,
                &[0, 1, 4, 4, 1, 5, 1, 3, 5, 5, 3, 7, 0, 3, 1, 4, 5, 7],
            ),
            edge_depth: pipeline("vs_stroke_edge", "fs_stroke_depth", &depth, Step::Write),
            edge: pipeline("vs_stroke_edge", "fs_stroke_edge", color, Step::Test),
            alone: pipeline("vs_stroke_edge", "fs_stroke_alone", color, Step::Edge),
            middles: Indices::new(device, &[1, 2, 5, 5, 2, 6]),
            sides: Indices::new(device, &[0, 1, 4, 4, 1, 5, 2, 3, 6, 6, 3, 7]),
            edges: Indices::new(
                device,
                &[
                    0, 1, 4, 4, 1, 5, 2, 3, 6, 6, 3, 7, 0, 3, 1, 1, 3, 2, 4, 5, 7, 5, 6, 7,
                ],
            ),
            fan_middles: Indices::new(device, &[0, 1, 2]),
            fan_edges: Indices::new(device, &[1, 2, 4, 1, 4, 3]),
        }
    }

    pub(super) fn draw(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        bindings: &Bindings,
        group: &StrokeGroup,
        size: Size<DevicePixels>,
    ) {
        pass.set_stencil_reference(DEPTH_MARK);
        // Reset before clipping. The depths belong to earlier groups and their
        // masks can extend beyond this group's mask.
        if !group.resets.is_empty() {
            let resets = bindings.resets.as_ref().expect("nonempty reset range");
            pass.set_pipeline(&self.reset);
            pass.set_bind_group(1, &resets.bind_group, &[]);
            pass.draw(0..4, instance_range(group.resets.clone()));
        }
        let Some([x, y, width, height]) = group.scissor(size) else {
            return;
        };
        pass.set_scissor_rect(x, y, width, height);
        pass.set_bind_group(1, &bindings.data, &[]);
        if !group.middles.is_empty() || !group.middle_joints.is_empty() {
            pass.set_pipeline(match group.kind {
                StrokeGroupKind::Opaque => &self.opaque_middle,
                StrokeGroupKind::Translucent => &self.middle,
                StrokeGroupKind::Blended => &self.blended_middle,
            });
            self.middles.draw(pass, &group.middles, 0);
            self.fan_middles.draw(pass, &group.middle_joints, 1);
        }
        match group.kind {
            StrokeGroupKind::Opaque | StrokeGroupKind::Blended => {
                debug_assert!(group.joints.is_empty());
                if group.simple_edges {
                    // Both inner vertices coincide at each end of a simple
                    // hairline. Drop the two degenerate triangles.
                    pass.set_pipeline(&self.narrow_edge);
                    self.narrow.draw(pass, &group.points, 0);
                } else {
                    pass.set_pipeline(&self.edge);
                    self.edges.draw(pass, &group.points, 0);
                }
            }
            StrokeGroupKind::Translucent => {
                let color = if group.simple_edges {
                    &self.simple_alone
                } else {
                    &self.alone
                };
                for pipeline in [&self.edge_depth, color] {
                    pass.set_pipeline(pipeline);
                    self.sides.draw(pass, &group.points, 0);
                    self.fan_edges.draw(pass, &group.joints, 1);
                }
            }
        }
        pass.set_scissor_rect(0, 0, size.width.0 as u32, size.height.0 as u32);
    }
}
