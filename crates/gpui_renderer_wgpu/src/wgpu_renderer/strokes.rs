//! Indexed triangles generated from the scene's center lines. See gpui::StrokeGroupKind
//! for depth and blending rules. WGPU can draw opaque interiors ahead of other groups.

use super::{
    InstanceBinding, InstanceData, WgpuBindGroupLayouts, WgpuRendererCore, instance_range,
};
use anyhow::{Context as _, Result};
use gpui::{DevicePixels, Scene, Size, StrokeGroup, StrokeGroupKind, StrokePaint, StrokePoint};
use std::ops::Range;
use wgpu::util::DeviceExt as _;

const _: () = assert!(size_of::<StrokePoint>() == 28 && size_of::<StrokePaint>() == 108);

pub(super) struct Bindings {
    data: wgpu::BindGroup,
    resets: Option<InstanceBinding>,
    pub(super) groups: Vec<StrokeGroup>,
}

// On an RX 7900 XTX (RADV 25.0.7), a single large mapped write can
// stall on first access after runtime suspend. With wgpu 31, 96K points
// (2.625 MiB) fit alongside the index uploads in the first 4 MiB block.
// This is only a sizing heuristic. Keep the tail in one allocation so
// very large scenes don't force a succession of larger staging blocks.
// Keep the split in dense_strokes_preserve_color_and_quad_order in sync.
const UPLOAD_PREFIX: usize = 96 * 1024;

fn point_uploads(
    count: usize,
    device_type: wgpu::DeviceType,
) -> impl Iterator<Item = Range<usize>> {
    let split = if device_type == wgpu::DeviceType::DiscreteGpu {
        count.min(UPLOAD_PREFIX)
    } else {
        count
    };
    [0..split, split..count]
        .into_iter()
        .filter(|range| !range.is_empty())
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
            // Reserve both views before touching mapped memory, so we can
            // fill the prefix while the new allocation becomes writable.
            let mut staging = smallvec::SmallVec::<[wgpu::QueueWriteBufferView; 2]>::new();
            for range in point_uploads(count, self.adapter_info.device_type) {
                let len = range.len();
                let offset = start + (range.start * size_of::<StrokePoint>()) as u64;
                let size = wgpu::BufferSize::new((len * size_of::<StrokePoint>()) as u64)
                    .context("empty stroke point upload")?;
                staging.push(
                    self.resources
                        .queue
                        .write_buffer_with(&buffer, offset, size)
                        .context("allocating stroke point upload")?,
                );
            }
            let mut slots = staging.iter_mut().flat_map(|view| {
                view.slice(..)
                    .into_chunks::<{ size_of::<StrokePoint>() }>()
                    .0
            });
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
                    slots.next().expect("stroke point count").write(bytes);
                },
                &mut joints,
                &mut resets,
            );
            anyhow::ensure!(slots.next().is_none(), "stroke point count mismatch");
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

// When reusing stencil values, the depth pass marks winning pixels and
// the first edge at that depth replaces the mark. Both values carry the
// bit that lets a reset clear stroke depths without touching opaque quads.
const DEPTH_MARK: u32 = 2;
const EDGE_MARK: u32 = DEPTH_MARK | 1;

enum Step {
    Write,
    WriteMarked,
    Test,
    Edge,
    Reset,
}

impl Step {
    fn state(self) -> wgpu::DepthStencilState {
        use wgpu::{
            CompareFunction::{Always, Equal, Greater, NotEqual},
            StencilOperation::{Keep, Replace, Zero},
        };
        let (depth, write, stencil, mask, pass_op) = match self {
            Self::Write => (Greater, true, Always, 0, Keep),
            Self::WriteMarked => (Greater, true, Always, 0xff, Replace),
            Self::Test => (Greater, false, Always, 0, Keep),
            Self::Edge => (Equal, false, NotEqual, 0xff, Replace),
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
    marked_edge_depth: wgpu::RenderPipeline,
    edge_depth: wgpu::RenderPipeline,
    marked_translucent_middle: wgpu::RenderPipeline,
    blended_middle: wgpu::RenderPipeline,
    opaque_middle: wgpu::RenderPipeline,
    marked_opaque_middle: wgpu::RenderPipeline,
    translucent_middle: wgpu::RenderPipeline,
    narrow_edge: wgpu::RenderPipeline,
    simple_alone: wgpu::RenderPipeline,
    wide_alone: Option<wgpu::RenderPipeline>,
    narrow: Indices,
    edge: wgpu::RenderPipeline,
    alone: wgpu::RenderPipeline,
    middles: Indices,
    front_to_back: Indices,
    sides: Indices,
    edges: Indices,
    fan_middles: Indices,
    fan_edges: Indices,
}

// Eight slots per segment or fan part, with a local u16 index and a base
// vertex that selects the first point or joint of this draw.
const PIECES: usize = 8192;

#[derive(Clone, Copy)]
enum Order {
    Paint,
    FrontToBack,
}

struct Indices {
    buffer: wgpu::Buffer,
    per_piece: u32,
    order: Order,
}

impl Indices {
    fn new(device: &wgpu::Device, pattern: &[u16]) -> Self {
        Self::build(device, pattern, Order::Paint)
    }

    fn build(device: &wgpu::Device, pattern: &[u16], order: Order) -> Self {
        let indices: Vec<_> = (0..PIECES as u16)
            .map(|i| match order {
                Order::FrontToBack => PIECES as u16 - 1 - i,
                Order::Paint => i,
            })
            .flat_map(|piece| pattern.iter().map(move |corner| piece * 8 + corner))
            .collect();
        Self {
            buffer: device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("stroke_indices"),
                contents: bytemuck::cast_slice(&indices),
                usage: wgpu::BufferUsages::INDEX,
            }),
            per_piece: pattern.len() as u32,
            order,
        }
    }

    fn draw(&self, pass: &mut wgpu::RenderPass<'_>, pieces: &Range<usize>, instance: u32) {
        if pieces.is_empty() {
            return;
        }
        pass.set_index_buffer(self.buffer.slice(..), wgpu::IndexFormat::Uint16);
        let starts = pieces.clone().step_by(PIECES);
        let mut draw = |start: usize| {
            let count = (pieces.end - start).min(PIECES) as u32;
            // The last partial page needs the low vertex indices. These are
            // at the end of the index buffer in front-to-back order.
            let first = match self.order {
                Order::Paint => 0,
                Order::FrontToBack => (PIECES as u32 - count) * self.per_piece,
            };
            pass.draw_indexed(
                first..first + count * self.per_piece,
                (start * 8) as i32,
                instance..instance + 1,
            );
        };
        match self.order {
            Order::Paint => starts.for_each(&mut draw),
            Order::FrontToBack => starts.rev().for_each(draw),
        }
    }
}

impl Pipelines {
    pub(super) fn prepare<'a>(
        device: &'a wgpu::Device,
        layouts: &WgpuBindGroupLayouts,
        color: &'a wgpu::ColorTargetState,
        batch: &mut super::PipelineBatch,
    ) -> impl FnOnce() -> Self + use<'a> {
        let mut shaders =
            super::ShaderModules::storage(device, "stroke_shaders", super::sources::STROKES);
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
        let mut pipeline = move |vertex, fragment, target: &wgpu::ColorTargetState, step: Step| {
            let (layout, topology) = match step {
                Step::Reset => (&reset_layout, wgpu::PrimitiveTopology::TriangleStrip),
                Step::Write | Step::WriteMarked | Step::Test | Step::Edge => {
                    (&stroke_layout, wgpu::PrimitiveTopology::TriangleList)
                }
            };
            super::Pipeline {
                device: device.clone(),
                label: fragment,
                layout: layout.clone(),
                vertex: (vertex, shaders.entry(device, vertex)),
                fragment: (fragment, shaders.entry(device, fragment)),
                target: target.clone(),
                topology,
                depth: step.state(),
            }
        };
        let opaque = wgpu::ColorTargetState {
            blend: None,
            ..color.clone()
        };
        // On a Ryzen 7700 (RADV 25.0.7), moving solid color conversion
        // to the vertex stage helps wide strokes. Hairlines and mixed
        // scenes on an RX 7900 XTX favor the smaller fragment input.
        let adapter = device.adapter_info();
        let prefetch =
            adapter.device_type == wgpu::DeviceType::IntegratedGpu && adapter.driver == "radv";
        let mark = if prefetch {
            "vs_stroke_painted_mark"
        } else {
            "vs_stroke_mark"
        };
        let alone = pipeline(mark, "fs_stroke_alone", color, Step::Edge).queue(batch);
        let edge = pipeline("vs_stroke_edge", "fs_stroke_edge", color, Step::Test).queue(batch);
        let simple_alone = pipeline(mark, "fs_stroke_simple_alone", color, Step::Edge).queue(batch);
        let wide_alone = prefetch
            .then(|| pipeline(mark, "fs_stroke_painted_alone", color, Step::Edge).queue(batch));
        let narrow_edge =
            pipeline("vs_stroke_edge", "fs_stroke_narrow", color, Step::Test).queue(batch);
        move || Self {
            reset: pipeline("vs_stroke_reset", "fs_stroke_depth", &depth, Step::Reset).build(),
            edge_depth: pipeline(mark, "fs_stroke_depth", &depth, Step::Write).build(),
            marked_edge_depth: pipeline(mark, "fs_stroke_depth", &depth, Step::WriteMarked).build(),
            marked_translucent_middle: pipeline(mark, "fs_stroke_mark", color, Step::WriteMarked)
                .build(),
            blended_middle: pipeline("vs_stroke_middle", "fs_stroke_middle", color, Step::Test)
                .build(),
            translucent_middle: pipeline(mark, "fs_stroke_mark", color, Step::Write).build(),
            opaque_middle: pipeline("vs_stroke_middle", "fs_stroke_middle", &opaque, Step::Write)
                .build(),
            marked_opaque_middle: pipeline(
                "vs_stroke_middle",
                "fs_stroke_middle",
                &opaque,
                Step::WriteMarked,
            )
            .build(),
            narrow_edge: narrow_edge(),
            simple_alone: simple_alone(),
            wide_alone: wide_alone.map(|finish| finish()),
            narrow: Indices::new(
                device,
                &[0, 1, 4, 4, 1, 5, 1, 3, 5, 5, 3, 7, 0, 3, 1, 4, 5, 7],
            ),
            edge: edge(),
            alone: alone(),
            front_to_back: Indices::build(device, &[1, 2, 5, 5, 2, 6], Order::FrontToBack),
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
        range: Range<usize>,
        size: Size<DevicePixels>,
        device_type: wgpu::DeviceType,
    ) {
        // Consecutive groups share their buffers and often the same clip.
        // A reset is the only draw within the batch that changes the bindings.
        let full = [0, 0, size.width.0 as u32, size.height.0 as u32];
        let mut clip = full;
        let mut bound = false;
        let groups = &bindings.groups[range.clone()];
        // Within a single depth range later opaque interiors hide everything
        // behind them. Draw those interiors front to back so hidden edges
        // and translucent fragments fail depth before running their shaders.
        // Keep all blending in paint order. Never cross a batch boundary,
        // depth reset, fallback group or scissor change.
        let mut drew_opaque = false;
        if bindings.resets.is_none()
            && let [first, _, ..] = groups
            && groups
                .iter()
                .all(|g| g.mask == first.mask && g.kind != StrokeGroupKind::Blended)
            && groups
                .iter()
                .any(|g| g.kind == StrokeGroupKind::Translucent)
            && groups
                .iter()
                .any(|g| g.kind == StrokeGroupKind::Opaque && !g.middles.is_empty())
            && let Some(rect) = first.scissor(size)
        {
            if rect != full {
                pass.set_scissor_rect(rect[0], rect[1], rect[2], rect[3]);
                clip = rect;
            }
            pass.set_bind_group(1, &bindings.data, &[]);
            bound = true;
            pass.set_pipeline(&self.opaque_middle);
            for group in groups.iter().rev() {
                if group.kind == StrokeGroupKind::Opaque {
                    self.front_to_back.draw(pass, &group.middles, 0);
                }
            }
            drew_opaque = true;
        }
        for (index, group) in range.zip(groups) {
            // Reset before clipping. Earlier depths can extend beyond both
            // the previous mask and this group's mask.
            if !group.resets.is_empty() {
                if clip != full {
                    pass.set_scissor_rect(0, 0, full[2], full[3]);
                    clip = full;
                }
                let resets = bindings.resets.as_ref().expect("nonempty reset range");
                pass.set_stencil_reference(DEPTH_MARK);
                pass.set_pipeline(&self.reset);
                pass.set_bind_group(1, &resets.bind_group, &[]);
                pass.draw(0..4, instance_range(group.resets.clone()));
                bound = false;
            }
            let Some(rect) = group.scissor(size) else {
                continue;
            };
            if clip != rect {
                let [x, y, width, height] = rect;
                pass.set_scissor_rect(x, y, width, height);
                clip = rect;
            }
            if !bound {
                pass.set_bind_group(1, &bindings.data, &[]);
                bound = true;
            }
            if drew_opaque && group.kind == StrokeGroupKind::Opaque {
                self.draw_flat_edges(pass, group);
            } else {
                self.draw_group(pass, group, index, bindings.resets.is_some(), device_type);
            }
        }
        if clip != full {
            pass.set_scissor_rect(0, 0, full[2], full[3]);
        }
    }

    fn draw_flat_edges(&self, pass: &mut wgpu::RenderPass<'_>, group: &StrokeGroup) {
        debug_assert!(group.joints.is_empty() && group.middle_joints.is_empty());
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

    fn draw_group(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        group: &StrokeGroup,
        index: usize,
        resets: bool,
        device_type: wgpu::DeviceType,
    ) {
        // Stencil starts at zero. Give each group its own nonzero value
        // until the byte is full. Only the edge color pass needs to write
        // it, and the first fragment at the winning depth excludes all ties.
        // After that, overwrite old marks in the edge depth pass before
        // reusing EDGE_MARK. If the scene has any depth resets, mark every
        // depth from the start, including interiors drawn before a reset.
        let unique = !resets && index < u8::MAX as usize;
        if !unique && group.resets.is_empty() {
            pass.set_stencil_reference(DEPTH_MARK);
        }
        let has_middle = !group.middles.is_empty() || !group.middle_joints.is_empty();
        // Keeping the interior pipeline bound saves a state change at the
        // expense of blending transparent black. On discrete RADV this helps
        // small groups, while larger groups benefit from disabling color writes.
        const DEPTH_ONLY_POINTS: usize = 1024;
        let separate_depth = !has_middle
            || device_type != wgpu::DeviceType::DiscreteGpu
            || group.points.len() >= DEPTH_ONLY_POINTS;
        if has_middle {
            let (pipeline, indices) = match group.kind {
                // Every overlapping opaque stroke has a greater depth than the
                // previous one. Reject hidden interiors early. The edges still
                // blend in paint order against the resulting depth buffer.
                StrokeGroupKind::Opaque if resets => {
                    (&self.marked_opaque_middle, &self.front_to_back)
                }
                StrokeGroupKind::Opaque => (&self.opaque_middle, &self.front_to_back),
                // When the same pipeline also draws edges, use the
                // stencil state required by the edge depth pass.
                StrokeGroupKind::Translucent if !resets && (unique || separate_depth) => {
                    (&self.translucent_middle, &self.middles)
                }
                StrokeGroupKind::Translucent => (&self.marked_translucent_middle, &self.middles),
                StrokeGroupKind::Blended => (&self.blended_middle, &self.middles),
            };
            pass.set_pipeline(pipeline);
            indices.draw(pass, &group.middles, 0);
            self.fan_middles.draw(pass, &group.middle_joints, 1);
        }
        match group.kind {
            StrokeGroupKind::Opaque | StrokeGroupKind::Blended => {
                self.draw_flat_edges(pass, group);
            }
            StrokeGroupKind::Translucent => {
                let color = if !group.simple_edges {
                    &self.alone
                } else if group.wide_uncut {
                    self.wide_alone.as_ref().unwrap_or(&self.simple_alone)
                } else {
                    &self.simple_alone
                };
                if separate_depth {
                    pass.set_pipeline(if unique {
                        &self.edge_depth
                    } else {
                        &self.marked_edge_depth
                    });
                }
                // Equality needs identical vertex positions and depths. Both
                // passes use the same entry point, indices and instances.
                self.sides.draw(pass, &group.points, 2);
                self.fan_edges.draw(pass, &group.joints, 3);
                pass.set_stencil_reference(if unique { index as u32 + 1 } else { EDGE_MARK });
                pass.set_pipeline(color);
                self.sides.draw(pass, &group.points, 2);
                self.fan_edges.draw(pass, &group.joints, 3);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{UPLOAD_PREFIX as N, point_uploads};
    use wgpu::DeviceType;

    #[test]
    fn point_uploads_leave_a_single_contiguous_tail() {
        let ranges = |n| point_uploads(n, DeviceType::DiscreteGpu).collect::<Vec<_>>();
        assert!(ranges(0).is_empty());
        assert_eq!(ranges(1), [0..1]);
        assert_eq!(ranges(N), [0..N]);
        assert_eq!(ranges(N + 1), [0..N, N..N + 1]);
        let large = 3 * N + 1;
        assert_eq!(ranges(large), [0..N, N..large]);
        assert!(point_uploads(large, DeviceType::IntegratedGpu).eq(std::iter::once(0..large)));
    }
}
