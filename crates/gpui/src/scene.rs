// todo("windows"): remove
#![cfg_attr(windows, allow(dead_code))]

mod bounds_tree;
mod composite;

pub(crate) use composite::CompositeStyle;
pub use composite::{BlendMode, CompositePrimitive, CompositeTargets, PaintComposite};

use bounds_tree::BoundsTree;
use composite::{OpenComposite, largest_render_target};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::{
    AtlasTextureId, AtlasTile, Background, Bounds, Corners, DevicePixels, Edges, Hsla, Path,
    PathCurve, PathTile, Pixels, Point, ScaledPixels, Size, StrokePaint, StrokePoint,
    TimedTransformation, TransformationMatrix,
    color::BackgroundTag,
    path::{PathTiles, StrokeMesh},
    window::ElementSpace,
};
use smallvec::SmallVec;
use std::{
    borrow::Cow, collections::VecDeque, fmt::Debug, iter::Peekable, ops::Range, rc::Rc, slice,
    time::Duration,
};

#[expect(missing_docs)]
pub type DrawOrder = u32;

/// Indicates which region of the window is visible. Content falling outside of this mask will not be
/// rendered. Currently, only rectangular content masks are supported, but we give the mask its own type
/// to leave room to support more complex shapes in the future.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct ContentMask<P: Clone + Debug + Default + PartialEq> {
    /// The bounds
    pub bounds: Bounds<P>,
}

impl ContentMask<Pixels> {
    /// Scale the content mask's pixel units by the given scaling factor.
    pub fn scale(&self, factor: f32) -> ContentMask<ScaledPixels> {
        ContentMask {
            bounds: self.bounds.scale(factor),
        }
    }

    /// Intersect the content mask with the given content mask.
    pub fn intersect(&self, other: &Self) -> Self {
        let bounds = self.bounds.intersect(&other.bounds);
        ContentMask { bounds }
    }
}

/// A boolean stored as a `u32` so that GPU-facing structs contain no
/// compiler-inserted padding bytes, which would be undefined behavior to
/// reinterpret as `&[u8]` when writing instance buffers. Guaranteed to be
/// `0` or `1` by construction; shaders read it as a `u32`/`uint`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct PaddedBool32(u32);

impl From<bool> for PaddedBool32 {
    fn from(value: bool) -> Self {
        PaddedBool32(value as u32)
    }
}

impl PaddedBool32 {
    /// The wrapped boolean.
    pub fn as_bool(self) -> bool {
        self.0 != 0
    }
}

struct Layer {
    primitives: SmallVec<[Range<usize>; 1]>,
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    /// Whether the layer can't be drawn as one, because it has a primitive that has to be
    /// covered by what was painted after it. See [`PrimitiveKind::splits_layers`].
    is_split: bool,
}

#[derive(Default)]
#[expect(missing_docs)]
pub struct Scene {
    /// Transient buffer holding primitives only while nested layers are open.
    layer_primitives: Vec<Primitive>,
    primitive_bounds: BoundsTree,
    layer_stack: Vec<usize>,
    layers: VecDeque<Layer>,
    /// First-seen `(NativeViewId, HitboxId)` pairs in exact paint order, used by
    /// `keep_first_painted_native_views` when a native view is painted more than once.
    native_view_paint_order: SmallVec<[(NativeViewId, HitboxId); 4]>,
    /// The draw orders that more than one stroke of a layer has. Unlike other strokes that share
    /// a draw order, those may overlap. Sorted once the scene is finished.
    layered_stroke_orders: Vec<DrawOrder>,
    /// Number of meshes already painted at the last switch from meshes to tiles in a layer.
    path_group: u32,
    pub shadows: Vec<Shadow>,
    pub quads: Vec<Quad>,
    pub paths: Vec<PaintedPath>,
    /// Strokes whose segments the GPU draws by themselves. See [`Scene::stroke_points`].
    pub strokes: Vec<PaintedPath>,
    pub underlines: Vec<Underline>,
    pub monochrome_sprites: Vec<MonochromeSprite>,
    pub subpixel_sprites: Vec<SubpixelSprite>,
    pub polychrome_sprites: Vec<PolychromeSprite>,
    pub surfaces: Vec<PaintSurface>,
    pub native_views: Vec<PaintNativeView>,
    pub(crate) composites: Vec<PaintComposite>,
    /// What the composites draw. Each has the coordinates of the composite's own texture.
    composited_scenes: Vec<Scene>,
    /// What composites that show nothing would draw. Cached views can draw it again later without
    /// painting it, so the tiles it uses have to stay in the atlas.
    hidden_scenes: Vec<Scene>,
    /// Scenes that the previous frame composited, to reuse their buffers.
    spare_scenes: Vec<Scene>,
    /// The scene this one will be composited into, while this one is still being painted.
    open_composite: Option<Box<OpenComposite>>,
    animations: Vec<SpriteAnimation>,
    /// Reusable scratch buffer for index-keyed sorting in [`Self::finish`].
    sort_keys: Vec<(u64, u32)>,
}

#[expect(missing_docs)]
impl Scene {
    pub fn clear(&mut self) {
        self.open_composite = None;
        self.layer_primitives.clear();
        self.native_view_paint_order.clear();
        self.layered_stroke_orders.clear();
        self.path_group = 0;
        self.primitive_bounds.clear();
        self.layer_stack.clear();
        self.layers.clear();
        self.paths.clear();
        self.strokes.clear();
        self.shadows.clear();
        self.quads.clear();
        self.underlines.clear();
        self.monochrome_sprites.clear();
        self.subpixel_sprites.clear();
        self.polychrome_sprites.clear();
        self.surfaces.clear();
        self.native_views.clear();
        self.composites.clear();
        self.spare_scenes = std::mem::take(&mut self.composited_scenes);
        self.spare_scenes.append(&mut self.hidden_scenes);
        self.animations.clear();
    }

    /// How long the window may wait between presents of this scene while only
    /// its animations need a frame: `None` when nothing in it animates, and
    /// zero when an animation wants every frame.
    pub(crate) fn animation_frame_interval(&self) -> Option<Duration> {
        let own = self.animations.iter().map(|animation| {
            animation
                .transformation
                .min_frame_interval()
                .unwrap_or_default()
        });
        let composited = self
            .composited_scenes
            .iter()
            .filter_map(Self::animation_frame_interval);
        own.chain(composited).min()
    }

    /// Moves every animated sprite to its pose at `elapsed` time on the app's
    /// synced animation clock, without the scene being rebuilt.
    pub(crate) fn advance_animations(&mut self, elapsed: Duration) {
        for animation in &self.animations {
            let Some(sprite) = self.monochrome_sprites.get_mut(animation.sprite_index) else {
                continue;
            };
            let pose = animation.transformation.at(elapsed);
            sprite.transformation = pose.into_matrix(animation.center, animation.scale_factor);
            sprite.color = animation.base_color.opacity(pose.alpha_factor());
        }
        for scene in &mut self.composited_scenes {
            scene.advance_animations(elapsed);
        }
    }

    pub fn len(&self) -> usize {
        self.shadows.len()
            + self.quads.len()
            + self.paths.len()
            + self.strokes.len()
            + self.underlines.len()
            + self.monochrome_sprites.len()
            + self.subpixel_sprites.len()
            + self.polychrome_sprites.len()
            + self.surfaces.len()
            + self.native_views.len()
            + self.composites.len()
            + self.composited_scenes.iter().map(Self::len).sum::<usize>()
    }

    pub fn push_layer(&mut self) {
        self.layer_stack.push(self.layers.len());
        self.layers.push_back(Layer {
            primitives: SmallVec::new(),
            bounds: Bounds::default(),
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
            is_split: false,
        });
    }

    pub fn pop_layer(&mut self) {
        self.layer_stack.pop();
        if self.layer_stack.is_empty() {
            let layer_primitives = std::mem::take(&mut self.layer_primitives);
            while let Some(layer) = self.layers.pop_front() {
                self.insert_layer(layer, &layer_primitives);
            }
            self.layer_primitives = layer_primitives;
            self.layer_primitives.clear();
        }
    }

    fn insert_layer(&mut self, layer: Layer, layer_primitives: &[Primitive]) {
        if layer.primitives.is_empty() {
            return;
        }
        if layer.is_split {
            self.insert_split_layer(layer, layer_primitives);
            return;
        }
        let order =
            self.primitive_bounds
                .insert(layer.bounds, layer.max_kind, layer.max_shared_kind);
        let primitives = layer.primitives.into_iter();
        self.push_layer_primitives(primitives.flat_map(|range| &layer_primitives[range]), order);
    }

    fn record_native_view_paint(&mut self, id: NativeViewId, hitbox_id: HitboxId) {
        let order = &mut self.native_view_paint_order;
        if !order.iter().any(|(painted, _)| *painted == id) {
            order.push((id, hitbox_id));
        }
    }

    /// Inserts a layer that a native view or a composite was painted in.
    ///
    /// A layer's primitives share one place in the drawing order, where they
    /// are drawn by kind and not in the order they were painted. A native
    /// view erases what is drawn before it, and a composite can contain
    /// anything, so the layer is inserted in parts: what was painted before
    /// each of them, the view or composite, and what was painted after.
    fn insert_split_layer(&mut self, layer: Layer, layer_primitives: &[Primitive]) {
        let mut part = Vec::new();
        for index in layer.primitives.into_iter().flatten() {
            let primitive = &layer_primitives[index];
            if primitive.kind().splits_layers() {
                self.insert_layer_part(&part);
                part.clear();
                self.insert_layer_part(&[primitive]);
            } else {
                part.push(primitive);
            }
        }
        self.insert_layer_part(&part);
    }

    fn insert_layer_part(&mut self, primitives: &[&Primitive]) {
        let Some(first) = primitives.first() else {
            return;
        };
        let mut bounds = first.clipped_bounds();
        let mut max_kind = PrimitiveKind::Shadow;
        let mut max_shared_kind = PrimitiveKind::NativeView;
        for primitive in primitives {
            let kind = primitive.kind();
            bounds = bounds.join(&primitive.clipped_bounds());
            max_kind = max_kind.max(kind);
            max_shared_kind = max_shared_kind.min(kind.max_shared_kind());
        }
        let order = self
            .primitive_bounds
            .insert(bounds, max_kind, max_shared_kind);
        self.push_layer_primitives(primitives.iter().copied(), order);
    }

    /// Pushes primitives of a layer, which share its place in the drawing order.
    fn push_layer_primitives<'a>(
        &mut self,
        primitives: impl Iterator<Item = &'a Primitive>,
        order: DrawOrder,
    ) {
        let first_stroke = self.strokes.len();
        for primitive in primitives {
            // Within a group, tiles batch before meshes. Only a tile painted
            // after a mesh in the same layer needs to start another group.
            if self.strokes.len() > first_stroke
                && let Primitive::Path(path) = primitive
                && !path.is_mesh()
            {
                self.path_group = self.strokes.len() as u32;
            }
            self.push_primitive(primitive, order);
        }
        if self.strokes.len() - first_stroke > 1 {
            // The strokes in a layer share a draw order, even where they
            // overlap. Find independent strokes within each tile and clip
            // boundary before grouping by opacity. An all-opaque run can
            // already draw together. Leave the recorded primitives intact.
            let strokes = &mut self.strokes[first_stroke..];
            for run in strokes.chunk_by_mut(|a, b| {
                a.path_group == b.path_group && a.paint.content_mask == b.paint.content_mask
            }) {
                if run.len() < 64 || run.iter().all(PaintedPath::is_opaque) {
                    continue;
                }
                let mut tree = BoundsTree::default();
                let kind = PrimitiveKind::Stroke;
                for stroke in run.iter_mut() {
                    stroke.order = tree.insert(stroke.bounds, kind, kind.max_shared_kind());
                }
                sort_independent_strokes(run, &[]);
                for stroke in run {
                    stroke.order = order;
                }
            }
            self.layered_stroke_orders.push(order);
        }
    }

    pub fn insert_primitive(&mut self, primitive: impl Into<Primitive>) {
        self.try_insert_primitive(Cow::Owned(primitive.into()));
    }

    /// Returns whether the primitive was kept, rather than clipped away.
    fn try_insert_primitive(&mut self, primitive: Cow<'_, Primitive>) -> bool {
        let clipped_bounds = primitive.clipped_bounds();
        if clipped_bounds.is_empty() {
            return false;
        }

        let kind = primitive.kind();
        if let Primitive::NativeView(native_view) = primitive.as_ref() {
            self.record_native_view_paint(native_view.id, native_view.hitbox_id);
        }
        if let Some(&layer) = self.layer_stack.last() {
            let layer = &mut self.layers[layer];
            layer.bounds = layer.bounds.join(&clipped_bounds);
            layer.max_kind = layer.max_kind.max(kind);
            layer.max_shared_kind = layer.max_shared_kind.min(kind.max_shared_kind());
            layer.is_split |= kind.splits_layers();
            let index = self.layer_primitives.len();
            self.layer_primitives.push(primitive.into_owned());
            match layer.primitives.last_mut() {
                Some(range) if range.end == index => range.end += 1,
                _ => layer.primitives.push(index..index + 1),
            }
        } else {
            let order = self
                .primitive_bounds
                .insert(clipped_bounds, kind, kind.max_shared_kind());
            self.push_primitive(&primitive, order);
        }
        true
    }

    #[inline]
    fn push_primitive(&mut self, primitive: &Primitive, order: DrawOrder) {
        match primitive {
            Primitive::Shadow(shadow) => self.shadows.push(Shadow { order, ..*shadow }),
            Primitive::Quad(quad) => self.quads.push(Quad { order, ..*quad }),
            Primitive::Path(path) => {
                let mut path = path.clone();
                path.order = order;
                path.path_group = self.path_group;
                if path.is_mesh() {
                    self.strokes.push(path);
                } else {
                    self.paths.push(path);
                }
            }
            Primitive::Underline(underline) => self.underlines.push(Underline {
                order,
                ..*underline
            }),
            Primitive::MonochromeSprite(sprite) => self
                .monochrome_sprites
                .push(MonochromeSprite { order, ..*sprite }),
            Primitive::SubpixelSprite(sprite) => self
                .subpixel_sprites
                .push(SubpixelSprite { order, ..*sprite }),
            Primitive::PolychromeSprite(sprite) => self
                .polychrome_sprites
                .push(PolychromeSprite { order, ..*sprite }),
            Primitive::Surface(surface) => {
                let mut surface = surface.clone();
                surface.order = order;
                self.surfaces.push(surface);
            }
            Primitive::NativeView(native_view) => self.native_views.push(PaintNativeView {
                order,
                ..*native_view
            }),
            Primitive::Composite(CompositePrimitive(composite)) => {
                self.composites.push(PaintComposite {
                    order,
                    ..*composite
                });
            }
        }
    }

    pub(crate) fn replay_operations<C: Copy>(
        &mut self,
        mut operations: &[PaintOperation<C>],
        on_child: &mut impl FnMut(&mut Self, C),
    ) {
        while let [operation, rest @ ..] = operations {
            match operation {
                PaintOperation::Primitive(primitive) => {
                    self.try_insert_primitive(Cow::Borrowed(primitive));
                    operations = rest;
                }
                PaintOperation::AnimatedSprite(sprite, animation) => {
                    self.insert_animated_sprite(*sprite, *animation);
                    operations = rest;
                }
                PaintOperation::FlatLayer(header) => {
                    let body_len = header.len as usize;
                    if self.layer_stack.is_empty() {
                        if body_len > 0 {
                            let order = self.primitive_bounds.insert(
                                header.bounds,
                                header.max_kind,
                                header.max_shared_kind,
                            );
                            let body = rest[..body_len].iter();
                            self.push_layer_primitives(
                                body.filter_map(|operation| match operation {
                                    PaintOperation::Primitive(primitive) => Some(primitive),
                                    PaintOperation::AnimatedSprite(..)
                                    | PaintOperation::FlatLayer(_)
                                    | PaintOperation::StartLayer
                                    | PaintOperation::EndLayer
                                    | PaintOperation::StartComposite(_)
                                    | PaintOperation::EndComposite
                                    | PaintOperation::Child(_) => None,
                                }),
                                order,
                            );
                        }
                        // Skip the layer body and its matching trailing EndLayer.
                        operations = &rest[body_len + 1..];
                    } else {
                        self.push_layer();
                        operations = rest;
                    }
                }
                PaintOperation::StartLayer => {
                    self.push_layer();
                    operations = rest;
                }
                PaintOperation::EndLayer => {
                    self.pop_layer();
                    operations = rest;
                }
                PaintOperation::StartComposite(style) => {
                    self.push_composite(style.opacity, style.blend_mode);
                    operations = rest;
                }
                PaintOperation::EndComposite => {
                    self.pop_composite();
                    operations = rest;
                }
                PaintOperation::Child(child) => {
                    on_child(self, *child);
                    operations = rest;
                }
            }
        }
    }

    pub(crate) fn insert_animated_sprite(
        &mut self,
        mut sprite: MonochromeSprite,
        mut animation: SpriteAnimation,
    ) {
        sprite.animation = SpriteAnimationId(self.animations.len() as u32);
        animation.base_color = sprite.color;
        if self.try_insert_primitive(Cow::Owned(sprite.into())) {
            self.animations.push(animation);
        }
    }

    pub fn finish(&mut self) {
        debug_assert!(self.open_composite.is_none(), "unbalanced composites");
        let first_painted = std::mem::take(&mut self.native_view_paint_order);
        self.finish_with_native_views(&first_painted);
        self.native_view_paint_order = first_painted;
    }

    /// Finishes the scene and what it composites, keeping only the occurrences of the native views
    /// in `first_painted` that are in there.
    fn finish_with_native_views(&mut self, first_painted: &[(NativeViewId, HitboxId)]) {
        debug_assert!(self.layer_stack.is_empty(), "unbalanced scene layers");
        let keys = &mut self.sort_keys;
        sort_in_place(&mut self.shadows, keys, |shadow| (shadow.order, 0));
        sort_in_place(&mut self.quads, keys, |quad| (quad.order, 0));
        self.paths.sort_by_key(|path| path.order);
        self.layered_stroke_orders.sort_unstable();
        self.layered_stroke_orders.dedup();
        if self.strokes.len() >= 64 {
            sort_independent_strokes(&mut self.strokes, &self.layered_stroke_orders);
        } else if !self.strokes.is_sorted_by_key(|stroke| stroke.order) {
            self.strokes.sort_by_cached_key(|stroke| stroke.order);
        }
        sort_in_place(&mut self.underlines, keys, |underline| (underline.order, 0));
        sort_in_place(&mut self.monochrome_sprites, keys, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.subpixel_sprites, keys, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        sort_in_place(&mut self.polychrome_sprites, keys, |sprite| {
            (sprite.order, sprite.tile.texture_id.index)
        });
        self.surfaces.sort_by_key(|surface| surface.order);
        self.native_views
            .sort_by_key(|native_view| native_view.order);
        self.keep_first_painted_native_views(first_painted);
        self.composites.sort_by_key(|composite| composite.order);
        for scene in &mut self.composited_scenes {
            scene.finish_with_native_views(first_painted);
        }

        // Sorting moved the sprites, so animations learn where theirs ended up.
        if !self.animations.is_empty() {
            for (index, sprite) in self.monochrome_sprites.iter().enumerate() {
                if let Some(animation) = self.animations.get_mut(sprite.animation.0 as usize) {
                    animation.sprite_index = index;
                }
            }
        }
    }

    /// Drops every occurrence of a native view but the one painted first,
    /// because a platform view can only be in one place.
    ///
    /// That is the occurrence whose hitbox takes the view's mouse input. It
    /// isn't always the first in the drawing order, which depends on what each
    /// occurrence overlaps.
    fn keep_first_painted_native_views(&mut self, first_painted: &[(NativeViewId, HitboxId)]) {
        self.native_views.retain(|native_view| {
            first_painted
                .iter()
                .find(|(id, _)| *id == native_view.id)
                // It isn't in there if it was added to the scene without painting it.
                .is_none_or(|(_, hitbox_id)| *hitbox_id == native_view.hitbox_id)
        });
    }

    #[cfg_attr(
        all(
            any(target_os = "linux", target_os = "freebsd"),
            not(any(feature = "x11", feature = "wayland"))
        ),
        allow(dead_code)
    )]
    pub fn batches(&self) -> impl Iterator<Item = PrimitiveBatch> + '_ {
        BatchIterator {
            shadows_start: 0,
            shadows_iter: self.shadows.iter().peekable(),
            quads_start: 0,
            quads_iter: self.quads.iter().peekable(),
            paths_start: 0,
            paths_iter: self.paths.iter().peekable(),
            strokes_start: 0,
            strokes_iter: self.strokes.iter().peekable(),
            underlines_start: 0,
            underlines_iter: self.underlines.iter().peekable(),
            monochrome_sprites_start: 0,
            monochrome_sprites_iter: self.monochrome_sprites.iter().peekable(),
            subpixel_sprites_start: 0,
            subpixel_sprites_iter: self.subpixel_sprites.iter().peekable(),
            polychrome_sprites_start: 0,
            polychrome_sprites_iter: self.polychrome_sprites.iter().peekable(),
            surfaces_start: 0,
            surfaces_iter: self.surfaces.iter().peekable(),
            native_views_start: 0,
            native_views_iter: self.native_views.iter().peekable(),
            composites_start: 0,
            composites_iter: self.composites.iter().peekable(),
        }
    }
}

/// The bounds tree assigns overlapping strokes increasing orders, except
/// within layers. Keep each layer's local order and never cross a tile.
/// Otherwise group strokes that use the same depth and blend passes.
fn sort_independent_strokes(strokes: &mut [PaintedPath], layered: &[DrawOrder]) {
    let key = |stroke: &PaintedPath| {
        let opaque = layered.binary_search(&stroke.order).is_err() && stroke.is_opaque();
        (stroke.order, stroke.path_group, opaque)
    };
    if !strokes.is_sorted_by_key(key) {
        strokes.sort_by_cached_key(key);
    }
}

/// Sorts small `(key, index)` pairs instead of the primitives themselves, then moves each
/// primitive into place once. Primitives are large, so a comparison sort that shuffles them
/// directly spends most of its time copying. Ties keep insertion order, as `sort_by_key`
/// does, because the index is part of what is sorted.
fn sort_in_place<T: Copy>(
    primitives: &mut [T],
    keys: &mut Vec<(u64, u32)>,
    key: impl Fn(&T) -> (u32, u32),
) {
    if primitives.is_sorted_by_key(&key) {
        return;
    }
    keys.clear();
    keys.extend(primitives.iter().enumerate().map(|(index, primitive)| {
        let (major, minor) = key(primitive);
        ((major as u64) << 32 | minor as u64, index as u32)
    }));
    keys.sort_unstable();

    // `keys[target].1` is the source index for `target`. Follow each cycle of that
    // permutation, marking visited slots by pointing them at themselves.
    for start in 0..primitives.len() {
        if keys[start].1 as usize == start {
            continue;
        }
        let displaced = primitives[start];
        let mut target = start;
        loop {
            let source = keys[target].1 as usize;
            keys[target].1 = target as u32;
            if source == start {
                primitives[target] = displaced;
                break;
            }
            primitives[target] = primitives[source];
            target = source;
        }
    }
}

impl Scene {
    /// Collects the points and paints of [`Scene::strokes`], and returns the groups to draw them
    /// in, in order. Each group belongs to one [`PrimitiveBatch::Strokes`].
    ///
    /// Parts of a stroke that overlap must not blend with each other. The depth buffer keeps them
    /// from it: each stroke has its own depths, between that of the quad before it and that of
    /// the next one. See [`StrokeGroupKind`] for what to draw with them.
    ///
    /// Once the strokes between two quads took all the depths between them, the next ones start
    /// over with the first. `resets` gets the bounds of the strokes before them, whose depths
    /// have to be set back first: see [`StrokeGroup::resets`].
    ///
    /// `joints` gets the parts of the fans of triangles for caps and joins, as
    /// [`StrokePoint::FAN_PART_SHIFT`] tells. See [`mesh`](crate::path::mesh).
    pub fn stroke_points(
        &self,
        paints: &mut Vec<StrokePaint>,
        points: &mut Vec<StrokePoint>,
        joints: &mut Vec<u32>,
        resets: &mut Vec<Bounds<ScaledPixels>>,
    ) -> Vec<StrokeGroup> {
        points.reserve(self.stroke_point_count());
        self.write_stroke_points(paints, points.len(), |p| points.push(p), joints, resets)
    }

    /// Size of the point buffer for the scene, including the sentinel after the last segment.
    pub fn stroke_point_count(&self) -> usize {
        if self.strokes.is_empty() {
            return 0;
        }
        1 + self
            .strokes
            .iter()
            .filter_map(|stroke| match &stroke.geometry {
                PathGeometry::Mesh(mesh) => Some(mesh.point_count()),
                PathGeometry::Tiles(_) => None,
            })
            .take(1 << StrokePoint::STROKE_BITS)
            .sum::<usize>()
    }

    /// Like [`Self::stroke_points`], writing directly into a renderer buffer.
    /// `point_count` is the number of points already in that buffer.
    pub fn write_stroke_points(
        &self,
        paints: &mut Vec<StrokePaint>,
        mut point_count: usize,
        mut write: impl FnMut(StrokePoint),
        joints: &mut Vec<u32>,
        resets: &mut Vec<Bounds<ScaledPixels>>,
    ) -> Vec<StrokeGroup> {
        let mut groups: Vec<StrokeGroup> = Vec::new();
        if self.strokes.is_empty() {
            return groups;
        }
        let depth_scale = quad_depth_scale(self.quads.len());
        // The smallest difference between depths.
        let step = 1. / (1 << 24) as f32;
        // How many of them are between two quads. Rasterizers may be off by one, so what one
        // stroke draws is at least two away from what another one does, and from the quads.
        let steps = (((1 << 24) as f32 * depth_scale) as u32).saturating_sub(STROKE_DEPTH_MARGIN);
        let mut quad_cursor = 0;
        // The steps that the strokes since the last quad took.
        let mut steps_taken = 0_u32;
        // The draw order of the strokes that share the last of those steps, whether there is room
        // below them for edges that fall off.
        let mut span: Option<(DrawOrder, bool)> = None;
        // Strokes within a layer can overlap even at the same draw order. Keep their
        // bounds separate so a stroke in the gap between two others can share their
        // depth. Bound the cost of searching a long run by combining only the tail.
        const MAX_LAYER_BOUNDS: usize = 128;
        let mut layer_bounds: Vec<Bounds<ScaledPixels>> = Vec::new();
        // A stroke uses at most one translucent span. Skip recording
        // reset rectangles if even the whole scene fits between two quads.
        let may_reset = self.strokes.len() > (steps / STROKE_DEPTH_SPAN) as usize;
        // The bounds of the strokes since the last quad whose depths weren't set back yet, and
        // those in `resets` that the next group has to set back.
        let mut drawn: Vec<Bounds<ScaledPixels>> = Vec::new();
        let mut reset = resets.len()..resets.len();
        for batch in self.batches() {
            let strokes = match batch {
                PrimitiveBatch::Quads(range) => {
                    quad_cursor += range.len() as u32;
                    steps_taken = 0;
                    span = None;
                    // All that follows is above the depths of these.
                    drawn.clear();
                    reset = resets.len()..resets.len();
                    continue;
                }
                PrimitiveBatch::Strokes(range) => range,
                PrimitiveBatch::Shadows(_)
                | PrimitiveBatch::Paths(_)
                | PrimitiveBatch::Underlines(_)
                | PrimitiveBatch::MonochromeSprites { .. }
                | PrimitiveBatch::SubpixelSprites { .. }
                | PrimitiveBatch::PolychromeSprites { .. }
                | PrimitiveBatch::Surfaces(_)
                | PrimitiveBatch::NativeViews(_)
                | PrimitiveBatch::Composites(_) => continue,
            };
            // What is between two batches is drawn between their strokes, so a group is of one.
            let mut first_group = groups.len();
            // The draw order of the last stroke of this batch.
            let mut group_order = None;
            let mut simple_tail = None;
            for index in strokes {
                let stroke = &self.strokes[index];
                let PathGeometry::Mesh(mesh) = &stroke.geometry else {
                    continue;
                };
                let is_opaque = stroke.is_opaque();
                let offset = stroke.offset;
                let mask = stroke.paint.content_mask.bounds;
                let layered = self
                    .layered_stroke_orders
                    .binary_search(&stroke.order)
                    .is_ok();
                // Only layer overlap and depth resets need clipped bounds.
                let bounds = (layered || may_reset).then(|| {
                    let mut bounds = mesh.painted_bounds();
                    bounds.origin += offset.map(ScaledPixels);
                    bounds.intersect(&mask)
                });
                // Strokes with the same draw order share their depths, as they don't overlap:
                // except for those of a layer, which may. One that does is above the others.
                let (shares, overlaps) = match span {
                    Some((order, falls)) if order == stroke.order => {
                        let overlaps = bounds.is_some_and(|bounds| {
                            layer_bounds.iter().any(|prior| prior.intersects(&bounds))
                        });
                        (!overlaps && (is_opaque || falls), overlaps)
                    }
                    Some(_) | None => (false, false),
                };
                if overlaps {
                    // It isn't drawn together with them either.
                    group_order = None;
                }
                if !shares {
                    span = Some((stroke.order, !is_opaque));
                    layer_bounds.clear();
                    let taken = if is_opaque {
                        STROKE_FLAT_DEPTH_SPAN
                    } else {
                        STROKE_DEPTH_SPAN
                    };
                    steps_taken = if steps_taken.saturating_add(taken) <= steps {
                        steps_taken + taken
                    } else if taken <= steps {
                        // They ran out, so this stroke starts over, in a group that first sets
                        // back the depths of all that was drawn with them.
                        debug_assert!(may_reset);
                        resets.append(&mut drawn);
                        reset.end = resets.len();
                        first_group = groups.len();
                        taken
                    } else {
                        // There is no room for even one. What follows is above what is drawn
                        // without, until a stroke that takes fewer starts over.
                        u32::MAX
                    };
                }
                if layered && let Some(bounds) = bounds {
                    if let Some(tail) = layer_bounds.get_mut(MAX_LAYER_BOUNDS - 1) {
                        *tail = tail.join(&bounds);
                    } else {
                        layer_bounds.push(bounds);
                    }
                }
                let (kind, depth, edge_depth) = if steps_taken <= steps {
                    let depth = quad_cursor as f32 * depth_scale + steps_taken as f32 * step;
                    let kind = if is_opaque {
                        StrokeGroupKind::Opaque
                    } else {
                        StrokeGroupKind::Translucent
                    };
                    (kind, depth, depth - STROKE_DEPTH_MARGIN as f32 * step)
                } else {
                    // The stroke is still above the ones before it, but where it overlaps itself,
                    // it is drawn twice. It is as deep as the next quad, which hides it.
                    let depth = quad_depth(quad_cursor, depth_scale);
                    (StrokeGroupKind::Blended, depth, depth)
                };
                let radius = mesh.radius();
                // Match the paint limit used by stroke_point_count.
                if paints.len() >= 1 << StrokePoint::STROKE_BITS {
                    continue;
                }
                // The index of the point is all that there is room for below the part of a fan,
                // and such a stroke isn't drawn right without its fans.
                let has_fans = point_count + mesh.point_count() <= 1 << StrokePoint::FAN_PART_SHIFT;
                let (kind, edge_depth) = match kind {
                    StrokeGroupKind::Translucent if !has_fans => (StrokeGroupKind::Blended, depth),
                    StrokeGroupKind::Opaque
                    | StrokeGroupKind::Translucent
                    | StrokeGroupKind::Blended => (kind, edge_depth),
                };
                let paint = paints.len() as u32;
                paints.push(StrokePaint {
                    bounds: stroke.paint.bounds,
                    color: stroke.paint.color,
                    radius,
                    depth,
                    edge_depth,
                    miter_limit: mesh.miter_limit(),
                    shape: mesh.shape()
                        | match kind {
                            StrokeGroupKind::Opaque | StrokeGroupKind::Blended => StrokePaint::FLAT,
                            StrokeGroupKind::Translucent => 0,
                        },
                });
                let first = point_count;
                mesh.write_points(offset, paint, &mut write);
                point_count += mesh.point_count();
                let first_joint = joints.len();
                match kind {
                    StrokeGroupKind::Translucent => mesh.fans(first as u32, joints),
                    StrokeGroupKind::Opaque | StrokeGroupKind::Blended => {}
                }
                match kind {
                    StrokeGroupKind::Opaque | StrokeGroupKind::Translucent => {
                        if may_reset && let Some(bounds) = bounds {
                            drawn.push(bounds);
                        }
                    }
                    // Leaves the depths as they are.
                    StrokeGroupKind::Blended => {}
                }
                let simple_edges = mesh.simple_edges()
                    && matches!(stroke.paint.color.tag, BackgroundTag::Solid)
                    && (kind == StrokeGroupKind::Translucent
                        || (kind == StrokeGroupKind::Opaque && radius < StrokePaint::NARROW));
                // Where edges are drawn once for all of the group, those of strokes that may
                // overlap are drawn one after the other.
                const MIN_SIMPLE_POINTS: usize = 1024;
                let mut start = index;
                let mut first_point = first;
                let mut joins_group = groups[first_group..].last().is_some_and(|group| {
                    group.mask == mask
                        && group.kind == kind
                        && match kind {
                            StrokeGroupKind::Opaque => {
                                simple_edges
                                    || !group.simple_edges
                                    || group.points.len() < MIN_SIMPLE_POINTS
                            }
                            StrokeGroupKind::Translucent | StrokeGroupKind::Blended => {
                                group_order == Some(stroke.order)
                            }
                        }
                });
                // Split off a run of simple opaque strokes only once it is
                // long enough to use the smaller shader. These strokes have
                // no middles or fans, so only the point and stroke ranges
                // move. Short runs stay in the general draw.
                if joins_group
                    && kind == StrokeGroupKind::Opaque
                    && simple_edges
                    && let Some(group) = groups.last_mut()
                    && !group.simple_edges
                {
                    let (run, point, wide) =
                        *simple_tail.get_or_insert((index, first, group.wide_uncut));
                    if point_count - point >= MIN_SIMPLE_POINTS {
                        group.strokes.end = run;
                        group.points.end = point;
                        group.wide_uncut = wide;
                        start = run;
                        first_point = point;
                        joins_group = false;
                    }
                } else {
                    simple_tail = None;
                }
                if !joins_group {
                    groups.push(StrokeGroup {
                        simple_edges: true,
                        wide_uncut: true,
                        strokes: start..index,
                        points: first_point..first,
                        joints: first_joint..first_joint,
                        middles: first_point..first_point,
                        middle_joints: first_joint..first_joint,
                        resets: std::mem::replace(&mut reset, resets.len()..resets.len()),
                        kind,
                        mask,
                    });
                }
                group_order = Some(stroke.order);
                let Some(group) = groups.last_mut() else {
                    continue;
                };
                group.wide_uncut &= mesh.wide_uncut();
                group.simple_edges &= simple_edges;
                group.strokes.end = index + 1;
                group.points.end = point_count;
                group.joints.end = joints.len();
                // Narrow strokes have no middles.
                if radius >= StrokePaint::NARROW {
                    if group.middles.is_empty() {
                        group.middles.start = first;
                        group.middle_joints.start = first_joint;
                    }
                    group.middles.end = point_count;
                    group.middle_joints.end = joints.len();
                }
            }
        }
        // Each segment looks at the two points after the one it starts at.
        write(StrokePoint::default());
        groups
    }
}

/// How many depth steps are between what a stroke draws and what another one or a quad does, and
/// between what it covers entirely and its edges.
const STROKE_DEPTH_MARGIN: u32 = 4;

/// How many depth steps a stroke takes: two for each of [`StrokePaint::LEVELS`] that its edges
/// fall off by, a sixteenth of that for their outsides, and the margins around them.
const STROKE_DEPTH_SPAN: u32 =
    2 * StrokePaint::LEVELS + StrokePaint::LEVELS / 8 + 3 * STROKE_DEPTH_MARGIN;

/// How many depth steps a stroke takes whose edges are all at one depth: the margins below them,
/// between them and what the stroke covers entirely, and above that.
const STROKE_FLAT_DEPTH_SPAN: u32 = 3 * STROKE_DEPTH_MARGIN;

/// The depth step between consecutive quads in a frame with `quad_count` quads.
pub fn quad_depth_scale(quad_count: usize) -> f32 {
    let denominator = (quad_count.min((1 << 24) - 1) + 1).next_power_of_two();
    1.0 / denominator as f32
}

/// Maps a quad's index in [`Scene::quads`] to depth, with greater values closer.
pub fn quad_depth(quad_id: u32, scale: f32) -> f32 {
    ((quad_id + 1) as f32 * scale).min(1.0)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Default)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
enum PrimitiveKind {
    Shadow,
    #[default]
    Quad,
    Path,
    /// A path that is drawn as a mesh. See [`PathGeometry::Mesh`].
    Stroke,
    Underline,
    MonochromeSprite,
    SubpixelSprite,
    PolychromeSprite,
    Surface,
    Composite,
    NativeView,
}

impl PrimitiveKind {
    /// Whether what a layer paints after a primitive of this kind has to be drawn above it. For
    /// other kinds, a layer draws its primitives by kind.
    fn splits_layers(self) -> bool {
        match self {
            Self::Composite | Self::NativeView => true,
            Self::Shadow
            | Self::Quad
            | Self::Path
            | Self::Stroke
            | Self::Underline
            | Self::MonochromeSprite
            | Self::SubpixelSprite
            | Self::PolychromeSprite
            | Self::Surface => false,
        }
    }

    /// We guarantee that overlapping primitives are drawn in paint order.
    /// But, to improve GPU draw batching, the renderer sorts primitives that
    /// share a draw order by kind, then by atlas texture, and only then in
    /// paint order. So, a primitive can only share the draw order of the
    /// topmost primitive it overlaps if that primitive's kind is at most the
    /// one returned here. Otherwise, it needs a new draw order.
    fn max_shared_kind(self) -> Self {
        match self {
            // Strokes that overlap need different draw orders, which their depths come from.
            Self::Stroke => Self::Path,
            Self::MonochromeSprite => Self::Underline,
            Self::SubpixelSprite => Self::MonochromeSprite,
            Self::PolychromeSprite => Self::SubpixelSprite,
            kind @ (Self::Shadow
            | Self::Quad
            | Self::Path
            | Self::Underline
            | Self::Surface
            | Self::Composite
            | Self::NativeView) => kind,
        }
    }
}

/// Precomputed summary for a non-nested layer whose body holds only non-empty,
/// primitives that don't split layers, enabling single-pass replay without re-scanning bounds.
#[derive(Clone, Copy)]
pub(crate) struct FlatLayerHeader {
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    len: u32,
}

#[derive(Clone)]
pub(crate) enum PaintOperation<C = ()> {
    Primitive(Primitive),
    AnimatedSprite(MonochromeSprite, SpriteAnimation),
    StartLayer,
    FlatLayer(FlatLayerHeader),
    EndLayer,
    StartComposite(CompositeStyle),
    EndComposite,
    Child(C),
}

/// Tracks an open `StartLayer` while recording paint operations so non-nested
/// layers collapse to [`PaintOperation::FlatLayer`] in O(1) on `pop_layer`
/// without re-scanning recorded primitives.
#[derive(Clone, Copy)]
pub(crate) struct OpenLayer {
    start_ix: usize,
    bounds: Bounds<ScaledPixels>,
    max_kind: PrimitiveKind,
    max_shared_kind: PrimitiveKind,
    len: u32,
    flat: bool,
}

impl OpenLayer {
    #[inline]
    pub(crate) fn new(start_ix: usize) -> Self {
        Self {
            start_ix,
            bounds: Bounds::default(),
            max_kind: PrimitiveKind::Shadow,
            max_shared_kind: PrimitiveKind::NativeView,
            len: 0,
            flat: true,
        }
    }

    #[inline]
    pub(crate) fn invalidate(&mut self) {
        self.flat = false;
    }

    #[inline]
    pub(crate) fn record_primitive(
        &mut self,
        primitive: &Primitive,
        clipped_bounds: Bounds<ScaledPixels>,
    ) {
        if !self.flat {
            return;
        }
        let kind = primitive.kind();
        if kind.splits_layers() {
            self.flat = false;
            return;
        }
        let Some(next_len) = self.len.checked_add(1) else {
            self.flat = false;
            return;
        };
        self.bounds = if self.len == 0 {
            clipped_bounds
        } else {
            self.bounds.join(&clipped_bounds)
        };
        self.max_kind = self.max_kind.max(kind);
        self.max_shared_kind = self.max_shared_kind.min(kind.max_shared_kind());
        self.len = next_len;
    }

    #[inline]
    pub(crate) fn finish<C>(self, operations: &mut [PaintOperation<C>]) {
        if self.flat {
            operations[self.start_ix] = PaintOperation::FlatLayer(FlatLayerHeader {
                bounds: self.bounds,
                max_kind: self.max_kind,
                max_shared_kind: self.max_shared_kind,
                len: self.len,
            });
        }
    }
}

#[derive(Clone)]
#[expect(missing_docs)]
pub enum Primitive {
    Shadow(Shadow),
    Quad(Quad),
    Path(PaintedPath),
    Underline(Underline),
    MonochromeSprite(MonochromeSprite),
    SubpixelSprite(SubpixelSprite),
    PolychromeSprite(PolychromeSprite),
    Surface(PaintSurface),
    NativeView(PaintNativeView),
    Composite(CompositePrimitive),
}

#[expect(missing_docs)]
impl Primitive {
    fn kind(&self) -> PrimitiveKind {
        match self {
            Primitive::Shadow(_) => PrimitiveKind::Shadow,
            Primitive::Quad(_) => PrimitiveKind::Quad,
            Primitive::Path(path) if path.is_mesh() => PrimitiveKind::Stroke,
            Primitive::Path(_) => PrimitiveKind::Path,
            Primitive::Underline(_) => PrimitiveKind::Underline,
            Primitive::MonochromeSprite(_) => PrimitiveKind::MonochromeSprite,
            Primitive::SubpixelSprite(_) => PrimitiveKind::SubpixelSprite,
            Primitive::PolychromeSprite(_) => PrimitiveKind::PolychromeSprite,
            Primitive::Surface(_) => PrimitiveKind::Surface,
            Primitive::NativeView(_) => PrimitiveKind::NativeView,
            Primitive::Composite(_) => PrimitiveKind::Composite,
        }
    }

    pub fn bounds(&self) -> &Bounds<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.bounds,
            Primitive::Quad(quad) => &quad.bounds,
            Primitive::Path(path) => &path.bounds,
            Primitive::Underline(underline) => &underline.bounds,
            Primitive::MonochromeSprite(sprite) => &sprite.bounds,
            Primitive::SubpixelSprite(sprite) => &sprite.bounds,
            Primitive::PolychromeSprite(sprite) => &sprite.bounds,
            Primitive::Surface(surface) => &surface.bounds,
            Primitive::NativeView(native_view) => &native_view.bounds,
            Primitive::Composite(composite) => &composite.0.content_mask.bounds,
        }
    }

    fn transformation(&self) -> TransformationMatrix {
        match self {
            Primitive::MonochromeSprite(sprite) => sprite.transformation,
            Primitive::SubpixelSprite(sprite) => sprite.transformation,
            Primitive::Shadow(_)
            | Primitive::Quad(_)
            | Primitive::Path(_)
            | Primitive::Underline(_)
            | Primitive::PolychromeSprite(_)
            | Primitive::Surface(_)
            | Primitive::NativeView(_)
            | Primitive::Composite(_) => TransformationMatrix::unit(),
        }
    }

    pub(crate) fn clipped_bounds(&self) -> Bounds<ScaledPixels> {
        self.transformation()
            .transform_bounds(*self.bounds())
            .intersect(&self.content_mask().bounds)
    }

    pub fn content_mask(&self) -> &ContentMask<ScaledPixels> {
        match self {
            Primitive::Shadow(shadow) => &shadow.content_mask,
            Primitive::Quad(quad) => &quad.content_mask,
            Primitive::Path(path) => &path.paint.content_mask,
            Primitive::Underline(underline) => &underline.content_mask,
            Primitive::MonochromeSprite(sprite) => &sprite.content_mask,
            Primitive::SubpixelSprite(sprite) => &sprite.content_mask,
            Primitive::PolychromeSprite(sprite) => &sprite.content_mask,
            Primitive::Surface(surface) => &surface.content_mask,
            Primitive::NativeView(native_view) => &native_view.content_mask,
            Primitive::Composite(composite) => &composite.0.content_mask,
        }
    }
}

#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
struct BatchIterator<'a> {
    shadows_start: usize,
    shadows_iter: Peekable<slice::Iter<'a, Shadow>>,
    quads_start: usize,
    quads_iter: Peekable<slice::Iter<'a, Quad>>,
    paths_start: usize,
    paths_iter: Peekable<slice::Iter<'a, PaintedPath>>,
    strokes_start: usize,
    strokes_iter: Peekable<slice::Iter<'a, PaintedPath>>,
    underlines_start: usize,
    underlines_iter: Peekable<slice::Iter<'a, Underline>>,
    monochrome_sprites_start: usize,
    monochrome_sprites_iter: Peekable<slice::Iter<'a, MonochromeSprite>>,
    subpixel_sprites_start: usize,
    subpixel_sprites_iter: Peekable<slice::Iter<'a, SubpixelSprite>>,
    polychrome_sprites_start: usize,
    polychrome_sprites_iter: Peekable<slice::Iter<'a, PolychromeSprite>>,
    surfaces_start: usize,
    surfaces_iter: Peekable<slice::Iter<'a, PaintSurface>>,
    native_views_start: usize,
    native_views_iter: Peekable<slice::Iter<'a, PaintNativeView>>,
    composites_start: usize,
    composites_iter: Peekable<slice::Iter<'a, PaintComposite>>,
}

impl<'a> Iterator for BatchIterator<'a> {
    type Item = PrimitiveBatch;

    fn next(&mut self) -> Option<Self::Item> {
        // A stroke may need tiles instead of a mesh. Merge both streams in
        // paint order within a layer, stopping a batch at each change of renderer.
        let path_key = |path: &PaintedPath| (path.order, path.path_group);
        let next_tile = self.paths_iter.peek().copied().map(path_key);
        let next_mesh = self.strokes_iter.peek().copied().map(path_key);
        let next_path = match (next_tile, next_mesh) {
            (Some(tile), Some(mesh)) if mesh < tile => (Some(mesh.0), PrimitiveKind::Stroke),
            (Some(tile), _) => (Some(tile.0), PrimitiveKind::Path),
            (None, mesh) => (mesh.map(|key| key.0), PrimitiveKind::Stroke),
        };
        let mut orders_and_kinds = [
            (
                self.shadows_iter.peek().map(|s| s.order),
                PrimitiveKind::Shadow,
            ),
            (self.quads_iter.peek().map(|q| q.order), PrimitiveKind::Quad),
            next_path,
            (
                self.underlines_iter.peek().map(|u| u.order),
                PrimitiveKind::Underline,
            ),
            (
                self.monochrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::MonochromeSprite,
            ),
            (
                self.subpixel_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::SubpixelSprite,
            ),
            (
                self.polychrome_sprites_iter.peek().map(|s| s.order),
                PrimitiveKind::PolychromeSprite,
            ),
            (
                self.surfaces_iter.peek().map(|s| s.order),
                PrimitiveKind::Surface,
            ),
            (
                self.native_views_iter
                    .peek()
                    .map(|native_view| native_view.order),
                PrimitiveKind::NativeView,
            ),
            (
                self.composites_iter.peek().map(|composite| composite.order),
                PrimitiveKind::Composite,
            ),
        ];
        orders_and_kinds.sort_by_key(|(order, kind)| (order.unwrap_or(u32::MAX), *kind));

        let first = orders_and_kinds[0];
        let second = orders_and_kinds[1];
        let (batch_kind, max_order_and_kind) = if first.0.is_some() {
            (first.1, (second.0.unwrap_or(u32::MAX), second.1))
        } else {
            return None;
        };

        match batch_kind {
            PrimitiveKind::Shadow => {
                let shadows_start = self.shadows_start;
                let mut shadows_end = shadows_start + 1;
                self.shadows_iter.next();
                while self
                    .shadows_iter
                    .next_if(|shadow| (shadow.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    shadows_end += 1;
                }
                self.shadows_start = shadows_end;
                Some(PrimitiveBatch::Shadows(shadows_start..shadows_end))
            }
            PrimitiveKind::Quad => {
                let quads_start = self.quads_start;
                let mut quads_end = quads_start + 1;
                self.quads_iter.next();
                while self
                    .quads_iter
                    .next_if(|quad| (quad.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    quads_end += 1;
                }
                self.quads_start = quads_end;
                Some(PrimitiveBatch::Quads(quads_start..quads_end))
            }
            PrimitiveKind::Path => {
                let paths_start = self.paths_start;
                let mut paths_end = paths_start + 1;
                self.paths_iter.next();
                while self
                    .paths_iter
                    .next_if(|path| {
                        (path.order, batch_kind) < max_order_and_kind
                            && next_mesh.is_none_or(|mesh| path_key(path) <= mesh)
                    })
                    .is_some()
                {
                    paths_end += 1;
                }
                self.paths_start = paths_end;
                Some(PrimitiveBatch::Paths(paths_start..paths_end))
            }
            PrimitiveKind::Stroke => {
                let strokes_start = self.strokes_start;
                let mut strokes_end = strokes_start + 1;
                self.strokes_iter.next();
                while self
                    .strokes_iter
                    .next_if(|stroke| {
                        (stroke.order, batch_kind) < max_order_and_kind
                            && next_tile.is_none_or(|tile| path_key(stroke) < tile)
                    })
                    .is_some()
                {
                    strokes_end += 1;
                }
                self.strokes_start = strokes_end;
                Some(PrimitiveBatch::Strokes(strokes_start..strokes_end))
            }
            PrimitiveKind::Underline => {
                let underlines_start = self.underlines_start;
                let mut underlines_end = underlines_start + 1;
                self.underlines_iter.next();
                while self
                    .underlines_iter
                    .next_if(|underline| (underline.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    underlines_end += 1;
                }
                self.underlines_start = underlines_end;
                Some(PrimitiveBatch::Underlines(underlines_start..underlines_end))
            }
            PrimitiveKind::MonochromeSprite => {
                let texture_id = self.monochrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.monochrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.monochrome_sprites_iter.next();
                while self
                    .monochrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.monochrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::MonochromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::SubpixelSprite => {
                let texture_id = self.subpixel_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.subpixel_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.subpixel_sprites_iter.next();
                while self
                    .subpixel_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.subpixel_sprites_start = sprites_end;
                Some(PrimitiveBatch::SubpixelSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::PolychromeSprite => {
                let texture_id = self.polychrome_sprites_iter.peek().unwrap().tile.texture_id;
                let sprites_start = self.polychrome_sprites_start;
                let mut sprites_end = sprites_start + 1;
                self.polychrome_sprites_iter.next();
                while self
                    .polychrome_sprites_iter
                    .next_if(|sprite| {
                        (sprite.order, batch_kind) < max_order_and_kind
                            && sprite.tile.texture_id == texture_id
                    })
                    .is_some()
                {
                    sprites_end += 1;
                }
                self.polychrome_sprites_start = sprites_end;
                Some(PrimitiveBatch::PolychromeSprites {
                    texture_id,
                    range: sprites_start..sprites_end,
                })
            }
            PrimitiveKind::Surface => {
                let surfaces_start = self.surfaces_start;
                let mut surfaces_end = surfaces_start + 1;
                self.surfaces_iter.next();
                while self
                    .surfaces_iter
                    .next_if(|surface| (surface.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    surfaces_end += 1;
                }
                self.surfaces_start = surfaces_end;
                Some(PrimitiveBatch::Surfaces(surfaces_start..surfaces_end))
            }
            PrimitiveKind::NativeView => {
                let native_views_start = self.native_views_start;
                let mut native_views_end = native_views_start + 1;
                self.native_views_iter.next();
                while self
                    .native_views_iter
                    .next_if(|native_view| (native_view.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    native_views_end += 1;
                }
                self.native_views_start = native_views_end;
                Some(PrimitiveBatch::NativeViews(
                    native_views_start..native_views_end,
                ))
            }
            PrimitiveKind::Composite => {
                let composites_start = self.composites_start;
                let mut composites_end = composites_start + 1;
                self.composites_iter.next();
                while self
                    .composites_iter
                    .next_if(|composite| (composite.order, batch_kind) < max_order_and_kind)
                    .is_some()
                {
                    composites_end += 1;
                }
                self.composites_start = composites_end;
                Some(PrimitiveBatch::Composites(composites_start..composites_end))
            }
        }
    }
}

#[derive(Debug)]
#[cfg_attr(
    all(
        any(target_os = "linux", target_os = "freebsd"),
        not(any(feature = "x11", feature = "wayland"))
    ),
    allow(dead_code)
)]
#[allow(missing_docs)]
pub enum PrimitiveBatch {
    Shadows(Range<usize>),
    Quads(Range<usize>),
    Paths(Range<usize>),
    /// Indices into [`Scene::strokes`]. See [`Scene::stroke_points`] for how to draw them.
    Strokes(Range<usize>),
    Underlines(Range<usize>),
    MonochromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    #[cfg_attr(target_os = "macos", allow(dead_code))]
    SubpixelSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    PolychromeSprites {
        texture_id: AtlasTextureId,
        range: Range<usize>,
    },
    Surfaces(Range<usize>),
    NativeViews(Range<usize>),
    /// Indices into [`Scene::composites()`].
    Composites(Range<usize>),
}

impl PrimitiveBatch {
    #[expect(missing_docs)]
    pub fn label(&self) -> String {
        match self {
            Self::Shadows(range) => format!("shadows ({})", range.len()),
            Self::Quads(range) => format!("quads ({})", range.len()),
            Self::Paths(range) => format!("paths ({})", range.len()),
            Self::Strokes(range) => format!("strokes ({})", range.len()),
            Self::Underlines(range) => format!("underlines ({})", range.len()),
            Self::MonochromeSprites { texture_id, range } => {
                format!(
                    "monochrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::SubpixelSprites { texture_id, range } => {
                format!(
                    "subpixel sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::PolychromeSprites { texture_id, range } => {
                format!(
                    "polychrome sprites ({}) on atlas {}",
                    range.len(),
                    texture_id.index
                )
            }
            Self::Surfaces(range) => format!("surfaces ({})", range.len()),
            Self::NativeViews(range) => format!("native views ({})", range.len()),
            Self::Composites(range) => format!("composites ({})", range.len()),
        }
    }
}

#[derive(Default, Debug, Copy, Clone)]
#[cfg_attr(test, derive(PartialEq))]
#[repr(C)]
#[expect(missing_docs)]
pub struct Quad {
    pub order: DrawOrder,
    pub border_style: BorderStyle,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub background: Background,
    pub border_color: Hsla,
    pub corner_radii: Corners<ScaledPixels>,
    pub border_widths: Edges<ScaledPixels>,
}

impl From<Quad> for Primitive {
    fn from(quad: Quad) -> Self {
        Primitive::Quad(quad)
    }
}

#[derive(Debug, Copy, Clone)]
#[cfg_attr(test, derive(PartialEq))]
#[repr(C)]
#[expect(missing_docs)]
pub struct Underline {
    pub order: DrawOrder,
    /// The requested thickness in device pixels, before `thickness` is rounded to whole device
    /// pixels. A wavy underline's period and amplitude scale with it, so the wave keeps its
    /// logical size at every scale factor.
    pub wave_thickness: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub thickness: ScaledPixels,
    pub wavy: PaddedBool32,
}

impl From<Underline> for Primitive {
    fn from(underline: Underline) -> Self {
        Primitive::Underline(underline)
    }
}

#[derive(Debug, Copy, Clone)]
#[cfg_attr(test, derive(PartialEq))]
#[repr(C)]
#[expect(missing_docs)]
pub struct Shadow {
    pub order: DrawOrder,
    pub blur_radius: ScaledPixels,
    pub bounds: Bounds<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub shape_bounds: Bounds<ScaledPixels>,
    pub shape_corner_radii: Corners<ScaledPixels>,
    pub inset: PaddedBool32,
    pub pad: u32, // align to 8 bytes
}

impl From<Shadow> for Primitive {
    fn from(shadow: Shadow) -> Self {
        Primitive::Shadow(shadow)
    }
}

/// The style of a border.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, JsonSchema)]
#[repr(C)]
pub enum BorderStyle {
    /// A solid border.
    #[default]
    Solid = 0,
    /// A dashed border.
    Dashed = 1,
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct MonochromeSprite {
    pub order: DrawOrder,
    pub animation: SpriteAnimationId,
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

/// Refers to an animation of the scene a sprite is inserted into.
///
/// A single `u32` so it fits the sprite's existing padding and leaves the
/// instance layout unchanged on every backend; renderers ignore it.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct SpriteAnimationId(u32);

impl SpriteAnimationId {
    /// No animation.
    pub const NONE: Self = Self(u32::MAX);
}

impl Default for SpriteAnimationId {
    fn default() -> Self {
        Self::NONE
    }
}

/// A [`TimedTransformation`] the window applies to a sprite right before
/// every present, so the scene can be presented again without being redrawn.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SpriteAnimation {
    transformation: TimedTransformation,
    center: Point<Pixels>,
    scale_factor: f32,
    base_color: Hsla,
    sprite_index: usize,
}

impl SpriteAnimation {
    pub(crate) fn new(
        transformation: TimedTransformation,
        center: Point<Pixels>,
        scale_factor: f32,
    ) -> Self {
        Self {
            transformation,
            center,
            scale_factor,
            base_color: Hsla::default(),
            sprite_index: usize::MAX,
        }
    }

    /// Contains the sprite with these bounds at any time.
    fn reach(&self, bounds: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        self.transformation
            .reach(bounds, self.center, self.scale_factor)
    }

    /// Converts the animation of an element drawn in `space` to apply to its scaled sprite.
    pub(crate) fn in_element_space(self, space: ElementSpace) -> Self {
        Self {
            // The scale factor below applies to the center too.
            center: space.point_to_window(self.center) / space.scale,
            scale_factor: self.scale_factor * space.scale,
            ..self
        }
    }
}

impl From<MonochromeSprite> for Primitive {
    fn from(sprite: MonochromeSprite) -> Self {
        Primitive::MonochromeSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct SubpixelSprite {
    pub order: DrawOrder,
    pub pad: u32, // align to 8 bytes
    pub tile: AtlasTile,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Hsla,
    pub transformation: TransformationMatrix,
}

impl From<SubpixelSprite> for Primitive {
    fn from(sprite: SubpixelSprite) -> Self {
        Primitive::SubpixelSprite(sprite)
    }
}

#[derive(Copy, Clone, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PolychromeSprite {
    pub order: DrawOrder,
    pub pad: u32,
    pub tile: AtlasTile,
    pub grayscale: PaddedBool32,
    pub opacity: f32,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub corner_radii: Corners<ScaledPixels>,
}

impl From<PolychromeSprite> for Primitive {
    fn from(sprite: PolychromeSprite) -> Self {
        Primitive::PolychromeSprite(sprite)
    }
}

#[derive(Clone, Debug)]
#[allow(missing_docs)]
pub struct PaintSurface {
    pub order: DrawOrder,
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    pub image_buffer: objc2_core_foundation::CFRetained<objc2_core_video::CVPixelBuffer>,
}

impl From<PaintSurface> for Primitive {
    fn from(surface: PaintSurface) -> Self {
        Primitive::Surface(surface)
    }
}

/// Identifies a [`crate::Hitbox`] within its window.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct HitboxId(u64);

impl HitboxId {
    pub(crate) const FIRST: Self = Self(0);

    pub(crate) fn next(self) -> Self {
        Self(self.0.wrapping_add(1))
    }

    /// A placeholder for tests where the identity of the hitbox does not matter.
    #[cfg(any(test, feature = "test-support"))]
    pub const fn placeholder() -> Self {
        Self::FIRST
    }
}

/// Identifies a [`crate::NativeView`] within its window.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct NativeViewId(u64);

impl NativeViewId {
    pub(crate) const FIRST: Self = Self(0);

    pub(crate) fn next(self) -> Self {
        Self(self.0 + 1)
    }

    /// Makes an ID for a test that needs one without a window to attach a view to.
    #[cfg(any(test, feature = "test-support"))]
    pub fn for_test(id: u64) -> Self {
        Self(id)
    }
}

/// Where a platform view shows through the scene.
///
/// The view sits beneath the window's rendered content, so the renderer
/// erases everything painted earlier within these bounds, and everything
/// painted later covers the view. The view is therefore treated as opaque.
#[derive(Clone, Copy, Debug)]
pub struct PaintNativeView {
    /// The view's position among the scene's other primitives.
    pub order: DrawOrder,
    /// The view these bounds belong to.
    pub id: NativeViewId,
    /// The hitbox that decides whether a mouse position reaches the view.
    pub hitbox_id: HitboxId,
    /// Where the view is laid out, before clipping.
    pub bounds: Bounds<ScaledPixels>,
    /// The clip applied to the view.
    pub content_mask: ContentMask<ScaledPixels>,
    /// The color to show where the view has not caught up with these bounds,
    /// or a transparent color for none.
    pub background: Hsla,
}

impl From<PaintNativeView> for Primitive {
    fn from(native_view: PaintNativeView) -> Self {
        Primitive::NativeView(native_view)
    }
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(test, derive(PartialEq))]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathPaint {
    /// The path's bounds, in device pixels.
    pub bounds: Bounds<ScaledPixels>,
    pub content_mask: ContentMask<ScaledPixels>,
    pub color: Background,
    pub even_odd: PaddedBool32,
    /// If this isn't zero, the path is a stroke. It covers everything within this distance of the
    /// curves, which are straight segments. Some can be cut off or be quadrilaterals instead; see
    /// `PathCurve`.
    pub stroke_radius: ScaledPixels,
}

#[derive(Clone, Debug)]
#[cfg_attr(test, derive(PartialEq))]
#[expect(missing_docs)]
pub struct PaintedPath {
    order: DrawOrder,
    /// Within a draw order, each group draws its tiles before its meshes.
    path_group: u32,
    pub(crate) bounds: Bounds<ScaledPixels>,
    geometry: PathGeometry,
    /// How far the path has moved since `geometry` was computed.
    offset: Point<f32>,
    paint: PathPaint,
}

/// What the GPU draws a path from.
#[derive(Clone, Debug)]
#[cfg_attr(test, derive(PartialEq))]
enum PathGeometry {
    /// Curves, or segments of a stroke, listed for each tile.
    Tiles(Rc<PathTiles>),
    /// Segments of a stroke that are each drawn by themselves.
    Mesh(Rc<StrokeMesh>),
}

/// Strokes that are drawn together: first what they cover entirely, then their edges.
#[derive(Clone, Debug, PartialEq)]
pub struct StrokeGroup {
    /// The indices of the strokes in [`Scene::strokes`]. Unless they are
    /// [`StrokeGroupKind::Opaque`], they don't overlap each other.
    pub strokes: Range<usize>,
    /// The indices of their points, in what [`Scene::stroke_points`] collected. A segment starts
    /// at each of them, unless it is [`StrokePoint::SKIPPED`].
    pub points: Range<usize>,
    /// Where the parts of their fans for caps and joins are, in what [`Scene::stroke_points`]
    /// collected.
    pub joints: Range<usize>,
    /// The points whose middles are drawn before the edges of this group, and where the parts
    /// of their fans are: those of its strokes, without the ones at its start and at its end
    /// that are too narrow to cover a pixel entirely.
    pub middles: Range<usize>,
    /// See [`StrokeGroup::middles`].
    pub middle_joints: Range<usize>,
    /// Where the bounds of the strokes before this group are, in what [`Scene::stroke_points`]
    /// collected, whose depths this group starts over with. Before drawing it, set the depth
    /// back to zero in every pixel of them in which a stroke wrote one: nothing that is drawn
    /// later is below the strokes that did. Empty for most groups.
    pub resets: Range<usize>,
    /// Every stroke has a radius of at least 2.5 device pixels and none
    /// of its joins are beveled or clipped.
    pub wide_uncut: bool,
    /// The edges of these solid-color strokes need no tests for clipped
    /// joins, reversals or a cap beside another segment. For opaque
    /// strokes this also requires that no segment has a solid middle.
    pub simple_edges: bool,
    /// What to draw for them.
    pub kind: StrokeGroupKind,
    /// What the strokes are clipped to.
    pub mask: Bounds<ScaledPixels>,
}

/// What to draw for the strokes of a [`StrokeGroup`], with the depth test that quads use.
///
/// Each segment and each fan has triangles for its middle, which are at [`StrokePaint::depth`],
/// and triangles for its edges, which fall off below [`StrokePaint::edge_depth`] towards the
/// outside of the stroke.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrokeGroupKind {
    /// Nothing shows through what the strokes cover entirely. They can overlap each other.
    ///
    /// Draw the middles without blending, writing depth. Then draw the edges, blended, without
    /// writing depth. Each stroke's are all at one depth below its middles, so none is drawn over
    /// what its stroke or a later one covers entirely. Where edges overlap, each covers its part
    /// of the pixel.
    Opaque,
    /// The strokes show what is below them, so no pixel may be drawn twice.
    ///
    /// Draw the middles, blended, writing depth. They are all at the same depth, so the depth
    /// test leaves out what was drawn before. Draw the edges twice. First keep the
    /// greatest depth in each pixel. Then blend only at that depth and mark the pixel
    /// in the stencil so ties blend only once. The group needs a fresh stencil mark
    /// or the depth pass must clear the old mark where it writes.
    Translucent,
    /// There are too few depths between two quads for a stroke, or it has more points than fans
    /// can tell apart, so all of it is at [`StrokePaint::depth`]. Draw the middles and then the
    /// edges once, blended, without writing depth or looking at the stencil. Where a stroke
    /// overlaps itself, it is drawn twice.
    Blended,
}

impl StrokeGroup {
    /// The left, top, width and height of the pixels in a target of the given size whose centers
    /// are in the mask, or nothing if there are none.
    pub fn scissor(&self, target: Size<DevicePixels>) -> Option<[u32; 4]> {
        let pixels = |edge: ScaledPixels, limit: DevicePixels| {
            ((edge.0 - 0.5).ceil().max(0.) as u32).min(limit.0.max(0) as u32)
        };
        let (left, top) = (
            pixels(self.mask.origin.x, target.width),
            pixels(self.mask.origin.y, target.height),
        );
        let corner = self.mask.bottom_right();
        let (right, bottom) = (
            pixels(corner.x, target.width),
            pixels(corner.y, target.height),
        );
        (right > left && bottom > top).then(|| [left, top, right - left, bottom - top])
    }
}

#[expect(missing_docs)]
impl PaintedPath {
    /// Bins `path` into tiles, to be filled with `color` within `content_mask`. Every renderer
    /// draws these.
    pub fn new(
        path: Path,
        scale_factor: f32,
        content_mask: ContentMask<Pixels>,
        color: Background,
    ) -> Self {
        Self::build(path, scale_factor, content_mask, color, false)
    }

    /// The same for a renderer that draws strokes as segments, which is far less work than
    /// binning them: see [`PlatformWindow::draws_stroke_segments`]. Another renderer draws
    /// nothing for a stroke that is made this way. Fills are binned into tiles all the same.
    ///
    /// Segments don't add up what a stroke covers of a pixel, as tiles do. Where parts of one
    /// stroke that aren't next to each other have an edge in the same pixel, each covers its
    /// share of what the other one left of it, which is a little off where the stroke lies
    /// right beside or over itself.
    ///
    /// [`PlatformWindow::draws_stroke_segments`]: crate::PlatformWindow::draws_stroke_segments
    pub fn with_stroke_segments(
        path: Path,
        scale_factor: f32,
        content_mask: ContentMask<Pixels>,
        color: Background,
    ) -> Self {
        Self::build(path, scale_factor, content_mask, color, true)
    }

    fn build(
        path: Path,
        scale_factor: f32,
        content_mask: ContentMask<Pixels>,
        color: Background,
        draws_stroke_segments: bool,
    ) -> Self {
        let content_mask = content_mask.scale(scale_factor);
        // The mask can be huge as well.
        let target = content_mask.bounds.intersect(&largest_render_target());
        let even_odd = path.even_odd().into();
        let stroke_radius = ScaledPixels(path.stroke_radius() * scale_factor);
        if draws_stroke_segments && let Some(mesh) = path.mesh(scale_factor, content_mask.bounds) {
            // Only gradients and patterns span the bounds of the path, and those of a stroke take
            // a while to find.
            let bounds = match color.tag {
                BackgroundTag::Solid => mesh.painted_bounds(),
                BackgroundTag::LinearGradient
                | BackgroundTag::PatternSlash
                | BackgroundTag::Checkerboard => {
                    path.stroke_bounds(scale_factor).unwrap_or_default()
                }
            };
            return Self {
                order: 0,
                path_group: 0,
                bounds: mesh.painted_bounds().intersect(&target),
                offset: Point::default(),
                paint: PathPaint {
                    bounds,
                    content_mask,
                    color,
                    even_odd,
                    stroke_radius,
                },
                geometry: PathGeometry::Mesh(Rc::new(mesh)),
            };
        }
        let mut tiles = path.bin(scale_factor, content_mask.bounds);
        tiles.retain_visible(content_mask.bounds);
        let paint = PathPaint {
            bounds: tiles.bounds(),
            content_mask,
            color,
            even_odd,
            stroke_radius,
        };
        Self {
            order: 0,
            path_group: 0,
            bounds: tiles.painted_bounds(target),
            geometry: PathGeometry::Tiles(Rc::new(tiles)),
            offset: Point::default(),
            paint,
        }
    }

    /// Whether the GPU draws each of its segments by itself, instead of tiles.
    fn is_mesh(&self) -> bool {
        match self.geometry {
            PathGeometry::Tiles(_) => false,
            PathGeometry::Mesh(_) => true,
        }
    }

    /// Whether nothing shows through it where it covers a pixel entirely.
    fn is_opaque(&self) -> bool {
        let color = &self.paint.color;
        match color.tag {
            BackgroundTag::Solid => color.solid.a >= 1.,
            BackgroundTag::LinearGradient => color.colors.iter().all(|stop| stop.color.a >= 1.),
            BackgroundTag::PatternSlash | BackgroundTag::Checkerboard => false,
        }
    }

    /// Moves the path, but not its content mask.
    fn move_by(&mut self, offset: Point<ScaledPixels>) {
        let Self {
            bounds,
            offset: total_offset,
            paint,
            order: _,
            path_group: _,
            geometry: _,
        } = self;
        bounds.origin += offset;
        *total_offset += offset.map(|offset| offset.0);
        paint.bounds.origin += offset;
    }

    pub fn tile_count(&self) -> usize {
        match &self.geometry {
            PathGeometry::Tiles(tiles) => tiles.tiles().len(),
            PathGeometry::Mesh(_) => 0,
        }
    }

    pub fn segment_count(&self) -> usize {
        match &self.geometry {
            PathGeometry::Tiles(_) => 0,
            PathGeometry::Mesh(mesh) => mesh.segment_count(),
        }
    }

    /// Whether it is a stroke whose pieces aren't all round. These need a different shader.
    pub fn is_shaped(&self) -> bool {
        match &self.geometry {
            PathGeometry::Tiles(tiles) => tiles.is_shaped(),
            PathGeometry::Mesh(_) => false,
        }
    }

    pub fn append_to(
        &self,
        paints: &mut Vec<PathPaint>,
        curves: &mut Vec<PathCurve>,
        tiles: &mut Vec<PathTile>,
    ) {
        let PathGeometry::Tiles(own_tiles) = &self.geometry else {
            return;
        };
        let path_group = paints.len() as u32;
        let curve_start = curves.len() as u32;
        paints.push(self.paint);
        curves.extend_from_slice(own_tiles.curves());
        let added_curves = &mut curves[curve_start as usize..];
        let first_tile = tiles.len();
        tiles.extend(own_tiles.tiles().iter().map(|tile| PathTile {
            paint: path_group,
            curve_start: curve_start + tile.curve_start,
            ..*tile
        }));
        if self.offset != Point::default() {
            let offset = self.offset;
            for curve in added_curves {
                curve.p0 += offset;
                curve.p1 += offset;
            }
            for tile in &mut tiles[first_tile..] {
                tile.top_left += offset;
                tile.bottom_right += offset;
                tile.reference += offset;
                tile.curves_top_left += offset;
                tile.curves_bottom_right += offset;
            }
        }
    }
}

impl From<PaintedPath> for Primitive {
    fn from(path: PaintedPath) -> Self {
        Primitive::Path(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{point, size};

    fn square(x: f32) -> Bounds<ScaledPixels> {
        Bounds {
            origin: point(ScaledPixels(x), ScaledPixels(0.)),
            size: size(ScaledPixels(10.), ScaledPixels(10.)),
        }
    }

    fn quad(x: f32) -> Quad {
        Quad {
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            ..Default::default()
        }
    }

    fn underline(x: f32) -> Underline {
        Underline {
            order: 0,
            wave_thickness: ScaledPixels(1.),
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            color: Hsla::default(),
            thickness: ScaledPixels(1.),
            wavy: false.into(),
        }
    }

    #[test]
    fn separate_fills_and_outlines_take_two_batches() -> anyhow::Result<()> {
        use crate::{PathBuilder, black, px};

        let mut scene = Scene::default();
        for x in [10., 50., 90.] {
            for mut path in [PathBuilder::fill(), PathBuilder::stroke(px(2.))] {
                path.move_to(point(px(x), px(10.)));
                path.line_to(point(px(x + 10.), px(20.)));
                path.line_to(point(px(x), px(30.)));
                path.close();
                scene.insert_primitive(PaintedPath::with_stroke_segments(
                    path.build()?,
                    1.,
                    ContentMask {
                        bounds: Bounds::new(Point::default(), size(px(120.), px(50.))),
                    },
                    black().opacity(0.5).into(),
                ));
            }
        }
        scene.finish();
        let batches = scene.batches().collect::<Vec<_>>();
        assert_eq!(batches.len(), 2, "{batches:?}");
        assert_eq!(scene.paths.len(), 3);
        assert_eq!(scene.strokes.len(), 3);
        Ok(())
    }

    #[test]
    fn appending_strokes_preserves_point_indices_and_normalizes_every_segment() -> anyhow::Result<()>
    {
        use crate::{PathBuilder, black, px};

        let mut paints = Vec::new();
        let mut points = Vec::new();
        let mut joints = Vec::new();
        let mut resets = Vec::new();
        // Exercise every tail length with zero, one and two groups of four.
        for count in 2..=10 {
            let mut scene = Scene::default();
            let mut path = PathBuilder::stroke(px(2.));
            path.move_to(point(px(10.), px(10.)));
            for i in 1..count {
                path.line_to(point(
                    px(10. + 3. * i as f32),
                    px(if i % 2 == 0 { 10. } else { 14. }),
                ));
            }
            scene.insert_primitive(PaintedPath::with_stroke_segments(
                path.build()?,
                1.,
                ContentMask {
                    bounds: Bounds::new(Point::default(), size(px(64.), px(32.))),
                },
                black().opacity(0.5).into(),
            ));
            scene.finish();

            let stroke = paints.len() as u32;
            let start = points.len();
            let end = start + count;
            let groups = scene.stroke_points(&mut paints, &mut points, &mut joints, &mut resets);
            assert_eq!(groups.len(), 1);
            assert_eq!(groups[0].points, start..end);
            assert_eq!(groups[0].middles, start..end);
            assert_eq!(points.len(), end + 1);
            assert_eq!(points[end], StrokePoint::default());
            for (i, segment) in points[start..end - 1].iter().enumerate() {
                assert_eq!(segment.stroke, stroke);
                assert_eq!(segment.length, 5.);
                assert_eq!(
                    segment.direction,
                    point(0.6, if i % 2 == 0 { 0.8 } else { -0.8 })
                );
            }
        }
        Ok(())
    }

    #[test]
    fn gentle_miters_use_the_turn_bound_but_keep_the_tip() -> anyhow::Result<()> {
        use crate::{LineJoin, PathBuilder, PathStyle, StrokeOptions, black, px};
        let mut scene = Scene::default();
        for y in [60., 124.] {
            let mut path = PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
                line_width: 20.,
                line_join: LineJoin::Miter,
                miter_limit: 8.,
                ..Default::default()
            }));
            path.move_to(point(px(10.), px(y + 28.)));
            path.line_to(point(px(60.), px(y)));
            path.line_to(point(px(110.), px(y + 28.)));
            scene.insert_primitive(PaintedPath::with_stroke_segments(
                path.build()?,
                1.,
                ContentMask {
                    bounds: Bounds::new(Point::default(), size(px(128.), px(180.))),
                },
                black().opacity(0.5).into(),
            ));
        }
        scene.finish();
        assert_eq!(scene.strokes.len(), 2);
        // The tip projects more than one radius from the center line.
        let top = scene.strokes[0].bounds.origin.y.0;
        assert!((47. ..48.55).contains(&top), "{top}");
        assert_eq!(scene.strokes[0].order, scene.strokes[1].order);
        Ok(())
    }

    #[test]
    fn stroke_groups_only_skip_corner_work_when_all_segments_allow_it() -> anyhow::Result<()> {
        use crate::{LineCap, LineJoin, PathBuilder, PathStyle, StrokeOptions, black, px};
        let group = |width, cap, join, vertices: &[(f32, f32)]| -> anyhow::Result<StrokeGroup> {
            let mut scene = Scene::default();
            let mut path = PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
                line_width: width,
                line_cap: cap,
                line_join: join,
                ..Default::default()
            }));
            for (index, &(x, y)) in vertices.iter().enumerate() {
                if index == 0 {
                    path.move_to(point(px(x), px(y)));
                } else {
                    path.line_to(point(px(x), px(y)));
                }
            }
            scene.insert_primitive(PaintedPath::with_stroke_segments(
                path.build()?,
                1.,
                ContentMask {
                    bounds: Bounds::new(Point::default(), size(px(128.), px(64.))),
                },
                black().opacity(0.5).into(),
            ));
            scene.finish();
            let groups = scene.stroke_points(
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
            );
            assert_eq!(groups.len(), 1);
            Ok(groups.into_iter().next().unwrap())
        };
        let gentle = &[(10., 10.), (30., 10.), (50., 15.)];
        let round =
            |width, points: &[(f32, f32)]| group(width, LineCap::Round, LineJoin::Round, points);
        assert!(round(1., gentle)?.simple_edges);
        assert!(round(12., gentle)?.simple_edges);
        assert!(!group(1., LineCap::Square, LineJoin::Round, gentle)?.simple_edges);
        assert!(
            !group(
                12.,
                LineCap::Butt,
                LineJoin::Bevel,
                &[(10., 10.), (30., 10.), (50., 30.)]
            )?
            .simple_edges
        );
        assert!(!round(12., &[(10., 10.), (30., 10.), (30., 30.)])?.simple_edges);
        // At 36 degrees the far cap must be more than 1.898 px away.
        for (length, simple) in [(1.88, false), (1.92, true)] {
            let x = 10. + length;
            let points = [(10., 10.), (x, 10.), (x + 8.09017, 15.87785)];
            assert_eq!(round(1., &points)?.simple_edges, simple);
        }
        for (cosine, simple) in [(0.79_f32, false), (0.81, true)] {
            let sine = (1. - cosine * cosine).sqrt();
            let points = [
                (10., 10.),
                (30., 10.),
                (30. + 10. * cosine, 10. + 10. * sine),
            ];
            assert_eq!(round(1., &points)?.simple_edges, simple);
        }
        // At this 30 degree turn the cap clears the next segment once
        // its length exceeds 1 + (1 + 7 * 0.5) / cos(30 degrees).
        for (length, simple) in [(6.1, false), (6.3, true)] {
            let x = 10. + length;
            let points = [(10., 10.), (x, 10.), (x + 0.866, 10.5), (40., 18.)];
            assert_eq!(round(12., &points)?.simple_edges, simple);
        }
        // A cap beside a tight turn can cover the other segment.
        for points in [
            [(10., 10.), (11., 10.), (18., 14.)],
            [(18., 14.), (11., 10.), (10., 10.)],
        ] {
            assert!(!round(12., &points)?.simple_edges);
        }
        Ok(())
    }

    #[test]
    fn only_long_runs_of_simple_opaque_strokes_split_a_batch() -> anyhow::Result<()> {
        use crate::{LineCap, PathBuilder, PathStyle, StrokeOptions, black, px};
        for frequent in [true, false] {
            let mut scene = Scene::default();
            for i in 0..1500 {
                let mut path =
                    PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
                        line_width: 1.,
                        line_cap: if i == 750 || (frequent && i % 50 == 0) {
                            LineCap::Square
                        } else {
                            LineCap::Round
                        },
                        ..Default::default()
                    }));
                path.move_to(point(px(4.), px(4.)));
                path.line_to(point(px(20.), px(10.)));
                scene.insert_primitive(PaintedPath::with_stroke_segments(
                    path.build()?,
                    1.,
                    ContentMask {
                        bounds: Bounds::new(Point::default(), size(px(32.), px(32.))),
                    },
                    black().into(),
                ));
            }
            scene.finish();
            let groups = scene.stroke_points(
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
            );
            if frequent {
                assert_eq!(groups.len(), 1);
                assert!(!groups[0].simple_edges);
                continue;
            }
            assert_eq!(groups.len(), 3);
            assert_eq!(groups[1].strokes, 750..751);
            assert_eq!(groups[1].points, 1500..1502);
            assert_eq!(groups[2].points, 1502..3000);
            assert!(groups[0].simple_edges && groups[2].simple_edges);
            assert!(!groups[1].simple_edges && groups[1].strokes.contains(&750));
        }
        Ok(())
    }

    #[test]
    fn wide_stroke_coverage_is_selected_per_group() -> anyhow::Result<()> {
        use crate::{LineJoin, PathBuilder, PathStyle, StrokeOptions, black, px};
        for (width, join) in [
            (4.99, LineJoin::Round),
            (8., LineJoin::Bevel),
            (8., LineJoin::MiterClip),
            (8., LineJoin::Miter),
        ] {
            let mut scene = Scene::default();
            scene.push_layer();
            // The first pair share a group. The last stroke crosses the first,
            // so it must get its own group, unaffected by the second stroke.
            for (x, width, join) in [
                (8., 6., LineJoin::Round),
                (80., width, join),
                (8., 5., LineJoin::Round),
            ] {
                let mut path =
                    PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
                        line_width: width,
                        line_join: join,
                        miter_limit: 1.1,
                        ..Default::default()
                    }));
                path.move_to(point(px(x), px(40.)));
                path.line_to(point(px(x + 15.), px(10.)));
                path.line_to(point(px(x + 30.), px(40.)));
                scene.insert_primitive(PaintedPath::with_stroke_segments(
                    path.build()?,
                    1.,
                    ContentMask {
                        bounds: Bounds::new(Point::default(), size(px(128.), px(64.))),
                    },
                    black().opacity(0.5).into(),
                ));
            }
            scene.pop_layer();
            scene.finish();
            let groups = scene.stroke_points(
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
            );
            assert_eq!(groups.len(), 2, "{join:?}");
            assert_eq!(groups[0].strokes, 0..2);
            assert!(!groups[0].wide_uncut, "{join:?}");
            assert!(groups[1].wide_uncut, "{join:?}");
        }
        Ok(())
    }

    #[test]
    fn mixed_stacks_batch_by_opacity_without_reversing_overlaps() -> anyhow::Result<()> {
        use crate::{PathBuilder, black, px};
        for layered in [false, true] {
            let mut scene = Scene::default();
            if layered {
                scene.push_layer();
            }
            for col in 0..64 {
                let x = px(10. + col as f32 * 20.);
                for top in [false, true] {
                    let mut path = PathBuilder::stroke(px(2.));
                    path.move_to(point(x, px(10.)));
                    path.line_to(point(x, px(40.)));
                    let alpha = if top == (col % 2 == 0) { 1. } else { 0.5 };
                    scene.insert_primitive(PaintedPath::with_stroke_segments(
                        path.build()?,
                        1.,
                        ContentMask {
                            bounds: Bounds::new(Point::default(), size(px(1280.), px(50.))),
                        },
                        black().opacity(alpha).into(),
                    ));
                }
            }
            if layered {
                scene.pop_layer();
            }
            scene.finish();
            let groups = scene.stroke_points(
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
                &mut Vec::new(),
            );
            assert!(
                groups.len() <= 4,
                "layered={layered}, groups={}",
                groups.len()
            );
            for col in 0..64 {
                let x = ScaledPixels(10. + col as f32 * 20.);
                let stack = scene
                    .strokes
                    .iter()
                    .filter(|stroke| stroke.bounds.left() < x && x < stroke.bounds.right())
                    .map(PaintedPath::is_opaque)
                    .collect::<Vec<_>>();
                assert_eq!(stack, [col % 2 != 0, col % 2 == 0]);
            }
        }
        Ok(())
    }

    #[test]
    fn a_layer_with_tiles_does_not_split_independent_strokes_elsewhere() -> anyhow::Result<()> {
        use crate::{PathBuilder, black, px};
        let path = |mut builder: PathBuilder, x: f32, alpha: f32| -> anyhow::Result<_> {
            builder.move_to(point(px(x), px(10.)));
            builder.line_to(point(px(x), px(40.)));
            builder.line_to(point(px(x + 5.), px(40.)));
            Ok(PaintedPath::with_stroke_segments(
                builder.build()?,
                1.,
                ContentMask {
                    bounds: Bounds::new(Point::default(), size(px(3000.), px(50.))),
                },
                black().opacity(alpha).into(),
            ))
        };
        let mut scene = Scene::default();
        for col in 0..128 {
            if col == 64 {
                scene.push_layer();
                scene.insert_primitive(path(PathBuilder::stroke(px(2.)), 2700., 1.)?);
                scene.insert_primitive(path(PathBuilder::fill(), 2700., 0.5)?);
                scene.pop_layer();
            }
            let alpha = if col % 2 == 0 { 1. } else { 0.5 };
            scene.insert_primitive(path(
                PathBuilder::stroke(px(2.)),
                10. + col as f32 * 20.,
                alpha,
            )?);
        }
        scene.finish();
        let groups = scene.stroke_points(
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
        );
        assert_eq!(groups.len(), 4);
        assert!(matches!(scene.batches().collect::<Vec<_>>().as_slice(),
            [PrimitiveBatch::Strokes(before), PrimitiveBatch::Paths(_), PrimitiveBatch::Strokes(after)]
            if before.len() == 65 && after.len() == 64));
        Ok(())
    }

    #[test]
    fn independent_stack_pairs_in_a_layer_take_two_groups() -> anyhow::Result<()> {
        use crate::{PathBuilder, black, px};
        let mut scene = Scene::default();
        scene.push_layer();
        for col in 0..64 {
            for alpha in [0.25, 0.75] {
                let x = px(10. + col as f32 * 20.);
                let mut path = PathBuilder::stroke(px(2.));
                path.move_to(point(x, px(10.)));
                path.line_to(point(x, px(40.)));
                scene.insert_primitive(PaintedPath::with_stroke_segments(
                    path.build()?,
                    1.,
                    ContentMask {
                        bounds: Bounds::new(Point::default(), size(px(1280.), px(50.))),
                    },
                    black().opacity(alpha).into(),
                ));
            }
        }
        scene.pop_layer();
        scene.finish();
        let groups = scene.stroke_points(
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
        );
        assert_eq!(groups.len(), 2);
        for (group, alpha) in groups.iter().zip([0.25, 0.75]) {
            let strokes = &scene.strokes[group.strokes.clone()];
            assert_eq!(strokes.len(), 64);
            assert!(
                strokes
                    .iter()
                    .all(|stroke| stroke.paint.color.solid.a == alpha)
            );
        }
        Ok(())
    }

    #[test]
    fn separated_translucent_strokes_in_a_layer_share_a_group() -> anyhow::Result<()> {
        use crate::{PathBuilder, black, px};
        let mut scene = Scene::default();
        assert_eq!(scene.stroke_point_count(), 0);
        scene.push_layer();
        // The third is inside the combined bounds but misses both earlier strokes.
        // The fourth crosses the first, so it needs a fresh depth and group.
        for x in [10., 90., 50., 10.] {
            let mut path = PathBuilder::stroke(px(2.));
            path.move_to(point(px(x), px(10.)));
            path.line_to(point(px(x), px(40.)));
            scene.insert_primitive(PaintedPath::with_stroke_segments(
                path.build()?,
                1.,
                ContentMask {
                    bounds: Bounds::new(Point::default(), size(px(100.), px(50.))),
                },
                black().opacity(0.5).into(),
            ));
        }
        scene.pop_layer();
        scene.finish();
        let mut points = Vec::new();
        let groups = scene.stroke_points(
            &mut Vec::new(),
            &mut points,
            &mut Vec::new(),
            &mut Vec::new(),
        );
        // Four pairs of endpoints and one sentinel, even across group boundaries.
        assert_eq!(points.len(), 9);
        assert_eq!(scene.stroke_point_count(), points.len());
        assert_eq!(points.last(), Some(&StrokePoint::default()));
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].points, 0..6);
        assert_eq!(groups[1].points, 6..8);
        assert_eq!(groups[0].strokes, 0..3);
        assert_eq!(groups[1].strokes, 3..4);
        Ok(())
    }

    #[test]
    fn counts_finished_instances_not_layer_commands_or_batches() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(quad(100.));
        scene.insert_primitive(underline(200.));
        scene.pop_layer();
        scene.finish();
        let counts = scene.primitive_counts();
        assert_eq!(counts.quads, 2);
        assert_eq!(counts.underlines, 1);
        assert_eq!(counts.total(), 3);
        scene.clear();
        assert_eq!(scene.primitive_counts().total(), 0);
    }

    fn batch_labels(scene: &mut Scene) -> Vec<String> {
        scene.finish();
        scene.batches().map(|batch| batch.label()).collect()
    }

    fn draw_orders(scene: &Scene) -> [Vec<DrawOrder>; 3] {
        [
            scene.quads.iter().map(|quad| quad.order).collect(),
            scene
                .underlines
                .iter()
                .map(|underline| underline.order)
                .collect(),
            scene.native_views.iter().map(|view| view.order).collect(),
        ]
    }

    #[test]
    fn a_native_view_in_a_layer_is_covered_by_what_the_layer_paints_after_it() {
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(0.),
            content_mask: ContentMask { bounds: square(0.) },
            background: Hsla::default(),
        });
        scene.insert_primitive(quad(0.));
        // A quad beside the view shares nothing with it, so it isn't held back.
        scene.insert_primitive(quad(20.));
        scene.pop_layer();
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "native views (1)", "quads (2)"]
        );
    }

    #[test]
    fn a_native_view_painted_twice_is_kept_where_it_was_painted_first() {
        let native_view = |hitbox_id: HitboxId, x: f32| PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            background: Hsla::default(),
        };
        let first_hitbox = HitboxId::placeholder();
        let second_hitbox = first_hitbox.next();
        let mut scene = Scene::default();
        // The quad can't be drawn with the underline it covers, so the first
        // occurrence, painted over both, is drawn after the second, which
        // overlaps nothing.
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(native_view(first_hitbox, 0.));
        scene.insert_primitive(native_view(second_hitbox, 20.));
        scene.finish();

        let shown = scene
            .native_views
            .iter()
            .map(|native_view| native_view.bounds)
            .collect::<Vec<_>>();
        assert_eq!(shown, [square(0.)]);
    }

    #[test]
    fn a_native_view_added_without_painting_it_is_kept() {
        let native_view = |id: u64| PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(id),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(0.),
            content_mask: ContentMask { bounds: square(0.) },
            background: Hsla::default(),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(native_view(1));
        scene.native_views.push(native_view(2));
        scene.finish();
        assert_eq!(scene.native_views.len(), 2);
    }

    #[test]
    fn layers_are_drawn_in_paint_order() {
        // A quad painted after a layer goes above it.
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(5.));
        assert_eq!(
            batch_labels(&mut scene),
            ["quads (1)", "underlines (2)", "quads (1)"]
        );

        // A layer goes above the layer painted before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }

    #[test]
    fn nested_layers_are_drawn_above_their_parents() {
        // A layer has one draw order, so what it paints after a nested layer
        // still goes below that layer.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(underline(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (2)", "quads (1)"]);

        // The same holds when the nested layer shares its parent's order.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.insert_primitive(quad(0.));
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        scene.insert_primitive(quad(8.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["quads (3)"]);
        assert_eq!(
            scene
                .quads
                .iter()
                .map(|quad| quad.bounds)
                .collect::<Vec<_>>(),
            [square(0.), square(8.), square(5.)]
        );

        // A layer goes above the layers nested in the layer before it.
        let mut scene = Scene::default();
        scene.push_layer();
        scene.push_layer();
        scene.insert_primitive(underline(0.));
        scene.pop_layer();
        scene.pop_layer();
        scene.push_layer();
        scene.insert_primitive(quad(5.));
        scene.pop_layer();
        assert_eq!(batch_labels(&mut scene), ["underlines (1)", "quads (1)"]);
    }

    #[test]
    fn replayed_layers_preserve_batching_across_frames() {
        let native_view = PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id: HitboxId::placeholder(),
            bounds: square(0.),
            content_mask: ContentMask { bounds: square(0.) },
            background: Hsla::default(),
        };

        let mut direct = Scene::default();
        direct.insert_primitive(quad(0.));
        // Flat layer (fast path on replay).
        direct.push_layer();
        direct.insert_primitive(underline(0.));
        direct.insert_primitive(underline(5.));
        direct.pop_layer();
        // Empty layer.
        direct.push_layer();
        direct.pop_layer();
        // Nested layer (fallback path on replay).
        direct.push_layer();
        direct.insert_primitive(underline(0.));
        direct.push_layer();
        direct.insert_primitive(quad(5.));
        direct.pop_layer();
        direct.insert_primitive(underline(5.));
        direct.pop_layer();
        // Layer with a native view (fallback path on replay).
        direct.push_layer();
        direct.insert_primitive(quad(0.));
        direct.insert_primitive(native_view);
        direct.insert_primitive(quad(0.));
        direct.pop_layer();

        let mut operations: Vec<PaintOperation<()>> = Vec::new();
        let mut open_layers: Vec<OpenLayer> = Vec::new();
        let push_layer = |ops: &mut Vec<PaintOperation<()>>, layers: &mut Vec<OpenLayer>| {
            if let Some(outer) = layers.last_mut() {
                outer.invalidate();
            }
            layers.push(OpenLayer::new(ops.len()));
            ops.push(PaintOperation::StartLayer);
        };
        let push_primitive = |ops: &mut Vec<PaintOperation<()>>,
                              layers: &mut Vec<OpenLayer>,
                              primitive: Primitive| {
            let clipped = primitive.clipped_bounds();
            if let Some(layer) = layers.last_mut() {
                layer.record_primitive(&primitive, clipped);
            }
            ops.push(PaintOperation::Primitive(primitive));
        };
        let pop_layer = |ops: &mut Vec<PaintOperation<()>>, layers: &mut Vec<OpenLayer>| {
            if let Some(layer) = layers.pop() {
                layer.finish(ops);
            }
            ops.push(PaintOperation::EndLayer);
        };

        push_primitive(&mut operations, &mut open_layers, quad(0.).into());
        // Flat layer (collapsed into FlatLayer header).
        push_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, underline(0.).into());
        push_primitive(&mut operations, &mut open_layers, underline(5.).into());
        pop_layer(&mut operations, &mut open_layers);
        assert!(matches!(operations[1], PaintOperation::FlatLayer(_)));
        // Empty layer (collapsed into empty FlatLayer header).
        push_layer(&mut operations, &mut open_layers);
        pop_layer(&mut operations, &mut open_layers);
        // Nested layer (stays StartLayer).
        push_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, underline(0.).into());
        push_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, quad(5.).into());
        pop_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, underline(5.).into());
        pop_layer(&mut operations, &mut open_layers);
        // Layer with a native view (stays StartLayer).
        push_layer(&mut operations, &mut open_layers);
        push_primitive(&mut operations, &mut open_layers, quad(0.).into());
        push_primitive(&mut operations, &mut open_layers, native_view.into());
        push_primitive(&mut operations, &mut open_layers, quad(0.).into());
        pop_layer(&mut operations, &mut open_layers);

        let expected = batch_labels(&mut direct);

        // Replay twice in a row to verify repeated replays preserve batching.
        for _ in 0..2 {
            let mut replayed = Scene::default();
            replayed.replay_operations(&operations, &mut |_, _| {});
            assert_eq!(batch_labels(&mut replayed), expected);
            assert_eq!(draw_orders(&replayed), draw_orders(&direct));
        }

        // Replaying a flat layer inside an already-open layer falls back cleanly.
        let mut nested = Scene::default();
        nested.push_layer();
        nested.replay_operations(&operations, &mut |_, _| {});
        nested.pop_layer();
        nested.finish();
        assert_eq!(nested.quads.len(), direct.quads.len());
        assert_eq!(nested.underlines.len(), direct.underlines.len());
        assert_eq!(nested.native_views.len(), direct.native_views.len());
    }
}
