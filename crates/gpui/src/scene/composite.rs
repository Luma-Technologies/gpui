//! Parts of a scene that are drawn into a texture of their own first, and then drawn into the scene
//! as one picture.

use super::{
    DrawOrder, MonochromeSprite, PaintNativeView, PaintSurface, PolychromeSprite, Primitive, Quad,
    Scene, Shadow, SpriteAnimation, SubpixelSprite, Underline,
};
use crate::{
    AtlasTile, Bounds, ContentMask, DevicePixels, Point, ScaledPixels, Size, TransformationMatrix,
    size,
};

/// No graphics API has render targets that are larger than this.
const MAX_RENDER_TARGET_SIZE: ScaledPixels = ScaledPixels(65536.);

/// Nothing outside of this is ever drawn.
pub(super) fn largest_render_target() -> Bounds<ScaledPixels> {
    Bounds {
        origin: Point::default(),
        size: size(MAX_RENDER_TARGET_SIZE, MAX_RENDER_TARGET_SIZE),
    }
}

/// How a picture is mixed with what was drawn before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum BlendMode {
    /// The picture covers what is behind it.
    #[default]
    Normal = 0,
    /// The colors are multiplied, like ink on paper: white leaves what is behind it as it is, and
    /// black stays black. Use it to highlight text without covering it.
    Multiply = 1,
}

/// How to draw a composite into the scene around it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct CompositeStyle {
    pub(crate) opacity: f32,
    pub(crate) blend_mode: BlendMode,
}

/// Draws a part of the scene as one picture. Painted between [`Scene::push_composite`] and
/// [`Scene::pop_composite`].
///
/// It refers to what that scene composites, so it can't be inserted into another one. To copy it,
/// insert the primitives of its [`Scene::composited_scene`] into a composite of the other scene,
/// and do the same for each of [`Scene::composites()`] in it.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(test, derive(PartialEq))]
pub struct PaintComposite {
    /// The composite's position among the scene's other primitives.
    pub order: DrawOrder,
    /// Everything the composite draws, in whole device pixels.
    pub content_mask: ContentMask<ScaledPixels>,
    /// The opacity of the whole picture.
    pub opacity: f32,
    /// How the picture is mixed with what is behind it.
    pub blend_mode: BlendMode,
    /// Its index in [`Scene::composited_scenes`].
    pub(super) scene: usize,
}

/// A composite that its scene is about to insert. Only [`Scene::pop_composite`] can make one, since
/// a [`PaintComposite`] means nothing without the scene it is from.
#[derive(Clone, Copy, Debug)]
pub struct CompositePrimitive(pub(super) PaintComposite);

/// The textures that a renderer draws composites into, which are reused between frames.
pub struct CompositeTargets<T> {
    /// Drawn into in the previous frame, but not yet in this one.
    idle: Vec<(Size<DevicePixels>, T)>,
    used: Vec<(Size<DevicePixels>, T)>,
}

impl<T> Default for CompositeTargets<T> {
    fn default() -> Self {
        Self {
            idle: Vec::new(),
            used: Vec::new(),
        }
    }
}

impl<T: Clone> CompositeTargets<T> {
    /// The sizes of textures are multiples of this, so that a composite that grows or shrinks a
    /// little can keep its texture.
    const SIZE_STEP: u32 = 64;

    /// Returns a texture for `composite` that nothing else in this frame uses, and how much of it
    /// to draw into, which is at most what is visible in the `viewport` that the composite is drawn
    /// into. Only calls `create` if there is none of the right size.
    ///
    /// Returns `None` if nothing is visible, so that there is nothing to draw.
    pub fn acquire<E>(
        &mut self,
        composite: &PaintComposite,
        viewport: Size<DevicePixels>,
        create: impl FnOnce(Size<DevicePixels>) -> Result<T, E>,
    ) -> Result<Option<(Size<DevicePixels>, T)>, E> {
        let Bounds { origin, size } = composite.content_mask.bounds;
        let visible = |origin: ScaledPixels, length: ScaledPixels, viewport: DevicePixels| {
            let visible = length.0.min(viewport.0 as f32 - origin.0);
            DevicePixels(visible as i32)
        };
        let viewport_size = Size {
            width: visible(origin.x, size.width, viewport.width),
            height: visible(origin.y, size.height, viewport.height),
        };
        if viewport_size.width.0 <= 0 || viewport_size.height.0 <= 0 {
            return Ok(None);
        }
        let size = viewport_size
            .map(|length| DevicePixels((length.0 as u32).next_multiple_of(Self::SIZE_STEP) as i32));
        let idle = self.idle.iter().position(|(idle, _)| *idle == size);
        let target = match idle {
            Some(index) => self.idle.swap_remove(index).1,
            None => create(size)?,
        };
        self.used.push((size, target.clone()));
        Ok(Some((viewport_size, target)))
    }

    /// Makes the textures of this frame available to the next one, and drops the ones that this
    /// frame didn't need.
    pub fn finish_frame(&mut self) {
        self.idle = std::mem::take(&mut self.used);
    }

    /// Drops all textures, such as when the device that they belong to is lost.
    pub fn clear(&mut self) {
        self.idle.clear();
        self.used.clear();
    }
}

/// What a scene goes back to once it has been painted.
pub(super) struct OpenComposite {
    parent: Scene,
    style: CompositeStyle,
}

impl Scene {
    /// Draws everything that is inserted until the matching [`Self::pop_composite`] into a texture
    /// first, and then draws that with `opacity` and `blend_mode`.
    ///
    /// Layers that are open stay open around the composite.
    ///
    /// Don't insert subpixel sprites in between. They have an alpha for each color, which the
    /// texture has no place for. [`Window`](crate::Window) paints monochrome sprites instead.
    pub fn push_composite(&mut self, opacity: f32, blend_mode: BlendMode) {
        let mut scene = self.spare_scenes.pop().unwrap_or_default();
        scene.clear();
        let parent = std::mem::replace(self, scene);
        self.open_composite = Some(Box::new(OpenComposite {
            parent,
            style: CompositeStyle {
                opacity,
                blend_mode,
            },
        }));
    }

    /// Ends the part of the scene that [`Self::push_composite`] started.
    pub fn pop_composite(&mut self) {
        debug_assert!(self.layer_stack.is_empty(), "unbalanced layers");
        let Some(open) = self.open_composite.take() else {
            debug_assert!(false, "no composite to end");
            return;
        };
        let OpenComposite { parent, style } = *open;
        let mut scene = std::mem::replace(self, parent);

        // Native views are beneath everything the window draws, so to show one, each texture above
        // it needs a hole. They are inserted in the order they are drawn in, which can differ from
        // the one they were painted in.
        for (id, hitbox_id) in &scene.native_view_paint_order {
            self.record_native_view_paint(*id, *hitbox_id);
        }
        for native_view in &scene.native_views {
            self.insert_primitive(*native_view);
        }

        let CompositeStyle {
            opacity,
            blend_mode,
        } = style;
        let bounds = scene.drawn_bounds();
        if bounds.is_empty() || opacity.is_nan() || opacity <= 0. {
            self.hidden_scenes.push(scene);
            return;
        }
        scene.move_to_origin(bounds);
        let index = self.composited_scenes.len();
        self.composited_scenes.push(scene);
        let composite = PaintComposite {
            order: 0,
            content_mask: ContentMask { bounds },
            opacity: opacity.min(1.),
            blend_mode,
            scene: index,
        };
        self.insert_primitive(Primitive::Composite(CompositePrimitive(composite)));
    }

    /// The composites that the scene draws, in the order they are drawn in once it's finished.
    pub fn composites(&self) -> &[PaintComposite] {
        &self.composites
    }

    /// The scene that the composite at `index` in [`Self::composites`] draws, in the coordinates of
    /// its texture.
    ///
    /// # Panics
    ///
    /// If there is no such composite.
    pub fn composited_scene(&self, index: usize) -> &Scene {
        &self.composited_scenes[self.composites[index].scene]
    }

    /// This scene, and the ones that are composited into it.
    pub fn for_each_scene(&self, visit: &mut impl FnMut(&Scene)) {
        visit(self);
        for scene in &self.composited_scenes {
            scene.for_each_scene(visit);
        }
    }

    /// Every tile of the atlas that the scene uses, or would use if its composites were visible.
    pub(crate) fn for_each_tile(&self, visit: &mut impl FnMut(&AtlasTile)) {
        for sprite in &self.monochrome_sprites {
            visit(&sprite.tile);
        }
        for sprite in &self.subpixel_sprites {
            visit(&sprite.tile);
        }
        for sprite in &self.polychrome_sprites {
            visit(&sprite.tile);
        }
        for scene in self.composited_scenes.iter().chain(&self.hidden_scenes) {
            scene.for_each_tile(visit);
        }
    }

    /// The whole device pixels that the scene can draw, while it's animated as well.
    fn drawn_bounds(&self) -> Bounds<ScaledPixels> {
        let render_target = largest_render_target();
        let mut drawn: Option<Bounds<ScaledPixels>> = None;
        let mut add = |bounds: Bounds<ScaledPixels>, mask: &ContentMask<ScaledPixels>| {
            // Nothing is drawn where a coordinate isn't a number, or outside of a render target.
            let Bounds { origin, size } = bounds;
            if [origin.x, origin.y, size.width, size.height]
                .iter()
                .any(|length| length.0.is_nan())
            {
                return;
            }
            let bounds = bounds.intersect(&mask.bounds).intersect(&render_target);
            if !bounds.is_empty() {
                drawn = Some(drawn.map_or(bounds, |drawn| drawn.union(&bounds)));
            }
        };
        let Self {
            shadows,
            quads,
            paths,
            strokes,
            underlines,
            monochrome_sprites,
            subpixel_sprites,
            polychrome_sprites,
            surfaces,
            native_views,
            composites,
            animations,
            composited_scenes: _,
            layer_primitives: _,
            primitive_bounds: _,
            layer_stack: _,
            layers: _,
            native_view_paint_order: _,
            layered_stroke_orders: _,
            path_group: _,
            hidden_scenes: _,
            spare_scenes: _,
            open_composite: _,
            sort_keys: _,
        } = self;
        for shadow in shadows {
            add(shadow.bounds, &shadow.content_mask);
        }
        for quad in quads {
            add(quad.bounds, &quad.content_mask);
        }
        for path in paths.iter().chain(strokes) {
            add(path.bounds, &path.paint.content_mask);
        }
        for underline in underlines {
            add(underline.bounds, &underline.content_mask);
        }
        for sprite in monochrome_sprites {
            let bounds = match animations.get(sprite.animation.0 as usize) {
                Some(animation) => animation.reach(sprite.bounds),
                None => sprite.transformation.transform_bounds(sprite.bounds),
            };
            add(bounds, &sprite.content_mask);
        }
        for sprite in subpixel_sprites {
            let bounds = sprite.transformation.transform_bounds(sprite.bounds);
            add(bounds, &sprite.content_mask);
        }
        for sprite in polychrome_sprites {
            add(sprite.bounds, &sprite.content_mask);
        }
        for surface in surfaces {
            add(surface.bounds, &surface.content_mask);
        }
        for native_view in native_views {
            add(native_view.bounds, &native_view.content_mask);
        }
        for composite in composites {
            add(composite.content_mask.bounds, &composite.content_mask);
        }
        drawn.map_or_else(Bounds::default, |drawn| {
            Bounds::from_corners(
                drawn.origin.map(|c| ScaledPixels(c.0.floor())),
                drawn.bottom_right().map(|c| ScaledPixels(c.0.ceil())),
            )
        })
    }

    /// Moves everything within `drawn_bounds`, which start at whole device pixels, to the origin.
    fn move_to_origin(&mut self, drawn_bounds: Bounds<ScaledPixels>) {
        let offset = Point::default() - drawn_bounds.origin;
        // Moving huge ones could round their origin, and thus move their other edge elsewhere.
        let move_mask = |mask: &mut ContentMask<ScaledPixels>| {
            mask.bounds = mask.bounds.intersect(&drawn_bounds);
            mask.bounds.origin += offset;
        };
        let Self {
            shadows,
            quads,
            paths,
            strokes,
            underlines,
            monochrome_sprites,
            subpixel_sprites,
            polychrome_sprites,
            surfaces,
            native_views,
            composites,
            animations,
            // These have their own coordinates.
            composited_scenes: _,
            // Draw orders stay as they are.
            layered_stroke_orders: _,
            path_group: _,
            // These are only used until the scene is painted.
            layer_primitives: _,
            primitive_bounds: _,
            layer_stack: _,
            layers: _,
            native_view_paint_order: _,
            hidden_scenes: _,
            spare_scenes: _,
            open_composite: _,
            sort_keys: _,
        } = self;
        for shadow in shadows {
            let Shadow {
                bounds,
                shape_bounds,
                content_mask,
                order: _,
                blur_radius: _,
                corner_radii: _,
                color: _,
                shape_corner_radii: _,
                inset: _,
                pad: _,
            } = shadow;
            bounds.origin += offset;
            shape_bounds.origin += offset;
            move_mask(content_mask);
        }
        for quad in quads {
            let Quad {
                bounds,
                content_mask,
                order: _,
                border_style: _,
                background: _,
                border_color: _,
                corner_radii: _,
                border_widths: _,
            } = quad;
            bounds.origin += offset;
            move_mask(content_mask);
        }
        for path in paths.iter_mut().chain(strokes) {
            path.move_by(offset);
            move_mask(&mut path.paint.content_mask);
        }
        for underline in underlines {
            let Underline {
                bounds,
                content_mask,
                order: _,
                wave_thickness: _,
                color: _,
                thickness: _,
                wavy: _,
            } = underline;
            bounds.origin += offset;
            move_mask(content_mask);
        }
        for sprite in monochrome_sprites {
            let MonochromeSprite {
                bounds,
                content_mask,
                transformation,
                order: _,
                animation: _,
                tile: _,
                color: _,
            } = sprite;
            bounds.origin += offset;
            move_mask(content_mask);
            *transformation = move_transformation(*transformation, offset);
        }
        for sprite in subpixel_sprites {
            let SubpixelSprite {
                bounds,
                content_mask,
                transformation,
                order: _,
                pad: _,
                tile: _,
                color: _,
            } = sprite;
            bounds.origin += offset;
            move_mask(content_mask);
            *transformation = move_transformation(*transformation, offset);
        }
        for sprite in polychrome_sprites {
            let PolychromeSprite {
                bounds,
                content_mask,
                order: _,
                pad: _,
                tile: _,
                grayscale: _,
                opacity: _,
                corner_radii: _,
            } = sprite;
            bounds.origin += offset;
            move_mask(content_mask);
        }
        for surface in surfaces {
            let PaintSurface {
                bounds,
                content_mask,
                order: _,
                #[cfg(any(target_os = "macos", target_os = "ios"))]
                    image_buffer: _,
            } = surface;
            bounds.origin += offset;
            move_mask(content_mask);
        }
        for native_view in native_views {
            let PaintNativeView {
                bounds,
                content_mask,
                order: _,
                id: _,
                hitbox_id: _,
                background: _,
            } = native_view;
            bounds.origin += offset;
            move_mask(content_mask);
        }
        for composite in composites {
            let PaintComposite {
                content_mask,
                order: _,
                opacity: _,
                blend_mode: _,
                scene: _,
            } = composite;
            move_mask(content_mask);
        }
        for animation in animations {
            let SpriteAnimation {
                center,
                scale_factor,
                transformation: _,
                base_color: _,
                sprite_index: _,
            } = animation;
            *center += offset.map(|offset| crate::px(offset.0 / *scale_factor));
        }
    }
}

/// The transformation that does the same to something that was moved by `offset`.
fn move_transformation(
    transformation: TransformationMatrix,
    offset: Point<ScaledPixels>,
) -> TransformationMatrix {
    TransformationMatrix::unit()
        .translate(offset)
        .compose(transformation)
        .translate(Point::default() - offset)
}

#[cfg(test)]
mod tests {
    use super::super::PaintOperation;
    use super::*;
    use crate::{
        AtlasTextureId, AtlasTextureKind, AtlasTile, Easing, HitboxId, NativeViewId, TileId,
        TimedTransformation, Transformation, point, px, turns,
    };
    use std::time::Duration;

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

    fn native_view(hitbox_id: HitboxId, x: f32) -> PaintNativeView {
        PaintNativeView {
            order: 0,
            id: NativeViewId::for_test(1),
            hitbox_id,
            bounds: square(x),
            content_mask: ContentMask { bounds: square(x) },
            background: Default::default(),
        }
    }

    fn batch_labels(scene: &Scene) -> Vec<String> {
        scene.batches().map(|batch| batch.label()).collect()
    }

    const HALF: CompositeStyle = CompositeStyle {
        opacity: 0.5,
        blend_mode: BlendMode::Normal,
    };

    #[test]
    fn composites_are_drawn_in_paint_order() {
        // In a layer, quads would otherwise share one batch.
        let operations: [PaintOperation; 14] = [
            PaintOperation::Primitive(quad(0.).into()),
            PaintOperation::StartLayer,
            PaintOperation::Primitive(quad(2.).into()),
            PaintOperation::StartComposite(HALF),
            PaintOperation::Primitive(quad(3.).into()),
            PaintOperation::StartLayer,
            PaintOperation::Primitive(quad(8.5).into()),
            PaintOperation::EndLayer,
            PaintOperation::StartComposite(CompositeStyle {
                opacity: 1.,
                blend_mode: BlendMode::Multiply,
            }),
            PaintOperation::Primitive(quad(5.).into()),
            PaintOperation::EndComposite,
            PaintOperation::EndComposite,
            PaintOperation::Primitive(quad(4.).into()),
            PaintOperation::EndLayer,
        ];
        let mut scene = Scene::default();
        // The second frame reuses what the first one allocated.
        for _ in 0..2 {
            scene.clear();
            scene.replay_operations(&operations, &mut |_, _| {});
            scene.finish();

            assert_eq!(
                batch_labels(&scene),
                ["quads (2)", "composites (1)", "quads (1)"]
            );
            assert_eq!(scene.len(), 8);
            let [composite] = &scene.composites[..] else {
                panic!("expected one composite");
            };
            // Whole pixels around what it draws.
            assert_eq!(
                composite.content_mask.bounds,
                Bounds::from_corners(
                    point(ScaledPixels(3.), ScaledPixels(0.)),
                    point(ScaledPixels(19.), ScaledPixels(10.)),
                )
            );
            assert_eq!(composite.opacity, 0.5);

            let composited = scene.composited_scene(0);
            assert_eq!(
                batch_labels(composited),
                ["quads (2)", "composites (1)"],
                "drawn after both quads that it overlaps"
            );
            let positions = composited.quads.iter().map(|quad| quad.bounds);
            assert_eq!(positions.collect::<Vec<_>>(), [square(0.), square(5.5)]);
            let nested = &composited.composites[0];
            assert_eq!(nested.blend_mode, BlendMode::Multiply);
            assert_eq!(nested.content_mask.bounds, square(2.));
            let nested = composited.composited_scene(0);
            assert_eq!(nested.quads[0].bounds, square(0.));
        }
    }

    #[test]
    fn composites_that_show_nothing_are_not_drawn() {
        let mut scene = Scene::default();
        for opacity in [0., -1., f32::NAN] {
            scene.push_composite(opacity, BlendMode::Normal);
            scene.insert_primitive(quad(0.));
            scene.pop_composite();
        }
        scene.push_composite(1., BlendMode::Multiply);
        scene.insert_primitive(Quad {
            content_mask: ContentMask {
                bounds: square(50.),
            },
            ..quad(0.)
        });
        scene.pop_composite();
        scene.finish();
        assert_eq!(scene.len(), 0);
    }

    #[test]
    fn native_views_show_through_composites() {
        let first_hitbox = HitboxId::placeholder();
        let second_hitbox = first_hitbox.next();
        let mut scene = Scene::default();
        scene.insert_primitive(quad(0.));
        scene.push_composite(0.5, BlendMode::Normal);
        scene.insert_primitive(quad(1.));
        scene.insert_primitive(native_view(first_hitbox, 0.));
        scene.insert_primitive(quad(2.));
        scene.pop_composite();
        // Painted again, which has no effect.
        scene.insert_primitive(native_view(second_hitbox, 20.));
        scene.push_composite(0.5, BlendMode::Normal);
        scene.insert_primitive(native_view(second_hitbox, 40.));
        scene.insert_primitive(quad(40.));
        scene.pop_composite();
        scene.finish();

        // What is painted before the view is covered by it, in both scenes.
        assert_eq!(
            batch_labels(&scene),
            ["quads (1)", "native views (1)", "composites (2)"]
        );
        assert_eq!(scene.native_views[0].bounds, square(0.));
        assert_eq!(scene.composites.len(), 2);
        assert_eq!(
            batch_labels(scene.composited_scene(0)),
            ["quads (1)", "native views (1)", "quads (1)"]
        );
        assert_eq!(batch_labels(scene.composited_scene(1)), ["quads (1)"]);

        // It isn't faded, so it's there even if the rest is not visible.
        let mut scene = Scene::default();
        scene.push_composite(0., BlendMode::Normal);
        scene.insert_primitive(quad(0.));
        scene.insert_primitive(native_view(first_hitbox, 0.));
        scene.pop_composite();
        scene.finish();
        assert_eq!(batch_labels(&scene), ["native views (1)"]);
    }

    #[test]
    fn native_views_in_layers_are_shown_where_they_were_painted_first() {
        let first_hitbox = HitboxId::placeholder();
        let second_hitbox = first_hitbox.next();
        let mut scene = Scene::default();
        scene.push_composite(0.5, BlendMode::Normal);
        scene.push_layer();
        scene.push_layer();
        scene.insert_primitive(native_view(first_hitbox, 0.));
        scene.pop_layer();
        // The layer around the first one is inserted before it.
        scene.insert_primitive(native_view(second_hitbox, 20.));
        scene.pop_layer();
        scene.pop_composite();
        scene.finish();
        for scene in [&scene, scene.composited_scene(0)] {
            let shown = scene.native_views.iter().map(|view| view.hitbox_id);
            assert_eq!(shown.collect::<Vec<_>>(), [first_hitbox]);
        }
    }

    #[test]
    fn textures_only_cover_what_can_be_seen() {
        let wide_quad = |x: f32, width: f32| {
            let mut bounds = square(x);
            bounds.size.width = ScaledPixels(width);
            Quad {
                bounds,
                content_mask: ContentMask { bounds },
                ..Default::default()
            }
        };
        let mut scene = Scene::default();
        scene.push_composite(0.5, BlendMode::Normal);
        scene.insert_primitive(wide_quad(-20000., 5.));
        scene.insert_primitive(wide_quad(-20000., 20003.));
        scene.insert_primitive(wide_quad(7., f32::NAN));
        scene.insert_primitive(wide_quad(f32::NAN, 5.));
        scene.insert_primitive(quad(5.));
        scene.pop_composite();
        scene.push_composite(0.5, BlendMode::Normal);
        scene.insert_primitive(wide_quad(5., f32::INFINITY));
        scene.pop_composite();
        scene.finish();
        assert_eq!(
            scene.composites[0].content_mask.bounds,
            Bounds::from_corners(
                Point::default(),
                point(ScaledPixels(15.), ScaledPixels(10.))
            )
        );
        let endless = scene.composites[1].content_mask.bounds;
        assert_eq!(endless.right(), MAX_RENDER_TARGET_SIZE);
    }

    #[test]
    fn animated_sprites_stay_within_their_composite() {
        let mask = ContentMask {
            bounds: Bounds {
                origin: Point::default(),
                size: size(ScaledPixels(1000.), ScaledPixels(1000.)),
            },
        };
        let sprite = MonochromeSprite {
            order: 0,
            animation: Default::default(),
            tile: AtlasTile {
                texture_id: AtlasTextureId {
                    index: 0,
                    kind: AtlasTextureKind::Monochrome,
                },
                tile_id: TileId(0),
                padding: 0,
                bounds: Default::default(),
            },
            bounds: Bounds {
                origin: point(ScaledPixels(430.), ScaledPixels(400.)),
                size: size(ScaledPixels(10.), ScaledPixels(10.)),
            },
            content_mask: mask,
            color: crate::black(),
            transformation: TransformationMatrix::unit(),
        };
        let end = Transformation::default()
            .with_scaling(size(-3., 2.))
            .with_translation(point(px(-20.), px(40.)))
            .with_rotation(turns(1.));
        for easing in [
            Easing::Linear,
            Easing::Quadratic,
            Easing::EaseInOut,
            Easing::EaseOutQuint,
            Easing::Heartbeat,
        ] {
            let transformation = TimedTransformation::new(Duration::from_secs(1))
                .to(end)
                .with_easing(easing);
            let animation = SpriteAnimation::new(transformation, point(px(215.), px(203.)), 2.);

            let mut direct = Scene::default();
            direct.insert_animated_sprite(sprite, animation);
            direct.finish();
            let mut scene = Scene::default();
            scene.push_composite(0.5, BlendMode::Normal);
            scene.insert_animated_sprite(sprite, animation);
            scene.pop_composite();
            scene.finish();
            assert_eq!(scene.animation_frame_interval(), Some(Duration::ZERO));

            let composite = scene.composites[0];
            let origin = composite.content_mask.bounds.origin;
            for step in 0..=100 {
                let elapsed = Duration::from_millis(step * 10);
                direct.advance_animations(elapsed);
                scene.advance_animations(elapsed);
                let drawn = |scene: &Scene| {
                    let sprite = scene.monochrome_sprites[0];
                    sprite.transformation.transform_bounds(sprite.bounds)
                };
                let expected = drawn(&direct);
                let mut actual = drawn(scene.composited_scene(0));
                actual.origin += origin;
                let error = (actual.origin - expected.origin).map(|length| length.0.abs());
                assert!(
                    error.x < 0.01 && error.y < 0.01,
                    "{actual:?} should be {expected:?} at {elapsed:?}"
                );
                let clipped = expected.intersect(&composite.content_mask.bounds);
                assert_eq!(clipped, expected, "{easing:?} leaves at {elapsed:?}");
            }
        }
    }

    #[test]
    fn textures_are_reused_and_dropped() {
        let composite = |x: f32, width: f32, height: f32| PaintComposite {
            order: 0,
            content_mask: ContentMask {
                bounds: Bounds {
                    origin: point(ScaledPixels(x), ScaledPixels(0.)),
                    size: size(ScaledPixels(width), ScaledPixels(height)),
                },
            },
            opacity: 1.,
            blend_mode: BlendMode::Normal,
            scene: 0,
        };
        let pixels = |width, height| size(DevicePixels(width), DevicePixels(height));
        let mut targets = CompositeTargets::default();
        let mut created = Vec::new();
        let mut acquire_at = |targets: &mut CompositeTargets<usize>, x, width, height| {
            let created = &mut created;
            targets
                .acquire(&composite(x, width, height), pixels(300, 200), |size| {
                    created.push(size);
                    anyhow::Ok(created.len())
                })
                .unwrap()
        };
        let mut acquire = |targets: &mut _, width, height| {
            acquire_at(targets, 0., width, height).expect("visible")
        };

        assert_eq!(acquire(&mut targets, 100., 20.), (pixels(100, 20), 1));
        // Not the same one, even though it has the same size.
        assert_eq!(acquire(&mut targets, 128., 64.), (pixels(128, 64), 2));
        // Only as large as what it is drawn into.
        assert_eq!(acquire(&mut targets, 500., 900.), (pixels(300, 200), 3));
        targets.finish_frame();

        let (_, reused) = acquire(&mut targets, 110., 30.);
        assert!([1, 2].contains(&reused));
        targets.finish_frame();

        // The other ones weren't needed in the last frame.
        assert_eq!(acquire(&mut targets, 110., 30.).1, reused);
        assert_eq!(acquire(&mut targets, 100., 20.).1, 4);
        assert_eq!(acquire(&mut targets, 300., 200.).1, 5);
        targets.clear();
        assert_eq!(acquire(&mut targets, 300., 200.).1, 6);
        // Most of it, and all of it, is beyond the right edge.
        let (visible, _) = acquire_at(&mut targets, 290., 100., 20.).expect("visible");
        assert_eq!(visible, pixels(10, 20));
        for x in [300., 400.] {
            assert_eq!(acquire_at(&mut targets, x, 100., 20.), None);
        }
        assert_eq!(
            created,
            [
                pixels(128, 64),
                pixels(128, 64),
                pixels(320, 256),
                pixels(128, 64),
                pixels(320, 256),
                pixels(320, 256),
                pixels(64, 64),
            ]
        );
    }
}
