//! The coordinates elements use while they are drawn at a scale.
//!
//! Elements inside [`scaled`](crate::scaled) are laid out, and handle input, as if they weren't
//! scaled. Everything that crosses into the rest of the window is converted here or by the
//! `Window` method it crosses in: painting, hit testing, events, input handlers, tooltips,
//! autoscroll requests and accessibility bounds.

use crate::{
    App, BackGestureEvent, Bounds, FileDropEvent, InputHandler, LayoutId, LongPressEvent,
    MouseDownEvent, MouseExitEvent, MouseMoveEvent, MousePressureEvent, MouseUpEvent, PinchEvent,
    Pixels, Point, ScaledPixels, ScrollDelta, ScrollEvent, Size, TouchDragEvent,
    TransformationMatrix, Window, point, px, util::round_to_device_pixel,
};

/// Scales outside of this range are clamped to it, so that window coordinates can always be
/// converted back.
const SCALE_RANGE: std::ops::RangeInclusive<f32> = 1e-4..=1e4;

/// How text and SVGs are rasterized inside [`scaled`](crate::scaled).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ScaleQuality {
    /// Rasterize at the size they are drawn at, up to a limit so that a large scale doesn't
    /// take up an unreasonable amount of memory. Use it for a scale that isn't changing.
    #[default]
    Sharp,
    /// Stretch images rasterized at a nearby size. Use it while the scale is changing: a zoom
    /// then needs a few sizes in total rather than a new one for each frame, and text moves
    /// smoothly instead of being aligned to whole pixels.
    Fast,
}

/// The largest images, in device pixels, that are rasterized because of a scale. Beyond them
/// images are magnified, because a zoom can go arbitrarily far.
#[derive(Clone, Copy)]
pub(crate) struct RasterLimits {
    /// The limit for [`ScaleQuality::Fast`]. It can be low because it's hard to see in motion.
    pub(super) fast: f32,
    /// The limit for [`ScaleQuality::Sharp`].
    pub(super) sharp: f32,
}

/// Maps the coordinates of the elements being drawn to those of the window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElementSpace {
    pub(crate) scale: f32,
    /// Where the elements' zero point is in the window.
    offset: Point<Pixels>,
    pub(crate) quality: ScaleQuality,
}

impl Default for ElementSpace {
    fn default() -> Self {
        Self {
            scale: 1.,
            offset: Point::default(),
            quality: ScaleQuality::Sharp,
        }
    }
}

impl ElementSpace {
    /// The space of elements drawn at `scale` within this one, with their zero point at `origin`.
    fn scaled(self, scale: f32, origin: Point<Pixels>, quality: ScaleQuality) -> Self {
        // `max` comes first because it turns NaN into a number.
        let scale = scale.max(*SCALE_RANGE.start()).min(*SCALE_RANGE.end());
        let total = (self.scale * scale)
            .max(*SCALE_RANGE.start())
            .min(*SCALE_RANGE.end());
        Self {
            scale: total,
            offset: self.point_to_window(origin),
            quality: match (self.quality, quality) {
                (ScaleQuality::Sharp, ScaleQuality::Sharp) => ScaleQuality::Sharp,
                (ScaleQuality::Fast, _) | (_, ScaleQuality::Fast) => ScaleQuality::Fast,
            },
        }
    }

    pub(crate) fn point_to_window(&self, point: Point<Pixels>) -> Point<Pixels> {
        point * self.scale + self.offset
    }

    pub(crate) fn point_from_window(&self, point: Point<Pixels>) -> Point<Pixels> {
        (point - self.offset) / self.scale
    }

    pub(crate) fn bounds_to_window(&self, bounds: Bounds<Pixels>) -> Bounds<Pixels> {
        Bounds {
            origin: self.point_to_window(bounds.origin),
            size: bounds.size.map(|length| length * self.scale),
        }
    }

    pub(crate) fn bounds_from_window(&self, bounds: Bounds<Pixels>) -> Bounds<Pixels> {
        Bounds {
            origin: self.point_from_window(bounds.origin),
            size: bounds.size.map(|length| length / self.scale),
        }
    }

    /// Rounds what elements are moved by, such as to scroll them, to whole device pixels as they
    /// are drawn. Layout instead rounds to device pixels as if there were no scale.
    pub(crate) fn snap_offset(&self, offset: Point<Pixels>, scale_factor: f32) -> Point<Pixels> {
        let scale = scale_factor * self.scale;
        offset.map(|length| px(round_to_device_pixel(length.0, scale) / scale))
    }

    /// Converts a matrix that applies to device pixels before scaling into one that applies
    /// after it.
    pub(super) fn matrix_to_window(
        &self,
        matrix: TransformationMatrix,
        scale_factor: f32,
    ) -> TransformationMatrix {
        if *self == Self::default() {
            return matrix;
        }
        let offset = self.offset.scale(scale_factor);
        let scale = |scale: f32| Size {
            width: scale,
            height: scale,
        };
        TransformationMatrix::unit()
            .translate(offset)
            .scale(scale(self.scale))
            .compose(matrix)
            .scale(scale(1. / self.scale))
            .translate(offset.map(|offset| ScaledPixels(-offset.0)))
    }

    /// The scale to rasterize an image at that is stretched to the size it is drawn at, or
    /// `None` to rasterize it at that size. It is `extent` device pixels large when it isn't
    /// scaled.
    ///
    /// For [`ScaleQuality::Fast`] this is the next power of two, so that images are shrunk to
    /// between half and all of their size, which linear filtering can do without artifacts.
    /// The limits never apply to a scale of 1 or less.
    pub(super) fn stretched_raster_scale(&self, extent: f32, limits: RasterLimits) -> Option<f32> {
        let RasterLimits { fast, sharp } = limits;
        match self.quality {
            ScaleQuality::Sharp => {
                let largest = (sharp / extent).max(1.);
                (self.scale > largest).then_some(largest)
            }
            ScaleQuality::Fast => {
                let mut scale = self.scale.log2().ceil().exp2();
                while scale > 1. && extent * scale > fast {
                    scale /= 2.;
                }
                Some(scale)
            }
        }
    }
}

/// What a scaled element that is being prepainted is in.
#[derive(Clone, Copy)]
pub(crate) struct OuterSpace {
    pub(crate) space: ElementSpace,
    pub(crate) element_offset: Point<Pixels>,
}

/// An event with a position, which elements receive in their own coordinates.
pub trait ElementSpaceEvent: Clone {
    fn from_window(&self, space: &ElementSpace) -> Self;
}

macro_rules! convert_positions {
    ($($event:ident { $($position:ident),+ })+) => {
        $(impl ElementSpaceEvent for $event {
            fn from_window(&self, space: &ElementSpace) -> Self {
                let mut event = self.clone();
                $(event.$position = space.point_from_window(self.$position);)+
                event
            }
        })+
    };
}

convert_positions! {
    MouseDownEvent { position }
    MouseUpEvent { position }
    MouseMoveEvent { position }
    MouseExitEvent { position }
    MousePressureEvent { position }
    PinchEvent { position }
    LongPressEvent { start_position, position }
    TouchDragEvent { start_position, position }
    BackGestureEvent { start_position }
}

impl ElementSpaceEvent for ScrollEvent {
    fn from_window(&self, space: &ElementSpace) -> Self {
        Self {
            position: space.point_from_window(self.position),
            delta: match self.delta {
                // Content follows the fingers at any scale.
                ScrollDelta::Pixels(delta) => ScrollDelta::Pixels(delta / space.scale),
                // Lines and pages are already relative to the element that scrolls.
                delta @ (ScrollDelta::Lines(_) | ScrollDelta::Pages(_)) => delta,
            },
            modifiers: self.modifiers,
            touch_phase: self.touch_phase,
            source: self.source,
        }
    }
}

impl ElementSpaceEvent for FileDropEvent {
    fn from_window(&self, space: &ElementSpace) -> Self {
        match self {
            Self::Entered { position, paths } => Self::Entered {
                position: space.point_from_window(*position),
                paths: paths.clone(),
            },
            Self::Pending { position } => Self::Pending {
                position: space.point_from_window(*position),
            },
            Self::Submit { position } => Self::Submit {
                position: space.point_from_window(*position),
            },
            Self::Exited => Self::Exited,
            Self::Ended => Self::Ended,
        }
    }
}

/// The input handler of an element, which can only be called in the element's space.
pub(crate) struct ElementInputHandler {
    handler: Box<dyn InputHandler>,
    space: ElementSpace,
}

impl ElementInputHandler {
    pub(crate) fn new(handler: Box<dyn InputHandler>, space: ElementSpace) -> Self {
        Self { handler, space }
    }

    /// Converts the positions that the platform and the handler exchange.
    pub(crate) fn space(&self) -> ElementSpace {
        self.space
    }

    pub(crate) fn update<R>(
        &mut self,
        window: &mut Window,
        f: impl FnOnce(&mut dyn InputHandler, &mut Window) -> R,
    ) -> R {
        window.with_element_space(self.space, |window| f(self.handler.as_mut(), window))
    }

    pub(crate) fn apple_press_and_hold_enabled(&mut self) -> bool {
        self.handler.apple_press_and_hold_enabled()
    }
}

impl Window {
    /// Draws the elements in `f` at `scale`, with their zero point at `origin`.
    pub(crate) fn with_scale<R>(
        &mut self,
        scale: f32,
        origin: Point<Pixels>,
        quality: ScaleQuality,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_paint_or_prepaint();
        let space = self.element_space.scaled(scale, origin, quality);
        self.with_element_space(space, f)
    }

    /// Like [`Self::with_scale`], for prepainting the element laid out as `root`. Layout in `f`
    /// is relative to `root` instead of to where its parent placed it.
    pub(crate) fn prepaint_with_scale<R>(
        &mut self,
        scale: f32,
        origin: Point<Pixels>,
        quality: ScaleQuality,
        root: LayoutId,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.outer_spaces.push(OuterSpace {
            space: self.element_space,
            element_offset: self.element_offset(),
        });
        let result = self.with_scale(scale, origin, quality, |window| {
            window.with_layout_root(Some(root), |window| {
                window.with_absolute_element_offset(Point::default(), f)
            })
        });
        self.outer_spaces.pop();
        result
    }

    pub(super) fn with_layout_root<R>(
        &mut self,
        root: Option<LayoutId>,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        self.invalidator.debug_assert_prepaint();
        let previous = std::mem::replace(&mut self.layout_root, root);
        let result = f(self);
        self.layout_root = previous;
        result
    }

    #[inline]
    pub(crate) fn with_element_space<R>(
        &mut self,
        space: ElementSpace,
        f: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let previous = std::mem::replace(&mut self.element_space, space);
        let result = f(self);
        self.element_space = previous;
        result
    }

    /// The scale that the elements being drawn, or the listener being run, are drawn at. See
    /// [`scaled`](crate::scaled).
    pub fn element_scale(&self) -> f32 {
        self.element_space.scale
    }

    /// Converts a position from the coordinates of the elements being drawn, or whose listener
    /// is running, to those of the window. They only differ inside
    /// [`scaled`](crate::scaled).
    pub fn element_to_window(&self, position: Point<Pixels>) -> Point<Pixels> {
        self.element_space.point_to_window(position)
    }

    /// The inverse of [`Self::element_to_window`].
    pub fn window_to_element(&self, position: Point<Pixels>) -> Point<Pixels> {
        self.element_space.point_from_window(position)
    }

    /// Runs the listener of an element drawn in `space` with the element's view of `event`.
    #[inline]
    pub(super) fn dispatch_in_element_space<E: ElementSpaceEvent>(
        &mut self,
        space: ElementSpace,
        event: &E,
        cx: &mut App,
        listener: impl FnOnce(&E, &mut Window, &mut App),
    ) {
        self.with_element_space(space, |window| {
            if space == ElementSpace::default() {
                listener(event, window, cx)
            } else {
                listener(&event.from_window(&space), window, cx)
            }
        })
    }

    /// The number of device pixels per pixel of the elements being drawn.
    #[inline]
    pub(super) fn device_scale(&self) -> f32 {
        self.scale_factor * self.element_space.scale
    }

    /// Converts a position to device pixels without rounding it.
    #[inline]
    pub(super) fn device_point(&self, position: Point<Pixels>) -> Point<ScaledPixels> {
        let scale = self.device_scale();
        let offset = self.element_space.offset;
        point(
            ScaledPixels(position.x.0 * scale + offset.x.0 * self.scale_factor),
            ScaledPixels(position.y.0 * scale + offset.y.0 * self.scale_factor),
        )
    }

    /// Converts bounds to the device pixels of their corners without rounding them.
    #[inline]
    pub(super) fn device_corners(
        &self,
        bounds: Bounds<Pixels>,
    ) -> (Point<ScaledPixels>, Point<ScaledPixels>) {
        (
            self.device_point(bounds.origin),
            self.device_point(bounds.bottom_right()),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Context, IntoElement, ParentElement, Render, Styled, TestAppContext, TextRenderingMode,
        canvas, div, px, scaled, text_system::font_resolution_tests::CountingTextSystem,
    };
    use std::sync::Arc;

    fn space(scale: f32, quality: ScaleQuality) -> ElementSpace {
        ElementSpace::default().scaled(scale, point(px(30.), px(70.)), quality)
    }

    #[test]
    fn positions_start_at_the_origin() {
        let origin = point(px(30.), px(70.));
        let outer = space(4., ScaleQuality::Sharp);
        assert_eq!(outer.point_to_window(Point::default()), origin);

        let inner = outer.scaled(0.5, point(px(50.), px(90.)), ScaleQuality::Sharp);
        assert_eq!(inner.scale, 2.);
        assert_eq!(
            inner.point_to_window(point(px(1.), px(2.))),
            point(px(232.), px(434.))
        );
        assert_eq!(
            inner.point_from_window(inner.point_to_window(origin)),
            origin
        );
    }

    #[test]
    fn everything_inside_a_changing_scale_is_fast() {
        let (sharp, fast) = (ScaleQuality::Sharp, ScaleQuality::Fast);
        for (outer, inner, expected) in [
            (sharp, sharp, sharp),
            (sharp, fast, fast),
            (fast, sharp, fast),
            (fast, fast, fast),
        ] {
            let nested = space(2., outer).scaled(2., Point::default(), inner);
            assert_eq!(nested.quality, expected);
        }
    }

    #[test]
    fn raster_scales_are_limited() {
        const LIMITS: RasterLimits = RasterLimits {
            fast: 256.,
            sharp: 1024.,
        };
        let raster_scale =
            |quality, scale, extent| space(scale, quality).stretched_raster_scale(extent, LIMITS);
        for (scale, expected) in [
            (0.3, 0.5),
            (0.5, 0.5),
            (0.51, 1.),
            (1., 1.),
            (1.01, 2.),
            (8., 8.),
            (1000., 8.),
        ] {
            let actual = raster_scale(ScaleQuality::Fast, scale, 32.);
            assert_eq!(actual, Some(expected), "at {scale}");
        }
        for (scale, expected) in [(0.3, None), (1., None), (32., None), (33., Some(32.))] {
            let actual = raster_scale(ScaleQuality::Sharp, scale, 32.);
            assert_eq!(actual, expected, "at {scale}");
        }
        // Something that is large without a scale isn't rasterized smaller, only not larger.
        assert_eq!(raster_scale(ScaleQuality::Fast, 3., 2000.), Some(1.));
        assert_eq!(raster_scale(ScaleQuality::Sharp, 1., 2000.), None);
        assert_eq!(raster_scale(ScaleQuality::Sharp, 3., 2000.), Some(1.));
    }

    #[test]
    fn text_has_no_subpixel_colors_while_its_scale_changes() {
        struct Text(f32);
        impl Render for Text {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                // The test platform doesn't support subpixel text, so enable it before the
                // text is painted.
                let enable = canvas(
                    |_, _, _| {},
                    |_, _, window, _| window.can_use_subpixel_rendering = true,
                );
                div()
                    .child(enable.size(px(1.)))
                    .child(scaled("text", self.0, div().child("abc")))
            }
        }
        let mut cx = TestAppContext::builder()
            .with_text_system(Arc::new(CountingTextSystem::new(1)))
            .build();
        cx.update(|cx| cx.set_text_rendering_mode(TextRenderingMode::Subpixel));
        let (text, mut cx) = cx.add_window_view(|_, _| Text(1.));
        let mut count = |scale: f32| {
            text.update(&mut *cx, |text, _| text.0 = scale);
            cx.update(|window, cx| {
                window.refresh();
                window.draw(cx).clear(cx);
                let scene = &window.rendered_frame.scene;
                (scene.subpixel_sprites.len(), scene.monochrome_sprites.len())
            })
        };
        assert_eq!(count(1.), (3, 0));
        assert_eq!(count(2.), (0, 3));
    }

    #[crate::test]
    fn unscaled_code_that_a_listener_reaches_sees_the_window(cx: &mut TestAppContext) {
        // Keystroke observers don't belong to an element, so nothing sets their space.
        let scales = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let _subscription = cx.update(|cx| {
            let scales = scales.clone();
            cx.observe_keystrokes(move |_, window, _| {
                scales.borrow_mut().push(window.element_scale());
            })
        });
        let (_, mut cx) = cx.add_window_view(|_, _| crate::Empty);
        cx.update(|window, cx| {
            let event = crate::KeyDownEvent {
                keystroke: crate::Keystroke::parse("a").unwrap(),
                is_held: false,
                prefer_character_input: false,
            };
            window.with_element_space(space(3., ScaleQuality::Sharp), |window| {
                window.dispatch_event(crate::PlatformInput::KeyDown(event), cx);
                assert_eq!(window.element_scale(), 3.);
            });
        });
        assert_eq!(*scales.borrow(), [1.]);
    }
}
