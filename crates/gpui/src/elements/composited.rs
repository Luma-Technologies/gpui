use crate::{
    AnyElement, App, BlendMode, Bounds, Element, ElementId, GlobalElementId, InspectorElementId,
    IntoElement, LayoutId, Pixels, Window,
};

/// Draws `child` as one picture, to fade or blend it as a whole.
///
/// The child is drawn as if the picture were opaque, and then its opacity applies once to the
/// result. So where opaque parts overlap, only the topmost one shows. With
/// [`Styled::opacity`](crate::Styled::opacity), each part is faded by itself and shows through the
/// ones above it instead, which is cheaper and looks the same if nothing overlaps.
///
/// This draws the child into a texture, also if the picture is opaque. Leave it out where it's not
/// needed, such as after fading something in.
///
/// The child is laid out and receives events as if it weren't composited. See
/// [`Window::paint_composited`] for what else to know. Deferred elements and tooltips inside the
/// child are drawn above the window's other content, so they aren't part of the picture.
///
/// # Example
///
/// ```
/// # use gpui::{BlendMode, composited, div, px, yellow, ParentElement, Styled};
/// // A card that fades out without its contents showing through each other.
/// composited(div().bg(gpui::white()).child(div().bg(gpui::red()))).opacity(0.5);
///
/// // Highlights the text beneath it, without covering it.
/// composited(div().absolute().w(px(120.)).h(px(20.)).bg(yellow())).blend_mode(BlendMode::Multiply);
/// ```
pub fn composited(child: impl IntoElement) -> Composited {
    Composited {
        opacity: 1.,
        blend_mode: BlendMode::Normal,
        child: child.into_any_element(),
    }
}

/// An element that draws its child as one picture, created with [`composited`].
pub struct Composited {
    opacity: f32,
    blend_mode: BlendMode,
    child: AnyElement,
}

impl Composited {
    /// Sets the opacity of the picture, from 0 to 1.
    pub fn opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    /// Sets how the picture is mixed with what is behind it.
    pub fn blend_mode(mut self, blend_mode: BlendMode) -> Self {
        self.blend_mode = blend_mode;
        self
    }
}

impl Element for Composited {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, ()) {
        (self.child.request_layout(window, cx), ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) {
        window.prepaint_composited(|window| self.child.prepaint(window, cx));
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut (),
        _prepaint: &mut (),
        window: &mut Window,
        cx: &mut App,
    ) {
        window.paint_composited(self.opacity, self.blend_mode, |window| {
            self.child.paint(window, cx);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AnyView, AppContext, Context, Entity, InteractiveElement, Modifiers, ParentElement, Render,
        Scene, SharedString, StatefulInteractiveElement, StyleRefinement, Styled, TestAppContext,
        TextRenderingMode, VisualTestContext, canvas, div, fill, point, px, rgb,
        text_system::font_resolution_tests::CountingTextSystem,
    };
    use std::{cell::Cell, rc::Rc, slice, sync::Arc};

    type Build<T> = Rc<dyn Fn(&T) -> AnyElement>;

    /// Draws what `build` returns for `state`.
    struct Stage<T: 'static> {
        state: T,
        build: Build<T>,
    }

    impl<T> Render for Stage<T> {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            (self.build)(&self.state)
        }
    }

    fn stage<T, E: IntoElement>(
        cx: &mut TestAppContext,
        state: T,
        build: impl Fn(&T) -> E + 'static,
    ) -> (Entity<Stage<T>>, VisualTestContext) {
        cx.add_window_view(|_, _| Stage {
            state,
            build: Rc::new(move |state| build(state).into_any_element()),
        })
    }

    fn draw(cx: &mut VisualTestContext) {
        cx.update(|window, cx| window.draw(cx).clear(cx));
    }

    fn set_state<T>(stage: &Entity<Stage<T>>, state: T, cx: &mut VisualTestContext) {
        stage.update(&mut **cx, |stage, cx| {
            stage.state = state;
            cx.notify();
        });
        draw(cx);
    }

    /// The opacity of each composite in the scene, and the ones in them.
    fn opacities(scene: &Scene) -> Vec<(f32, Vec<f32>)> {
        let composites = scene.composites.iter();
        composites
            .enumerate()
            .map(|(index, composite)| {
                let nested = scene.composited_scene(index).composites.iter();
                (composite.opacity, nested.map(|c| c.opacity).collect())
            })
            .collect()
    }

    fn alphas(scene: &Scene) -> Vec<f32> {
        let quads = scene.quads.iter();
        quads
            .map(|quad| quad.background.as_solid().unwrap().a)
            .collect()
    }

    #[crate::test]
    fn opacity_around_a_composite_applies_to_the_picture(cx: &mut TestAppContext) {
        let tile = || div().size(px(10.)).bg(rgb(0xff0000));
        let (stage, mut cx) = stage(cx, (1., 1., 1.), move |(outer, own, nested)| {
            div().opacity(*outer).child(tile()).child(
                composited(
                    div()
                        .child(tile())
                        .child(composited(tile()).opacity(*nested)),
                )
                .opacity(*own),
            )
        });
        for (state, tile_alpha, composite) in [
            // Even if it's opaque, only the rest of the picture is behind what is in it.
            ((1., 1., 1.), 1., (1., vec![1.])),
            ((1., 0.5, 1.), 1., (0.5, vec![1.])),
            ((0.5, 1., 1.), 0.5, (0.5, vec![1.])),
            ((0.5, 0.5, 0.25), 0.5, (0.25, vec![0.25])),
        ] {
            set_state(&stage, state, &mut cx);
            cx.update(|window, _| {
                let scene = &window.rendered_frame.scene;
                assert_eq!(alphas(scene), [tile_alpha], "{state:?}");
                assert_eq!(opacities(scene), slice::from_ref(&composite), "{state:?}");
                for index in 0..scene.composites.len() {
                    let alphas = alphas(scene.composited_scene(index));
                    assert!(alphas.iter().all(|alpha| *alpha == 1.), "{alphas:?}");
                }
            });
        }
    }

    #[crate::test]
    fn invisible_composites_are_still_clicked(cx: &mut TestAppContext) {
        let clicks = Rc::new(Cell::new(0));
        let (_stage, mut cx) = stage(cx, (), {
            let clicks = clicks.clone();
            move |_| {
                let clicks = clicks.clone();
                composited(
                    div()
                        .id("button")
                        .size(px(20.))
                        .bg(rgb(0xff0000))
                        .on_click(move |_, _, _| clicks.set(clicks.get() + 1)),
                )
                .opacity(0.)
            }
        });
        cx.simulate_click(point(px(5.), px(5.)), Modifiers::none());
        assert_eq!(clicks.get(), 1);
        cx.update(|window, _| assert_eq!(window.rendered_frame.scene.len(), 0));
    }

    fn cx_with_text() -> TestAppContext {
        let cx = TestAppContext::builder()
            .with_text_system(Arc::new(CountingTextSystem::new(1)))
            .build();
        cx.update(|cx| cx.set_text_rendering_mode(TextRenderingMode::Subpixel));
        cx
    }

    /// The test platform doesn't support subpixel text, so this enables it for what is painted
    /// after it.
    fn enable_subpixel_text() -> impl IntoElement {
        canvas(
            |_, _, _| {},
            |_, _, window, _| window.can_use_subpixel_rendering = true,
        )
        .size(px(1.))
    }

    /// How many glyphs have their own alpha for each color, and how many don't, in every scene.
    fn glyph_counts(cx: &mut VisualTestContext) -> (usize, usize) {
        cx.update(|window, _| {
            let mut counts = (0, 0);
            window.rendered_frame.scene.for_each_scene(&mut |scene| {
                counts.0 += scene.subpixel_sprites.len();
                counts.1 += scene.monochrome_sprites.len();
            });
            counts
        })
    }

    #[test]
    fn text_in_composites_has_no_subpixel_colors() {
        let mut cx = cx_with_text();
        let (stage, mut cx) = stage(&mut cx, 1., |opacity| {
            div()
                .child(enable_subpixel_text())
                .child(composited(div().child("abc")).opacity(*opacity))
                .child("de")
        });
        for opacity in [0.5, 1.] {
            set_state(&stage, opacity, &mut cx);
            assert_eq!(glyph_counts(&mut cx), (2, 3), "at {opacity}");
        }
    }

    struct Label {
        text: SharedString,
        renders: Rc<Cell<usize>>,
    }

    impl Render for Label {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            div()
                .child(composited(div().size(px(10.)).bg(rgb(0xff0000))).opacity(0.5))
                .child(self.text.clone())
        }
    }

    #[test]
    fn cached_views_are_drawn_again_when_they_become_part_of_a_composite() {
        let mut cx = cx_with_text();
        let renders = Rc::new(Cell::new(0));
        let label = cx.new(|_| Label {
            text: "abc".into(),
            renders: renders.clone(),
        });
        let (stage, mut cx) = stage(&mut cx, false, move |is_composited| {
            let label = AnyView::from(label.clone())
                .cached(StyleRefinement::default().size(px(100.)))
                .into_any_element();
            div()
                .child(enable_subpixel_text())
                .child(if *is_composited {
                    composited(label).into_any_element()
                } else {
                    label
                })
        });
        // The first frame turns on subpixel text.
        cx.update(|window, _| window.refresh());
        draw(&mut cx);
        for (is_composited, glyphs, composites) in [
            (false, (3, 0), vec![(0.5, vec![])]),
            (true, (0, 3), vec![(1., vec![0.5])]),
            (false, (3, 0), vec![(0.5, vec![])]),
        ] {
            set_state(&stage, is_composited, &mut cx);
            renders.set(0);
            for _ in 0..2 {
                assert_eq!(glyph_counts(&mut cx), glyphs, "{is_composited}");
                let actual = cx.update(|window, _| opacities(&window.rendered_frame.scene));
                assert_eq!(actual, composites, "{is_composited}");
                // Now the view is replayed.
                set_state(&stage, is_composited, &mut cx);
            }
            assert_eq!(renders.get(), 0, "nothing changed");
        }
    }

    #[test]
    fn cached_text_stays_the_same_when_hovering_fades_it() {
        let mut cx = cx_with_text();
        let label = cx.new(|_| Label {
            text: "abc".into(),
            renders: Rc::default(),
        });
        // Whether the mouse is above the faded element isn't known yet when it's prepainted.
        let (stage, mut cx) = stage(&mut cx, 10., move |width| {
            let label =
                AnyView::from(label.clone()).cached(StyleRefinement::default().size(px(100.)));
            div().child(enable_subpixel_text()).child(
                div()
                    .id("faded")
                    .w(px(*width))
                    .h(px(100.))
                    .hover(|style| style.opacity(0.5))
                    .child(composited(label)),
            )
        });
        cx.simulate_mouse_move(point(px(50.), px(50.)), None, Modifiers::none());
        for (width, opacity) in [(10., 1.), (90., 0.5), (90., 0.5), (10., 1.)] {
            set_state(&stage, width, &mut cx);
            assert_eq!(glyph_counts(&mut cx), (0, 3), "{width} wide");
            let actual = cx.update(|window, _| opacities(&window.rendered_frame.scene));
            assert_eq!(actual, [(opacity, vec![0.5])], "{width} wide");
        }
    }

    struct Layered;

    impl Render for Layered {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let paint = |bounds: Bounds<Pixels>, _: (), window: &mut Window, _: &mut App| {
                let quad = fill(bounds, rgb(0xff0000));
                window.paint_layer(|window| {
                    window.paint_quad(quad.clone());
                    window.paint_composited(1., BlendMode::Multiply, |window| {
                        window.paint_quad(quad.clone());
                    });
                    window.paint_quad(quad);
                });
            };
            canvas(|_, _, _| {}, paint).size(px(10.))
        }
    }

    #[crate::test]
    fn composites_keep_their_place_in_layers(cx: &mut TestAppContext) {
        let layered = cx.new(|_| Layered);
        let (stage, mut cx) = stage(cx, false, move |is_cached| {
            let layered = AnyView::from(layered.clone());
            if *is_cached {
                layered
                    .cached(StyleRefinement::default().size(px(50.)))
                    .into_any_element()
            } else {
                layered.into_any_element()
            }
        });
        for is_cached in [false, true, true] {
            set_state(&stage, is_cached, &mut cx);
            cx.update(|window, _| {
                let batches = window.rendered_frame.scene.batches();
                let labels = batches.map(|batch| batch.label()).collect::<Vec<_>>();
                assert_eq!(labels, ["quads (1)", "composites (1)", "quads (1)"]);
            });
        }
    }
}
