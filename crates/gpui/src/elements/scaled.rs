use crate::{
    AnyElement, App, Bounds, Element, ElementId, GlobalElementId, InspectorElementId, IntoElement,
    LayoutId, Pixels, Task, Window, window::ScaleQuality,
};
use std::{cell::Cell, rc::Rc, time::Duration};

/// How long the scale has to stay the same before text is drawn sharply again. It is longer
/// than the gap between two notches of a mouse wheel.
const SETTLE_DELAY: Duration = Duration::from_millis(150);

/// Draws `child` at `scale`, with its top left corner staying in place.
///
/// The child is laid out as if it weren't scaled, and takes up that much space in its parent.
/// Zooming therefore never moves its contents relative to each other, and the child doesn't
/// need to know about the scale. Nested scales multiply.
///
/// # Coordinates
///
/// Positions inside the child start at its top left corner and aren't scaled. That goes for
/// layout, bounds, content masks, hitboxes and events, and for [`Window::mouse_position`] while
/// elements are drawn and while their listeners run. It also goes for what is documented to be
/// relative to the window, such as the position of an [`anchored`](crate::anchored) element and
/// the bounds that scroll handles return. Convert positions that leave the child, such as to
/// place a menu elsewhere in the window, with [`Window::element_to_window`].
///
/// Elements don't have a position yet while they request their layout. That includes
/// [`Render::render`](crate::Render::render), unless the view is cached, so don't rely on
/// [`Window::mouse_position`] there.
///
/// Deferred elements are scaled too. Tooltips and drag previews aren't, and neither are the
/// contents of native views, though their frames are.
///
/// # Text and SVGs
///
/// While the scale is changing, text and SVGs are stretched from a few sizes. They are drawn
/// sharply once the scale has stopped changing. The `id` identifies the element between frames
/// to tell when that is.
///
/// # Example
///
/// ```
/// # use gpui::{div, px, scaled, ParentElement, Styled};
/// # let (zoom, position) = (0.5, gpui::Point::<gpui::Pixels>::default());
/// div()
///     .absolute()
///     .left(position.x)
///     .top(position.y)
///     .child(scaled("card", zoom, div().w(px(320.)).child("Laid out at 320 px")));
/// ```
pub fn scaled(id: impl Into<ElementId>, scale: f32, child: impl IntoElement) -> Scaled {
    Scaled {
        id: id.into(),
        scale,
        child: child.into_any_element(),
    }
}

/// An element that draws its child at a scale, created with [`scaled`].
pub struct Scaled {
    id: ElementId,
    scale: f32,
    child: AnyElement,
}

struct ScaledState {
    scale: f32,
    is_changing: Rc<Cell<bool>>,
    /// Replacing the task cancels it.
    settle: Option<Task<()>>,
}

impl Scaled {
    /// Notes the scale of this frame, and schedules another frame for when it has settled.
    fn update_quality(
        &self,
        id: &GlobalElementId,
        window: &mut Window,
        cx: &mut App,
    ) -> ScaleQuality {
        window.with_element_state(id, |state: Option<ScaledState>, window| {
            let mut state = state.unwrap_or_else(|| ScaledState {
                scale: self.scale,
                is_changing: Rc::default(),
                settle: None,
            });
            if state.scale.to_bits() != self.scale.to_bits() {
                state.scale = self.scale;
                state.is_changing.set(true);
                let is_changing = state.is_changing.clone();
                let view = window.current_view();
                state.settle = Some(window.spawn(cx, async move |cx| {
                    cx.background_executor().timer(SETTLE_DELAY).await;
                    is_changing.set(false);
                    cx.update(|_, cx| cx.notify(view)).ok();
                }));
            }
            let quality = if state.is_changing.get() {
                ScaleQuality::Fast
            } else {
                ScaleQuality::Sharp
            };
            (quality, state)
        })
    }
}

impl Element for Scaled {
    type RequestLayoutState = LayoutId;
    type PrepaintState = ScaleQuality;

    fn id(&self) -> Option<ElementId> {
        Some(self.id.clone())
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
    ) -> (LayoutId, LayoutId) {
        let layout_id = self.child.request_layout(window, cx);
        (layout_id, layout_id)
    }

    fn prepaint(
        &mut self,
        id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        layout_id: &mut LayoutId,
        window: &mut Window,
        cx: &mut App,
    ) -> ScaleQuality {
        let quality = self.update_quality(id.expect("the element has an id"), window, cx);
        window.prepaint_with_scale(self.scale, bounds.origin, quality, *layout_id, |window| {
            self.child.prepaint(window, cx);
        });
        quality
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        bounds: Bounds<Pixels>,
        _layout_id: &mut LayoutId,
        quality: &mut ScaleQuality,
        window: &mut Window,
        cx: &mut App,
    ) {
        window.with_scale(self.scale, bounds.origin, *quality, |window| {
            self.child.paint(window, cx);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AppContext, ClickEvent, Context, DispatchPhase, Div, DragMoveEvent, Empty, Entity,
        HitboxBehavior, InputEvent, InputHandler, InteractiveElement, KeyBinding, ListAlignment,
        ListState, Modifiers, MouseButton, MouseDownEvent, MouseMoveEvent, ParentElement,
        PathBuilder, Point, Render, ScaledPixels, ScrollAnchor, ScrollDelta, ScrollEvent,
        ScrollHandle, Size, StatefulInteractiveElement, StyleRefinement, Styled, TestAppContext,
        TimedTransformation, TouchPhase, Transformation, UTF16Selection, UniformListScrollHandle,
        VisualTestContext, anchored, canvas, deferred, div, list, pattern_slash, point, px,
        relative, rgb, size, svg, text_system::font_resolution_tests::CountingTextSystem, turns,
        uniform_list,
    };
    use std::{
        cell::RefCell,
        ops::Range,
        sync::{Arc, atomic::Ordering},
    };

    const SCALES: [f32; 4] = [0.3, 1., 1.7, 4.];
    const ORIGIN: Point<Pixels> = Point {
        x: px(40.),
        y: px(30.),
    };

    const SQUARE: &[u8] = b"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 8 8'>\
        <rect width='8' height='8'/></svg>";

    /// Draws what `build` returns at `scale`, with its top left corner at `origin`.
    struct Stage {
        scale: f32,
        origin: Point<Pixels>,
        build: Rc<dyn Fn(&mut Window, &mut App) -> AnyElement>,
    }

    impl Render for Stage {
        fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
            div().size_full().child(
                div()
                    .absolute()
                    .left(self.origin.x)
                    .top(self.origin.y)
                    .child(scaled("stage", self.scale, (self.build)(window, cx))),
            )
        }
    }

    fn stage<E: IntoElement>(
        cx: &mut TestAppContext,
        scale: f32,
        build: impl Fn(&mut Window, &mut App) -> E + 'static,
    ) -> (Entity<Stage>, VisualTestContext) {
        cx.add_window_view(|_, _| Stage {
            scale,
            origin: ORIGIN,
            build: Rc::new(move |window, cx| build(window, cx).into_any_element()),
        })
    }

    fn set_scale(stage: &Entity<Stage>, scale: f32, cx: &mut VisualTestContext) {
        stage.update(&mut **cx, |stage, cx| {
            stage.scale = scale;
            cx.notify();
        });
        draw(cx);
    }

    fn draw(cx: &mut VisualTestContext) {
        cx.run_until_parked();
        cx.update(|window, cx| window.draw(cx).clear(cx));
    }

    /// Where a position on the stage is in the window.
    fn on_stage(x: f32, y: f32, scale: f32) -> Point<Pixels> {
        ORIGIN + point(px(x), px(y)) * scale
    }

    #[track_caller]
    fn assert_near(actual: Point<Pixels>, expected: Point<Pixels>) {
        assert!(
            (actual - expected).magnitude() < 0.01,
            "{actual:?} should be {expected:?}"
        );
    }

    #[track_caller]
    fn assert_bounds_near(actual: Bounds<Pixels>, expected: Bounds<Pixels>) {
        assert_near(actual.origin, expected.origin);
        assert_near(actual.bottom_right(), expected.bottom_right());
    }

    type Log<T> = Rc<RefCell<Vec<T>>>;

    #[crate::test]
    fn clicks_land_on_what_is_drawn(cx: &mut TestAppContext) {
        let clicks: Log<(&str, Point<Pixels>, Point<Pixels>)> = Rc::default();
        let button = {
            let clicks = clicks.clone();
            move |name: &'static str| {
                let clicks = clicks.clone();
                div()
                    .id(name)
                    .debug_selector(move || name.into())
                    .absolute()
                    .w(px(20.))
                    .h(px(10.))
                    .on_click(move |event, window, _| {
                        clicks
                            .borrow_mut()
                            .push((name, event.position(), window.mouse_position()));
                    })
            }
        };
        let (stage, mut cx) = stage(cx, 1., move |_, _| {
            div()
                .size(px(200.))
                .child(button("a").left(px(50.)).top(px(20.)))
                .child(button("b").left(px(70.)).top(px(20.)))
                .child(div().absolute().left(px(100.)).top(px(60.)).child(scaled(
                    "nested",
                    2.,
                    button("nested").relative(),
                )))
        });
        for scale in SCALES {
            set_scale(&stage, scale, &mut cx);
            assert_bounds_near(
                cx.debug_bounds("b").unwrap(),
                Bounds::from_corners(on_stage(70., 20., scale), on_stage(90., 30., scale)),
            );
            assert_bounds_near(
                cx.debug_bounds("nested").unwrap(),
                Bounds::from_corners(on_stage(100., 60., scale), on_stage(140., 80., scale)),
            );
            // Just inside of the first two buttons, on both sides of their shared edge.
            for (x, y, name) in [(50.2, 20.2, "a"), (69.8, 29.8, "a"), (70.2, 20.2, "b")] {
                cx.simulate_click(on_stage(x, y, scale), Modifiers::none());
                let (clicked, event, mouse) = clicks.borrow_mut().pop().expect("no click");
                assert_eq!(clicked, name, "at {scale}");
                assert_near(event, point(px(x), px(y)));
                assert_near(mouse, point(px(x), px(y)));
            }
            for (x, y) in [(49.8, 25.), (90.2, 25.), (75., 19.8), (75., 30.2)] {
                cx.simulate_click(on_stage(x, y, scale), Modifiers::none());
                assert_eq!(clicks.borrow().len(), 0, "({x}, {y}) at {scale}");
            }

            // Its positions start at its own corner, and it is drawn at twice the scale.
            cx.simulate_click(on_stage(139., 79., scale), Modifiers::none());
            let (clicked, event, mouse) = clicks.borrow_mut().pop().expect("no click");
            assert_eq!(clicked, "nested");
            assert_near(event, point(px(19.5), px(9.5)));
            assert_near(mouse, point(px(19.5), px(9.5)));
        }
        cx.simulate_mouse_move(point(px(7.), px(8.)), None, Modifiers::none());
        cx.update(|window, _| assert_eq!(window.mouse_position(), point(px(7.), px(8.))));
    }

    #[crate::test]
    fn layout_depends_on_neither_scale_nor_position(cx: &mut TestAppContext) {
        let seen: Log<Bounds<Pixels>> = Rc::default();
        let (stage, mut cx) = stage(cx, 1., {
            let seen = seen.clone();
            move |_, _| {
                let record = || {
                    let seen = seen.clone();
                    canvas(
                        move |bounds, _, _| seen.borrow_mut().push(bounds),
                        |_, _, _, _| {},
                    )
                    .w(px(11.))
                    .h(px(7.))
                };
                // Centering an odd size in an even one, and thirds, end between pixels.
                div()
                    .w(px(100.))
                    .child("Words that wrap onto several lines at this width")
                    .child(div().flex().justify_center().child(record()))
                    .child(
                        div()
                            .flex()
                            .children((0..3).map(|_| div().w(relative(1. / 3.)).child(record()))),
                    )
            }
        });
        draw(&mut cx);
        let expected = seen.take();
        assert_eq!(expected.len() % 4, 0);
        let expected = &expected[..4];
        for scale in SCALES {
            // Both sides of zero, because halves round toward it.
            for origin in [-20., -0.3, 0.4, 33.7] {
                stage.update(&mut *cx, |stage, _| {
                    stage.origin = point(px(origin), px(10.))
                });
                set_scale(&stage, scale, &mut cx);
                let seen = seen.take();
                assert_eq!(&seen[seen.len() - 4..], expected, "{scale} at {origin}");
            }
        }
    }

    /// Prepaints a scaled element and undoes it, then draws another.
    struct Retries(Log<Bounds<Pixels>>);

    impl Element for Retries {
        type RequestLayoutState = [(LayoutId, AnyElement); 2];
        type PrepaintState = ();

        fn id(&self) -> Option<ElementId> {
            None
        }

        fn source_location(&self) -> Option<&'static core::panic::Location<'static>> {
            None
        }

        fn request_layout(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            window: &mut Window,
            cx: &mut App,
        ) -> (LayoutId, Self::RequestLayoutState) {
            let children = [0, 1].map(|index: usize| {
                let child = div().size(px(10.)).child(div().size(px(5.)));
                let mut child = scaled(index, 2., child).into_any_element();
                (child.request_layout(window, cx), child)
            });
            let ids = [children[0].0, children[1].0];
            let mut style = crate::Style::default();
            style.padding.left = px(25.).into();
            (window.request_layout(style, ids, cx), children)
        }

        fn prepaint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            children: &mut Self::RequestLayoutState,
            window: &mut Window,
            cx: &mut App,
        ) {
            let [(first_id, first), (_, second)] = children;
            let before = window.layout_bounds(*first_id);
            let undone: Result<(), ()> = window.transact(|window| {
                first.prepaint(window, cx);
                Err(())
            });
            assert_eq!(undone, Err(()));
            second.prepaint(window, cx);
            let after = window.layout_bounds(*first_id);
            self.0.borrow_mut().extend([before, after]);
        }

        fn paint(
            &mut self,
            _: Option<&GlobalElementId>,
            _: Option<&InspectorElementId>,
            _: Bounds<Pixels>,
            [_, (_, second)]: &mut Self::RequestLayoutState,
            _: &mut (),
            window: &mut Window,
            cx: &mut App,
        ) {
            second.paint(window, cx);
        }
    }

    #[crate::test]
    fn parents_still_see_where_they_placed_a_scaled_element(cx: &mut TestAppContext) {
        let seen: Log<Bounds<Pixels>> = Rc::default();
        let (_stage, mut cx) = stage(cx, 1., {
            let seen = seen.clone();
            move |_, _| Retries(seen.clone())
        });
        draw(&mut cx);
        for bounds in seen.take() {
            let expected = Bounds::new(point(px(25.), px(0.)), size(px(10.), px(10.)));
            assert_eq!(bounds, expected);
        }
    }

    #[crate::test]
    fn painting_is_scaled(cx: &mut TestAppContext) {
        let (stage, mut cx) = stage(cx, 1., |_, _| {
            div()
                .size(px(100.))
                .overflow_hidden()
                .child(
                    div()
                        .absolute()
                        .left(px(80.))
                        .top(px(20.))
                        .size(px(40.))
                        .rounded(px(10.))
                        .border(px(5.))
                        .border_color(rgb(0xff0000))
                        .bg(pattern_slash(rgb(0x00ff00), 1., 4.)),
                )
                .child(
                    canvas(
                        |_, _, _| {},
                        |bounds, _, window, _| {
                            let mut path = PathBuilder::fill();
                            path.move_to(bounds.origin);
                            path.line_to(bounds.top_right());
                            path.line_to(bounds.bottom_right());
                            window.paint_path(path.build().unwrap(), rgb(0x0000ff));
                        },
                    )
                    .absolute()
                    .left(px(10.))
                    .top(px(50.))
                    .size(px(30.)),
                )
        });
        for scale in SCALES {
            set_scale(&stage, scale, &mut cx);
            cx.update(|window, _| {
                let factor = window.scale_factor();
                let to_device = |position: Point<Pixels>| position.scale(factor);
                let near = |actual: ScaledPixels, expected: ScaledPixels| {
                    assert!((actual - expected).0.abs() <= 1., "{actual:?} {expected:?}");
                };
                let near_points = |actual: Point<ScaledPixels>, expected: Point<ScaledPixels>| {
                    near(actual.x, expected.x);
                    near(actual.y, expected.y);
                };

                // The border and the inside may be separate quads.
                let quads = window.painted_quads();
                assert!(!quads.is_empty());
                let pattern = pattern_slash(rgb(0x00ff00), 1., 4.).scale_pattern(scale);
                assert!(quads.iter().any(|quad| quad.background == pattern));
                assert!(quads.iter().any(|quad| !quad.border_color.is_transparent()));
                for quad in &quads {
                    near_points(quad.bounds.origin, to_device(on_stage(80., 20., scale)));
                    near_points(
                        quad.bounds.bottom_right(),
                        to_device(on_stage(120., 60., scale)),
                    );
                    let clip = to_device(on_stage(100., 100., scale));
                    let mask = quad.content_mask.bounds.bottom_right();
                    assert!(mask.x <= clip.x.ceil() && mask.y <= clip.y.ceil());
                    if !quad.border_color.is_transparent() {
                        near(
                            quad.corner_radii.top_left,
                            ScaledPixels(10. * scale * factor),
                        );
                        near(quad.border_widths.top, ScaledPixels(5. * scale * factor));
                    }
                }

                let paths = window.painted_path_bounds();
                let [path] = paths.as_slice() else {
                    panic!("expected one path")
                };
                near_points(path.origin, to_device(on_stage(10., 50., scale)));
                near_points(path.bottom_right(), to_device(on_stage(40., 80., scale)));
            });
        }
    }

    #[crate::test]
    fn clipped_parts_do_not_get_clicks(cx: &mut TestAppContext) {
        let clicks = Rc::new(Cell::new(0));
        let (stage, mut cx) = stage(cx, 1., {
            let clicks = clicks.clone();
            move |_, _| {
                let clicks = clicks.clone();
                div().size(px(50.)).overflow_hidden().child(
                    div()
                        .id("large")
                        .size(px(100.))
                        .on_click(move |_, _, _| clicks.set(clicks.get() + 1)),
                )
            }
        });
        for scale in SCALES {
            set_scale(&stage, scale, &mut cx);
            clicks.set(0);
            cx.simulate_click(on_stage(49., 49., scale), Modifiers::none());
            assert_eq!(clicks.get(), 1);
            cx.simulate_click(on_stage(51., 49., scale), Modifiers::none());
            assert_eq!(clicks.get(), 1, "clicked a clipped part at {scale}");
        }
    }

    #[crate::test]
    fn hitboxes_can_be_tested_at_local_positions(cx: &mut TestAppContext) {
        let hovered: Log<bool> = Rc::default();
        let (stage, mut cx) = stage(cx, 1., {
            let hovered = hovered.clone();
            move |_, _| {
                let hovered = hovered.clone();
                canvas(
                    |bounds, window, _| window.insert_hitbox(bounds, HitboxBehavior::Normal),
                    move |_, hitbox, window, _| {
                        window.on_mouse_event(move |event: &MouseDownEvent, phase, window, _| {
                            if phase == DispatchPhase::Bubble {
                                let hovered_here = hitbox.is_hovered_at(event.position, window);
                                assert_eq!(hovered_here, hitbox.is_hovered(window));
                                hovered.borrow_mut().push(hovered_here);
                            }
                        });
                    },
                )
                .size(px(50.))
            }
        });
        for scale in SCALES {
            set_scale(&stage, scale, &mut cx);
            for x in [49., 51.] {
                let position = on_stage(x, 10., scale);
                cx.simulate_mouse_down(position, MouseButton::Left, Modifiers::none());
            }
            assert_eq!(hovered.take(), [true, false], "at {scale}");
        }
    }

    #[crate::test]
    fn deferred_elements_are_drawn_where_they_are_laid_out(cx: &mut TestAppContext) {
        let (stage, mut cx) = stage(cx, 1., |_, _| {
            div().p(px(10.)).child(deferred(
                div().debug_selector(|| "deferred".into()).size(px(20.)),
            ))
        });
        for scale in SCALES {
            set_scale(&stage, scale, &mut cx);
            assert_bounds_near(
                cx.debug_bounds("deferred").unwrap(),
                Bounds::from_corners(on_stage(10., 10., scale), on_stage(30., 30., scale)),
            );
        }
    }

    #[crate::test]
    fn popovers_follow_the_mouse_at_large_scales(cx: &mut TestAppContext) {
        let position = Rc::new(Cell::new(Point::default()));
        let (stage, mut cx) = stage(cx, 20., {
            let position = position.clone();
            move |_, _| {
                deferred(
                    anchored()
                        .position(position.get())
                        .child(div().debug_selector(|| "popover".into()).size(px(10.))),
                )
            }
        });
        for x in [3., 3.2, 3.45] {
            position.set(point(px(x), px(1.)));
            set_scale(&stage, 20., &mut cx);
            let bounds = cx.debug_bounds("popover").unwrap();
            let distance = (bounds.origin - on_stage(x, 1., 20.)).magnitude();
            assert!(distance <= 0.51, "{distance} away from {x}");
        }
    }

    #[crate::test]
    fn scrolled_content_follows_the_fingers(cx: &mut TestAppContext) {
        let handle = ScrollHandle::new();
        let (stage, mut cx) = stage(cx, 1., {
            let handle = handle.clone();
            move |_, _| {
                div()
                    .id("scroll")
                    .size(px(100.))
                    .overflow_y_scroll()
                    .track_scroll(&handle)
                    .child(div().h(px(1000.)))
            }
        });
        for scale in SCALES {
            handle.set_offset(Point::default());
            set_scale(&stage, scale, &mut cx);
            cx.simulate_scroll(on_stage(50., 50., scale), point(px(0.), px(-34.)));
            assert_near(handle.offset(), point(px(0.), px(-34.) / scale));

            handle.set_offset(Point::default());
            cx.simulate_event(ScrollEvent {
                position: on_stage(50., 50., scale),
                delta: ScrollDelta::Lines(point(0., -1.)),
                touch_phase: TouchPhase::Moved,
                ..Default::default()
            });
            let lines = handle.offset();
            assert!(lines.y < px(0.));
            assert_near(
                lines,
                point(px(0.), -cx.update(|window, _| window.line_height())),
            );
        }
    }

    #[crate::test]
    fn drawn_content_moves_by_as_much_as_the_scroll(cx: &mut TestAppContext) {
        fn row(height: f32) -> Div {
            div().h(px(height)).w_full().bg(rgb(0xff0000))
        }
        type Build = Box<dyn Fn() -> AnyElement>;
        let scrollers: [fn() -> Build; 3] = [
            || {
                Box::new(|| {
                    div()
                        .id("div")
                        .size(px(30.))
                        .overflow_y_scroll()
                        .child(row(500.))
                        .into_any_element()
                })
            },
            || {
                let state = ListState::new(50, ListAlignment::Top, px(0.)).measure_all();
                Box::new(move || {
                    list(state.clone(), |_, _, _| row(10.).into_any_element())
                        .size(px(30.))
                        .into_any_element()
                })
            },
            || {
                let handle = UniformListScrollHandle::new();
                Box::new(move || {
                    let rows = uniform_list("uniform", 50, |range, _, _| {
                        range.map(|_| row(10.)).collect()
                    });
                    rows.track_scroll(&handle).size(px(30.)).into_any_element()
                })
            },
        ];
        for (index, scroller) in scrollers.into_iter().enumerate() {
            for scale in [1., 1.7, 5., 20.] {
                let build = scroller();
                let (_stage, mut cx) = stage(cx, scale, move |_, _| build());
                for scrolled in 1..=6 {
                    cx.simulate_scroll(on_stage(15., 15., scale), point(px(0.), px(-1.)));
                    draw(&mut cx);
                    cx.update(|window, _| {
                        let quads = window.painted_quads();
                        let top = quads.iter().map(|quad| quad.bounds.top().0);
                        let top = top.reduce(f32::min).unwrap();
                        let expected = (ORIGIN.y.0 - scrolled as f32) * window.scale_factor();
                        assert!(
                            (top - expected).abs() <= 1.,
                            "{top} should be {expected} in scroller {index} at {scale}"
                        );
                    });
                }
            }
        }
    }

    #[crate::test]
    fn scrolling_locks_to_an_axis_at_the_same_distance_at_every_scale(cx: &mut TestAppContext) {
        let handle = ScrollHandle::new();
        let (stage, mut cx) = stage(cx, 1., {
            let handle = handle.clone();
            move |_, _| {
                let mut scroller = div()
                    .id("scroll")
                    .size(px(100.))
                    .overflow_scroll()
                    .track_scroll(&handle)
                    .child(div().size(px(1000.)));
                scroller.style().restrict_scroll_to_axis = Some(true);
                scroller
            }
        });
        for scale in SCALES {
            handle.set_offset(Point::default());
            set_scale(&stage, scale, &mut cx);
            for (delta, touch_phase) in [
                (point(px(0.), px(-2.)), TouchPhase::Started),
                // Too short to leave the vertical axis, and then long enough.
                (point(px(-5.), px(0.)), TouchPhase::Moved),
                (point(px(-8.), px(-1.)), TouchPhase::Moved),
            ] {
                cx.simulate_event(ScrollEvent {
                    position: on_stage(20., 20., scale),
                    delta: ScrollDelta::Pixels(delta),
                    touch_phase,
                    ..Default::default()
                });
            }
            assert_near(handle.offset(), point(px(-8.), px(-2.)) / scale);
        }
    }

    #[crate::test]
    fn drags_start_after_the_same_distance_at_every_scale(cx: &mut TestAppContext) {
        let moves: Log<(Point<Pixels>, Bounds<Pixels>)> = Rc::default();
        let (stage, mut cx) = stage(cx, 1., {
            let moves = moves.clone();
            move |_, _| {
                let moves = moves.clone();
                div()
                    .id("drag")
                    .size(px(100.))
                    .on_drag((), |_, _, _, cx| cx.new(|_| Empty))
                    .on_drag_move(move |event: &DragMoveEvent<()>, _, _| {
                        moves
                            .borrow_mut()
                            .push((event.event.position, event.bounds));
                    })
            }
        });
        for scale in SCALES {
            set_scale(&stage, scale, &mut cx);
            let start = on_stage(50., 50., scale);
            cx.simulate_mouse_down(start, MouseButton::Left, Modifiers::none());
            let step = |x: f32| start + point(px(x), px(0.));
            cx.simulate_mouse_move(step(1.5), MouseButton::Left, Modifiers::none());
            assert!(!cx.update(|_, cx| cx.has_active_drag()), "at {scale}");
            cx.simulate_mouse_move(step(3.), MouseButton::Left, Modifiers::none());
            assert!(cx.update(|_, cx| cx.has_active_drag()), "at {scale}");
            cx.simulate_mouse_move(step(6.), MouseButton::Left, Modifiers::none());
            let (position, bounds) = moves.borrow_mut().pop().unwrap();
            assert_near(position, point(px(50. + 6. / scale), px(50.)));
            assert_eq!(
                bounds,
                Bounds::new(Point::default(), size(px(100.), px(100.)))
            );
            cx.simulate_mouse_up(step(6.), MouseButton::Left, Modifiers::none());
        }
    }

    #[crate::test]
    fn popovers_are_scaled_and_stay_in_the_window(cx: &mut TestAppContext) {
        let clicks: Log<Point<Pixels>> = Rc::default();
        let (stage, mut cx) = stage(cx, 1., {
            let clicks = clicks.clone();
            move |_, _| {
                let clicks = clicks.clone();
                div().size(px(20.)).overflow_hidden().child(deferred(
                    anchored()
                        .position(point(px(10.), px(10.)))
                        .snap_to_window()
                        .child(
                            div()
                                .id("popover")
                                .debug_selector(|| "popover".into())
                                .w(px(100.))
                                .h(px(50.))
                                .on_click(move |event, _, _| {
                                    clicks.borrow_mut().push(event.position())
                                }),
                        ),
                ))
            }
        });
        for scale in SCALES {
            set_scale(&stage, scale, &mut cx);
            assert_bounds_near(
                cx.debug_bounds("popover").unwrap(),
                Bounds::from_corners(on_stage(10., 10., scale), on_stage(110., 60., scale)),
            );
            cx.simulate_click(on_stage(105., 55., scale), Modifiers::none());
            assert_near(clicks.borrow_mut().pop().unwrap(), point(px(105.), px(55.)));
        }

        // Without room to the right, it moves until it touches the window's edge.
        let viewport = cx.update(|window, _| window.viewport_size());
        stage.update(&mut *cx, |stage, _| {
            stage.origin.x = viewport.width - px(60.);
        });
        set_scale(&stage, 2., &mut cx);
        let bounds = cx.debug_bounds("popover").unwrap();
        assert!(
            (bounds.right() - viewport.width).abs() <= px(1.),
            "{bounds:?}"
        );
        assert!((bounds.size.width - px(200.)).abs() < px(0.01));
    }

    #[crate::test]
    fn zooming_during_a_press_does_not_start_a_drag(cx: &mut TestAppContext) {
        let clicks: Log<ClickEvent> = Rc::default();
        let (stage, mut cx) = stage(cx, 1., {
            let clicks = clicks.clone();
            move |_, _| {
                let clicks = clicks.clone();
                div()
                    .id("card")
                    .size(px(100.))
                    .on_drag((), |_, _, _, cx| cx.new(|_| Empty))
                    .on_click(move |event, _, _| clicks.borrow_mut().push(event.clone()))
            }
        });
        let start = on_stage(40., 40., 1.);
        cx.simulate_mouse_down(start, MouseButton::Left, Modifiers::none());
        set_scale(&stage, 2., &mut cx);
        let end = start + point(px(1.), px(0.));
        cx.simulate_mouse_move(end, MouseButton::Left, Modifiers::none());
        assert!(!cx.update(|_, cx| cx.has_active_drag()));

        cx.simulate_mouse_up(end, MouseButton::Left, Modifiers::none());
        let clicks = clicks.take();
        let [ClickEvent::Mouse(click)] = clicks.as_slice() else {
            panic!("expected one click: {clicks:?}")
        };
        // Both are where the mouse is on the card at its new scale.
        assert_near(click.down.position, point(px(20.), px(20.)));
        assert_near(click.up.position, point(px(20.5), px(20.)));
    }

    #[crate::test]
    fn scroll_anchors_work_across_scales(cx: &mut TestAppContext) {
        let handle = ScrollHandle::new();
        let anchor = ScrollAnchor::for_handle(handle.clone());
        let (stage, mut cx) = stage(cx, 1., {
            let (handle, anchor) = (handle.clone(), anchor.clone());
            move |_, _| {
                let target = div()
                    .id("target")
                    .h(px(10.))
                    .anchor_scroll(Some(anchor.clone()));
                div()
                    .id("scroll")
                    .size(px(100.))
                    .overflow_y_scroll()
                    .track_scroll(&handle)
                    .child(div().h(px(200.)))
                    .child(scaled(
                        "inner",
                        2.,
                        div().h(px(1000.)).pt(px(30.)).child(target),
                    ))
            }
        });
        for scale in SCALES {
            for start in [px(0.), px(-57.)] {
                handle.set_offset(point(px(0.), start));
                set_scale(&stage, scale, &mut cx);
                cx.update(|window, cx| anchor.scroll_to(window, cx));
                cx.platform_window().simulate_scheduled_frame();
                draw(&mut cx);
                // The padding is drawn at twice its size, whatever the scale of the container.
                assert_near(handle.offset(), point(px(0.), px(-260.)));
            }
        }
    }

    #[crate::test]
    fn scroll_anchors_ignore_the_scroll_around_their_container(cx: &mut TestAppContext) {
        let (outer, inner) = (ScrollHandle::new(), ScrollHandle::new());
        let anchor = ScrollAnchor::for_handle(inner.clone());
        let (_stage, mut cx) = stage(cx, 1., {
            let (outer, inner, anchor) = (outer.clone(), inner.clone(), anchor.clone());
            move |_, _| {
                let target = div()
                    .id("target")
                    .h(px(10.))
                    .anchor_scroll(Some(anchor.clone()));
                let content = scaled("content", 2., div().h(px(1000.)).pt(px(30.)).child(target));
                div()
                    .id("outer")
                    .size(px(100.))
                    .overflow_y_scroll()
                    .track_scroll(&outer)
                    .child(
                        div()
                            .id("inner")
                            .size(px(100.))
                            .overflow_y_scroll()
                            .track_scroll(&inner)
                            .child(div().h(px(200.)))
                            .child(content),
                    )
                    .child(div().h(px(500.)))
            }
        });
        // Each rounds to nothing by itself, but not together.
        let offset = point(
            px(0.),
            px(-0.4) / cx.update(|window, _| window.scale_factor()),
        );
        outer.set_offset(offset);
        inner.set_offset(offset);
        cx.update(|window, _| window.refresh());
        draw(&mut cx);
        cx.update(|window, cx| anchor.scroll_to(window, cx));
        cx.platform_window().simulate_scheduled_frame();
        assert_eq!(inner.offset(), point(px(0.), px(-260.)));
    }

    #[crate::test]
    fn scroll_anchors_ignore_the_rounding_of_scrollers_in_between(cx: &mut TestAppContext) {
        for is_deferred in [false, true] {
            let (outer, inner) = (ScrollHandle::new(), ScrollHandle::new());
            let anchor = ScrollAnchor::for_handle(outer.clone());
            let (_stage, mut cx) = stage(cx, 1., {
                let (outer, inner, anchor) = (outer.clone(), inner.clone(), anchor.clone());
                move |_, _| {
                    let target = div()
                        .id("target")
                        .h(px(10.))
                        .anchor_scroll(Some(anchor.clone()));
                    let target = if is_deferred {
                        deferred(target).into_any_element()
                    } else {
                        target.into_any_element()
                    };
                    let content =
                        scaled("content", 2., div().h(px(1000.)).pt(px(30.)).child(target));
                    div()
                        .id("outer")
                        .size(px(100.))
                        .overflow_y_scroll()
                        .track_scroll(&outer)
                        .child(div().h(px(200.)))
                        .child(
                            div()
                                .id("inner")
                                .h(px(500.))
                                .overflow_y_scroll()
                                .track_scroll(&inner)
                                .child(content),
                        )
                }
            });
            // Each rounds to nothing by itself, but not together.
            let offset = point(
                px(0.),
                px(-0.4) / cx.update(|window, _| window.scale_factor()),
            );
            outer.set_offset(offset);
            inner.set_offset(offset);
            cx.update(|window, _| window.refresh());
            draw(&mut cx);
            cx.update(|window, cx| anchor.scroll_to(window, cx));
            cx.platform_window().simulate_scheduled_frame();
            assert_eq!(outer.offset(), point(px(0.), px(-260.)), "{is_deferred}");
        }
    }

    #[crate::test]
    fn pending_tooltips_follow_the_zoom(cx: &mut TestAppContext) {
        let built: Log<Point<Pixels>> = Rc::default();
        let (stage, mut cx) = stage(cx, 2., {
            let built = built.clone();
            move |_, _| {
                let built = built.clone();
                div().id("owner").size(px(100.)).tooltip(move |window, cx| {
                    built.borrow_mut().push(window.mouse_position());
                    cx.new(|_| Empty).into()
                })
            }
        });
        for (zoomed_to, expected) in [(1., None), (4., Some(point(px(37.5), px(5.))))] {
            set_scale(&stage, 2., &mut cx);
            cx.simulate_mouse_move(on_stage(75., 10., 2.), None, Modifiers::none());
            // The mouse doesn't move. At a scale of 1 it is no longer over the owner.
            set_scale(&stage, zoomed_to, &mut cx);
            cx.advance_clock(Duration::from_secs(2));
            draw(&mut cx);
            assert_eq!(built.take().first().copied(), expected);
            cx.simulate_mouse_move(point(px(0.), px(0.)), None, Modifiers::none());
            draw(&mut cx);
        }
    }

    #[crate::test]
    fn hover_changes_from_zooming_are_local(cx: &mut TestAppContext) {
        let hovers: Log<(bool, Point<Pixels>)> = Rc::default();
        let (stage, mut cx) = stage(cx, 2., {
            let hovers = hovers.clone();
            move |_, _| {
                let hovers = hovers.clone();
                div()
                    .id("owner")
                    .size(px(100.))
                    .on_hover(move |hovered, window, _| {
                        hovers
                            .borrow_mut()
                            .push((*hovered, window.mouse_position()));
                    })
            }
        });
        cx.simulate_mouse_move(on_stage(75., 25., 2.), None, Modifiers::none());
        set_scale(&stage, 1., &mut cx);
        set_scale(&stage, 1., &mut cx);
        assert_eq!(
            hovers.take(),
            [
                (true, point(px(75.), px(25.))),
                (false, point(px(150.), px(50.)))
            ]
        );
    }

    #[crate::test]
    fn tooltips_appear_at_the_mouse(cx: &mut TestAppContext) {
        struct Tooltip;
        impl Render for Tooltip {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div()
                    .debug_selector(|| "tooltip".into())
                    .w(px(30.))
                    .h(px(10.))
            }
        }
        let (stage, mut cx) = stage(cx, 1., |_, _| {
            div()
                .id("owner")
                .size(px(100.))
                .tooltip(|_, cx| cx.new(|_| Tooltip).into())
        });
        let mut offset = None;
        for scale in [1., 0.3, 4.] {
            set_scale(&stage, scale, &mut cx);
            cx.simulate_mouse_move(on_stage(200., 0., scale), None, Modifiers::none());
            draw(&mut cx);
            assert_eq!(cx.debug_bounds("tooltip"), None);

            let mouse = on_stage(80., 90., scale);
            cx.simulate_mouse_move(mouse, None, Modifiers::none());
            cx.advance_clock(Duration::from_secs(2));
            draw(&mut cx);
            let bounds = cx.debug_bounds("tooltip").expect("no tooltip");
            assert_eq!(bounds.size, size(px(30.), px(10.)));
            assert_near(
                bounds.origin - mouse,
                *offset.get_or_insert(bounds.origin - mouse),
            );
            // It stays while the mouse is over its owner.
            draw(&mut cx);
            assert!(cx.debug_bounds("tooltip").is_some(), "at {scale}");

            // It stays where it is while its owner zooms.
            set_scale(&stage, scale * 1.2, &mut cx);
            assert_eq!(cx.debug_bounds("tooltip"), Some(bounds));
        }
    }

    #[crate::test]
    fn transformed_svgs_are_scaled(cx: &mut TestAppContext) {
        let turned = Transformation::translate(point(px(8.), px(3.))).with_rotation(turns(0.125));
        let period = Duration::from_secs(1);
        let start = move || svg().size(px(20.)).text_color(rgb(0xff0000)).data(SQUARE);
        let (stage, mut cx) = stage(cx, 1., move |_, _| {
            div()
                .p(px(10.))
                .child(start().with_transformation(turned))
                .child(
                    start().with_timed_transformation(
                        TimedTransformation::new(period)
                            .from(turned)
                            .to(turned.with_scaling(size(2., 2.))),
                    ),
                )
        });
        // Where the first corner of both SVGs ends up on the stage.
        let corners = |scale: f32, cx: &mut VisualTestContext| {
            cx.update(|window, _| {
                let factor = window.scale_factor();
                window.rendered_frame.scene.advance_animations(period / 2);
                let mut corners: Vec<_> = window
                    .painted_monochrome_sprites()
                    .iter()
                    .map(|sprite| {
                        let corner = sprite.bounds.origin;
                        let moved = sprite
                            .transformation
                            .transform_bounds(Bounds::new(corner, Size::default()))
                            .origin;
                        (moved.map(|value| px(value.0 / factor)) - ORIGIN) / scale
                    })
                    .collect();
                corners.sort_by(|a, b| a.y.0.total_cmp(&b.y.0));
                corners
            })
        };
        draw(&mut cx);
        let expected = corners(1., &mut cx);
        assert_eq!(expected.len(), 2);
        assert!((expected[1] - expected[0] - point(px(0.), px(20.))).magnitude() > 1.);
        for scale in SCALES {
            for settle in [Duration::ZERO, SETTLE_DELAY] {
                set_scale(&stage, scale, &mut cx);
                cx.advance_clock(settle);
                draw(&mut cx);
                for (corner, expected) in corners(scale, &mut cx).iter().zip(&expected) {
                    // The size rounds to device pixels before it is transformed.
                    let distance = (*corner - *expected).magnitude() * f64::from(scale);
                    assert!(distance < 2., "{corner:?} {expected:?} at {scale}");
                }
            }
        }
    }

    #[crate::test]
    fn key_and_action_listeners_see_local_mouse_positions(cx: &mut TestAppContext) {
        crate::actions!(scaled_tests, [Act]);
        cx.update(|cx| cx.bind_keys([KeyBinding::new("a", Act, None)]));
        let focus = cx.update(|cx| cx.focus_handle());
        let seen: Log<(&str, Point<Pixels>)> = Rc::default();
        let (stage, mut cx) = stage(cx, 1., {
            let (focus, seen) = (focus.clone(), seen.clone());
            move |_, _| {
                let record = |name| {
                    let seen = seen.clone();
                    move |window: &mut Window| {
                        seen.borrow_mut().push((name, window.mouse_position()))
                    }
                };
                let (action, key, modifiers) =
                    (record("action"), record("key"), record("modifiers"));
                div()
                    .size(px(50.))
                    .track_focus(&focus)
                    .on_action(move |_: &Act, window, _| action(window))
                    .on_key_down(move |_, window, _| key(window))
                    .on_modifiers_changed(move |_, window, _| modifiers(window))
            }
        });
        cx.update(|window, cx| window.focus(&focus, cx));
        for scale in SCALES {
            set_scale(&stage, scale, &mut cx);
            cx.simulate_mouse_move(on_stage(20., 30., scale), None, Modifiers::none());
            seen.take();
            cx.simulate_keystrokes("a b");
            cx.simulate_modifiers_change(Modifiers::shift());
            let seen = seen.take();
            let names: Vec<_> = seen.iter().map(|(name, _)| *name).collect();
            assert_eq!(names, ["action", "key", "modifiers"]);
            for (_, position) in seen {
                assert_near(position, point(px(20.), px(30.)));
            }
        }
    }

    /// A text field whose characters are 10 by 20 pixels large, and which notes where the mouse
    /// is when it receives text.
    struct Field(Bounds<Pixels>, Log<Point<Pixels>>);

    impl InputHandler for Field {
        fn selected_text_range(
            &mut self,
            _: bool,
            _: &mut Window,
            _: &mut App,
        ) -> Option<UTF16Selection> {
            Some(UTF16Selection {
                range: 3..3,
                reversed: false,
            })
        }

        fn marked_text_range(&mut self, _: &mut Window, _: &mut App) -> Option<Range<usize>> {
            None
        }

        fn text_for_range(
            &mut self,
            _: Range<usize>,
            _: &mut Option<Range<usize>>,
            _: &mut Window,
            _: &mut App,
        ) -> Option<String> {
            None
        }

        fn replace_text_in_range(
            &mut self,
            _: Option<Range<usize>>,
            _: &str,
            window: &mut Window,
            _: &mut App,
        ) {
            self.1.borrow_mut().push(window.mouse_position());
        }

        fn replace_and_mark_text_in_range(
            &mut self,
            _: Option<Range<usize>>,
            _: &str,
            _: Option<Range<usize>>,
            _: &mut Window,
            _: &mut App,
        ) {
        }

        fn unmark_text(&mut self, _: &mut Window, _: &mut App) {}

        fn bounds_for_range(
            &mut self,
            range: Range<usize>,
            _: &mut Window,
            _: &mut App,
        ) -> Option<Bounds<Pixels>> {
            Some(Bounds::new(
                self.0.origin + point(px(10.) * range.start as f32, px(0.)),
                size(px(10.) * range.len() as f32, px(20.)),
            ))
        }

        fn selection_bounds_for_range(
            &mut self,
            range: Range<usize>,
            window: &mut Window,
            cx: &mut App,
        ) -> Vec<Bounds<Pixels>> {
            self.bounds_for_range(range, window, cx)
                .into_iter()
                .collect()
        }

        fn character_index_for_point(
            &mut self,
            position: Point<Pixels>,
            _: &mut Window,
            _: &mut App,
        ) -> Option<usize> {
            Some(((position.x - self.0.left()) / px(10.)) as usize)
        }
    }

    #[crate::test]
    fn text_input_uses_window_coordinates(cx: &mut TestAppContext) {
        let focus = cx.update(|cx| cx.focus_handle());
        let typed_at: Log<Point<Pixels>> = Rc::default();
        let (stage, mut cx) = stage(cx, 1., {
            let (focus, typed_at) = (focus.clone(), typed_at.clone());
            move |_, _| {
                let (focus, typed_at) = (focus.clone(), typed_at.clone());
                div().p(px(5.)).track_focus(&focus).child(
                    canvas(
                        |_, _, _| {},
                        move |bounds, _, window, cx| {
                            let field = Field(bounds, typed_at.clone());
                            window.handle_input(&focus, field, cx);
                        },
                    )
                    .w(px(100.))
                    .h(px(20.)),
                )
            }
        });
        cx.update(|window, cx| window.focus(&focus, cx));
        for scale in SCALES {
            set_scale(&stage, scale, &mut cx);
            cx.simulate_mouse_move(on_stage(20., 30., scale), None, Modifiers::none());
            cx.simulate_input("a");
            let mut handler = cx
                .update(|window, _| window.platform_window.take_input_handler())
                .expect("no input handler");
            let expected =
                Bounds::from_corners(on_stage(25., 5., scale), on_stage(45., 25., scale));
            assert_bounds_near(handler.bounds_for_range(2..4).unwrap(), expected);
            let selection = handler.selection_bounds_for_range(2..4);
            assert_eq!(selection.len(), 1);
            assert_bounds_near(selection[0], expected);
            assert_eq!(
                handler.character_index_for_point(on_stage(39., 10., scale)),
                Some(3)
            );
            let caret = cx.update(|window, cx| handler.selected_bounds(window, cx).unwrap());
            assert_near(caret.origin, on_stage(35., 5., scale));

            handler.replace_text_in_range(None, "b");
            cx.update(|window, cx| handler.dispatch_input("c", window, cx));
            let typed_at = typed_at.take();
            assert_eq!(typed_at.len(), 3);
            for position in typed_at {
                assert_near(position, point(px(20.), px(30.)));
            }
        }
    }

    #[crate::test]
    fn accessibility_nodes_use_window_coordinates(cx: &mut TestAppContext) {
        let incremented_at = Rc::new(Cell::new(0.));
        let (stage, mut cx) = stage(cx, 1., {
            let incremented_at = incremented_at.clone();
            move |_, _| {
                let incremented_at = incremented_at.clone();
                div().p(px(10.)).child(
                    div()
                        .id("button")
                        .role(accesskit::Role::Button)
                        .on_a11y_action(accesskit::Action::Increment, move |_, window, _| {
                            incremented_at.set(window.element_scale());
                        })
                        .w(px(40.))
                        .h(px(20.)),
                )
            }
        });
        cx.simulate_accessibility_activation();
        for scale in SCALES {
            set_scale(&stage, scale, &mut cx);
            cx.update(|window, cx| {
                let update = window.last_a11y_tree_update().unwrap();
                let (target_node, node) = update
                    .nodes
                    .iter()
                    .find(|(_, node)| node.role() == accesskit::Role::Button)
                    .unwrap();
                let bounds = node.bounds().unwrap();
                let request = accesskit::ActionRequest {
                    action: accesskit::Action::Increment,
                    target_tree: update.tree_id,
                    target_node: *target_node,
                    data: None,
                };
                window.handle_a11y_action(request, cx);
                assert_eq!(incremented_at.get(), scale);
                let expected_origin = on_stage(10., 10., scale).scale(window.scale_factor());
                let expected_far = on_stage(50., 30., scale).scale(window.scale_factor());
                for (actual, expected) in [
                    (bounds.x0, expected_origin.x),
                    (bounds.y0, expected_origin.y),
                    (bounds.x1, expected_far.x),
                    (bounds.y1, expected_far.y),
                ] {
                    assert!((actual - f64::from(expected.0)).abs() <= 1.);
                }
            });
        }
    }

    #[crate::test]
    fn lists_scroll_to_what_a_scaled_item_asks_for(cx: &mut TestAppContext) {
        struct Items(ListState, f32);
        impl Render for Items {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let scale = self.1;
                list(self.0.clone(), move |_, _, _| {
                    // Asks for the row at 100, which is drawn at 100 * scale.
                    let row = canvas(
                        |bounds, window, _| {
                            window.request_autoscroll(Bounds::new(
                                bounds.origin + point(px(0.), px(100.)),
                                size(px(10.), px(10.)),
                            ))
                        },
                        |_, _, _, _| {},
                    );
                    div()
                        .h(px(400.))
                        .child(scaled("item", scale, row.size(px(10.))))
                        .into_any_element()
                })
                .w(px(100.))
                .h(px(100.))
            }
        }
        for scale in [0.5, 1., 2.] {
            let state = ListState::new(1, ListAlignment::Top, px(0.));
            let (_, mut cx) = cx.add_window_view(|_, _| Items(state.clone(), scale));
            draw(&mut cx);
            let offset = state.logical_scroll_top().offset_in_item;
            let expected = (px(110.) * scale - px(100.)).max(px(0.));
            assert!(
                (offset - expected).abs() < px(0.01),
                "{offset:?} at {scale}"
            );
        }
    }

    #[crate::test]
    fn cached_views_are_drawn_again_at_a_new_scale(cx: &mut TestAppContext) {
        struct Inner(Rc<Cell<usize>>);
        impl Render for Inner {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                self.0.set(self.0.get() + 1);
                div().size(px(10.)).bg(rgb(0xff0000))
            }
        }
        let renders = Rc::new(Cell::new(0));
        let inner = cx.new(|_| Inner(renders.clone()));
        let (stage, mut cx) = stage(cx, 1., move |_, _| {
            crate::AnyView::from(inner.clone()).cached(StyleRefinement::default().size(px(10.)))
        });
        for scale in [2., 5., 1.] {
            set_scale(&stage, scale, &mut cx);
            cx.advance_clock(SETTLE_DELAY);
            draw(&mut cx);
            let width = cx.update(|window, _| {
                window.painted_quads()[0].bounds.size.width.0 / window.scale_factor()
            });
            assert_eq!(width, 10. * scale);
        }
        renders.set(0);
        set_scale(&stage, 1., &mut cx);
        assert_eq!(renders.get(), 0, "nothing changed");
    }

    #[crate::test]
    fn listeners_can_draw_and_dispatch(cx: &mut TestAppContext) {
        let seen: Log<Point<Pixels>> = Rc::default();
        let target = on_stage(10., 10., 2.);
        let (_stage, mut cx) = stage(cx, 2., {
            let seen = seen.clone();
            move |_, _| {
                let seen = seen.clone();
                canvas(
                    |_, _, _| {},
                    move |_, _, window, _| {
                        window.on_mouse_event(move |_: &MouseDownEvent, phase, window, cx| {
                            if phase == DispatchPhase::Bubble {
                                window.draw(cx).clear(cx);
                                let event = MouseMoveEvent {
                                    position: target,
                                    ..Default::default()
                                };
                                window.dispatch_event(event.to_platform_input(), cx);
                                assert_eq!(window.element_scale(), 2.);
                            }
                        });
                        window.on_mouse_event(move |event: &MouseMoveEvent, phase, _, _| {
                            if phase == DispatchPhase::Bubble {
                                seen.borrow_mut().push(event.position);
                            }
                        });
                    },
                )
                .size(px(50.))
            }
        });
        cx.simulate_mouse_down(on_stage(40., 40., 2.), MouseButton::Left, Modifiers::none());
        assert_eq!(seen.borrow().last(), Some(&point(px(10.), px(10.))));
        cx.update(|window, _| assert_eq!(window.element_scale(), 1.));
    }

    #[crate::test]
    fn unusable_scales_are_clamped(cx: &mut TestAppContext) {
        let (stage, mut cx) = stage(cx, 1., |_, _| {
            div()
                .id("content")
                .size(px(100.))
                .bg(rgb(0xff0000))
                .child("text")
                .on_click(|_, _, _| {})
        });
        for scale in [0., -1., f32::NAN, f32::INFINITY, 1e-30, 1e30] {
            set_scale(&stage, scale, &mut cx);
            cx.simulate_click(ORIGIN, Modifiers::none());
            cx.update(|window, _| {
                for quad in window.painted_quads() {
                    assert!(quad.bounds.size.width.0.is_finite());
                }
            });
        }
    }

    fn stage_with_text(
        scale: f32,
        text_system: &Arc<CountingTextSystem>,
    ) -> (TestAppContext, Entity<Stage>, VisualTestContext) {
        let mut cx = TestAppContext::builder()
            .with_text_system(text_system.clone())
            .build();
        let (stage, window) = stage(&mut cx, scale, |_, _| {
            div().text_size(px(16.)).child("abcdef")
        });
        (cx, stage, window)
    }

    #[test]
    fn zooming_reuses_glyph_images_until_it_stops() {
        let text_system = Arc::new(CountingTextSystem::new(1));
        let (_app, stage, mut cx) = stage_with_text(1., &text_system);
        let glyphs = || text_system.rasterize_calls.load(Ordering::SeqCst);
        let at_rest = glyphs();
        assert!(at_rest > 0);

        // A hundred frames from 1 to about 2.7 need the images for up to 2 and up to 4.
        let mut scale = 1.;
        for _ in 0..100 {
            scale *= 1.01;
            set_scale(&stage, scale, &mut cx);
            cx.advance_clock(Duration::from_millis(16));
        }
        let while_zooming = glyphs() - at_rest;
        assert!(
            while_zooming <= 2 * 6,
            "{while_zooming} images for six letters"
        );

        // It is drawn once more by itself, now in the exact size.
        let sprite_width = |cx: &mut VisualTestContext| {
            cx.update(|window, _| {
                let sprite = window.painted_monochrome_sprites()[0];
                (
                    sprite.bounds.size.width.0,
                    sprite.tile.bounds.size.width.0 as f32,
                )
            })
        };
        let (drawn, image) = sprite_width(&mut cx);
        assert!(drawn < image, "{drawn} should be shrunk from {image}");
        let before = glyphs();
        cx.advance_clock(SETTLE_DELAY);
        cx.run_until_parked();
        cx.platform_window().simulate_scheduled_frame();
        assert!(glyphs() > before);
        let (drawn, image) = sprite_width(&mut cx);
        assert_eq!(drawn, image);

        let settled = glyphs();
        draw(&mut cx);
        assert_eq!(glyphs(), settled);
    }

    #[test]
    fn images_stay_small_at_extreme_scales() {
        let mut cx = TestAppContext::builder()
            .with_text_system(Arc::new(CountingTextSystem::new(1)))
            .build();
        let (stage, mut cx) = stage(&mut cx, 1., |_, _| {
            div()
                .text_size(px(16.))
                .child("a")
                .child(svg().size(px(10.)).text_color(rgb(0xff0000)).data(SQUARE))
        });
        // This text system's images start 2 device pixels below the baseline.
        let baseline = cx.update(|window, _| {
            let sprites = window.painted_monochrome_sprites();
            let top = sprites.iter().map(|sprite| sprite.bounds.top().0);
            (top.reduce(f32::min).unwrap() - 2.) / window.scale_factor() - ORIGIN.y.0
        });
        // Moves what is `y` pixels from the top into the window.
        let mut show = |y: f32, scale: f32, settle: Duration| {
            stage.update(&mut *cx, |stage, _| stage.origin.y = px(100. - y * scale));
            set_scale(&stage, scale, &mut cx);
            cx.advance_clock(settle);
            draw(&mut cx);
            cx.update(|window, _| {
                let sprites = window.painted_monochrome_sprites();
                let [sprite] = sprites else {
                    panic!("expected one image in the window: {sprites:#?}")
                };
                let image = sprite.tile.bounds.size.width.0 as f32;
                (image, sprite.bounds.size.width.0 / image)
            })
        };
        // This text system's images are 8 pixels wide at any size, so how much one is stretched
        // tells which font size it was asked for: 32 device pixels times the scale.
        let (_, stretch) = show(baseline, 1e4, SETTLE_DELAY);
        assert_eq!(stretch, 32. * 1e4 / 1024.);
        let (_, stretch) = show(baseline, 200., SETTLE_DELAY);
        assert_eq!(stretch, 32. * 200. / 1024.);
        let (_, stretch) = show(baseline, 210., Duration::ZERO);
        assert_eq!(stretch, 32. * 210. / 256.);

        // SVGs are rasterized at twice their size, which is 20 device pixels times the scale.
        const SVG_TOP: f32 = 26.;
        assert_eq!(show(SVG_TOP, 100., SETTLE_DELAY).0, 2. * 20. * 100.);
        assert_eq!(show(SVG_TOP, 1e4, SETTLE_DELAY).0, 2. * 2048.);
    }

    #[test]
    fn text_in_cached_views_is_sharp_after_a_zoom() {
        struct Text;
        impl Render for Text {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                "abcdef"
            }
        }
        let mut cx = TestAppContext::builder()
            .with_text_system(Arc::new(CountingTextSystem::new(1)))
            .build();
        let text = cx.new(|_| Text);
        let (stage, mut cx) = stage(&mut cx, 1., move |_, _| {
            crate::AnyView::from(text.clone()).cached(StyleRefinement::default().size(px(100.)))
        });
        let is_stretched = |cx: &mut VisualTestContext| {
            cx.update(|window, _| {
                let sprite = window.painted_monochrome_sprites()[0];
                sprite.bounds.size.width.0 != sprite.tile.bounds.size.width.0 as f32
            })
        };
        set_scale(&stage, 1.5, &mut cx);
        assert!(is_stretched(&mut cx));
        cx.advance_clock(SETTLE_DELAY);
        draw(&mut cx);
        assert!(!is_stretched(&mut cx));
    }

    #[test]
    fn glyphs_keep_their_place_when_a_zoom_stops() {
        let text_system = Arc::new(CountingTextSystem::new(1));
        let (_app, stage, mut cx) = stage_with_text(1., &text_system);
        let origins = |cx: &mut VisualTestContext| {
            cx.update(|window, _| {
                let sprites = window.painted_monochrome_sprites().iter();
                let mut origins: Vec<_> = sprites.map(|sprite| sprite.bounds.origin).collect();
                origins.sort_by(|a, b| a.x.0.total_cmp(&b.x.0));
                origins
            })
        };
        for scale in [0.4, 1.5, 3.] {
            set_scale(&stage, scale, &mut cx);
            let moving = origins(&mut cx);
            cx.advance_clock(SETTLE_DELAY);
            draw(&mut cx);
            let still = origins(&mut cx);
            assert_eq!(moving.len(), 6);
            assert_eq!(still.len(), 6);
            for (moving, still) in moving.iter().zip(&still) {
                // This text system puts every image 1 and 2 pixels off, whatever its size.
                assert!((moving.x - still.x).0.abs() <= 2., "{moving:?} {still:?}");
                assert!((moving.y - still.y).0.abs() <= 3., "{moving:?} {still:?}");
            }
        }
    }
}
