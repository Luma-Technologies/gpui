//! A scene of elements drawn at a scale.

use std::time::Duration;

use gpui::{
    AppContext as _, BoxShadow, Context, InteractiveElement as _, IntoElement, ObjectFit,
    ParentElement as _, PathBuilder, Render, StatefulInteractiveElement as _, Styled,
    StyledImage as _, Window, canvas, div, img, pattern_slash, point, px, scaled, size, svg,
};

use crate::{
    cells::{label, scene_root},
    render::MONO_FONT,
    scene::{Frame, Palette, SceneSpec},
    scenes::images,
};

/// The size every card is laid out at.
const CARD: gpui::Size<gpui::Pixels> = size(px(200.), px(130.));

pub(crate) fn scaled_elements() -> SceneSpec {
    SceneSpec::new(
        "scaled_elements",
        "The same card drawn at scales of 0.5, 1, 1.5 and 2.25, each inside a thin outline \
         drawn at the size the card should have. All four must look like enlargements of one \
         another: the text wraps after the same words, and the border, corners, shadow, \
         stripes, triangle, underline and images keep their proportions and stay inside. \
         Frames: \"still\", with text as sharp as outside of a card; \"changing\", one frame \
         after every scale grew by a tenth, where text may be slightly softer but must not \
         shift relative to the shapes; and \"settled\", with the same scales as \"changing\" \
         and sharp text again.",
        size(px(900.), px(600.)),
        |palette, _, cx| {
            let palette = *palette;
            cx.new(|_| Cards { palette, zoom: 1. }).into()
        },
    )
    .with_frames(vec![
        Frame::new("still", |_| Ok(())),
        Frame::new("changing", |frame| {
            frame.mouse_down(point(px(2.), px(2.)))?;
            frame.mouse_up(point(px(2.), px(2.)))
        }),
        Frame::new("settled", |frame| {
            frame.advance_clock(Duration::from_millis(500));
            Ok(())
        }),
    ])
}

struct Cards {
    palette: Palette,
    zoom: f32,
}

impl Render for Cards {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let palette = self.palette;
        let places = [
            (0.5, 16., 60.),
            (1., 150., 60.),
            (1.5, 540., 60.),
            (2.25, 16., 250.),
        ];
        div()
            .id("zoom")
            .size_full()
            .on_click(cx.listener(|this, _, _, cx| {
                this.zoom = 1.1;
                cx.notify();
            }))
            .child(scene_root(&palette, "scaled_elements"))
            .children(
                places
                    .into_iter()
                    .enumerate()
                    .map(|(index, (scale, x, y))| {
                        let scale = scale * self.zoom;
                        let outline = CARD.map(|length| length * scale + px(4.));
                        div()
                            .absolute()
                            .left(px(x))
                            .top(px(y))
                            .child(label(&palette, format!("{scale:.2}")))
                            .child(
                                div()
                                    .w(outline.width)
                                    .h(outline.height)
                                    .border_1()
                                    .border_color(palette.muted_text)
                                    .p(px(1.))
                                    .child(scaled(index, scale, card(&palette))),
                            )
                    }),
            )
    }
}

fn card(palette: &Palette) -> impl IntoElement + use<> {
    let palette = *palette;
    let triangle = canvas(
        |_, _, _| {},
        move |bounds, _, window, _| {
            let mut path = PathBuilder::stroke(px(2.));
            path.move_to(bounds.bottom_left());
            path.line_to(point(bounds.center().x, bounds.top()));
            path.line_to(bounds.bottom_right());
            path.close();
            if let Ok(path) = path.build() {
                window.paint_path(path, palette.accent);
            }
        },
    );
    div().w(CARD.width).h(CARD.height).p_2().child(
        div()
            .size_full()
            .overflow_hidden()
            .flex()
            .flex_col()
            .gap_1()
            .p_2()
            .rounded(px(10.))
            .border_2()
            .border_color(palette.accent)
            .bg(palette.surface)
            .shadow(vec![BoxShadow {
                color: gpui::black().opacity(0.4),
                offset: point(px(0.), px(2.)),
                blur_radius: px(4.),
                spread_radius: px(0.),
                inset: false,
            }])
            .text_size(px(12.))
            .line_height(px(15.))
            .text_color(palette.text)
            .child("The quick brown fox jumps over the lazy dog, twice a day 🦊")
            .child(div().font_family(MONO_FONT).underline().child("let x = 1;"))
            .child(
                div()
                    .flex()
                    .gap_2()
                    .child(triangle.size(px(24.)))
                    .child(div().size(px(24.)).rounded(px(5.)).bg(pattern_slash(
                        palette.accent,
                        2.,
                        4.,
                    )))
                    .child(
                        svg()
                            .data(images::ARROW_SVG)
                            .size(px(24.))
                            .text_color(palette.text),
                    )
                    .child(
                        img(images::fit_target())
                            .size(px(24.))
                            .rounded(px(5.))
                            .object_fit(ObjectFit::Cover),
                    ),
            ),
    )
}
