//! A scene of elements that are drawn as one picture.

use gpui::{
    AnyElement, AppContext as _, BlendMode, BoxShadow, Context, IntoElement, LineCap, LineJoin,
    ParentElement as _, PathBuilder, PathStyle, Render, StrokeOptions, Styled, Window, canvas,
    composited, div, img, point, px, rgb, size,
};

use crate::{
    cells::{label, scene_root},
    scene::{Palette, SceneSpec},
    scenes::images,
};

pub(crate) fn composited_elements() -> SceneSpec {
    SceneSpec::new(
        "composited_elements",
        "Top row: the same card, opaque and then twice at half opacity. With \"opacity\", the \
         stripes behind the card show through each of its parts, and the parts show through one \
         another. With \"composited\", only the stripes show through, and the card must otherwise \
         look like the opaque one in lighter colors, with its shadow and rounded corners. In \
         \"nested\", the squares fade further than the rest, as one shape through which the card \
         shows. Bottom row: three overlapping marks on text, over a white and a colored page. \
         \"Normal\" marks fade the text, while \"multiply\" keeps it as dark as next to them. \
         Marks in the same picture don't darken each other, but separate ones do.",
        size(px(900.), px(480.)),
        |palette, _, cx| {
            let palette = *palette;
            cx.new(|_| Composites { palette }).into()
        },
    )
}

struct Composites {
    palette: Palette,
}

impl Render for Composites {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let palette = self.palette;
        let cards = [
            ("opaque", card(&palette, 1.).into_any_element()),
            (
                "opacity",
                card(&palette, 1.).opacity(0.5).into_any_element(),
            ),
            (
                "composited",
                composited(card(&palette, 1.))
                    .opacity(0.5)
                    .into_any_element(),
            ),
            (
                "nested",
                composited(card(&palette, 0.4))
                    .opacity(0.8)
                    .into_any_element(),
            ),
        ];
        let normal = || marks(BlendMode::Normal, 0.5, true);
        let together = || marks(BlendMode::Multiply, 1., true);
        let apart = || marks(BlendMode::Multiply, 1., false);
        let pages = [
            ("normal, one picture", normal()),
            ("multiply, one picture", together()),
            ("multiply, separate", apart()),
        ];
        div()
            .size_full()
            .child(scene_root(&palette, "composited_elements"))
            .children(cards.into_iter().enumerate().map(|(index, (name, card))| {
                div()
                    .absolute()
                    .left(px(16. + index as f32 * 218.))
                    .top(px(50.))
                    .child(label(&palette, name))
                    .child(
                        div()
                            .relative()
                            .size(px(200.))
                            .child(stripes(&palette))
                            .child(div().absolute().inset_0().p_4().child(card)),
                    )
            }))
            .children(pages.into_iter().enumerate().map(|(index, (name, marks))| {
                div()
                    .absolute()
                    .left(px(16. + index as f32 * 290.))
                    .top(px(290.))
                    .child(label(&palette, name))
                    .child(page(marks))
            }))
    }
}

fn stripes(palette: &Palette) -> impl IntoElement + use<> {
    let color = palette.muted_text;
    div()
        .absolute()
        .inset_0()
        .flex()
        .flex_col()
        .justify_between()
        .children((0..8).map(move |_| div().w_full().h(px(10.)).bg(color)))
}

/// Has parts that overlap, of every kind. The two squares have `squares_opacity`.
fn card(palette: &Palette, squares_opacity: f32) -> gpui::Div {
    let square = |left: f32, color| {
        div()
            .absolute()
            .left(px(left))
            .top(px(left / 3.))
            .size(px(36.))
            .rounded(px(8.))
            .bg(color)
    };
    let squares = div()
        .relative()
        .h(px(46.))
        .child(square(0., rgb(0xe5484d)))
        .child(square(24., rgb(0x30a46c)));
    let pen_stroke = canvas(
        |_, _, _| {},
        |bounds, _, window, _| {
            let mut path = PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
                line_width: 7.,
                line_cap: LineCap::Round,
                line_join: LineJoin::Round,
                ..Default::default()
            }));
            path.move_to(bounds.bottom_left());
            path.curve_to(bounds.top_right(), bounds.origin);
            path.line_to(bounds.bottom_right());
            if let Ok(path) = path.build() {
                window.paint_path(path, rgb(0x3e63dd));
            }
        },
    );
    div()
        .size_full()
        .flex()
        .flex_col()
        .gap_1()
        .p_3()
        .rounded(px(14.))
        .border_2()
        .border_color(palette.accent)
        .bg(palette.surface)
        .shadow(vec![BoxShadow {
            color: gpui::black().opacity(0.5),
            offset: point(px(0.), px(3.)),
            blur_radius: px(6.),
            spread_radius: px(0.),
            inset: false,
        }])
        .text_size(px(14.))
        .text_color(palette.text)
        .child(composited(squares).opacity(squares_opacity))
        .child("Text on a card 🦊")
        .child(
            div()
                .flex()
                .gap_3()
                .items_center()
                .child(img(images::fit_target()).size(px(36.)))
                .child(pen_stroke.w(px(60.)).h(px(24.))),
        )
}

/// Three marks, each overlapping the next.
fn marks(blend_mode: BlendMode, opacity: f32, is_one_picture: bool) -> Vec<AnyElement> {
    let marks = [
        (12., 14., rgb(0xffe45c)),
        (60., 28., rgb(0xffe45c)),
        (108., 42., rgb(0x9be7a0)),
    ]
    .map(|(left, top, color)| {
        div()
            .absolute()
            .left(px(left))
            .top(px(top))
            .w(px(120.))
            .h(px(24.))
            .bg(color)
            .into_any_element()
    });
    let composite = |child: AnyElement| {
        composited(child)
            .opacity(opacity)
            .blend_mode(blend_mode)
            .into_any_element()
    };
    if is_one_picture {
        let all = div().absolute().inset_0().children(marks);
        vec![composite(all.into_any_element())]
    } else {
        marks.into_iter().map(composite).collect()
    }
}

/// White on the left and colored on the right.
fn page(marks: Vec<AnyElement>) -> impl IntoElement {
    div()
        .relative()
        .w(px(270.))
        .h(px(140.))
        .bg(gpui::white())
        .child(
            div()
                .absolute()
                .right_0()
                .top_0()
                .h_full()
                .w(px(100.))
                .bg(rgb(0xbfd6ff)),
        )
        .child(
            div()
                .absolute()
                .inset_0()
                .p_3()
                .text_size(px(14.))
                .line_height(px(18.))
                .text_color(gpui::black())
                .child(
                    "Highlighting multiplies the color of the ink with the color of the page. \
                     Black text stays black, and white paper takes on the color of the ink.",
                ),
        )
        .children(marks)
}
