use crate::{
    AtlasKey, AtlasTextureId, AtlasTextureKind, AtlasTile, PlatformAtlas, RenderSvgParams, Scene,
    Size,
};
use gpui_util::collections::FxHashMap;

/// As much as for images. Zooming a page of text far in and back out fits, so the sizes on the way
/// back aren't rasterized twice.
pub(super) const MAX_UNUSED_TEXT_ATLAS_BYTES: usize = 64 * 1024 * 1024;

/// Far more than a window has at once, so that only sizes that are no longer painted reach it.
const MAX_CLIPPED_SVGS: usize = 16_384;

type TileKey = (AtlasTextureId, u32);

struct RasterizedTile {
    key: AtlasKey,
    bytes: usize,
    /// When the tile was rasterized or last found in use. Higher is later.
    last_used: u64,
}

/// Tracks the glyphs and SVGs a window rasterized into its atlas, and removes the ones it no
/// longer shows once enough have piled up.
///
/// Each size of a glyph or SVG is a tile of its own, so without this, zooming text or icons
/// fills the atlas with sizes that may never be drawn again.
///
/// The atlas can reuse the place of a tile it dropped, so whatever else removes glyphs or SVGs
/// from it has to be followed by [`Self::remove_where`] or [`Self::clear`].
pub(super) struct WindowTextAtlasCache {
    tiles: FxHashMap<TileKey, RasterizedTile>,
    bytes: usize,
    max_unused_bytes: usize,
    clock: u64,
    /// The original dimensions of SVGs that weren't rasterized because they are clipped. They tell
    /// whether an SVG still is without loading it again.
    ///
    /// The keys are those of the atlas, so an SVG whose content changes is loaded again exactly
    /// when it would be if it had been rasterized.
    clipped_svgs: FxHashMap<RenderSvgParams, Size<f32>>,
}

impl WindowTextAtlasCache {
    pub(super) fn new(max_unused_bytes: usize) -> Self {
        Self {
            tiles: FxHashMap::default(),
            bytes: 0,
            max_unused_bytes,
            clock: 0,
            clipped_svgs: FxHashMap::default(),
        }
    }

    /// Records a tile that was just added to the atlas.
    pub(super) fn record_rasterized(&mut self, key: AtlasKey, tile: &AtlasTile) {
        if let AtlasKey::Svg(params) = &key {
            self.clipped_svgs.remove(params);
        }
        let bytes = tile_bytes(tile);
        self.clock += 1;
        self.bytes += bytes;
        let rasterized = RasterizedTile {
            key,
            bytes,
            last_used: self.clock,
        };
        if let Some(replaced) = self.tiles.insert(tile_key(tile), rasterized) {
            self.bytes -= replaced.bytes;
        }
    }

    /// Records that an SVG wasn't rasterized because it is clipped.
    pub(super) fn record_clipped_svg(&mut self, params: RenderSvgParams, size: Size<f32>) {
        if self.clipped_svgs.len() >= MAX_CLIPPED_SVGS {
            self.clipped_svgs.clear();
        }
        self.clipped_svgs.insert(params, size);
    }

    /// The original dimensions of an SVG that was clipped when it was last painted.
    pub(super) fn clipped_svg_size(&self, params: &RenderSvgParams) -> Option<Size<f32>> {
        self.clipped_svgs.get(params).copied()
    }

    /// Forgets everything, after the atlas was cleared.
    pub(super) fn clear(&mut self) {
        self.tiles.clear();
        self.bytes = 0;
        self.clipped_svgs.clear();
    }

    /// Forgets tiles that were removed from the atlas, and which SVGs are clipped.
    pub(super) fn remove_where(&mut self, is_removed: impl Fn(&AtlasKey) -> bool) {
        self.tiles.retain(|_, tile| {
            let is_removed = is_removed(&tile.key);
            if is_removed {
                self.bytes -= tile.bytes;
            }
            !is_removed
        });
        self.clipped_svgs.clear();
    }

    /// Removes the older tiles that `rendered_scene` doesn't use if those take up more than the
    /// limit. Returns whether any were removed.
    ///
    /// The newer half stays because it is the likeliest to be needed again, such as when zooming
    /// back out. What is in use is only looked up while a window has more than the limit in
    /// total. A tile that was last used before then counts as old as when it was rasterized.
    ///
    /// The scene is the only complete record of what is in use, because cached views replay their
    /// primitives from it without painting their text again.
    pub(super) fn finish_frame(
        &mut self,
        sprite_atlas: &dyn PlatformAtlas,
        rendered_scene: &Scene,
    ) -> bool {
        if self.bytes <= self.max_unused_bytes {
            return false;
        }

        self.clock += 1;
        let monochrome = rendered_scene.monochrome_sprites.iter().map(|s| &s.tile);
        let subpixel = rendered_scene.subpixel_sprites.iter().map(|s| &s.tile);
        let polychrome = rendered_scene.polychrome_sprites.iter().map(|s| &s.tile);
        let mut unused_bytes = self.bytes;
        for tile in monochrome.chain(subpixel).chain(polychrome) {
            // Images are drawn like color glyphs, but aren't tracked here.
            if let Some(tile) = self.tiles.get_mut(&tile_key(tile))
                && tile.last_used != self.clock
            {
                tile.last_used = self.clock;
                unused_bytes -= tile.bytes;
            }
        }
        // Going through all tiles is slower, so only do it when some have to go.
        if unused_bytes <= self.max_unused_bytes {
            return false;
        }

        let mut unused: Vec<_> = self
            .tiles
            .iter()
            .filter(|(_, tile)| tile.last_used != self.clock)
            .map(|(key, tile)| (tile.last_used, *key))
            .collect();
        unused.sort_unstable_by_key(|(last_used, _)| *last_used);

        let mut removed_any = false;
        for (_, key) in unused {
            if unused_bytes <= self.max_unused_bytes / 2 {
                break;
            }
            if let Some(tile) = self.tiles.remove(&key) {
                sprite_atlas.remove(&tile.key);
                self.bytes -= tile.bytes;
                unused_bytes -= tile.bytes;
                removed_any = true;
            }
        }
        removed_any
    }
}

fn tile_key(tile: &AtlasTile) -> TileKey {
    (tile.texture_id, tile.tile_id.0)
}

fn tile_bytes(tile: &AtlasTile) -> usize {
    let bytes_per_pixel = match tile.texture_id.kind {
        AtlasTextureKind::Monochrome => 1,
        AtlasTextureKind::Polychrome | AtlasTextureKind::Subpixel => 4,
    };
    let size = tile.bounds.size;
    size.width.0.max(0) as usize * size.height.0.max(0) as usize * bytes_per_pixel
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        AppContext as _, AssetSource, Context, Entity, FontId, GlyphId, IntoElement,
        ParentElement as _, Pixels, Render, RenderImage, SharedString, StyleRefinement,
        Styled as _, TestAppContext, Transformation, TransformationMatrix, VisualTestContext,
        Window, black, canvas, div, img, point, px, scaled, svg,
        text_system::font_resolution_tests::CountingTextSystem,
    };
    use anyhow::Result;
    use image::{Frame, RgbaImage};
    use std::{
        borrow::Cow,
        cell::Cell,
        rc::Rc,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering::SeqCst},
        },
        time::Duration,
    };

    const LABEL_SIZE: Pixels = px(10.);
    /// `CountingTextSystem` draws every glyph into 80 bytes.
    const GLYPH_BYTES: usize = 80;
    const SVG: &[u8] = br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 8"><path d="M0 0h8v8H0z"/></svg>"#;

    struct Canvas {
        zoom: f32,
        label: Entity<Label>,
    }

    impl Render for Canvas {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            div()
                .child(
                    self.label
                        .clone()
                        .cached(StyleRefinement::default().size(px(100.))),
                )
                .child(div().text_size(px(20. * self.zoom)).child("mmmm"))
                .child(svg().data(SVG).text_color(black()).size(px(2. * self.zoom)))
        }
    }

    struct Label {
        renders: Rc<Cell<usize>>,
    }

    impl Render for Label {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            self.renders.set(self.renders.get() + 1);
            div().text_size(LABEL_SIZE).child("mm")
        }
    }

    fn draw_at(zoom: f32, canvas: &Entity<Canvas>, cx: &mut VisualTestContext) {
        canvas.update(cx, |canvas, cx| {
            canvas.zoom = zoom;
            cx.notify();
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
    }

    /// The font sizes of the glyphs in the atlas, and how many SVGs are.
    fn atlas_contents(cx: &mut VisualTestContext) -> (Vec<Pixels>, usize) {
        let (mut sizes, mut svgs) = (Vec::new(), 0);
        cx.update(|window, _| {
            window.sprite_atlas.remove_where(&mut |key| {
                match key {
                    AtlasKey::Glyph(params) => sizes.push(params.font_size),
                    AtlasKey::Svg(_) => svgs += 1,
                    AtlasKey::Image(_) => {}
                }
                false
            })
        });
        (sizes, svgs)
    }

    #[test]
    fn zooming_removes_sizes_that_are_no_longer_shown() {
        let text_system = Arc::new(CountingTextSystem::new(1));
        let mut cx = TestAppContext::builder()
            .with_text_system(text_system)
            .build();
        let renders = Rc::new(Cell::new(0));
        let (canvas, mut cx) = cx.add_window_view(|window, cx| {
            window.text_atlas_cache = WindowTextAtlasCache::new(200 * GLYPH_BYTES);
            let renders = renders.clone();
            Canvas {
                zoom: 1.,
                label: cx.new(|_| Label { renders }),
            }
        });
        let cx = &mut cx;

        let zooms = (0..500).map(|step| 1. + step as f32 / 100.);
        let mut most_glyphs = 0;
        for zoom in zooms {
            draw_at(zoom, &canvas, cx);
            let (sizes, svgs) = atlas_contents(cx);
            most_glyphs = most_glyphs.max(sizes.len());
            assert!(
                sizes.len() <= 210 && svgs <= 210,
                "{} glyphs and {svgs} SVGs are in the atlas at zoom {zoom}",
                sizes.len()
            );
            // The label's view is cached, so its glyphs are used without being painted again.
            assert!(sizes.contains(&LABEL_SIZE), "lost the label at zoom {zoom}");
            assert!(sizes.contains(&px(20. * zoom)), "nothing drawn at {zoom}");
            assert!(svgs > 0, "no SVG drawn at {zoom}");
        }
        assert!(most_glyphs > 20, "sizes were removed too eagerly");
        assert_eq!(renders.get(), 1);

        // A removed size is rasterized again rather than drawn from its old place in the atlas.
        assert!(!atlas_contents(cx).0.contains(&px(20.)));
        draw_at(1., &canvas, cx);
        assert!(atlas_contents(cx).0.contains(&px(20.)));
    }

    #[test]
    fn zooming_scaled_elements_removes_sizes_that_are_no_longer_shown() {
        struct Scaled(f32);
        impl Render for Scaled {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let content = div()
                    .text_size(px(20.))
                    .child("mmmm")
                    .child(svg().data(SVG).text_color(black()).size(px(8.)));
                scaled("content", self.0, content)
            }
        }
        let mut cx = TestAppContext::builder()
            .with_text_system(Arc::new(CountingTextSystem::new(1)))
            .build();
        let (view, mut cx) = cx.add_window_view(|window, _| {
            window.text_atlas_cache = WindowTextAtlasCache::new(50 * GLYPH_BYTES);
            Scaled(1.)
        });
        let cx = &mut cx;
        for step in 1..=300 {
            view.update(cx, |view, cx| {
                view.0 = 1. + step as f32 / 100.;
                cx.notify();
            });
            cx.update(|window, cx| window.draw(cx).clear(cx));
            // Pausing at every step draws each of them sharply.
            cx.advance_clock(Duration::from_secs(1));
            cx.run_until_parked();
            cx.update(|window, cx| window.draw(cx).clear(cx));
            let (sizes, svgs) = atlas_contents(cx);
            assert!(
                (1..=60).contains(&sizes.len()) && (1..=60).contains(&svgs),
                "{} glyphs and {svgs} SVGs are in the atlas at step {step}",
                sizes.len()
            );
            // Stretched glyphs have few sizes, but have to be removable too.
            let tracked = cx.update(|window, _| window.text_atlas_cache.tiles.len());
            assert_eq!(tracked, sizes.len() + svgs);
        }
    }

    #[test]
    fn closing_a_large_scene_removes_what_it_used() {
        /// Draws glyphs in this many sizes and one that is repeated, next to an image. Both the
        /// repeated glyph and the image cover more than all of the sizes.
        struct Sizes {
            count: usize,
            is_emoji: bool,
        }
        impl Render for Sizes {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let (count, is_emoji) = (self.count, self.is_emoji);
                let glyphs = canvas(
                    |_, _, _| {},
                    move |_, _, window, _| {
                        let origin = point(px(20.), px(20.));
                        for ix in 0..count + 300 {
                            let size = px(5. + ix.min(count) as f32 / 10.);
                            let (font, glyph, color) = (FontId(1), GlyphId(1), black());
                            if is_emoji {
                                window.paint_emoji(origin, font, glyph, size).unwrap();
                            } else {
                                window
                                    .paint_glyph(origin, font, glyph, size, color)
                                    .unwrap();
                            }
                        }
                    },
                );
                let image = RenderImage::new([Frame::new(RgbaImage::new(200, 200))]);
                div()
                    .child(glyphs.size(px(100.)))
                    .child(img(Arc::new(image)).size(px(200.)))
            }
        }
        for is_emoji in [false, true] {
            let glyph_bytes = if is_emoji {
                4 * GLYPH_BYTES
            } else {
                GLYPH_BYTES
            };
            let limit = 20 * glyph_bytes;
            let mut cx = TestAppContext::builder()
                .with_text_system(Arc::new(CountingTextSystem::new(1)))
                .build();
            let (view, mut cx) = cx.add_window_view(|window, _| {
                window.text_atlas_cache = WindowTextAtlasCache::new(limit);
                Sizes { count: 0, is_emoji }
            });
            let cx = &mut cx;
            let mut tracked_after_drawing = |count| {
                view.update(cx, |view, cx| {
                    view.count = count;
                    cx.notify();
                });
                cx.update(|window, cx| {
                    window.draw(cx).clear(cx);
                    assert!(!window.rendered_frame.scene.polychrome_sprites.is_empty());
                    let cache = &window.text_atlas_cache;
                    cache.bytes
                })
            };
            assert!(tracked_after_drawing(200) >= 200 * glyph_bytes);
            // What was closed is within the limit, so it stays for when it is needed again.
            assert!(tracked_after_drawing(185) >= 200 * glyph_bytes);
            assert!(tracked_after_drawing(1) <= limit);
        }
    }

    #[test]
    fn clipped_svgs_are_neither_rasterized_nor_loaded_again() {
        /// Counts how often it is asked for an SVG that is twice as high as it is wide.
        struct Assets(Arc<AtomicUsize>);
        impl AssetSource for Assets {
            fn load(&self, _: &str) -> Result<Option<Cow<'static, [u8]>>> {
                self.0.fetch_add(1, SeqCst);
                Ok(Some(Cow::Borrowed(
                    br#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 8 16"><path d="M0 0h8v16H0z"/></svg>"#,
                )))
            }
            fn list(&self, _: &str) -> Result<Vec<SharedString>> {
                Ok(Vec::new())
            }
        }
        /// Paints an SVG into a square of 10 pixels in a clip of 100 pixels. The first is how far
        /// down it is laid out, and the second how much further down a transformation moves it.
        struct Clip(Pixels, Pixels);
        impl Render for Clip {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let icon = svg()
                    .path("icon.svg")
                    .text_color(black())
                    .size(px(10.))
                    .with_transformation(Transformation::translate(point(px(0.), self.1)));
                div()
                    .relative()
                    .size(px(100.))
                    .overflow_hidden()
                    .child(icon.absolute().top(self.0))
            }
        }
        let loads = Arc::new(AtomicUsize::new(0));
        let mut cx = TestAppContext::builder()
            .with_assets(Arc::new(Assets(loads.clone())))
            .build();
        let (view, mut cx) = cx.add_window_view(|_, _| Clip(px(200.), px(0.)));
        let cx = &mut cx;
        // The SVG is centered on the square, so it reaches 5 pixels beyond it.
        for (top, moved, is_drawn, loads_so_far) in [
            (200., 0., false, 1),
            (106., 0., false, 1),
            (50., 100., false, 1),
            (150., -100., true, 2),
            (200., 0., true, 2),
            (50., 0., true, 2),
        ] {
            view.update(cx, |view, cx| {
                *view = Clip(px(top), px(moved));
                cx.notify();
            });
            cx.update(|window, cx| window.draw(cx).clear(cx));
            assert_eq!(
                atlas_contents(cx).1,
                usize::from(is_drawn),
                "at {top} + {moved}"
            );
            assert_eq!(loads.load(SeqCst), loads_so_far, "at {top} + {moved}");
        }
    }

    /// Paints a glyph in each of these sizes.
    struct Glyphs(Vec<usize>);

    impl Render for Glyphs {
        fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
            let sizes = self.0.clone();
            let glyphs = canvas(
                |_, _, _| {},
                move |_, _, window, _| {
                    for size in sizes {
                        let origin = point(px(20.), px(20.));
                        window
                            .paint_glyph(origin, FontId(1), GlyphId(1), px(size as f32), black())
                            .unwrap();
                    }
                },
            );
            let icon = svg().data(SVG).text_color(black()).size(px(8.));
            div().child(glyphs.size(px(100.))).child(icon)
        }
    }

    fn draw_sizes(sizes: Vec<usize>, view: &Entity<Glyphs>, cx: &mut VisualTestContext) {
        view.update(cx, |view, cx| {
            view.0 = sizes;
            cx.notify();
        });
        cx.update(|window, cx| window.draw(cx).clear(cx));
    }

    #[test]
    fn keeps_what_was_in_use_last() {
        let mut cx = TestAppContext::builder()
            .with_text_system(Arc::new(CountingTextSystem::new(1)))
            .build();
        let (view, mut cx) = cx.add_window_view(|window, _| {
            window.text_atlas_cache = WindowTextAtlasCache::new(20 * GLYPH_BYTES);
            Glyphs(Vec::new())
        });
        let cx = &mut cx;
        // The first size is the oldest, but stays in use the longest.
        draw_sizes((1..=25).collect(), &view, cx);
        draw_sizes((1..=5).collect(), &view, cx);
        draw_sizes((101..=125).collect(), &view, cx);
        let (sizes, _) = atlas_contents(cx);
        assert!(sizes.contains(&px(1.)), "removed the size used last");
        assert!(!sizes.contains(&px(6.)), "nothing was removed");
    }

    #[test]
    fn tracks_only_what_is_left_after_the_atlas_drops_tiles() {
        let mut cx = TestAppContext::builder()
            .with_text_system(Arc::new(CountingTextSystem::new(1)))
            .build();
        let (view, mut cx) = cx.add_window_view(|_, _| Glyphs(vec![10, 11, 12]));
        let cx = &mut cx;
        let assert_in_sync = |cx: &mut VisualTestContext| {
            let (sizes, svgs) = atlas_contents(cx);
            assert_eq!((sizes, svgs), (vec![px(10.)], 1));
            cx.update(|window, _| {
                let cache = &window.text_atlas_cache;
                let bytes: usize = cache.tiles.values().map(|tile| tile.bytes).sum();
                assert_eq!((cache.tiles.len(), cache.bytes), (2, bytes));
                assert!(cache.clipped_svgs.is_empty());
            });
        };
        let clip_svg = |cx: &mut VisualTestContext| {
            let params = RenderSvgParams {
                path: "clipped".into(),
                size: Size::default(),
            };
            cx.update(|window, _| {
                window
                    .text_atlas_cache
                    .record_clipped_svg(params, Size::new(1., 1.))
            });
        };

        // As after the GPU device was lost.
        clip_svg(cx);
        cx.update(|window, _| window.sprite_atlas.remove_where(&mut |_| true));
        draw_sizes(vec![10], &view, cx);
        assert_in_sync(cx);

        draw_sizes(vec![10, 11, 12], &view, cx);
        clip_svg(cx);
        view.update(cx, |view, _| view.0 = vec![10]);
        cx.simulate_scale_factor_change(1.5);
        cx.update(|window, cx| {
            window.refresh();
            window.draw(cx).clear(cx);
        });
        assert_in_sync(cx);
    }

    #[test]
    fn an_svg_whose_content_changed_is_not_mistaken_for_clipped() {
        const SQUARE: &str = "0 0 8 8";
        const TALL: &str = "0 0 8 80";
        struct Icon {
            view_box: &'static str,
            top: f32,
            size: f32,
        }
        impl Render for Icon {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                let (view_box, size) = (self.view_box, px(self.size));
                let icon = canvas(
                    |_, _, _| {},
                    move |bounds, _, window, cx| {
                        let data = format!(
                            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view_box}"><path d="M0 0h8v8H0z"/></svg>"#
                        );
                        let (path, data) = ("icon.svg".into(), Some(data.as_bytes()));
                        let transformation = TransformationMatrix::default();
                        window
                            .paint_svg(bounds, path, data, transformation, black(), cx)
                            .unwrap();
                    },
                );
                div()
                    .relative()
                    .size(px(100.))
                    .overflow_hidden()
                    .child(icon.absolute().top(px(self.top)).size(size))
            }
        }
        let mut cx = TestAppContext::single();
        let (view, mut cx) = cx.add_window_view(|_, _| Icon {
            view_box: SQUARE,
            top: 120.,
            size: 10.,
        });
        let cx = &mut cx;
        // At 120, only the tall SVG reaches into the clip.
        for (view_box, top, size, is_drawn) in [
            (SQUARE, 120., 10., false),
            (TALL, 120., 12., true),
            (TALL, 50., 10., true),
            (TALL, 120., 10., true),
        ] {
            view.update(cx, |view, cx| {
                *view = Icon {
                    view_box,
                    top,
                    size,
                };
                cx.notify();
            });
            cx.update(|window, cx| window.draw(cx).clear(cx));
            let drawn = cx.update(|window, _| window.rendered_frame.scene.monochrome_sprites.len());
            assert_eq!(drawn, usize::from(is_drawn), "{view_box} at {top}, {size}");
        }
    }

    #[test]
    fn remembers_a_limited_number_of_clipped_svgs() {
        let mut cache = WindowTextAtlasCache::new(0);
        for ix in 0..MAX_CLIPPED_SVGS + 10 {
            let params = RenderSvgParams {
                path: ix.to_string().into(),
                size: Size::default(),
            };
            cache.record_clipped_svg(params.clone(), Size::new(1., 1.));
            assert!(cache.clipped_svg_size(&params).is_some());
            assert!(cache.clipped_svgs.len() <= MAX_CLIPPED_SVGS);
        }
    }

    #[test]
    fn a_scene_over_the_limit_is_kept() {
        let text_system = Arc::new(CountingTextSystem::new(1));
        let counts = text_system.clone();
        let mut cx = TestAppContext::builder()
            .with_text_system(text_system)
            .build();
        let (canvas, mut cx) = cx.add_window_view(|window, cx| {
            window.text_atlas_cache = WindowTextAtlasCache::new(0);
            Canvas {
                zoom: 1.,
                label: cx.new(|_| Label {
                    renders: Rc::default(),
                }),
            }
        });
        let cx = &mut cx;
        let rasterized = || counts.rasterize_calls.load(SeqCst);

        draw_at(2., &canvas, cx);
        let once = rasterized();
        for _ in 0..5 {
            draw_at(2., &canvas, cx);
        }
        assert_eq!(rasterized(), once);
    }
}
