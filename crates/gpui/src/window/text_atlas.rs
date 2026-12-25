use crate::{AtlasKey, AtlasTextureId, AtlasTextureKind, AtlasTile, PlatformAtlas, Scene};
use gpui_util::collections::{FxHashMap, FxHashSet};

/// As much as for images. Zooming a page of text far in and back out fits, so the sizes on the way
/// back aren't rasterized twice.
pub(super) const MAX_UNUSED_TEXT_ATLAS_BYTES: usize = 64 * 1024 * 1024;

type TileKey = (AtlasTextureId, u32);

struct RasterizedTile {
    key: TileKey,
    bytes: usize,
    /// When the tile was rasterized or last found in use. Higher is later.
    last_used: u64,
}

/// Tracks the glyphs and SVGs a window rasterized into its atlas, and removes the ones it no
/// longer shows once enough have piled up.
///
/// Each size of a glyph or SVG is a tile of its own, so without this, zooming text or icons
/// fills the atlas with sizes that may never be drawn again.
pub(super) struct WindowTextAtlasCache {
    tiles: FxHashMap<AtlasKey, RasterizedTile>,
    /// Tells color glyphs apart from images, which are drawn the same way.
    color_glyphs: FxHashSet<TileKey>,
    bytes: usize,
    max_unused_bytes: usize,
    clock: u64,
}

impl WindowTextAtlasCache {
    pub(super) fn new(max_unused_bytes: usize) -> Self {
        Self {
            tiles: FxHashMap::default(),
            color_glyphs: FxHashSet::default(),
            bytes: 0,
            max_unused_bytes,
            clock: 0,
        }
    }

    /// Records a tile that was just added to the atlas.
    ///
    /// Entries aren't removed when the atlas drops tiles on its own, such as after device loss.
    /// They are replaced if the key is rasterized again, and otherwise go with the next sweep.
    pub(super) fn record_rasterized(&mut self, key: AtlasKey, tile: &AtlasTile) {
        let bytes = tile_bytes(tile);
        self.clock += 1;
        let replaced = self.tiles.insert(
            key,
            RasterizedTile {
                key: tile_key(tile),
                bytes,
                last_used: self.clock,
            },
        );
        if let Some(replaced) = replaced {
            self.forget(&replaced);
        }
        self.bytes += bytes;
        if tile.texture_id.kind == AtlasTextureKind::Polychrome {
            self.color_glyphs.insert(tile_key(tile));
        }
    }

    fn forget(&mut self, tile: &RasterizedTile) {
        self.bytes -= tile.bytes;
        self.color_glyphs.remove(&tile.key);
    }

    /// Removes the older tiles that `rendered_scene` doesn't use if those take up more than the
    /// limit. Returns whether any were removed.
    ///
    /// The newer half stays because it is the likeliest to be needed again, such as when zooming
    /// back out.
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

        let monochrome = rendered_scene.monochrome_sprites.iter().map(|s| &s.tile);
        let subpixel = rendered_scene.subpixel_sprites.iter().map(|s| &s.tile);
        let polychrome = rendered_scene.polychrome_sprites.iter().map(|s| &s.tile);
        let color_glyphs = polychrome.filter(|tile| self.color_glyphs.contains(&tile_key(tile)));
        let mut used = FxHashSet::default();
        let used_bytes: usize = monochrome
            .chain(subpixel)
            .chain(color_glyphs)
            .filter(|tile| used.insert(tile_key(tile)))
            .map(tile_bytes)
            .sum();
        // Going through all tiles is slower, so only do it when some have to go.
        if self.bytes.saturating_sub(used_bytes) <= self.max_unused_bytes {
            return false;
        }

        self.clock += 1;
        let mut unused = Vec::new();
        let mut unused_bytes = 0;
        for (key, tile) in &mut self.tiles {
            if used.contains(&tile.key) {
                tile.last_used = self.clock;
            } else {
                unused_bytes += tile.bytes;
                unused.push((tile.last_used, key.clone()));
            }
        }
        unused.sort_unstable_by_key(|(last_used, _)| *last_used);

        let mut removed_any = false;
        for (_, key) in unused {
            if unused_bytes <= self.max_unused_bytes / 2 {
                break;
            }
            if let Some(tile) = self.tiles.remove(&key) {
                sprite_atlas.remove(&key);
                self.forget(&tile);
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
        Styled as _, TestAppContext, Transformation, VisualTestContext, Window, black, canvas, div,
        img, point, px, scaled, svg, text_system::font_resolution_tests::CountingTextSystem,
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
                    let color_glyphs = if is_emoji { cache.tiles.len() } else { 0 };
                    assert_eq!(cache.color_glyphs.len(), color_glyphs);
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
