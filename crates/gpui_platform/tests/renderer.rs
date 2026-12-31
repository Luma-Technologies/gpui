//! Rendering behavior that every platform's renderer must share.
//!
//! These tests draw scenes with [`gpui_platform::current_headless_renderer`]: Metal on macOS,
//! Direct3D 11 on Windows and wgpu on Linux, and read back the pixels.

use std::borrow::Cow;

use anyhow::{Context as _, Result};
use gpui::{
    AtlasKey, AtlasTile, Background, BgraImage, BlendMode, BorderStyle, Bounds, ColorSpace,
    ContentMask, Corners, DevicePixels, Edges, Hsla, ImageId, LineCap, LineJoin, MonochromeSprite,
    PaintedPath, PathBuilder, PathStyle, PlatformAtlas, PlatformHeadlessRenderer, Point,
    PolychromeSprite, Quad, RenderImageParams, RenderSvgParams, ScaledPixels, Scene, Shadow,
    SharedString, Size, StrokeOptions, TransformationMatrix, Underline, linear_color_stop,
    linear_gradient, point, px,
};

/// Channels may differ by this much from the expected value, so the assertions hold across
/// drivers and gradient dithering without pinning exact rasterizer output.
const TOLERANCE: u8 = 3;

const RED: [u8; 4] = [255, 0, 0, 255];
const GREEN: [u8; 4] = [0, 255, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const WHITE: [u8; 4] = [255, 255, 255, 255];
const BLACK: [u8; 4] = [0, 0, 0, 255];

fn headless_renderer() -> Result<Box<dyn PlatformHeadlessRenderer>> {
    gpui_platform::current_headless_renderer()?.context("this platform has no headless renderer")
}

/// How the strokes of a path are painted: binned into tiles, which every renderer draws, or as
/// segments, which a window paints where its renderer draws those.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Strokes {
    Tiles,
    Segments,
}

thread_local! {
    static STROKES: std::cell::Cell<Strokes> = const { std::cell::Cell::new(Strokes::Tiles) };
}

/// Runs a test with strokes painted in each way that this platform's renderer draws.
fn for_each_stroke_route(test: impl Fn() -> Result<()>) -> Result<()> {
    test().context("with strokes in tiles")?;
    if headless_renderer()?.draws_stroke_segments() {
        // Shown if the test fails.
        eprintln!("with strokes as segments");
        STROKES.set(Strokes::Segments);
        let result = test();
        STROKES.set(Strokes::Tiles);
        result.context("with strokes as segments")?;
    }
    Ok(())
}

/// A path with its strokes painted in the way that the test is run for.
fn painted(
    path: gpui::Path,
    scale_factor: f32,
    content_mask: ContentMask<gpui::Pixels>,
    color: Background,
) -> PaintedPath {
    match STROKES.get() {
        Strokes::Tiles => PaintedPath::new(path, scale_factor, content_mask, color),
        Strokes::Segments => {
            PaintedPath::with_stroke_segments(path, scale_factor, content_mask, color)
        }
    }
}

fn render_gradient(
    renderer: &mut dyn PlatformHeadlessRenderer,
    width: i32,
    height: i32,
    background: Background,
) -> Result<BgraImage> {
    let mut quad = solid_quad(0., 0., width as f32, height as f32, gpui::black());
    quad.background = background;
    let mut scene = Scene::default();
    scene.insert_primitive(quad);
    scene.finish();
    renderer.render_scene_to_image(&scene, device_size(width, height))
}

/// Draws a horizontal gradient from `from` to `to` and returns the pixel halfway along it.
fn gradient_midpoint(
    renderer: &mut dyn PlatformHeadlessRenderer,
    from: Hsla,
    to: Hsla,
    color_space: ColorSpace,
) -> Result<[u8; 4]> {
    // An odd width puts the middle pixel's center exactly halfway along the gradient.
    let (width, height) = (65, 4);
    let background = linear_gradient(90., linear_color_stop(from, 0.), linear_color_stop(to, 1.))
        .color_space(color_space);
    let image = render_gradient(renderer, width, height, background)?;
    Ok(rgba_pixel(&image, width as usize / 2, height as usize / 2))
}

#[track_caller]
fn assert_color(actual: [u8; 4], expected: [u8; 4]) {
    assert!(
        colors_match(actual, expected),
        "pixel was {actual:?}, expected {expected:?}"
    );
}

fn colors_match(actual: [u8; 4], expected: [u8; 4]) -> bool {
    actual
        .iter()
        .zip(expected)
        .all(|(actual, expected)| actual.abs_diff(expected) <= TOLERANCE)
}

#[test]
fn gradients_interpolate_in_their_color_space() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let renderer = renderer.as_mut();

    // Halfway between red and blue, as CSS `color-mix()` gives it in each space.
    let (red, blue) = (gpui::red(), gpui::blue());
    let midpoint = gradient_midpoint(renderer, red, blue, ColorSpace::Srgb)?;
    assert_color(midpoint, [128, 0, 128, 255]);
    let midpoint = gradient_midpoint(renderer, red, blue, ColorSpace::Oklab)?;
    assert_color(midpoint, [140, 83, 162, 255]);

    // Red and blue have only 0 and 1 channels, which every transfer function leaves alone.
    // Mid-tone stops check that the stops are read in the right space: mixing them as linear
    // values gives 118 in sRGB and 117 in Oklab.
    let dark: Hsla = gpui::rgb(0x404040).into();
    let light: Hsla = gpui::rgb(0xc0c0c0).into();
    let midpoint = gradient_midpoint(renderer, dark, light, ColorSpace::Srgb)?;
    assert_color(midpoint, [128, 128, 128, 255]);
    let midpoint = gradient_midpoint(renderer, dark, light, ColorSpace::Oklab)?;
    assert_color(midpoint, [125, 125, 125, 255]);
    Ok(())
}

#[test]
fn gradient_angle_is_independent_of_aspect_ratio() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let background = linear_gradient(
        45.,
        linear_color_stop(gpui::red(), 0.),
        linear_color_stop(gpui::blue(), 1.),
    );
    for (width, height, dx, dy) in [(81, 23, 21, 5), (23, 81, 5, 21)] {
        let image = render_gradient(renderer.as_mut(), width, height, background)?;
        let (x, y) = (width as usize / 2, height as usize / 2);
        assert_pixel(&image, x + 5, y + 5, [128, 0, 128, 255]);
        assert_pixel(&image, x + dx, y - dy, [64, 0, 191, 255]);
        assert_pixel(&image, 0, height as usize - 1, [253, 0, 2, 255]);
        assert_pixel(&image, width as usize - 1, 0, [2, 0, 253, 255]);
    }
    Ok(())
}

#[test]
fn gradient_interpolates_between_stop_positions() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let background = linear_gradient(
        90.,
        linear_color_stop(gpui::red(), 0.125),
        linear_color_stop(gpui::blue(), 0.625),
    );
    let image = render_gradient(renderer.as_mut(), 68, 5, background)?;
    assert_pixel(&image, 0, 2, RED);
    assert_pixel(&image, 8, 2, RED);
    assert_pixel(&image, 25, 2, [128, 0, 128, 255]);
    assert_pixel(&image, 42, 2, BLUE);
    assert_pixel(&image, 67, 2, BLUE);
    Ok(())
}

#[test]
fn gradient_preserves_hard_stop_order() -> Result<()> {
    let mut renderer = headless_renderer()?;
    for to in [0.625, 0.25] {
        let background = linear_gradient(
            90.,
            linear_color_stop(gpui::red(), 0.625),
            linear_color_stop(gpui::blue(), to),
        );
        let image = render_gradient(renderer.as_mut(), 68, 5, background)?;
        assert_pixel(&image, 41, 2, RED);
        assert_pixel(&image, 42, 2, BLUE);
        assert_pixel(&image, 43, 2, BLUE);
    }
    Ok(())
}

#[test]
fn quads_draw_with_distinct_colors() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0., 0., 32., 32., gpui::red()));
    scene.insert_primitive(solid_quad(32., 0., 32., 32., gpui::blue()));
    scene.finish();

    let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
    assert_eq!(image.size(), device_size(64, 32));
    assert_pixel(&image, 8, 16, RED);
    assert_pixel(&image, 24, 16, RED);
    assert_pixel(&image, 40, 16, BLUE);
    assert_pixel(&image, 56, 16, BLUE);
    Ok(())
}

fn round_stroke_path(width: f32) -> PathBuilder {
    PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
        line_width: width,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    }))
}

fn painted_path(path: PathBuilder, color: Hsla) -> Result<PaintedPath> {
    let mask = ContentMask {
        bounds: Bounds::new(
            Point::default(),
            device_size(256, 256).map(|size| px(size.0 as f32)),
        ),
    };
    Ok(painted(path.build()?, 1., mask, color.into()))
}

/// A stroke of these points with round caps and joins.
fn round_stroke(width: f32, points: &[(f32, f32)], color: Hsla) -> Result<PaintedPath> {
    stroke_through(round_stroke_path(width), points, color)
}

fn stroke_through(
    mut path: PathBuilder,
    points: &[(f32, f32)],
    color: Hsla,
) -> Result<PaintedPath> {
    for (index, &(x, y)) in points.iter().enumerate() {
        let position = point(px(x), px(y));
        if index == 0 {
            path.move_to(position);
        } else {
            path.line_to(position);
        }
    }
    painted_path(path, color)
}

#[test]
fn round_strokes_are_even() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 128., 128., gpui::white()));
        // Crosses itself at (40, 40), and is wide enough for tiles that it fills.
        let points = [
            (20., 40.),
            (100., 40.),
            (100., 100.),
            (40., 100.),
            (40., 10.),
        ];
        scene.insert_primitive(round_stroke(36., &points, gpui::black().opacity(0.5))?);
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(128, 128))?;
        let gray = [128, 128, 128, 255];
        for (x, y) in [
            (20, 40),
            (40, 40),
            (70, 40),
            (100, 70),
            (40, 70),
            (50, 50),
            (112, 32),
        ] {
            assert_pixel(&image, x, y, gray);
        }
        // The ends are round, and so are the corners.
        for (x, y) in [(70, 70), (4, 24), (4, 56), (116, 116), (125, 40)] {
            assert_pixel(&image, x, y, WHITE);
        }
        Ok(())
    })
}

#[test]
fn round_strokes_fade_at_their_edges() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
        // Covers rows 9 and 10 and half of rows 8 and 11.
        scene.insert_primitive(round_stroke(3., &[(8., 10.), (56., 10.)], gpui::black())?);
        // Covers a quarter of row 30.
        scene.insert_primitive(round_stroke(
            0.25,
            &[(8., 30.5), (56., 30.5)],
            gpui::black(),
        )?);
        // Has no length, so it's only a dot.
        scene.insert_primitive(round_stroke(10., &[(32., 48.), (32., 48.)], gpui::black())?);
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
        for (y, level) in [
            (7, 255),
            (8, 128),
            (9, 0),
            (10, 0),
            (11, 128),
            (12, 255),
            (30, 191),
        ] {
            assert_pixel(&image, 32, y, [level, level, level, 255]);
        }
        assert_pixel(&image, 32, 48, BLACK);
        assert_pixel(&image, 28, 48, BLACK);
        assert_pixel(&image, 27, 43, WHITE);
        assert_pixel(&image, 26, 48, WHITE);
        Ok(())
    })
}

/// As when shading is zoomed out to see everything around it.
///
/// In tiles only. As segments, parts of a stroke that aren't next to each other each cover their
/// share of what the others left of a pixel, as if they were spread evenly over it. Parts that
/// lie over each other then cover more than they do, and each one that covers less than the
/// target can tell adds nothing.
#[test]
fn many_parts_of_a_round_stroke_share_a_pixel() -> Result<()> {
    let mut renderer = headless_renderer()?;
    for slope in [0., 0.5] {
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
        // Goes back and forth, 0.35 apart.
        let vertical_spacing = 0.35 * f32::hypot(1., slope);
        let mut points = Vec::new();
        for line in 0..300 {
            let y = -20. + line as f32 * vertical_spacing;
            // The corner in the middle makes no difference.
            let xs = [-10., 31., 90.].map(|x| (x, y + (x - 32.) * slope));
            if line % 2 == 0 {
                points.extend(xs);
            } else {
                points.extend(xs.into_iter().rev());
            }
        }
        scene.insert_primitive(round_stroke(0.2, &points, gpui::black())?);
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
        let levels = (24..40).flat_map(|y| (24..40).map(move |x| (x, y)));
        let sum: f32 = levels
            .map(|(x, y)| rgba_pixel(&image, x, y)[0] as f32)
            .sum();
        let (coverage, expected) = (1_f32 - sum / 256. / 255., 0.2 / 0.35);
        assert!(
            (coverage - expected).abs() < 0.03,
            "{coverage} instead of {expected} with a slope of {slope}"
        );
    }
    Ok(())
}

/// As in a dashed line. If its ends covered whole pixels, they would look like dots.
#[test]
fn thin_round_strokes_end_within_pixels() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
        // The second one goes on after a corner.
        for points in [
            &[(8., 20.5), (20.25, 20.5)][..],
            &[(8., 40.5), (20.5, 40.5), (20.5, 50.)],
            &[(40.5, 20.5), (40.5, 20.5)],
        ] {
            scene.insert_primitive(round_stroke(0.5, points, gpui::black())?);
        }
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
        for (x, y, level) in [
            (19, 20, 128),
            (20, 20, 198),
            (21, 20, 255),
            (19, 40, 128),
            (20, 40, 128),
            (20, 41, 128),
            (40, 20, 205),
            (41, 20, 255),
        ] {
            assert_pixel(&image, x, y, [level, level, level, 255]);
        }
        Ok(())
    })
}

/// Where a line crosses itself, both parts cover a share of the pixels.
#[test]
fn crossings_of_a_round_stroke_are_filled() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
        for (width, center) in [(0.5, 16.5), (1., 48.)] {
            let points = [
                (center - 12., center),
                (center + 12., center),
                (center + 12., center + 12.),
                (center, center + 12.),
                (center, center - 12.),
            ];
            scene.insert_primitive(round_stroke(width, &points, gpui::black())?);
        }
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
        for (x, y, level) in [
            (12, 16, 128),
            (16, 12, 128),
            (16, 16, 64),
            (44, 48, 128),
            (47, 47, 64),
            (48, 47, 64),
            (47, 48, 64),
            (48, 48, 64),
        ] {
            assert_pixel(&image, x, y, [level, level, level, 255]);
        }
        Ok(())
    })
}

/// Thin lines that end at another one, or go back over themselves, cover as much of each pixel
/// there as one of them does.
///
/// In tiles only. As segments, parts of a stroke that aren't next to each other each cover their
/// share of what the others left of a pixel, which is off where they lie over each other.
#[test]
fn thin_round_strokes_meet_evenly() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
    // Lines that end at another one, from above and from below. Each goes over itself, too.
    for (y, end) in [(20.5, 8.), (40.5, 52.)] {
        let points = [(8., y), (20.625, y), (20.625, end), (20.625, y), (32., y)];
        scene.insert_primitive(round_stroke(0.5, &points, gpui::black())?);
    }
    // The second one goes back over itself.
    for points in [
        &[(40., 20.5), (50.625, 20.5)][..],
        &[(40., 40.5), (50.625, 40.5), (40., 40.5), (50.625, 40.5)],
    ] {
        scene.insert_primitive(round_stroke(0.5, points, gpui::black())?);
    }
    scene.finish();
    let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
    for (x, y, level) in [
        (20, 20, 96),
        (20, 40, 96),
        (20, 14, 128),
        (20, 46, 128),
        (50, 20, 150),
        (50, 40, 150),
    ] {
        assert_pixel(&image, x, y, [level, level, level, 255]);
    }
    Ok(())
}

/// Both parts of the line cover a bit of the row of pixels between them.
///
/// In tiles only. As segments, each part covers its share of what the other one left of those
/// pixels, which is less than both together where they meet, so a faint seam shows.
#[test]
fn parallel_parts_of_a_round_stroke_have_no_seam() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
    for (y, spacing) in [(2.625, 3.75), (22.5, 4.), (42.5, 4.5)] {
        // Goes back, so that both are part of the same stroke.
        let points = [(-20., y), (90., y), (90., y + spacing), (-20., y + spacing)];
        scene.insert_primitive(round_stroke(4., &points, gpui::black().opacity(0.5))?);
    }
    scene.finish();
    let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
    for (y, level) in [
        (3, 128),
        (4, 128),
        (5, 128),
        (23, 128),
        (24, 128),
        (25, 128),
        (43, 128),
        // Half of this row is between the two.
        (44, 191),
        (45, 128),
    ] {
        assert_pixel(&image, 32, y, [level, level, level, 255]);
    }

    // Both are on the same side of the center of row 20. They cover 11/16 of it together.
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
    let points = [
        (-20., 20.5625),
        (90., 20.5625),
        (90., 21.0625),
        (-20., 21.0625),
    ];
    scene.insert_primitive(round_stroke(0.5, &points, gpui::black())?);
    scene.finish();
    let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
    assert_pixel(&image, 32, 20, [80, 80, 80, 255]);
    assert_pixel(&image, 32, 21, [175, 175, 175, 255]);
    Ok(())
}

/// Between the pixels, thin diagonal lines used to be half as dark as on them.
#[test]
fn thin_round_strokes_are_as_dark_wherever_they_are() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for (slope, width, expected) in [(1., 0.25, 90.), (1., 1., 361.), (0.5, 0.5, 143.)] {
            for offset in [0., 0.25, 0.5, 0.75] {
                let mut scene = Scene::default();
                scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
                let line = [(2., 10. + offset), (62., 10. + offset + 60. * slope)];
                scene.insert_primitive(round_stroke(width, &line, gpui::black())?);
                scene.finish();
                let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
                for x in [20, 21, 35] {
                    // How dark the pixels of this column are together, which is the length of the line
                    // within it times its width.
                    let dark: f32 = (0..64)
                        .map(|y| 255. - f32::from(rgba_pixel(&image, x, y)[0]))
                        .sum();
                    assert!(
                        (dark - expected).abs() < 6.,
                        "column {x} is {dark} dark instead of {expected}: {width} wide, at {offset}"
                    );
                }
            }
        }
        Ok(())
    })
}

type Segment = [(f32, f32); 2];

fn segments_through(points: &[(f32, f32)]) -> Vec<Segment> {
    points.windows(2).map(|ends| [ends[0], ends[1]]).collect()
}

/// How much of the pixel at `(x, y)` is within `radius` of `segments`, by checking many positions in
/// it.
fn stroke_share(segments: &[Segment], radius: f32, x: usize, y: usize) -> f32 {
    const STEPS: usize = 32;
    let distance = |x: f32, y: f32, from: (f32, f32), to: (f32, f32)| {
        let along = (to.0 - from.0, to.1 - from.1);
        let offset = (x - from.0, y - from.1);
        let t = (offset.0 * along.0 + offset.1 * along.1)
            / (along.0 * along.0 + along.1 * along.1).max(f32::MIN_POSITIVE);
        let t = t.clamp(0., 1.);
        f32::hypot(offset.0 - along.0 * t, offset.1 - along.1 * t)
    };
    let (left, top) = (x as f32, y as f32);
    let near: Vec<_> = segments
        .iter()
        .filter(|&&[from, to]| distance(left + 0.5, top + 0.5, from, to) < radius + 0.71)
        .collect();
    let covered = (0..STEPS * STEPS)
        .filter(|index| {
            let (column, row) = ((index % STEPS) as f32, (index / STEPS) as f32);
            let steps = STEPS as f32;
            let x = left + (column + (row + 0.5) / steps) / steps;
            let y = top + (row + (column + 0.5) / steps) / steps;
            near.iter()
                .any(|&&[from, to]| distance(x, y, from, to) <= radius)
        })
        .count();
    covered as f32 / (STEPS * STEPS) as f32
}

/// How much the parts of a line that are not next to each other share pixels.
#[derive(Clone, Copy)]
enum Overlap {
    None,
    Some,
    Dense,
}

/// How far off a pixel may be, and the pixels at edges on average, for a stroke that is painted in
/// the way that the test is run for.
///
/// Tiles tell what a stroke covers of each pixel. As segments, the parts of a stroke that are not
/// next to each other are drawn one over the other, and each covers its share of what the others
/// left of a pixel. That is only right where their edges cross. Curves are split into fewer
/// segments, too.
fn coverage_bounds(overlap: Overlap) -> (f32, f32) {
    match (STROKES.get(), overlap) {
        (Strokes::Tiles, _) => (0.06, 0.012),
        (Strokes::Segments, Overlap::None) => (0.08, 0.025),
        (Strokes::Segments, Overlap::Some) => (0.3, 0.03),
        (Strokes::Segments, Overlap::Dense) => (0.55, 0.12),
    }
}

/// Exercise both sides of the narrow-stroke cutoff with fractional turns.
#[test]
fn fractional_stroke_edges_follow_supersampled_coverage() -> Result<()> {
    use gpui::private::rand::{Rng as _, SeedableRng as _, rngs::StdRng};
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut rng = StdRng::seed_from_u64(0xaab0a4d);
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 64., 256., gpui::white()));
        let mut rows = Vec::new();
        for row in 0..16 {
            let width = [0.45, 1.49, 1.51, 4.8][row % 4];
            let alpha = if row % 8 < 4 { 1. } else { 0.6 };
            let y = 8. + row as f32 * 16.;
            let mut jitter = || rng.random_range(-2.5..2.5);
            let points = [
                (6. + jitter(), y + jitter()),
                (28. + jitter(), y + jitter()),
                (56. + jitter(), y + jitter()),
            ];
            scene.insert_primitive(round_stroke(width, &points, gpui::black().opacity(alpha))?);
            rows.push((segments_through(&points), width, alpha));
        }
        scene.finish();
        if STROKES.get() == Strokes::Segments {
            assert_eq!(scene.strokes.len(), rows.len());
        }
        let image = renderer.render_scene_to_image(&scene, device_size(64, 256))?;
        let (peak, mean) = coverage_bounds(Overlap::None);
        for (row, (segments, width, alpha)) in rows.iter().enumerate() {
            let mut total = 0.;
            let mut edges = 0;
            for y in row * 16..(row + 1) * 16 {
                for x in 0..64 {
                    let expected = stroke_share(segments, width / 2., x, y);
                    let actual = (1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.) / alpha;
                    let error = (expected - actual).abs();
                    assert!(
                        error <= peak,
                        "{x}, {y} covered {actual}, expected {expected} for {segments:?}"
                    );
                    if expected > 0. && expected < 1. {
                        edges += 1;
                        total += error;
                    }
                }
            }
            assert!(
                // Measure mean error in the displayed channel, including opacity.
                alpha * total / (edges as f32) < mean,
                "row {row}, error {total} across {edges} edges"
            );
        }
        Ok(())
    })
}

#[test]
fn clipped_gradient_strokes_fade_with_their_composite() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 80., 40., gpui::white()));
        scene.push_composite(0.5, BlendMode::Normal);
        let mut path = PathBuilder::stroke(px(8.));
        path.move_to(point(px(8.), px(16.)));
        path.line_to(point(px(72.), px(16.)));
        let mask = ContentMask {
            bounds: Bounds::new(point(px(15.6), px(0.)), gpui::size(px(48.), px(40.))),
        };
        let color = linear_gradient(
            90.,
            linear_color_stop(gpui::red().opacity(0.5), 0.),
            linear_color_stop(gpui::blue().opacity(0.5), 1.),
        );
        scene.insert_primitive(painted(path.build()?, 1., mask, color));
        scene.pop_composite();
        scene.insert_primitive(solid_quad(68., 10., 8., 8., gpui::rgb(0x00ff00).into()));
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(80, 40))?;
        assert_pixel(&image, 15, 16, WHITE);
        assert_pixel(&image, 64, 16, WHITE);
        assert_pixel(&image, 72, 14, GREEN);
        // The clip must not change where the gradient starts or ends.
        for x in [16, 39, 63] {
            let blue = (x as f32 + 0.5 - 8.) / 64.;
            assert_pixel(
                &image,
                x,
                16,
                [
                    (255. - 63.75 * blue).round() as u8,
                    191,
                    (191.25 + 63.75 * blue).round() as u8,
                    255,
                ],
            );
        }
        Ok(())
    })
}

/// Where parts of a line cross, turn or lie side by side, and along curves, pixels used to be up to
/// 40% too dark or light.
#[test]
fn round_strokes_cover_as_much_of_each_pixel_as_they_should() -> Result<()> {
    for_each_stroke_route(|| {
        const SIZE: usize = 64;
        let loops = |turns: f32, height: f32| -> Vec<(f32, f32)> {
            (0..300)
                .map(|step| {
                    let t = step as f32 / 300.;
                    let angle = t * turns * std::f32::consts::TAU;
                    (
                        8. + 48. * t + 5. * angle.sin(),
                        32. + height * angle.cos() * (1. + t) + 3. * (7. * t).sin(),
                    )
                })
                .collect()
        };
        let zigzag = (0..30)
            .map(|step| (5. + 1.8 * step as f32, 30. + (step % 2) as f32 * 9.7))
            .collect();
        let star = (0..12)
            .map(|step| {
                let angle = step as f32 * 2.6;
                (32. + 24. * angle.cos(), 32. + 24. * angle.sin())
            })
            .collect();
        let curve = [(6.3, 30.), (28., 9.), (36., 56.), (58., 27.7)];
        let along_curve = (0..=400)
            .map(|step| {
                let t = step as f32 / 400.;
                let share = |a: f32, b: f32, c: f32, d: f32| {
                    let u = 1. - t;
                    u * u * u * a + 3. * u * t * (u * b + t * c) + t * t * t * d
                };
                let [a, b, c, d] = curve;
                (share(a.0, b.0, c.0, d.0), share(a.1, b.1, c.1, d.1))
            })
            .collect();
        let lines: [(&str, Vec<(f32, f32)>, Overlap); 5] = [
            ("loops", loops(9., 9.), Overlap::Some),
            ("tiny loops", loops(24., 2.), Overlap::Dense),
            ("zigzag", zigzag, Overlap::Dense),
            ("star", star, Overlap::Dense),
            ("curve", along_curve, Overlap::None),
        ];

        let mut renderer = headless_renderer()?;
        for (name, points, overlap) in &lines {
            let (max_error, max_mean) = coverage_bounds(*overlap);
            let segments = segments_through(points);
            for width in [0.25, 0.5, 1., 1.5, 2.5, 3.9, 4.1, 7., 12.] {
                let mut scene = Scene::default();
                scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
                scene.insert_primitive(if *name == "curve" {
                    let [from, ctrl1, ctrl2, to] = curve.map(|(x, y)| point(px(x), px(y)));
                    let mut path = round_stroke_path(width);
                    path.move_to(from);
                    path.cubic_bezier_to(to, ctrl1, ctrl2);
                    painted_path(path, gpui::black())?
                } else {
                    round_stroke(width, points, gpui::black())?
                });
                scene.finish();
                let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
                let (mut sum, mut edges) = (0., 0);
                for (x, y) in (0..SIZE * SIZE).map(|index| (index % SIZE, index / SIZE)) {
                    let expected = stroke_share(&segments, width / 2., x, y);
                    let actual = 1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.;
                    let error = (actual - expected).abs();
                    assert!(
                        error < max_error,
                        "({x}, {y}) of the {name} is {actual} covered instead of {expected}, {width} wide"
                    );
                    if expected > 0. && expected < 1. {
                        sum += error;
                        edges += 1;
                    }
                }
                let mean = sum / edges as f32;
                assert!(
                    mean < max_mean,
                    "{name}: {mean} off on average, {width} wide"
                );
            }
        }
        Ok(())
    })
}

/// The convex parts that a stroke without round ends and corners consists of: what is beside each
/// segment, and what its corners and ends add.
fn stroke_parts(points: &[(f32, f32)], options: &StrokeOptions) -> Vec<Vec<(f32, f32)>> {
    let radius = options.line_width / 2.;
    let add = |a: (f32, f32), b: (f32, f32), scale: f32| (a.0 + b.0 * scale, a.1 + b.1 * scale);
    let segments: Vec<_> = segments_through(points)
        .into_iter()
        .map(|[from, to]| {
            let along = (to.0 - from.0, to.1 - from.1);
            let length = f32::hypot(along.0, along.1);
            (from, to, (along.0 / length, along.1 / length))
        })
        .collect();
    let beside = |from, to, along: (f32, f32)| {
        let across = (-along.1, along.0);
        vec![
            add(from, across, radius),
            add(to, across, radius),
            add(to, across, -radius),
            add(from, across, -radius),
        ]
    };
    let mut parts: Vec<_> = segments
        .iter()
        .map(|&(from, to, along)| beside(from, to, along))
        .collect();
    if options.line_cap == LineCap::Square {
        let (start, _, first) = segments[0];
        let (_, end, last) = segments[segments.len() - 1];
        parts.push(beside(add(start, first, -radius), start, first));
        parts.push(beside(end, add(end, last, radius), last));
    }
    for corner in segments.windows(2) {
        let ((_, at, before), (_, _, after)) = (corner[0], corner[1]);
        // On the outside of the turn.
        let side = if before.0 * after.1 < before.1 * after.0 {
            -radius
        } else {
            radius
        };
        let from = add(at, (before.1, -before.0), side);
        let to = add(at, (after.1, -after.0), side);
        let mut part = vec![at, from];
        let half_cos = ((1. + before.0 * after.0 + before.1 * after.1) / 2.)
            .max(0.)
            .sqrt();
        match options.line_join {
            LineJoin::Miter if 1. / half_cos <= options.miter_limit => {
                let half_sin = (1. - half_cos * half_cos).sqrt();
                part.push(add(from, before, radius * half_sin / half_cos));
            }
            LineJoin::Miter | LineJoin::Bevel => {}
            // The tip is cut off across the middle of the turn, as far from the point as the
            // limit tells.
            LineJoin::MiterClip => {
                let half_sin = (1. - half_cos * half_cos).sqrt();
                let limit = options.miter_limit.max(1.);
                if half_sin > 1e-6 && limit * half_cos < 1. {
                    let side = radius * (limit - half_cos) / half_sin;
                    part.push(add(from, before, side));
                    part.push(add(to, after, -side));
                } else if half_sin > 1e-6 {
                    part.push(add(from, before, radius * half_sin / half_cos));
                }
            }
            LineJoin::Round => unreachable!(),
        }
        part.push(to);
        parts.push(part);
    }
    parts
}

/// How much of the pixel at `(x, y)` these convex parts cover, by checking many positions in it.
fn parts_share(parts: &[Vec<(f32, f32)>], x: usize, y: usize) -> f32 {
    const STEPS: usize = 32;
    let (left, top) = (x as f32, y as f32);
    let is_inside = |part: &[(f32, f32)], (x, y): (f32, f32)| {
        let sides = (0..part.len()).map(|index| {
            let (from, to) = (part[index], part[(index + 1) % part.len()]);
            (to.0 - from.0) * (y - from.1) - (to.1 - from.1) * (x - from.0)
        });
        sides.clone().all(|side| side >= 0.) || sides.clone().all(|side| side <= 0.)
    };
    let near: Vec<_> = parts
        .iter()
        .filter(|part| {
            part.iter().any(|corner| corner.0 >= left)
                && part.iter().any(|corner| corner.0 <= left + 1.)
                && part.iter().any(|corner| corner.1 >= top)
                && part.iter().any(|corner| corner.1 <= top + 1.)
        })
        .collect();
    let pixel_corners = [(0., 0.), (1., 0.), (0., 1.), (1., 1.)].map(|(x, y)| (left + x, top + y));
    if near.is_empty() {
        return 0.;
    }
    if near
        .iter()
        .any(|part| pixel_corners.iter().all(|&corner| is_inside(part, corner)))
    {
        return 1.;
    }
    let covered = (0..STEPS * STEPS)
        .filter(|index| {
            let (column, row) = ((index % STEPS) as f32, (index / STEPS) as f32);
            let steps = STEPS as f32;
            let x = left + (column + (row + 0.5) / steps) / steps;
            let y = top + (row + (column + 0.5) / steps) / steps;
            near.iter().any(|part| is_inside(part, (x, y)))
        })
        .count();
    covered as f32 / (STEPS * STEPS) as f32
}

/// They are drawn like round strokes, except near ends and corners.
#[test]
fn flat_ends_and_sharp_corners_cover_as_much_of_each_pixel_as_they_should() -> Result<()> {
    for_each_stroke_route(|| {
        const SIZE: usize = 64;
        // The points are so close to each other that many are near both ends.
        let wave = |points: usize| -> Vec<(f32, f32)> {
            (0..points)
                .map(|step| {
                    let t = step as f32 / (points - 1) as f32;
                    (14.3 + 35. * t, 32. + 11. * (t * 9.).sin())
                })
                .collect()
        };
        let star = (0..9)
            .map(|step| {
                let angle = step as f32 * 2.3;
                (32. + 16. * angle.cos(), 32. + 16. * angle.sin())
            })
            .collect();
        let lines: [(&str, Vec<(f32, f32)>, Overlap); 5] = [
            ("line", vec![(12.3, 40.1), (50.6, 23.4)], Overlap::None),
            (
                "corner",
                vec![(16.2, 45.7), (30.4, 18.9), (47.3, 43.2)],
                Overlap::None,
            ),
            ("sparse wave", wave(12), Overlap::Some),
            ("dense wave", wave(60), Overlap::Some),
            ("star", star, Overlap::Dense),
        ];
        let styles = [
            (LineCap::Butt, LineJoin::Miter),
            (LineCap::Butt, LineJoin::Bevel),
            (LineCap::Butt, LineJoin::MiterClip),
            (LineCap::Square, LineJoin::Miter),
            (LineCap::Square, LineJoin::Bevel),
        ];

        let mut renderer = headless_renderer()?;
        for ((name, points, overlap), (line_cap, line_join)) in lines
            .iter()
            .flat_map(|line| styles.map(|style| (line, style)))
        {
            let (max_error, max_mean) = coverage_bounds(*overlap);
            for width in [0.25, 0.5, 1.5, 3.9, 4.1, 12.] {
                let options = StrokeOptions {
                    line_width: width,
                    line_cap,
                    line_join,
                    ..Default::default()
                };
                let parts = stroke_parts(points, &options);
                let path = PathBuilder::default().with_style(PathStyle::Stroke(options));
                let mut scene = Scene::default();
                scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
                scene.insert_primitive(stroke_through(path, points, gpui::black())?);
                scene.finish();
                let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
                let (mut sum, mut edges) = (0., 0);
                for (x, y) in (0..SIZE * SIZE).map(|index| (index % SIZE, index / SIZE)) {
                    let expected = parts_share(&parts, x, y);
                    let actual = 1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.;
                    let error = (actual - expected).abs();
                    assert!(
                        error < max_error,
                        "({x}, {y}) of the {name} is {actual} covered instead of {expected}, {options:?}"
                    );
                    if expected > 0. && expected < 1. {
                        sum += error;
                        edges += 1;
                    }
                }
                let mean = sum / edges as f32;
                assert!(
                    mean < max_mean,
                    "{name}: {mean} off on average, {options:?}"
                );
            }
        }
        Ok(())
    })
}

/// A line that all but turns back on itself has a corner that is round, cut off straight, or as
/// long as its limit allows, whichever way its strokes are painted. Each pixel beside both of its
/// segments is as dark as both cover it together, also where one of them ends there.
#[test]
fn corners_of_lines_that_turn_back_cover_as_much_of_each_pixel_as_they_should() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let (from, at) = ((14.3_f32, 22.6_f32), (52.7_f32, 35.1_f32));
        let back = (from.0 - at.0, from.1 - at.1);
        let styles = [
            (LineCap::Butt, LineJoin::Bevel),
            (LineCap::Butt, LineJoin::Miter),
            (LineCap::Butt, LineJoin::MiterClip),
            (LineCap::Square, LineJoin::MiterClip),
            (LineCap::Round, LineJoin::Round),
        ];
        for (((line_cap, line_join), degrees), length) in styles
            .into_iter()
            .flat_map(|style| [20_f32, 2., -1., -0.3, 0.].map(|degrees| (style, degrees)))
            .flat_map(|case| [0.5, 1.3].map(|length| (case, length)))
        {
            let (sin, cos) = degrees.to_radians().sin_cos();
            let to = (
                at.0 + length * (back.0 * cos - back.1 * sin),
                at.1 + length * (back.0 * sin + back.1 * cos),
            );
            let points = [from, at, to];
            for (width, alpha) in [(1.2, 1.), (4., 1.), (12., 1.), (4., 0.5), (12., 0.5)] {
                // The pieces of a stroke that shows what is below it are drawn without knowing
                // of each other: one of them for each pixel. Where the flat end of one segment
                // is in the other one or beside it, that can be the one that covers less of the
                // pixel: a square end that sticks out, or one that the other segment goes past.
                let is_alone = alpha < 1.;
                let has_end_beside = line_cap != LineCap::Butt || length > 1.;
                let overlap = if is_alone && has_end_beside {
                    Overlap::Some
                } else {
                    Overlap::None
                };
                let (max_error, max_mean) = coverage_bounds(overlap);
                let options = StrokeOptions {
                    line_width: width,
                    line_cap,
                    line_join,
                    ..Default::default()
                };
                let is_round = line_join == LineJoin::Round;
                let parts = if is_round {
                    Vec::new()
                } else {
                    stroke_parts(&points, &options)
                };
                let segments = segments_through(&points);
                let path = PathBuilder::default().with_style(PathStyle::Stroke(options));
                let mut scene = Scene::default();
                scene.insert_primitive(solid_quad(0., 0., 96., 64., gpui::white()));
                let color = gpui::black().opacity(alpha);
                scene.insert_primitive(stroke_through(path, &points, color)?);
                scene.finish();
                let image = renderer.render_scene_to_image(&scene, device_size(96, 64))?;
                let (mut sum, mut edges) = (0., 0);
                for (x, y) in (0..96 * 64).map(|index| (index % 96, index / 96)) {
                    let expected = if is_round {
                        stroke_share(&segments, width / 2., x, y)
                    } else {
                        parts_share(&parts, x, y)
                    };
                    let actual = (1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.) / alpha;
                    let error = (actual - expected).abs();
                    assert!(
                        error < max_error,
                        "({x}, {y}) is {actual} covered instead of {expected}: {degrees} degrees, \
                         {length} as long, {alpha} opaque, {options:?}"
                    );
                    if expected > 0. && expected < 1. {
                        sum += error;
                        edges += 1;
                    }
                }
                let mean = sum / edges as f32;
                assert!(
                    mean < max_mean,
                    "{mean} off on average: {degrees} degrees, {length} as long, {alpha} \
                     opaque, {options:?}"
                );
            }
        }
        Ok(())
    })
}

/// A line that goes back and forth along itself covers what one stroke along all of it does.
/// Segments used to be drawn one over the other there, which made every pixel at its edges up to
/// a quarter too dark.
#[test]
fn lines_that_go_back_and_forth_over_themselves_cover_as_much_as_one_does() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let lines: [&[f32]; 4] = [
            &[10.3, 60.3, 30.3, 80.3],
            &[10.3, 60.3, 30.3, 50.3, 20.3, 70.3],
            &[40.3, 60.3, 30.3, 50.3, 20.3, 70.3, 5.3, 45.3],
            &[40.3, 60.3, 59.3, 61.3, 59.9, 62.3, 58.3],
        ];
        let styles = [
            (LineCap::Butt, LineJoin::Bevel),
            (LineCap::Square, LineJoin::Miter),
            (LineCap::Round, LineJoin::Round),
        ];
        for (line, (line_cap, line_join)) in lines
            .into_iter()
            .flat_map(|line| styles.map(|style| (line, style)))
        {
            let points: Vec<_> = line.iter().map(|&x| (x, 20.4)).collect();
            for (width, alpha) in [(1.2, 1.), (4., 1.), (12., 1.), (4., 0.5)] {
                // The pieces of a stroke that shows what is below it are drawn one for each
                // pixel, which can be one that covers less of it than another.
                let overlap = if alpha < 1. {
                    Overlap::Some
                } else {
                    Overlap::None
                };
                let (max_error, max_mean) = coverage_bounds(overlap);
                let options = StrokeOptions {
                    line_width: width,
                    line_cap,
                    line_join,
                    ..Default::default()
                };
                let is_round = line_join == LineJoin::Round;
                let parts = if is_round {
                    Vec::new()
                } else {
                    stroke_parts(&points, &options)
                };
                let segments = segments_through(&points);
                let path = PathBuilder::default().with_style(PathStyle::Stroke(options));
                let mut scene = Scene::default();
                scene.insert_primitive(solid_quad(0., 0., 96., 40., gpui::white()));
                let color = gpui::black().opacity(alpha);
                scene.insert_primitive(stroke_through(path, &points, color)?);
                scene.finish();
                let image = renderer.render_scene_to_image(&scene, device_size(96, 40))?;
                let (mut sum, mut edges) = (0., 0);
                for (x, y) in (0..96 * 40).map(|index| (index % 96, index / 96)) {
                    let expected = if is_round {
                        stroke_share(&segments, width / 2., x, y)
                    } else {
                        parts_share(&parts, x, y)
                    };
                    let actual = (1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.) / alpha;
                    let error = (actual - expected).abs();
                    assert!(
                        error < max_error,
                        "({x}, {y}) is {actual} covered instead of {expected}: {line:?}, \
                         {alpha} opaque, {options:?}"
                    );
                    if expected > 0. && expected < 1. {
                        sum += error;
                        edges += 1;
                    }
                }
                let mean = sum / edges as f32;
                assert!(
                    mean < max_mean,
                    "{mean} off on average: {line:?}, {alpha} opaque, {options:?}"
                );
            }
        }
        Ok(())
    })
}

/// A corner covers what it does because both of its segments go on past it. Where the second one
/// ends at a flat cap right away, opaque strokes used to fill what would be beside it all the
/// same.
#[test]
fn corners_before_short_flat_ends_cover_as_much_of_each_pixel_as_they_should() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let (max_error, max_mean) = coverage_bounds(Overlap::None);
        for (end, width) in [(20.4_f32, 4_f32), (20.4, 8.), (20.4, 12.), (20.9, 8.)] {
            let points = [(12., 20.), (20., 20.), (20., end)];
            let options = StrokeOptions {
                line_width: width,
                ..Default::default()
            };
            let parts = stroke_parts(&points, &options);
            let path = PathBuilder::default().with_style(PathStyle::Stroke(options));
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 40., 40., gpui::white()));
            scene.insert_primitive(stroke_through(path, &points, gpui::black())?);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(40, 40))?;
            let (mut sum, mut edges) = (0., 0);
            for (x, y) in (0..40 * 40).map(|index| (index % 40, index / 40)) {
                let expected = parts_share(&parts, x, y);
                let actual = 1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.;
                let error = (actual - expected).abs();
                assert!(
                    error < max_error,
                    "({x}, {y}) is {actual} covered instead of {expected}: ends at {end}, \
                     {width} wide"
                );
                if expected > 0. && expected < 1. {
                    sum += error;
                    edges += 1;
                }
            }
            let mean = sum / edges as f32;
            assert!(
                mean < max_mean,
                "{mean} off on average: ends at {end}, {width} wide"
            );
        }
        Ok(())
    })
}

#[test]
fn two_short_legs_cover_the_inside_of_the_turn() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for line_join in [LineJoin::Miter, LineJoin::Bevel, LineJoin::Round] {
            let options = StrokeOptions {
                line_width: 12.,
                line_join,
                ..Default::default()
            };
            let points = [(20., 20.), (24., 20.), (24., 24.)];
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 40., 40., gpui::white()));
            let path = PathBuilder::default().with_style(PathStyle::Stroke(options));
            scene.insert_primitive(stroke_through(path, &points, gpui::black())?);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(40, 40))?;
            for y in 20..24 {
                for x in 18..24 {
                    assert_pixel(&image, x, y, BLACK);
                }
            }
        }
        Ok(())
    })
}

#[test]
fn two_short_legs_cover_the_flat_edge_only_once() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut points = [(20.5, 20.), (24.5, 20.), (24.5, 24.)];
        for _ in 0..2 {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 40., 40., gpui::white()));
            scene.insert_primitive(stroke_through(
                PathBuilder::stroke(px(12.)),
                &points,
                gpui::black(),
            )?);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(40, 40))?;
            let value = rgba_pixel(&image, 20, 19)[0];
            assert!(value.abs_diff(128) < 15, "half-covered cap was {value}");
            points.reverse();
        }
        Ok(())
    })
}

#[test]
fn the_shorter_arm_of_a_hairpin_keeps_its_miter() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut points = [
            (90.3, 104.4),
            (60., 52.6),
            (60., 80.),
            (69.6, 31.3),
            (106.2, 78.9),
        ];
        for alpha in [1., 0.75] {
            for _ in 0..2 {
                let mut scene = Scene::default();
                scene.insert_primitive(solid_quad(0., 0., 110., 110., gpui::white()));
                scene.insert_primitive(stroke_through(
                    PathBuilder::stroke(px(30.)),
                    &points,
                    gpui::black().opacity(alpha),
                )?);
                scene.finish();
                let image = renderer.render_scene_to_image(&scene, device_size(110, 110))?;
                // Both pixels are inside the short arm's miter. The second
                // also intersects the returning arm's antialiased edge.
                for (x, y) in [(52, 28), (53, 33)] {
                    let sample = rgba_pixel(&image, x, y)[0];
                    assert!(
                        sample.abs_diff((255. * (1. - alpha)) as u8) < 3,
                        "({x}, {y}) was {sample} at {alpha}"
                    );
                }
                points.reverse();
            }
        }
        Ok(())
    })
}

#[test]
fn a_stroke_keeps_its_miter_beside_a_hairpin() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let points = [
            (8., 65.),
            (46.75, 52.312),
            (49.25, 51.525),
            (50.5, 74.048),
            (51.75, 51.85),
            (54.25, 53.262),
            (85., 70.),
        ];
        for alpha in [1., 0.75] {
            // The tip meets at (63.16, 31.42). Sample just inside it,
            // then just outside its right edge after a subpixel shift.
            for (dx, dy, x, y, expected) in [
                (0., 0., 62, 37, (255. * (1. - alpha)) as u8),
                (0.25, 0.75, 64, 39, 255),
                (0., 0., 49, 35, (255. * (1. - alpha)) as u8),
                (0.5, 0.5, 51, 35, (255. * (1. - alpha)) as u8),
            ] {
                let mut shifted = points.map(|(x, y)| (x + dx, y + dy));
                for _ in 0..2 {
                    let mut scene = Scene::default();
                    scene.insert_primitive(solid_quad(0., 0., 100., 100., gpui::white()));
                    scene.insert_primitive(stroke_through(
                        PathBuilder::stroke(px(30.)),
                        &shifted,
                        gpui::black().opacity(alpha),
                    )?);
                    scene.finish();
                    if STROKES.get() == Strokes::Segments {
                        assert_eq!(scene.strokes.len(), 1);
                    }
                    let image = renderer.render_scene_to_image(&scene, device_size(100, 100))?;
                    let sample = rgba_pixel(&image, x, y)[0];
                    assert!(
                        sample.abs_diff(expected) < 3,
                        "({x}, {y}) was {sample} at {alpha}"
                    );
                    shifted.reverse();
                }
            }
        }
        Ok(())
    })
}

#[test]
fn a_flat_reversal_next_to_a_tight_turn_stops_at_the_turn() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for alpha in [1., 0.75] {
            let mut points = [(19., 22.), (20., 21.), (20., 20.), (20., 30.)];
            for _ in 0..2 {
                let mut scene = Scene::default();
                scene.insert_primitive(solid_quad(0., 0., 40., 40., gpui::white()));
                scene.insert_primitive(stroke_through(
                    PathBuilder::stroke(px(12.)),
                    &points,
                    gpui::black().opacity(alpha),
                )?);
                scene.finish();
                let image = renderer.render_scene_to_image(&scene, device_size(40, 40))?;
                // The diagonal ends on y = x + 1. This whole pixel is past
                // that cut and above the flat end of the vertical segment.
                assert!(rgba_pixel(&image, 19, 19)[0] >= 245);
                points.reverse();
            }
        }
        Ok(())
    })
}

#[test]
fn round_reversal_shows_past_a_nearby_butt_cap() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let options = StrokeOptions {
            line_width: 12.,
            line_join: LineJoin::Round,
            ..Default::default()
        };
        let points = [(20., 20.), (60., 20.), (40., 20.), (62., 20.)];
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 80., 40., gpui::white()));
        let path = PathBuilder::default().with_style(PathStyle::Stroke(options));
        scene.insert_primitive(stroke_through(path, &points, gpui::black())?);
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(80, 40))?;
        for x in 62..65 {
            assert_pixel(&image, x, 20, BLACK);
        }
        assert_pixel(&image, 66, 20, WHITE);
        Ok(())
    })
}

#[test]
fn retracing_at_large_coordinates_covers_the_same_line() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for (origin, dx, dy) in [(2100.71, 0.8, 0.6), (4100.71, 0.8, 0.6), (4200.2, 0.6, 0.8)] {
            let mut draw = |distances: &[f32]| -> Result<_> {
                let mut path =
                    PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
                        line_width: 8.,
                        line_join: LineJoin::Bevel,
                        ..Default::default()
                    }));
                path.move_to(point(px(origin), px(12.7)));
                for &d in distances {
                    path.line_to(point(px(origin + dx * d), px(12.7 + dy * d)));
                }
                let mask = ContentMask {
                    bounds: Bounds::new(Point::default(), gpui::size(px(4240.), px(44.))),
                };
                let mut scene = Scene::default();
                scene.insert_primitive(solid_quad(0., 0., 4240., 44., gpui::white()));
                scene.insert_primitive(painted(path.build()?, 1., mask, gpui::black().into()));
                scene.finish();
                renderer.render_scene_to_image(&scene, device_size(4240, 44))
            };
            let straight = draw(&[30.])?;
            let retraced = draw(&[30., 10., 25., 24.6, 24.9, 5.])?;
            for y in 8..42 {
                for x in origin as usize - 5..origin as usize + 31 {
                    let a = rgba_pixel(&straight, x, y)[0];
                    let b = rgba_pixel(&retraced, x, y)[0];
                    assert!(a.abs_diff(b) < 25, "({x}, {y}): {a} vs {b}");
                }
            }
        }
        Ok(())
    })
}

#[test]
fn flat_ends_of_cubics_keep_their_fractional_coverage() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for width in [12., 20.] {
            for alpha in [1., 0.75] {
                for offset in [0.3, 0.5, 0.7] {
                    let y = px(30. + offset);
                    let mut path = PathBuilder::stroke(px(width));
                    path.move_to(point(px(30.), y));
                    path.cubic_bezier_to(
                        point(px(50.), y),
                        point(px(30.), y + px(15.)),
                        point(px(50.), y + px(15.)),
                    );
                    let mut scene = Scene::default();
                    scene.insert_primitive(solid_quad(0., 0., 80., 60., gpui::white()));
                    scene.insert_primitive(painted_path(path, gpui::black().opacity(alpha))?);
                    scene.finish();
                    let image = renderer.render_scene_to_image(&scene, device_size(80, 60))?;
                    for x in [29, 30, 49, 50] {
                        let share = (1. - f32::from(rgba_pixel(&image, x, 30)[0]) / 255.) / alpha;
                        assert!(
                            (share - (1. - offset)).abs() < 0.08,
                            "column {x}, width {width}, offset {offset}, alpha {alpha}: {share}"
                        );
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
fn fractional_butt_caps_are_antialiased_next_to_a_turn() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for alpha in [1., 0.75] {
            for (mut points, expected) in [
                ([(20.4, 20.), (20.5, 20.), (24.946, 32.216)], 0.6),
                ([(20.14, 20.), (20.86, 20.), (40., 30.)], 0.86),
            ] {
                for _ in 0..2 {
                    let mut scene = Scene::default();
                    scene.insert_primitive(solid_quad(0., 0., 48., 48., gpui::white()));
                    scene.insert_primitive(stroke_through(
                        PathBuilder::stroke(px(12.)),
                        &points,
                        gpui::black().opacity(alpha),
                    )?);
                    scene.finish();
                    let image = renderer.render_scene_to_image(&scene, device_size(48, 48))?;
                    for y in 15..20 {
                        let share = (1. - f32::from(rgba_pixel(&image, 20, y)[0]) / 255.) / alpha;
                        assert!(
                            (share - expected).abs() < 0.06,
                            "row {y}: {share} at {alpha}"
                        );
                    }
                    points.reverse();
                }
            }
        }
        Ok(())
    })
}

/// A line that starts or ends with a segment that is much shorter than the stroke is wide, at a
/// flat cap: on the inside of the turn, the end of the longer segment shows past the short one,
/// which strokes used to fill as if the short one went on.
#[test]
fn ends_of_segments_show_past_short_flat_ends() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        // The tiles of such a stroke are of triangles that cover a little more or less there.
        let max_error = match STROKES.get() {
            Strokes::Tiles => 0.5,
            Strokes::Segments => 0.1,
        };
        for (length, degrees, width, is_last) in [
            (0.1_f32, 70_f32, 12_f32, false),
            (0.8, 70., 12., false),
            (0.8, 70., 12., true),
            (0.8, 110., 12., false),
            (0.1, 110., 4., true),
            (0.1, 45., 12., false),
        ] {
            let (sine, cosine) = degrees.to_radians().sin_cos();
            let mut points = [
                (20. - length, 20.),
                (20., 20.),
                (20. + 13. * cosine, 20. + 13. * sine),
            ];
            if is_last {
                points.reverse();
            }
            let options = StrokeOptions {
                line_width: width,
                ..Default::default()
            };
            let parts = stroke_parts(&points, &options);
            for alpha in [1., 0.75] {
                let path = PathBuilder::default().with_style(PathStyle::Stroke(options));
                let mut scene = Scene::default();
                scene.insert_primitive(solid_quad(0., 0., 48., 48., gpui::white()));
                scene.insert_primitive(stroke_through(
                    path,
                    &points,
                    gpui::black().opacity(alpha),
                )?);
                scene.finish();
                let image = renderer.render_scene_to_image(&scene, device_size(48, 48))?;
                for (x, y) in (0..48 * 48).map(|index| (index % 48, index / 48)) {
                    let expected = parts_share(&parts, x, y);
                    let actual = (1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.) / alpha;
                    assert!(
                        (actual - expected).abs() < max_error,
                        "({x}, {y}) is {actual} covered instead of {expected}: {length} long, \
                         turns by {degrees}, {width} wide, last: {is_last}, opacity: {alpha}"
                    );
                }
            }
        }
        Ok(())
    })
}

/// Every fifth corner of these lines has its point between two pixels of a column, and is as
/// steep to both sides. The centers of the pixels above it are then as near to both segments, and
/// right where what is drawn for one of them ends and what is drawn for the other one starts.
#[test]
fn pixels_between_the_sides_of_a_corner_are_filled() -> Result<()> {
    for_each_stroke_route(|| {
        let max_error = match STROKES.get() {
            Strokes::Tiles => 0.06,
            Strokes::Segments => 0.15,
        };
        let zigzag = |height: f32| -> Vec<(f32, f32)> {
            (0..40)
                .map(|step| (6. + 3.7 * step as f32, 6.5 + (step % 2) as f32 * height))
                .collect()
        };
        let mut renderer = headless_renderer()?;
        for (width, is_round, height, opacity) in [
            (2., true, 8., 1.),
            (3., true, 8., 1.),
            (1., false, 16., 0.5),
            (2., false, 16., 0.5),
        ] {
            let points = zigzag(height);
            let options = StrokeOptions {
                line_width: width,
                ..Default::default()
            };
            let path = if is_round {
                round_stroke_path(width)
            } else {
                PathBuilder::default().with_style(PathStyle::Stroke(options))
            };
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 160., 32., gpui::white()));
            let color = gpui::black().opacity(opacity);
            scene.insert_primitive(stroke_through(path, &points, color)?);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(160, 32))?;
            let segments = segments_through(&points);
            let parts = stroke_parts(&points, &options);
            for (x, y) in (0..160 * 32).map(|index| (index % 160, index / 160)) {
                let expected = if is_round {
                    stroke_share(&segments, width / 2., x, y)
                } else {
                    parts_share(&parts, x, y)
                };
                let actual = (1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.) / opacity;
                assert!(
                    (actual - expected).abs() < max_error,
                    "({x}, {y}) is {actual} covered instead of {expected}: {width} wide, \
                     round: {is_round}"
                );
            }
        }
        Ok(())
    })
}

/// Where a stroke turns back at a sharp corner, its two sides overlap, and each is drawn with
/// what the other one covers beside it. A side that ends soon after the corner covers nothing
/// past its end: neither one with a flat end, nor a short one before the next corner.
#[test]
fn short_sides_of_a_sharp_corner_cover_no_more_than_they_reach() -> Result<()> {
    for_each_stroke_route(|| {
        let max_error = match STROKES.get() {
            Strokes::Tiles => 0.06,
            Strokes::Segments => 0.15,
        };
        let mut renderer = headless_renderer()?;
        let cases: [(f32, &[(f32, f32)]); 2] = [
            // The tip of the corner at the bottom is long, and the side that goes up from it is
            // beside where the last one has already ended.
            (12., &[(15.2, 24.), (18.9, 36.), (22.6, 24.), (26.3, 36.)]),
            // The side in the middle is a small part of a pixel long.
            (
                1.,
                &[
                    (6.21595, 6.52342),
                    (6.28468, 6.29579),
                    (6.23911, 6.2585),
                    (6.09575, 6.40263),
                ],
            ),
        ];
        for (width, points) in cases {
            let options = StrokeOptions {
                line_width: width,
                ..Default::default()
            };
            let path = PathBuilder::default().with_style(PathStyle::Stroke(options));
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 48., 64., gpui::white()));
            scene.insert_primitive(stroke_through(path, points, gpui::black().opacity(0.5))?);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(48, 64))?;
            let parts = stroke_parts(points, &options);
            for (x, y) in (0..48 * 64).map(|index| (index % 48, index / 48)) {
                let expected = parts_share(&parts, x, y);
                let actual = (1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.) / 0.5;
                assert!(
                    (actual - expected).abs() < max_error,
                    "({x}, {y}) is {actual} covered instead of {expected}: {width} wide"
                );
            }
        }
        Ok(())
    })
}

/// A short first segment makes the edges cross on the inside of the turn, but the turn
/// is too slight for a separate fan. The two segments still have to meet on the outside.
#[test]
fn translucent_bevels_have_no_gaps_at_slight_turns() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut points = [(19., 20.), (20., 20.), (32., 17.)];
        for _ in 0..2 {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 40., 40., gpui::white()));
            let path = PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
                line_width: 12.,
                line_cap: LineCap::Square,
                line_join: LineJoin::Bevel,
                ..Default::default()
            }));
            scene.insert_primitive(stroke_through(path, &points, gpui::black().opacity(0.5))?);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(40, 40))?;
            assert_pixel(&image, 20, 24, [128, 128, 128, 255]);
            points.reverse();
        }
        Ok(())
    })
}

/// Both directions have a negative component, so their dot product can be negative zero.
#[test]
fn translucent_round_joins_cover_the_outside_of_right_angles() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for length in [0.8, 10.] {
            let points = [(20., 33.), (20., 20.), (20. - length, 20.)];
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 40., 40., gpui::white()));
            scene.insert_primitive(round_stroke(12., &points, gpui::black().opacity(0.5))?);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(40, 40))?;
            assert_pixel(&image, 24, 18, [128, 128, 128, 255]);
            assert_pixel(&image, 25, 15, WHITE);
        }
        Ok(())
    })
}

/// Its pieces overlap, which must not show.
#[test]
fn translucent_strokes_with_corners_are_even() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for (line_cap, line_join) in [
            (LineCap::Butt, LineJoin::Miter),
            (LineCap::Square, LineJoin::Bevel),
            (LineCap::Butt, LineJoin::Round),
        ] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 128., 128., gpui::white()));
            let path = PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
                line_width: 24.,
                line_cap,
                line_join,
                ..Default::default()
            }));
            // Crosses itself at (40, 40).
            let points = [
                (20., 40.),
                (100., 40.),
                (100., 100.),
                (40., 100.),
                (40., 16.),
            ];
            let color = gpui::black().opacity(0.5);
            scene.insert_primitive(stroke_through(path, &points, color)?);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(128, 128))?;
            let is_square = line_cap == LineCap::Square;
            let is_mitered = line_join == LineJoin::Miter;
            for (x, y, is_covered) in [
                (21, 29, true),
                (21, 50, true),
                (18, 40, is_square),
                (9, 29, is_square),
                (6, 40, false),
                (29, 17, true),
                (50, 13, is_square),
                (40, 2, false),
                (40, 40, true),
                (48, 48, true),
                (70, 50, true),
                (100, 70, true),
                (110, 29, is_mitered),
                (110, 110, is_mitered),
                (29, 110, is_mitered),
                (113, 40, false),
                (70, 70, false),
            ] {
                let level = if is_covered { 128 } else { 255 };
                assert_pixel(&image, x, y, [level, level, level, 255]);
            }
        }
        Ok(())
    })
}

/// Paths next to each other are drawn together, with a different shader if a stroke needs that.
#[test]
fn strokes_with_corners_do_not_change_other_paths() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut images = Vec::new();
        for has_corners in [false, true] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
            let mut fill = PathBuilder::fill();
            fill.move_to(point(px(4.3), px(6.1)));
            fill.curve_to(point(px(28.4), px(26.6)), point(px(30.2), px(3.5)));
            fill.close();
            scene.insert_primitive(painted_path(fill, gpui::red())?);
            for (width, y) in [(0.3, 8.), (1.2, 16.), (6., 26.)] {
                let points = [(34., y), (45., y + 3.7), (58., y + 1.1)];
                scene.insert_primitive(round_stroke(width, &points, gpui::blue())?);
            }
            // Where edges cross, most depends on how precisely each pixel is divided.
            for index in 0..5 {
                let mut cross = round_stroke_path(6.);
                let (x, y) = (5.485 + 12.37 * index as f32, 34.435 + 0.21 * index as f32);
                for [from, to] in [[(x, y - 5.), (x, y + 5.)], [(x - 5., y), (x + 5., y)]] {
                    cross.move_to(point(px(from.0), px(from.1)));
                    cross.line_to(point(px(to.0), px(to.1)));
                }
                scene.insert_primitive(painted_path(cross, gpui::blue())?);
            }
            if has_corners {
                let points = [(6., 50.), (30., 58.), (58., 50.)];
                let path = PathBuilder::stroke(px(5.));
                scene.insert_primitive(stroke_through(path, &points, gpui::black())?);
            }
            scene.finish();
            images.push(renderer.render_scene_to_image(&scene, device_size(64, 64))?);
        }
        for (x, y) in (0..64 * 44).map(|index| (index % 64, index / 64)) {
            let [alone, together] = [0, 1].map(|index| rgba_pixel(&images[index], x, y));
            assert_eq!(alone, together, "({x}, {y})");
        }
        assert_pixel(&images[1], 30, 57, BLACK);
        assert_pixel(&images[0], 30, 57, WHITE);
        Ok(())
    })
}

/// Strokes are drawn in their places among what is drawn between them, whatever else of the
/// frame they could have been drawn together with.
#[test]
fn strokes_keep_their_order_among_other_primitives() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for is_quad in [false, true] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
            let across = [(8., 32.), (56., 32.)];
            scene.insert_primitive(round_stroke(8., &across, gpui::red())?);
            if is_quad {
                scene.insert_primitive(solid_quad(16., 16., 32., 32., gpui::black()));
            } else {
                let mut fill = PathBuilder::fill();
                fill.move_to(point(px(16.), px(16.)));
                fill.line_to(point(px(48.), px(16.)));
                fill.line_to(point(px(48.), px(48.)));
                fill.line_to(point(px(16.), px(48.)));
                fill.close();
                scene.insert_primitive(painted_path(fill, gpui::black())?);
            }
            let down = [(32., 8.), (32., 56.)];
            scene.insert_primitive(round_stroke(8., &down, gpui::blue())?);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
            assert_pixel(&image, 10, 32, RED);
            assert_pixel(&image, 20, 32, BLACK);
            assert_pixel(&image, 44, 32, BLACK);
            assert_pixel(&image, 54, 32, RED);
            assert_pixel(&image, 32, 10, BLUE);
            assert_pixel(&image, 32, 20, BLUE);
            assert_pixel(&image, 32, 32, BLUE);
            assert_pixel(&image, 32, 54, BLUE);
        }
        Ok(())
    })
}

/// However many quads a frame has, and so however little room there is between the depths of
/// two of them, strokes that overlap are drawn one over the other, each only once where it
/// crosses itself, and below the quads that follow.
#[test]
fn strokes_are_drawn_the_same_among_many_quads() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut images = Vec::new();
        for quad_count in [0, 6000] {
            let mut scene = Scene::default();
            for _ in 0..quad_count {
                scene.insert_primitive(solid_quad(0., 0., 1., 1., gpui::black()));
            }
            scene.insert_primitive(solid_quad(0., 0., 128., 128., gpui::white()));
            for index in 0..24 {
                // Crosses itself.
                let (x, y) = (index as f32 * 0.7, index as f32 * 0.4);
                let mut points = vec![
                    (20. + x, 40. + y),
                    (100. + x, 40. + y),
                    (100. + x, 94. + y),
                    (40. + x, 94. + y),
                    (40. + x, 16. + y),
                ];
                // Extend an opaque stroke and one after the first depth
                // reset into a region that no other stroke has marked.
                if index == 6 || index == 8 {
                    points.extend([(40. + x, 7.), (100., 7.)]);
                }
                let color = if index == 6 {
                    gpui::green()
                } else {
                    [gpui::red(), gpui::blue()][index % 2].opacity(0.3)
                };
                let path = if index % 3 == 0 {
                    PathBuilder::stroke(px(10.))
                } else {
                    round_stroke_path(10.)
                };
                if index == 7 {
                    // The group immediately before the reset excludes the
                    // opaque extension at y=7. The reset must still reach it.
                    let mut path = path;
                    path.move_to(point(px(points[0].0), px(points[0].1)));
                    for &(x, y) in &points[1..] {
                        path.line_to(point(px(x), px(y)));
                    }
                    let mask = ContentMask {
                        bounds: Bounds::new(point(px(0.), px(25.)), Size::new(px(128.), px(103.))),
                    };
                    scene.insert_primitive(painted(path.build()?, 1., mask, color.into()));
                } else {
                    scene.insert_primitive(stroke_through(path, &points, color)?);
                }
            }
            for index in 0..200 {
                let x = 10. + (index % 50) as f32 * 2.;
                let points = [(x, 110.), (x + 4., 122.), (x + 8., 106.)];
                let color = [gpui::black(), gpui::green()][index % 2];
                scene.insert_primitive(round_stroke(3., &points, color)?);
            }
            scene.insert_primitive(solid_quad(60., 30., 20., 90., gpui::yellow()));
            scene.finish();
            if quad_count == 6000 && matches!(STROKES.get(), Strokes::Segments) {
                let groups = scene.stroke_points(
                    &mut Vec::new(),
                    &mut Vec::new(),
                    &mut Vec::new(),
                    &mut Vec::new(),
                );
                assert!(groups.windows(2).any(|pair| {
                    pair[0].strokes.contains(&7)
                        && pair[0].mask != pair[1].mask
                        && pair[1].strokes.start == 8
                        && !pair[1].resets.is_empty()
                }));
            }
            images.push(renderer.render_scene_to_image(&scene, device_size(128, 128))?);
        }
        for (x, y) in (0..128 * 128).map(|index| (index % 128, index / 128)) {
            let [few, many] = [0, 1].map(|index| rgba_pixel(&images[index], x, y));
            // Which of two pieces of an edge that are as deep in the stroke is drawn can depend
            // on the depths, and they differ by less than a level.
            assert!(
                colors_match(few, many),
                "({x}, {y}) is {many:?} among many quads instead of {few:?}"
            );
        }
        assert_ne!(rgba_pixel(&images[1], 45, 45), WHITE);
        assert_pixel(&images[1], 70, 45, rgba_pixel(&images[1], 70, 60));
        assert_ne!(rgba_pixel(&images[1], 70, 45), WHITE);
        Ok(())
    })
}

/// A stroke that takes the last of the depths between two quads makes the next one start over,
/// which first sets back the depths of the ones before it. It does so as well if it is out of
/// sight itself: the stroke after it used to be hidden by the ones before then.
#[test]
fn strokes_start_over_after_one_that_is_out_of_sight() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        // Whichever of these it is that takes the last of the depths.
        for stroke_count in 5..=9 {
            let mut images = Vec::new();
            for quad_count in [0, 6000] {
                let mut scene = Scene::default();
                for _ in 0..quad_count {
                    scene.insert_primitive(solid_quad(0., 0., 1., 1., gpui::black()));
                }
                scene.insert_primitive(solid_quad(0., 0., 128., 64., gpui::white()));
                let across = [(20., 40.), (100., 40.)];
                for _ in 0..stroke_count {
                    let path = PathBuilder::stroke(px(10.));
                    let color = gpui::red().opacity(0.4);
                    scene.insert_primitive(stroke_through(path, &across, color)?);
                }
                // Between two rows of pixels.
                let mask = ContentMask {
                    bounds: Bounds::new(point(px(0.), px(40.1)), gpui::size(px(128.), px(0.2))),
                };
                let mut path = PathBuilder::stroke(px(10.));
                path.move_to(point(px(20.), px(40.)));
                path.line_to(point(px(100.), px(40.)));
                let color = gpui::red().opacity(0.4);
                scene.insert_primitive(painted(path.build()?, 1., mask, color.into()));
                let path = PathBuilder::stroke(px(10.));
                let color = gpui::blue().opacity(0.4);
                scene.insert_primitive(stroke_through(path, &across, color)?);
                scene.finish();
                images.push(renderer.render_scene_to_image(&scene, device_size(128, 64))?);
            }
            for (x, y) in (0..128 * 64).map(|index| (index % 128, index / 128)) {
                let [few, many] = [0, 1].map(|index| rgba_pixel(&images[index], x, y));
                assert!(
                    colors_match(few, many),
                    "({x}, {y}) is {many:?} among many quads instead of {few:?}, after \
                     {stroke_count} strokes"
                );
            }
            assert_ne!(rgba_pixel(&images[1], 60, 40)[2], 0);
        }
        Ok(())
    })
}

#[test]
fn a_clipped_stroke_does_not_clip_the_next_batch() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 96., 96., gpui::white()));
        let mut path = round_stroke_path(10.);
        path.move_to(point(px(10.), px(40.)));
        path.line_to(point(px(84.), px(40.)));
        let mask = ContentMask {
            bounds: Bounds::new(Point::default(), Size::new(px(48.), px(96.))),
        };
        scene.insert_primitive(painted(path.build()?, 1., mask, gpui::red().into()));
        // Translucent so this quad draws after the stroke in the color pass.
        scene.insert_primitive(solid_quad(0., 0., 96., 96., gpui::blue().opacity(0.5)));
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(96, 96))?;
        let overlay = rgba_pixel(&image, 20, 8);
        assert_ne!(overlay, WHITE);
        assert_pixel(&image, 78, 40, overlay);
        assert_ne!(rgba_pixel(&image, 20, 40), overlay);
        Ok(())
    })
}

/// A square cap on a separate stroke makes the whole group use the
/// general shader. It must leave every pixel of the first stroke alone.
#[test]
fn simple_stroke_edges_match_general_coverage() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for (width, alpha) in [
            (1., 1.),
            (1.49, 1.),
            (1., 0.6),
            (4.98, 0.6),
            (5., 0.6),
            (12., 0.6),
        ] {
            for (cap, join) in [
                (LineCap::Round, LineJoin::Round),
                (LineCap::Butt, LineJoin::Miter),
            ] {
                let mut images = Vec::new();
                for extra in [false, true] {
                    let mut scene = Scene::default();
                    scene.insert_primitive(solid_quad(0., 0., 96., 96., gpui::white()));
                    let line = |line_cap| {
                        PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
                            line_width: width,
                            line_cap,
                            line_join: join,
                            ..Default::default()
                        }))
                    };
                    let color = gpui::hsla(0.931, 0.67, 0.521, alpha);
                    scene.insert_primitive(stroke_through(
                        line(cap),
                        &[
                            (7.25, 22.8),
                            (31.3, 20.8),
                            (46.1, 24.8),
                            (46.5, 25.1),
                            (63.4, 29.7),
                            (86.8, 28.2),
                        ],
                        color,
                    )?);
                    if width == 1. && alpha == 1. {
                        // Just above the narrow far-cap threshold at 36°.
                        // Try both directions at different pixel offsets.
                        for (i, shift) in [0.05, 0.38, 0.64, 0.92].into_iter().enumerate() {
                            let x = 10. + i as f32 * 19. + shift;
                            let y = 42. + shift;
                            for sign in [-1., 1.] {
                                let mut points =
                                    [(x, y), (x + 1.92, y), (x + 10.01017, y + sign * 5.87785)];
                                if i % 2 == 0 {
                                    points.reverse();
                                }
                                scene.insert_primitive(stroke_through(line(cap), &points, color)?);
                            }
                        }
                    }
                    if extra {
                        scene.insert_primitive(stroke_through(
                            line(LineCap::Square),
                            &[(12., 80.), (84., 80.)],
                            color,
                        )?);
                    }
                    scene.finish();
                    if matches!(STROKES.get(), Strokes::Segments) {
                        let groups = scene.stroke_points(
                            &mut Vec::new(),
                            &mut Vec::new(),
                            &mut Vec::new(),
                            &mut Vec::new(),
                        );
                        assert_eq!(groups.len(), 1);
                        if !extra {
                            assert_eq!(groups[0].wide_uncut, width >= 5.);
                        }
                        assert_eq!(groups[0].simple_edges, !extra, "{width} {alpha} {cap:?}");
                    }
                    images.push(renderer.render_scene_to_image(&scene, device_size(96, 96))?);
                }
                for y in 0..52 {
                    for x in 0..96 {
                        assert_eq!(
                            rgba_pixel(&images[0], x, y),
                            rgba_pixel(&images[1], x, y),
                            "{width} {alpha} {cap:?} at ({x}, {y})"
                        );
                    }
                }
            }
        }
        Ok(())
    })
}

/// A narrow cap or a bevel elsewhere in the scene selects the general
/// edge shader. Both shaders must cover the same pixels on the wide lines.
#[test]
fn wide_strokes_keep_their_coverage_in_mixed_scenes() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut images = Vec::new();
        for extra in [None, Some(LineJoin::Round), Some(LineJoin::Bevel)] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 96., 96., gpui::white()));
            let red = gpui::red().opacity(0.75);
            let blue = gpui::blue().opacity(0.5);
            scene.insert_primitive(round_stroke(
                5.,
                &[(8.4, 8.1), (48.1, 45.7), (16.2, 21.8), (84.4, 8.5)],
                red,
            )?);
            scene.insert_primitive(stroke_through(
                PathBuilder::stroke(px(12.)),
                &[(8.4, 40.5), (44.2, 14.3), (86.8, 42.5)],
                blue,
            )?);
            if let Some(join) = extra {
                let path = PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
                    line_width: if join == LineJoin::Round { 2. } else { 16. },
                    line_cap: LineCap::Round,
                    line_join: join,
                    ..Default::default()
                }));
                scene.insert_primitive(stroke_through(
                    path,
                    &[(12., 86.), (48., 66.), (84., 86.)],
                    red,
                )?);
            }
            scene.finish();
            images.push(renderer.render_scene_to_image(&scene, device_size(96, 96))?);
        }
        for image in &images[1..] {
            for y in 0..54 {
                for x in 0..96 {
                    assert_eq!(
                        rgba_pixel(image, x, y),
                        rgba_pixel(&images[0], x, y),
                        "({x}, {y})"
                    );
                }
            }
        }
        // A bevel cuts off the tip above the two outer edge endpoints.
        assert_pixel(&images[2], 48, 58, WHITE);
        assert_ne!(rgba_pixel(&images[2], 48, 60), WHITE);
        Ok(())
    })
}

/// A large stroke can end a render pass. The next stroke must still see the
/// colors below it and stay behind an opaque rectangle painted above it.
#[test]
fn dense_strokes_preserve_color_and_quad_order() -> Result<()> {
    let mut renderer = headless_renderer()?;
    if !renderer.draws_stroke_segments() {
        return Ok(());
    }
    // Exercise partial u16 index pages in both draw orders. In the last
    // case the blue stroke crosses the 96K-point staging boundary on
    // discrete Vulkan GPUs, so its final segment needs both uploads.
    for (alpha, overlay, contours) in [
        (0.5, false, 4096),
        (0.5, true, 4096),
        (1., false, 4096),
        (1., true, 49_151),
    ] {
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
        let mut path = round_stroke_path(10.);
        // Repeating a contour within a stroke should leave its coverage unchanged.
        for _ in 0..contours {
            path.move_to(point(px(8.), px(32.)));
            path.line_to(point(px(56.), px(32.)));
        }
        let mask = ContentMask {
            bounds: Bounds::new(Point::default(), gpui::size(px(64.), px(64.))),
        };
        scene.insert_primitive(PaintedPath::with_stroke_segments(
            path.build()?,
            1.,
            mask,
            gpui::red().opacity(alpha).into(),
        ));
        let mut across = round_stroke_path(10.);
        across.move_to(point(px(32.), px(8.)));
        across.line_to(point(px(34.), px(32.)));
        across.line_to(point(px(32.), px(56.)));
        scene.insert_primitive(PaintedPath::with_stroke_segments(
            across.build()?,
            1.,
            mask,
            gpui::blue().opacity(alpha).into(),
        ));
        if overlay {
            scene.insert_primitive(solid_quad(26., 26., 12., 12., gpui::black()));
        }
        scene.finish();
        assert_eq!(scene.stroke_point_count(), 2 * contours + 4);
        let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
        assert_pixel(&image, 1, 1, WHITE);
        let (red, blue, intersection) = if alpha == 1. {
            ([255, 0, 0, 255], [0, 0, 255, 255], [0, 0, 255, 255])
        } else {
            (
                [255, 128, 128, 255],
                [128, 128, 255, 255],
                [128, 64, 192, 255],
            )
        };
        assert_pixel(&image, 16, 32, red);
        assert_pixel(&image, 32, 16, blue);
        assert_pixel(&image, 32, 48, blue);
        assert_pixel(&image, 32, 32, if overlay { BLACK } else { intersection });
    }
    Ok(())
}

/// Only two strokes reach the sample on the right. On the left every
/// stroke overlaps, so even a renderer with one stencil value per group
/// runs out. Check collisions with an early mark and between reused marks,
/// with and without solid interiors.
#[test]
fn translucent_edges_survive_many_intervening_groups() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for (width, row) in [(1., 16), (4., 14)] {
            let mut sample = |first, last| -> Result<_> {
                let mut scene = Scene::default();
                scene.insert_primitive(solid_quad(0., 0., 64., 32., gpui::white()));
                for index in 0..=last {
                    let (end, color) = if index == first {
                        (56., gpui::red())
                    } else if index == last {
                        (56., gpui::blue())
                    } else {
                        (20., gpui::green())
                    };
                    scene.insert_primitive(round_stroke(
                        width,
                        &[(8., 16.5), (end, 16.5)],
                        color.opacity(0.5),
                    )?);
                }
                scene.finish();
                if matches!(STROKES.get(), Strokes::Segments) {
                    let groups = scene.stroke_points(
                        &mut Vec::new(),
                        &mut Vec::new(),
                        &mut Vec::new(),
                        &mut Vec::new(),
                    );
                    assert_eq!(groups.len(), last + 1);
                    assert!(groups.iter().all(|group| group.resets.is_empty()));
                }
                let image = renderer.render_scene_to_image(&scene, device_size(64, 32))?;
                Ok(rgba_pixel(&image, 44, row))
            };
            let expected = sample(0, 1)?;
            assert!(expected[2] > expected[0] && expected[0] > expected[1]);
            for (first, last) in [(0, 255), (2, 255), (2, 511), (255, 256), (255, 511)] {
                let actual = sample(first, last)?;
                assert!(
                    colors_match(actual, expected),
                    "{width}px groups {first} and {last} gave {actual:?}, expected {expected:?}"
                );
            }
        }
        Ok(())
    })
}

/// Keep both opacities in one batch so a scissor change or a depth reset
/// alone has to prevent the early draw of opaque interiors.
fn mixed_stroke_scene(quads: usize, opaque_clip_width: f32) -> Result<Scene> {
    let mut scene = Scene::default();
    for _ in 0..quads {
        scene.insert_primitive(solid_quad(0., 0., 1., 1., gpui::black()));
    }
    scene.insert_primitive(solid_quad(0., 0., 96., 64., gpui::white()));
    for i in 0..32 {
        let opaque = i % 3 == 1;
        let y = 12.25 + i as f32;
        let mut path = round_stroke_path(9.);
        path.move_to(point(px(8.), px(y)));
        path.line_to(point(px(88.), px(y + 2.5)));
        let width = if opaque { opaque_clip_width } else { 96. };
        let mask = ContentMask {
            bounds: Bounds::new(Point::default(), Size::new(px(width), px(64.))),
        };
        let ink = if opaque {
            gpui::red()
        } else {
            gpui::blue().opacity(0.4)
        };
        scene.insert_primitive(painted(path.build()?, 1., mask, ink.into()));
    }
    scene.finish();
    if STROKES.get() == Strokes::Segments {
        let groups = scene.stroke_points(
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
            &mut Vec::new(),
        );
        assert_eq!(
            groups.iter().any(|group| !group.resets.is_empty()),
            quads > 0
        );
    }
    Ok(scene)
}

#[test]
fn mixed_strokes_respect_depth_resets() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let size = device_size(96, 64);
        let full = renderer.render_scene_to_image(&mixed_stroke_scene(0, 96.)?, size)?;
        let reset = renderer.render_scene_to_image(&mixed_stroke_scene(6000, 96.)?, size)?;
        for y in 0..64 {
            for x in 0..96 {
                assert_pixel(&reset, x, y, rgba_pixel(&full, x, y));
            }
        }
        Ok(())
    })
}

#[test]
fn mixed_strokes_respect_opaque_clip() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let size = device_size(96, 64);
        let full = renderer.render_scene_to_image(&mixed_stroke_scene(0, 96.)?, size)?;
        let clipped = renderer.render_scene_to_image(&mixed_stroke_scene(0, 48.)?, size)?;
        for y in 0..64 {
            for x in 0..96 {
                if x < 48 {
                    assert_pixel(&clipped, x, y, rgba_pixel(&full, x, y));
                } else {
                    // Only blue ink over white. No red interior may escape.
                    let [r, g, b, _] = rgba_pixel(&clipped, x, y);
                    assert!(
                        r.abs_diff(g) <= TOLERANCE && b >= 252,
                        "{x} {y}: {r} {g} {b}"
                    );
                }
            }
        }
        Ok(())
    })
}

#[test]
fn mixed_opacities_preserve_both_paint_orders_in_one_batch() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for layered in [false, true] {
            let mut scene = Scene::default();
            if layered {
                scene.push_layer();
            }
            for col in 0..64 {
                let x = 5. + (col % 8) as f32 * 10.;
                let y = 10. + (col / 8) as f32 * 20.;
                let mut colors = [gpui::red(), gpui::blue().opacity(0.5)];
                if col % 2 != 0 {
                    colors.reverse();
                }
                for color in colors {
                    scene.insert_primitive(round_stroke(4., &[(x, y - 6.), (x, y + 6.)], color)?);
                }
            }
            if layered {
                scene.pop_layer();
            }
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(80, 160))?;
            for col in 0..64 {
                let pixel = rgba_pixel(&image, 5 + 10 * (col % 8), 10 + 20 * (col / 8));
                if col % 2 == 0 {
                    assert!(pixel[0] > 100 && pixel[2] > 100, "{col} {pixel:?}");
                } else {
                    assert!(colors_match(pixel, RED), "{col}");
                }
            }
        }
        Ok(())
    })
}

#[test]
fn large_translucent_layers_preserve_colored_overlap_chains() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let draw = |layered: bool| -> Result<Scene> {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 192., 144., gpui::white()));
            if layered {
                scene.push_layer();
            }
            // Each run is long enough to reorder. Inside a chain the middle
            // stroke crosses both neighbors, which miss one another.
            for run in 0..3 {
                if run == 1 {
                    scene.insert_primitive(round_stroke(
                        5.,
                        &[(6., 20.), (186., 20.)],
                        gpui::black(),
                    )?);
                } else if run == 2 {
                    let mut fill = PathBuilder::fill();
                    fill.move_to(point(px(5.), px(12.)));
                    fill.line_to(point(px(185.), px(12.)));
                    fill.line_to(point(px(110.), px(110.)));
                    fill.close();
                    scene.insert_primitive(painted_path(fill, gpui::black().opacity(0.65))?);
                }
                for chain in 0..24 {
                    let x = 10.25 + (chain % 6) as f32 * 31. + run as f32;
                    let y = 8.5 + (chain / 6) as f32 * 34.;
                    let colors = [gpui::red(), gpui::blue(), gpui::green()];
                    for j in 0..3 {
                        let color = colors[(j + run) % 3].opacity(0.6);
                        let x = x + 6. * j as f32;
                        scene.insert_primitive(round_stroke(9., &[(x, y), (x, y + 21.)], color)?);
                    }
                }
            }
            if layered {
                scene.pop_layer();
            }
            scene.finish();
            if STROKES.get() == Strokes::Segments {
                assert_eq!(scene.strokes.len(), 217);
                assert_eq!(scene.paths.len(), 1);
            }
            Ok(scene)
        };
        let size = device_size(192, 144);
        let separate = renderer.render_scene_to_image(&draw(false)?, size)?;
        let layered = renderer.render_scene_to_image(&draw(true)?, size)?;
        for y in 0..144 {
            for x in 0..192 {
                let a = rgba_pixel(&separate, x, y);
                let b = rgba_pixel(&layered, x, y);
                assert!(
                    colors_match(a, b),
                    "({x}, {y}) separate {a:?}, layered {b:?}"
                );
            }
        }
        Ok(())
    })
}

/// The strokes of a layer share its place in the drawing order. Where they cross, they are
/// still drawn one over the other in the order they were painted in, as they are without the
/// layer: the second one used to be left out there.
#[test]
fn strokes_that_cross_in_a_layer_keep_their_order() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for opacity in [1., 0.5] {
            let mut images = Vec::new();
            for is_layer in [false, true] {
                let mut scene = Scene::default();
                scene.insert_primitive(solid_quad(0., 0., 80., 64., gpui::white()));
                if is_layer {
                    scene.push_layer();
                }
                let lines: [(&[(f32, f32)], Hsla); 6] = [
                    (&[(20., 30.), (60., 30.)], gpui::red()),
                    (&[(40., 20.), (40., 40.)], gpui::blue()),
                    // The short first segment makes this one use tiles. It must
                    // still cover the first line and be covered by the next one.
                    (&[(52., 18.), (52.1, 18.), (52.1, 42.)], gpui::green()),
                    (&[(45., 39.), (67., 39.)], gpui::blue()),
                    // Apart from those, and from each other.
                    (&[(8., 50.), (30., 56.)], gpui::green()),
                    (&[(50., 56.), (72., 50.)], gpui::red()),
                ];
                for (line, color) in lines {
                    let path = PathBuilder::stroke(px(10.));
                    scene.insert_primitive(stroke_through(path, line, color.opacity(opacity))?);
                }
                if is_layer {
                    scene.pop_layer();
                }
                scene.finish();
                images.push(renderer.render_scene_to_image(&scene, device_size(80, 64))?);
            }
            for (x, y) in (0..80 * 64).map(|index| (index % 80, index / 80)) {
                let [alone, layered] = [0, 1].map(|index| rgba_pixel(&images[index], x, y));
                assert!(
                    colors_match(alone, layered),
                    "({x}, {y}) is {layered:?} in a layer instead of {alone:?}, {opacity} opaque"
                );
            }
            if opacity == 1. {
                assert_pixel(&images[1], 40, 30, BLUE);
                assert_pixel(&images[1], 28, 30, RED);
            } else {
                assert_ne!(
                    rgba_pixel(&images[1], 40, 30),
                    rgba_pixel(&images[1], 28, 30)
                );
            }
        }
        Ok(())
    })
}

/// A line that goes back and forth along itself and then ends with a short segment in another
/// direction keeps the cap of that segment, which is turned as it is. The line used to end
/// without it, at the turn before.
#[test]
fn ends_that_turn_away_after_going_back_and_forth_keep_their_caps() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let points = [
            (20., 20.),
            (40., 20.),
            (28., 20.),
            (33.95, 20.),
            (33.95006, 20.00006),
        ];
        for line_cap in [LineCap::Square, LineCap::Butt] {
            let options = StrokeOptions {
                line_width: 12.,
                line_cap,
                line_join: LineJoin::Bevel,
                ..Default::default()
            };
            let parts = stroke_parts(&points, &options);
            let path = PathBuilder::default().with_style(PathStyle::Stroke(options));
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 64., 40., gpui::white()));
            scene.insert_primitive(stroke_through(path, &points, gpui::black())?);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(64, 40))?;
            let (max_error, _) = coverage_bounds(Overlap::None);
            for (x, y) in (0..64 * 40).map(|index| (index % 64, index / 64)) {
                let expected = parts_share(&parts, x, y);
                let actual = 1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.;
                assert!(
                    (actual - expected).abs() < max_error,
                    "({x}, {y}) is {actual} covered instead of {expected}: {options:?}"
                );
            }
        }
        Ok(())
    })
}

/// Where a line turns right back twice, the last of the three segments hides the first turn
/// only if it passes right over it. Beside it, the round join of that turn shows, which used to
/// be left out.
#[test]
fn round_turns_beside_the_way_back_stay_in_sight() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let points = [(20., 12.), (400., 12.), (30., 12.45), (600., 12.45)];
        let options = StrokeOptions {
            line_width: 12.,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Round,
            ..Default::default()
        };
        let segments = segments_through(&points);
        let mut path = PathBuilder::default().with_style(PathStyle::Stroke(options));
        path.move_to(point(px(points[0].0), px(points[0].1)));
        for &(x, y) in &points[1..] {
            path.line_to(point(px(x), px(y)));
        }
        let mask = ContentMask {
            bounds: Bounds::new(Point::default(), gpui::size(px(620.), px(24.))),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 620., 24., gpui::white()));
        scene.insert_primitive(painted(path.build()?, 1., mask, gpui::black().into()));
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(620, 24))?;
        // The edge of the turn and that of the segment that passes it share pixels.
        let (max_error, _) = coverage_bounds(Overlap::Some);
        // All but the flat ends, which a stroke with round ones is the same as elsewhere.
        for (x, y) in (0..620 * 24)
            .map(|index| (index % 620, index / 620))
            .filter(|&(x, _)| (22..598).contains(&x))
        {
            let expected = stroke_share(&segments, 6., x, y);
            let actual = 1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.;
            assert!(
                (actual - expected).abs() < max_error,
                "({x}, {y}) is {actual} covered instead of {expected}"
            );
        }
        Ok(())
    })
}

/// A closed line that is only partly in sight keeps the corner that it starts and ends at,
/// whether its far end is left out or not.
#[test]
fn closed_strokes_that_leave_the_mask_keep_their_corners() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mask = ContentMask {
            bounds: Bounds::new(Point::default(), gpui::size(px(64.), px(64.))),
        };
        for far in [200., 6000.] {
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
            let mut path = PathBuilder::stroke(px(8.));
            path.move_to(point(px(20.), px(20.)));
            path.line_to(point(px(far), px(20.)));
            path.line_to(point(px(20.), px(42.)));
            path.close();
            scene.insert_primitive(painted(path.build()?, 1., mask, gpui::black().into()));
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
            for (x, y) in [(17, 17), (22, 17), (17, 22), (17, 44), (40, 20), (20, 30)] {
                assert_eq!(rgba_pixel(&image, x, y), BLACK, "({x}, {y}) with {far}");
            }
            for (x, y) in [(14, 14), (30, 30), (60, 60)] {
                assert_eq!(rgba_pixel(&image, x, y), WHITE, "({x}, {y}) with {far}");
            }
        }
        Ok(())
    })
}

/// A dot that covers next to nothing of a pixel leaves it as it was, and dashes that each cover a
/// hundredth of one add up to what they cover of it together.
///
/// In tiles only: as segments, each one covers less of a pixel than the target can tell, and
/// they aren't added up before they are drawn.
#[test]
fn strokes_much_smaller_than_a_pixel_are_faint() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
    let at = |x: f32, y: f32| point(px(x), px(y));
    let mut dot = PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
        line_width: 0.0005,
        line_cap: LineCap::Square,
        ..Default::default()
    }));
    dot.move_to(at(10.5, 10.5));
    dot.line_to(at(10.5, 10.5));
    scene.insert_primitive(painted_path(dot, gpui::black())?);
    let mut dashes = PathBuilder::stroke(px(0.14)).dash_array(&[px(0.01), px(0.09)]);
    dashes.move_to(at(2.025, 20.5));
    dashes.line_to(at(42.025, 20.5));
    scene.insert_primitive(painted_path(dashes, gpui::black())?);
    scene.finish();
    let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
    assert_pixel(&image, 10, 10, WHITE);
    let covered = |x| 1. - f32::from(rgba_pixel(&image, x, 20)[0]) / 255.;
    let average = (8..36).map(covered).sum::<f32>() / 28.;
    assert!((average - 0.014).abs() < 0.007, "{average}");
    Ok(())
}

#[test]
fn long_tips_of_hairlines_get_thinner() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for (line_width, is_curve) in [(0.28, false), (0.28, true), (0.14, false), (0.14, true)] {
            let mut path = PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
                line_width,
                miter_limit: 64.,
                ..Default::default()
            }));
            path.move_to(point(px(10.), px(20.1)));
            let tip = point(px(30.), px(20.5));
            if is_curve {
                path.curve_to(tip, point(px(20.), px(20.3)));
            } else {
                path.line_to(tip);
            }
            path.line_to(point(px(10.), px(20.9)));
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
            scene.insert_primitive(painted_path(path, gpui::black())?);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
            // It starts as high as the line is wide, and ends after 7 pixels if that is 0.28.
            let end = 30. + line_width * 25.;
            for x in 30..40 {
                let expected = ((end - (x as f32 + 0.5)) / 25.).max(0.);
                let actual = 1. - f32::from(rgba_pixel(&image, x, 20)[0]) / 255.;
                assert!(
                    (actual - expected).abs() < 0.03,
                    "{x}: {actual} instead of {expected}, {line_width} wide, curve: {is_curve}"
                );
            }
        }
        Ok(())
    })
}

/// The long line is near enough to the end of the short one to be cut off there. Tiles still have to
/// list it wherever its edge is. The other lines only make tiles smaller.
#[test]
fn long_lines_before_a_flat_end_have_no_gaps() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut path = PathBuilder::stroke(px(4.));
        let line = [(-1., 0.), (39., 0.), (2039., 34.8), (2039., 37.8)];
        path.move_to(point(px(line[0].0), px(line[0].1)));
        for (x, y) in &line[1..] {
            path.line_to(point(px(*x), px(*y)));
        }
        for index in 0..60 {
            let x = 33. * index as f32;
            path.move_to(point(px(x), px(210.)));
            path.line_to(point(px(x + 1.), px(211.)));
        }
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 2048., 256., gpui::white()));
        let path = path.build()?;
        let mask = ContentMask {
            bounds: Bounds {
                origin: Default::default(),
                size: Size {
                    width: px(2048.),
                    height: px(256.),
                },
            },
        };
        scene.insert_primitive(painted(path, 1., mask, gpui::black().into()));
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(2048, 256))?;
        let slope = 34.8 / 2000.;
        let half_height = 2. * f32::hypot(1., slope);
        for x in 60..2030 {
            let middle = (x as f32 + 0.5 - 39.) * slope;
            let (top, bottom) = (middle - half_height, middle + half_height);
            for y in 0..48 {
                let expected = (bottom.min(y as f32 + 1.) - top.max(y as f32)).clamp(0., 1.);
                let actual = 1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.;
                assert!(
                    (actual - expected).abs() < 0.05,
                    "({x}, {y}): {actual} instead of {expected}"
                );
            }
        }
        Ok(())
    })
}

/// The line is between the rows that the GPU divides pixels into where they are drawn with a short
/// piece, too.
#[test]
fn short_pieces_do_not_hide_hairlines() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut render = |line_cap: LineCap, has_pieces: bool| -> Result<_> {
            let options = StrokeOptions {
                line_width: 0.1,
                line_cap,
                ..Default::default()
            };
            let mut path = PathBuilder::default().with_style(PathStyle::Stroke(options));
            path.move_to(point(px(8.5), px(17.625)));
            path.line_to(point(px(48.5), px(22.625)));
            if has_pieces {
                for x in 9..48 {
                    let (x, y) = (x as f32 + 0.5, 17.5 + (x as f32 - 8.) / 8.);
                    // Square caps add half of the width to both sides.
                    let half = if line_cap == LineCap::Square {
                        0.
                    } else {
                        0.035
                    };
                    path.move_to(point(px(x - half), px(y)));
                    path.line_to(point(px(x + half), px(y)));
                }
            }
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
            let mask = ContentMask {
                bounds: Bounds {
                    origin: Default::default(),
                    size: Size {
                        width: px(64.),
                        height: px(64.),
                    },
                },
            };
            scene.insert_primitive(painted(path.build()?, 1., mask, gpui::black().into()));
            scene.finish();
            renderer.render_scene_to_image(&scene, device_size(64, 64))
        };
        for line_cap in [LineCap::Butt, LineCap::Square] {
            let (line, with_pieces) = (render(line_cap, false)?, render(line_cap, true)?);
            for y in 0..64 {
                for x in 0..64 {
                    let [line, with_pieces] = [&line, &with_pieces]
                        .map(|image| 1. - f32::from(rgba_pixel(image, x, y)[0]) / 255.);
                    // The pieces cover about a hundredth of a pixel each.
                    assert!(
                        with_pieces > line - 0.01 && with_pieces < line + 0.03,
                        "({x}, {y}), {line_cap:?}: {with_pieces} instead of {line}"
                    );
                }
            }
        }
        Ok(())
    })
}

/// The slope and the spacing of these hairlines are the same as those of the rows that the GPU
/// divides pixels into, so all of them can be between rows, or all on one. The line across them is
/// what makes it use rows in that direction.
///
/// In tiles only: as segments, strokes aren't added up in rows.
#[test]
fn hatching_with_hairlines_is_even() -> Result<()> {
    let mut renderer = headless_renderer()?;
    for (width, slope, spacing) in [
        (0.06, 1. / 16., 0.125),
        (0.12, 1. / 16., 0.1875),
        (0.12, -1. / 16., 0.25),
        (0.12, 0., 0.25),
        (0.25, 1. / 16., 0.3125),
        (0.4, 1. / 16., 0.5),
    ] {
        for swaps in [false, true] {
            let at = |x: f32, y: f32| {
                if swaps { (y, x) } else { (x, y) }
            };
            let mut segments: Vec<_> = (0..(20. / spacing) as usize)
                .map(|line| 22. + (line as f32 + 0.5) * spacing)
                .map(|y| [at(20.5, y - 12. * slope), at(44.5, y + 12. * slope)])
                .collect();
            for x in [24.5, 32.5, 39.7] {
                segments.push([at(x, 18.), at(x, 46.)]);
            }
            let mut path = round_stroke_path(width);
            for [from, to] in &segments {
                path.move_to(point(px(from.0), px(from.1)));
                path.line_to(point(px(to.0), px(to.1)));
            }
            let mut scene = Scene::default();
            scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
            scene.insert_primitive(painted_path(path, gpui::black())?);
            scene.finish();
            let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
            for (x, y) in (16..48).flat_map(|y| (16..48).map(move |x| (x, y))) {
                let expected = stroke_share(&segments, width / 2., x, y);
                let actual = 1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.;
                assert!(
                    (actual - expected).abs() < 0.07,
                    "({x}, {y}) is {actual} covered instead of {expected}: \
                    {width} wide, {spacing} apart, with a slope of {slope}, swapped: {swaps}"
                );
            }
        }
    }
    Ok(())
}

/// Two families of lines with these slopes and spacings, scaled around the center of 64 x 64 pixels.
fn cross_hatching(families: [(f32, f32); 2], scale: f32) -> Vec<Segment> {
    let mut segments = vec![];
    for (slope, spacing) in families {
        let (y, x) = f32::atan(slope).sin_cos();
        for line in 0..(28. / spacing) as usize {
            let across = (line as f32 + 0.5) * spacing - 14.;
            let at = |along: f32| {
                (
                    32.5 + scale * (along * x - across * y),
                    32.5 + scale * (along * y + across * x),
                )
            };
            segments.push([at(-14.), at(14.)]);
        }
    }
    segments
}

/// Two families of hairlines across each other, which can cover a pixel completely, about half of it,
/// or nearly none of it twice.
///
/// In tiles only. As segments, lines that cross in a pixel each cover their share of what the
/// other one left of it, which is a little off where they are that thin.
#[test]
fn cross_hatching_with_hairlines_is_even() -> Result<()> {
    let mut renderer = headless_renderer()?;
    for (width, families) in [
        // The first of these cover everything on their own.
        (0.07, [(16., 0.0625), (1. / 16., 0.125)]),
        (0.12, [(1. / 16., 0.25), (-16., 0.25)]),
        (0.12, [(0.3, 0.1875), (-2.5, 0.3125)]),
        (0.07, [(0.4, 0.13), (0.4, 0.13)]),
        // The places where these cross are about as far apart as the rows.
        (0.07, [(1., 0.125), (-2.087, 0.212345)]),
        (0.07, [(1., 0.2), (-1., 0.15)]),
        (0.25, [(0.5, 0.5), (-3., 0.4)]),
        (0.45, [(0., 0.5625), (f32::INFINITY, 0.5625)]),
    ] {
        let segments = cross_hatching(families, 1.);
        let mut path = round_stroke_path(width);
        for [from, to] in &segments {
            path.move_to(point(px(from.0), px(from.1)));
            path.line_to(point(px(to.0), px(to.1)));
        }
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
        scene.insert_primitive(painted_path(path, gpui::black())?);
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
        for (x, y) in (26..40).flat_map(|y| (26..40).map(move |x| (x, y))) {
            let expected = stroke_share(&segments, width / 2., x, y);
            let actual = 1. - f32::from(rgba_pixel(&image, x, y)[0]) / 255.;
            assert!(
                (actual - expected).abs() < 0.07,
                "({x}, {y}) is {actual} covered instead of {expected}: \
                {width} wide, with slopes and spacings of {families:?}"
            );
        }
    }
    Ok(())
}

/// The GPU measures lines of different widths in different ways, which mustn't show while zooming.
#[test]
fn hatching_does_not_change_abruptly_while_zooming() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        for (width, families) in [
            (0.2, [(-8.887, 0.25), (0.1125, 0.5)]),
            (0.5, [(-8.887, 0.75), (0.1125, 1.25)]),
            (4., [(-8.887, 9.), (0.1125, 7.)]),
        ] {
            let mut draw = |scale: f32| -> Result<_> {
                let mut path = round_stroke_path(width * scale);
                for [from, to] in cross_hatching(families, scale) {
                    path.move_to(point(px(from.0), px(from.1)));
                    path.line_to(point(px(to.0), px(to.1)));
                }
                let mut scene = Scene::default();
                scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
                scene.insert_primitive(painted_path(path, gpui::black())?);
                scene.finish();
                renderer.render_scene_to_image(&scene, device_size(64, 64))
            };
            let (before, after) = (draw(0.99999)?, draw(1.00001)?);
            for (x, y) in (26..40).flat_map(|y| (26..40).map(move |x| (x, y))) {
                let [before, after] = [&before, &after].map(|image| rgba_pixel(image, x, y)[0]);
                assert!(
                    before.abs_diff(after) < 15,
                    "({x}, {y}) goes from {before} to {after} where lines are {width} wide"
                );
            }
        }
        Ok(())
    })
}

/// The nearest edge decides in which direction the GPU divides a pixel into rows. The other one is
/// about parallel to them here, which is where they are the least precise.
#[test]
fn round_strokes_are_precise_beside_other_parts() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
        let mut path = round_stroke_path(4.125);
        let at = |x: f32, y: f32| point(px(32.5 + x), px(32.5 + y));
        path.move_to(at(0.017, -20.));
        path.line_to(at(5.017, 20.));
        path.move_to(at(-0.744, 2.281));
        path.line_to(at(-0.744, 2.281));
        scene.insert_primitive(painted_path(path, gpui::black())?);
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
        // They cover 19.2% of it.
        assert_pixel(&image, 32, 32, [206, 206, 206, 255]);
        Ok(())
    })
}

/// The GPU can't tell pixels apart in relation to where these end.
#[test]
fn endless_round_strokes_have_edges() -> Result<()> {
    for_each_stroke_route(|| {
        let mut renderer = headless_renderer()?;
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
        let far = 2_f32.powi(28);
        scene.insert_primitive(round_stroke(
            4.,
            &[(-far, -far), (far, far)],
            gpui::black(),
        )?);
        // So wide that it almost reaches the window.
        scene.insert_primitive(round_stroke(
            4e10,
            &[(-4e10, 0.), (0., 4e10)],
            gpui::black(),
        )?);
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
        for position in [1, 20, 40, 60] {
            assert_pixel(&image, position, position, BLACK);
            assert_pixel(&image, position + 1, position, BLACK);
        }
        for (x, y) in [(24, 20), (20, 24), (50, 60), (60, 50), (1, 60), (60, 1)] {
            assert_pixel(&image, x, y, WHITE);
        }
        Ok(())
    })
}

/// Overlapping primitives of every kind, away from the origin.
fn insert_every_primitive(scene: &mut Scene, atlas: &dyn PlatformAtlas) -> Result<()> {
    let bounds = |x: f32, y: f32, width: f32, height: f32| Bounds {
        origin: point(ScaledPixels(x), ScaledPixels(y)),
        size: Size {
            width: ScaledPixels(width),
            height: ScaledPixels(height),
        },
    };
    let content_mask = ContentMask {
        bounds: bounds(5., 5., 100., 100.),
    };
    scene.insert_primitive(Shadow {
        order: 0,
        blur_radius: ScaledPixels(4.),
        bounds: bounds(4., 4., 64., 64.),
        corner_radii: Corners::default(),
        content_mask,
        color: gpui::black(),
        shape_bounds: bounds(16., 16., 40., 40.),
        shape_corner_radii: Corners::all(ScaledPixels(6.)),
        inset: false.into(),
        pad: 0,
    });
    let mut gradient = solid_quad(20., 20., 50., 30., gpui::blue());
    gradient.background = linear_gradient(
        60.,
        linear_color_stop(gpui::red(), 0.),
        linear_color_stop(gpui::green(), 1.),
    );
    scene.insert_primitive(gradient);
    scene.insert_primitive(solid_quad(6., 70., 20., 20., gpui::red().opacity(0.5)));
    // Opaque, so it's drawn before everything else, also what it covers.
    scene.insert_primitive(solid_quad(8., 74., 30., 24., gpui::yellow()));
    let mut bordered = solid_quad(50., 14., 40., 40., gpui::white());
    bordered.background = gpui::pattern_slash(gpui::blue(), 3., 4.);
    bordered.corner_radii = Corners::all(ScaledPixels(9.));
    bordered.border_widths = Edges::all(ScaledPixels(3.));
    bordered.border_style = BorderStyle::Dashed;
    scene.insert_primitive(bordered);
    scene.insert_primitive(solid_quad(24., 40., 50., 8., gpui::black().opacity(0.4)));

    let mask = ContentMask {
        bounds: content_mask.bounds.map(|length| px(length.0)),
    };
    let mut path = PathBuilder::fill();
    path.move_to(point(px(30.), px(60.)));
    path.line_to(point(px(90.), px(50.)));
    path.curve_to(point(px(60.), px(95.)), point(px(95.), px(95.)));
    for step in 1..8 {
        let x = 60. - step as f32 * 3.7;
        path.line_to(point(px(x), px(if step % 2 == 0 { 91.3 } else { 72.6 })));
    }
    path.close();
    scene.insert_primitive(painted(
        path.build()?,
        1.,
        mask,
        linear_gradient(
            20.,
            linear_color_stop(gpui::green(), 0.),
            linear_color_stop(gpui::blue(), 1.),
        ),
    ));
    let points = [(12., 90.), (60., 60.), (30., 60.), (98., 98.)];
    scene.insert_primitive(round_stroke(5., &points, gpui::red().opacity(0.5))?);

    for (y, wavy) in [(70., false), (80., true)] {
        scene.insert_primitive(Underline {
            order: 0,
            wave_thickness: ScaledPixels(2.),
            bounds: bounds(40., y, 50., 10.),
            content_mask,
            color: gpui::black(),
            thickness: ScaledPixels(2.),
            wavy: wavy.into(),
        });
    }

    let coverage = (0..64).map(|index| index * 4).collect::<Vec<u8>>();
    let icon = insert_svg(atlas, "icon", device_size(8, 8), &coverage)?;
    let center = point(ScaledPixels(80.), ScaledPixels(30.));
    scene.insert_primitive(MonochromeSprite {
        order: 0,
        animation: Default::default(),
        tile: icon,
        bounds: bounds(76., 26., 8., 8.),
        content_mask,
        color: gpui::red(),
        transformation: TransformationMatrix::unit()
            .translate(center)
            .rotate(gpui::turns(0.1))
            .scale(Size {
                width: 2.,
                height: 3.,
            })
            .translate(Point::default() - center),
    });
    let pixels = (0..64)
        .flat_map(|index| bgra([index * 4, 255 - index * 4, 128, 255]))
        .collect::<Vec<u8>>();
    let tile = insert_image(atlas, 1, device_size(8, 8), &pixels)?;
    scene.insert_primitive(PolychromeSprite {
        order: 0,
        pad: 0,
        tile,
        grayscale: false.into(),
        opacity: 0.8,
        bounds: bounds(14., 64., 24., 24.),
        content_mask,
        corner_radii: Corners::all(ScaledPixels(4.)),
    });
    Ok(())
}

#[test]
fn composites_draw_the_same_as_their_contents() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let atlas = renderer.sprite_atlas();
    let mut images = Vec::new();
    // In the scene itself, in a composite, and in a composite in a composite.
    for depth in 0..3 {
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 112., 112., gpui::white()));
        for _ in 0..depth {
            scene.push_composite(1., BlendMode::Normal);
        }
        insert_every_primitive(&mut scene, atlas.as_ref())?;
        for _ in 0..depth {
            scene.pop_composite();
        }
        scene.finish();
        images.push(renderer.render_scene_to_image(&scene, device_size(112, 112))?);
    }
    let [direct, composited, nested] = images.as_slice() else {
        unreachable!();
    };
    for y in 0..112 {
        for x in 0..112 {
            let expected = rgba_pixel(direct, x, y);
            assert_pixel(composited, x, y, expected);
            assert_pixel(nested, x, y, expected);
        }
    }
    Ok(())
}

#[test]
fn composites_fade_as_one_picture() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let mut scene = Scene::default();
    // Covered, which the depth test takes care of.
    scene.insert_primitive(solid_quad(0., 0., 8., 8., gpui::black().opacity(0.5)));
    scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
    scene.push_composite(0.5, BlendMode::Normal);
    scene.insert_primitive(solid_quad(10., 10., 20., 20., gpui::red()));
    scene.insert_primitive(solid_quad(20., 20., 20., 20., gpui::blue()));
    scene.push_composite(0.5, BlendMode::Normal);
    scene.insert_primitive(solid_quad(50., 50., 10., 10., gpui::black()));
    scene.pop_composite();
    scene.pop_composite();
    // Not visible.
    scene.push_composite(0., BlendMode::Normal);
    scene.insert_primitive(solid_quad(0., 0., 8., 8., gpui::black()));
    scene.pop_composite();
    // Covers part of the composite, and is itself drawn before it by the depth test.
    scene.insert_primitive(solid_quad(34., 34., 20., 4., gpui::green()));
    scene.finish();
    let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
    for (x, y, color) in [
        (4, 4, WHITE),
        (9, 15, WHITE),
        (10, 15, [255, 128, 128, 255]),
        // Red doesn't show through blue.
        (25, 25, [128, 128, 255, 255]),
        (39, 39, [128, 128, 255, 255]),
        (40, 39, WHITE),
        (36, 36, [0, 128, 0, 255]),
        (55, 55, [191, 191, 191, 255]),
    ] {
        assert_pixel(&image, x, y, color);
    }
    Ok(())
}

/// Its bounds as a whole are rounded to 32 pixels.
#[test]
fn huge_fills_are_drawn_up_to_their_edges() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let mask = ContentMask {
        bounds: Bounds::new(
            point(px(98.), px(8.)),
            device_size(100, 48).map(|size| px(size.0 as f32)),
        ),
    };
    // Doesn't help with the rounding.
    let huge_mask = ContentMask {
        bounds: Bounds {
            origin: point(px(-536870912.), px(8.)),
            size: Size {
                width: px(536870912. + 256.),
                height: px(48.),
            },
        },
    };
    for (mask, left, is_composited) in [
        (mask, WHITE, false),
        (mask, WHITE, true),
        (huge_mask, RED, false),
        (huge_mask, RED, true),
    ] {
        let mut path = PathBuilder::fill();
        path.add_polygon(
            &[
                (-536870784., 10.),
                (140., 10.),
                (140., 40.),
                (-536870784., 40.),
            ]
            .map(|(x, y)| point(px(x), px(y))),
            true,
        );
        let path = painted(path.build()?, 1., mask, gpui::red().into());
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 256., 64., gpui::white()));
        if is_composited {
            scene.push_composite(1., BlendMode::Normal);
        }
        scene.insert_primitive(path);
        if is_composited {
            scene.pop_composite();
        }
        // Covers a part of the fill.
        scene.insert_primitive(solid_quad(130., 20., 8., 10., gpui::blue()));
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(256, 64))?;
        for (x, y, color) in [
            (97, 25, left),
            (98, 25, RED),
            (127, 25, RED),
            (129, 25, RED),
            (132, 25, BLUE),
            (139, 25, RED),
            (139, 11, RED),
            (140, 25, WHITE),
            (139, 40, WHITE),
        ] {
            assert_pixel(&image, x, y, color);
        }
    }
    Ok(())
}

#[test]
fn composites_keep_huge_content_masks() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let far = 536870912.;
    let mask = ContentMask {
        bounds: Bounds {
            origin: point(px(-far), px(0.)),
            size: Size {
                width: px(far + 128.),
                height: px(64.),
            },
        },
    };
    let mut fill = PathBuilder::fill();
    let corners = [(100., 10.), (140., 10.), (140., 20.), (100., 20.)];
    fill.add_polygon(&corners.map(|(x, y)| point(px(x), px(y))), true);
    let mut stroke = PathBuilder::default().with_style(PathStyle::Stroke(StrokeOptions {
        line_width: 4.,
        line_cap: LineCap::Round,
        line_join: LineJoin::Round,
        ..Default::default()
    }));
    stroke.move_to(point(px(100.), px(30.)));
    stroke.line_to(point(px(140.), px(30.)));
    let mut quad = solid_quad(100., 40., 40., 10., gpui::red());
    quad.content_mask = mask.scale(1.);

    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0., 0., 256., 64., gpui::white()));
    scene.push_composite(1., BlendMode::Normal);
    for path in [fill, stroke] {
        scene.insert_primitive(painted(path.build()?, 1., mask, gpui::red().into()));
    }
    scene.insert_primitive(quad);
    scene.pop_composite();
    scene.finish();
    let image = renderer.render_scene_to_image(&scene, device_size(256, 64))?;
    for y in [15, 30, 45] {
        for x in [101, 110, 127] {
            assert_pixel(&image, x, y, RED);
        }
        for x in [90, 128, 135] {
            assert_pixel(&image, x, y, WHITE);
        }
    }
    Ok(())
}

#[test]
fn composites_multiply_what_is_behind_them() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let color = |rgb: u32| -> Hsla { gpui::rgb(rgb).into() };
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
    scene.insert_primitive(solid_quad(0., 0., 64., 16., color(0x4080c0)));
    scene.insert_primitive(solid_quad(0., 16., 64., 16., gpui::black()));
    scene.push_composite(1., BlendMode::Multiply);
    // Overlapping parts are only multiplied once.
    scene.insert_primitive(solid_quad(0., 0., 32., 64., color(0xff8040)));
    scene.insert_primitive(solid_quad(8., 0., 8., 64., color(0xff8040)));
    scene.pop_composite();
    scene.push_composite(0.5, BlendMode::Multiply);
    scene.insert_primitive(solid_quad(32., 0., 32., 64., color(0xff8040)));
    scene.pop_composite();
    scene.finish();
    let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
    for x in [4, 12, 28] {
        assert_pixel(&image, x, 8, [64, 64, 48, 255]);
        assert_pixel(&image, x, 24, BLACK);
        assert_pixel(&image, x, 48, [255, 128, 64, 255]);
    }
    // Halfway between the background and the product.
    assert_pixel(&image, 48, 8, [64, 96, 120, 255]);
    assert_pixel(&image, 48, 24, BLACK);
    assert_pixel(&image, 48, 48, [255, 192, 160, 255]);

    // In a composite, there can be nothing or something translucent behind it.
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
    scene.push_composite(1., BlendMode::Normal);
    scene.insert_primitive(solid_quad(0., 0., 32., 64., color(0x4080c0).opacity(0.5)));
    scene.push_composite(1., BlendMode::Multiply);
    scene.insert_primitive(solid_quad(0., 0., 64., 32., color(0xff8040)));
    scene.pop_composite();
    scene.pop_composite();
    scene.finish();
    let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
    // Halfway between the color on its own and the product.
    assert_pixel(&image, 16, 16, [160, 96, 56, 255]);
    assert_pixel(&image, 48, 16, [255, 128, 64, 255]);
    assert_pixel(&image, 16, 48, [160, 192, 224, 255]);
    assert_pixel(&image, 48, 48, WHITE);
    Ok(())
}

#[test]
fn composites_of_changing_sizes_are_redrawn() -> Result<()> {
    let mut renderer = headless_renderer()?;
    for (index, length) in [100., 40., 41., 130., 40.].into_iter().enumerate() {
        let color = if index % 2 == 0 {
            gpui::red()
        } else {
            gpui::blue()
        };
        let mut scene = Scene::default();
        scene.insert_primitive(solid_quad(0., 0., 140., 140., gpui::white()));
        // Three that need textures of the same size at once.
        for (x, y, color) in [(5., 5., color), (7., 9., gpui::green()), (9., 13., color)] {
            scene.push_composite(1., BlendMode::Normal);
            scene.insert_primitive(solid_quad(x, y, length, 2., color));
            scene.insert_primitive(solid_quad(x, y, 2., length / 2., color));
            scene.pop_composite();
        }
        scene.finish();
        let image = renderer.render_scene_to_image(&scene, device_size(140, 140))?;
        let color = if index % 2 == 0 { RED } else { BLUE };
        let end = length as usize;
        assert_pixel(&image, 5 + end - 1, 5, color);
        assert_pixel(&image, 5 + end, 5, WHITE);
        assert_pixel(&image, 7 + end - 1, 9, [0, 128, 0, 255]);
        assert_pixel(&image, 7 + end, 9, WHITE);
        assert_pixel(&image, 9 + end - 1, 13, color);
        // Nothing is left of the previous frame.
        assert_pixel(&image, 30, 18, WHITE);
        assert_pixel(&image, 11 + end / 4, 13 + end / 4, WHITE);
    }
    Ok(())
}

#[test]
fn composites_beyond_the_edges_are_left_out() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0., 0., 64., 64., gpui::white()));
    for (x, y, color) in [
        (64., 0., gpui::black()),
        (56., 8., gpui::red()),
        (8., 100., gpui::black()),
        (8., 56., gpui::blue()),
    ] {
        scene.push_composite(1., BlendMode::Multiply);
        scene.insert_primitive(solid_quad(x, y, 32., 32., color));
        scene.pop_composite();
    }
    scene.finish();
    let image = renderer.render_scene_to_image(&scene, device_size(64, 64))?;
    for (x, y, color) in [
        (55, 8, WHITE),
        (56, 7, WHITE),
        (56, 8, RED),
        (63, 39, RED),
        (63, 40, WHITE),
        (7, 63, WHITE),
        (8, 55, WHITE),
        (8, 56, BLUE),
        (39, 63, BLUE),
    ] {
        assert_pixel(&image, x, y, color);
    }
    Ok(())
}

#[test]
fn images_have_each_requested_size() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(2., 2., 4., 3., gpui::red()));
    scene.finish();

    // 13 px rows are 52 bytes, so readback must strip any row padding the GPU adds.
    let image = renderer.render_scene_to_image(&scene, device_size(13, 7))?;
    assert_eq!(image.size(), device_size(13, 7));
    assert_pixel(&image, 0, 0, BLACK);
    assert_pixel(&image, 3, 3, RED);
    assert_pixel(&image, 12, 6, BLACK);

    let image = renderer.render_scene_to_image(&scene, device_size(17, 9))?;
    assert_eq!(image.size(), device_size(17, 9));
    assert_pixel(&image, 3, 3, RED);
    assert_pixel(&image, 16, 8, BLACK);

    let image = renderer.render_scene_to_image(&Scene::default(), device_size(13, 7))?;
    assert_eq!(image.size(), device_size(13, 7));
    assert!(image.pixels().iter().all(|pixel| *pixel == BLACK));
    Ok(())
}

#[test]
fn invalid_sizes_are_rejected() -> Result<()> {
    let mut renderer = headless_renderer()?;
    // Larger than any GPU's texture size limit.
    let too_large = 1 << 16;

    for size in [
        device_size(0, 8),
        device_size(8, 0),
        device_size(-1, 8),
        device_size(too_large, 8),
    ] {
        assert!(
            renderer.render_scene(&Scene::default(), size).is_err(),
            "render_scene should reject {size:?}"
        );
        assert!(
            renderer
                .render_scene_to_image(&Scene::default(), size)
                .is_err(),
            "render_scene_to_image should reject {size:?}"
        );
    }

    let image = renderer.render_scene_to_image(&Scene::default(), device_size(4, 4))?;
    assert_eq!(
        image.size(),
        device_size(4, 4),
        "a rejected size leaves the renderer usable"
    );
    Ok(())
}

/// An image drawn bigger than it is shows only its own pixels, up to its edges, where
/// filtering could otherwise blend in the image next to it in the atlas.
#[test]
fn images_sample_only_inside_their_tile() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let atlas = renderer.sprite_atlas();
    let red = insert_image(&*atlas, 1, device_size(2, 2), &bgra(RED).repeat(4))?;
    let blue = insert_image(&*atlas, 2, device_size(2, 2), &bgra(BLUE).repeat(4))?;
    assert_eq!(red.texture_id, blue.texture_id);

    let image = renderer.render_scene_to_image(&sprite_scene(red, 64.), device_size(64, 64))?;
    for along in [0, 32, 63] {
        for (x, y) in [(along, 0), (along, 63), (0, along), (63, along)] {
            assert_pixel(&image, x, y, RED);
        }
    }
    Ok(())
}

#[test]
fn svg_dimensions_follow_the_atlas_tile() -> Result<()> {
    let renderer = headless_renderer()?;
    let atlas = renderer.sprite_atlas();
    let key = RenderSvgParams {
        path: "fractional".into(),
        size: device_size(20, 20),
    };
    for intrinsic_size in [Size::new(3., 1.), Size::new(3.1, 1.)] {
        let entry = atlas
            .get_or_insert_svg_with(key.clone(), &mut || {
                Ok(Some(gpui::SvgAlphaMask {
                    intrinsic_size,
                    size: device_size(20, 6),
                    bytes: vec![255; 120],
                }))
            })?
            .context("missing SVG tile")?;
        assert_eq!(entry.svg_size, Some(intrinsic_size));
        let hit = atlas
            .get_or_insert_svg_with(key.clone(), &mut || anyhow::bail!("unexpected rebuild"))?
            .context("missing cached SVG tile")?;
        assert_eq!(hit.tile, entry.tile);
        assert_eq!(hit.svg_size, Some(intrinsic_size));
        atlas.remove(&AtlasKey::Svg(key.clone()));
    }
    Ok(())
}

/// A monochrome sprite, such as an SVG icon, drawn bigger than its tile shows only its own
/// coverage up to its edges, where filtering could otherwise blend in the coverage of the
/// sprite next to it in the atlas.
#[test]
fn monochrome_sprites_sample_only_inside_their_tile() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let atlas = renderer.sprite_atlas();
    let blank = insert_svg(&*atlas, "blank", device_size(2, 2), &[0; 4])?;
    let solid = insert_svg(&*atlas, "solid", device_size(2, 2), &[255; 4])?;
    assert_eq!(blank.texture_id, solid.texture_id);

    let mut scene = Scene::default();
    scene.insert_primitive(solid_quad(0., 0., 128., 64., gpui::black()));
    for (tile, x) in [(blank, 0.), (solid, 64.)] {
        let bounds = Bounds {
            origin: Point::new(ScaledPixels(x), ScaledPixels(0.)),
            size: Size::new(ScaledPixels(64.), ScaledPixels(64.)),
        };
        scene.insert_primitive(MonochromeSprite {
            order: 1,
            animation: Default::default(),
            tile,
            bounds,
            content_mask: ContentMask { bounds },
            color: gpui::red(),
            transformation: TransformationMatrix::unit(),
        });
    }
    scene.finish();

    let image = renderer.render_scene_to_image(&scene, device_size(128, 64))?;
    for along in [0, 32, 63] {
        for (x, y) in [(along, 0), (along, 63), (0, along), (63, along)] {
            assert_pixel(&image, x, y, BLACK);
            assert_pixel(&image, x + 64, y, RED);
        }
    }
    Ok(())
}

/// Image bytes are BGRA rows from the top, and the drawn image keeps that orientation and
/// channel order.
#[test]
fn images_draw_their_pixels_in_place() -> Result<()> {
    let mut renderer = headless_renderer()?;
    let atlas = renderer.sprite_atlas();
    let bytes = [RED, GREEN, BLUE, WHITE].map(bgra).concat();
    let tile = insert_image(&*atlas, 1, device_size(2, 2), &bytes)?;

    let image = renderer.render_scene_to_image(&sprite_scene(tile, 64.), device_size(64, 64))?;
    assert_pixel(&image, 4, 4, RED);
    assert_pixel(&image, 59, 4, GREEN);
    assert_pixel(&image, 4, 59, BLUE);
    assert_pixel(&image, 59, 59, WHITE);
    Ok(())
}

#[test]
fn removing_a_tile_frees_its_space_for_reuse() -> Result<()> {
    let renderer = headless_renderer()?;
    let atlas = renderer.sprite_atlas();
    let small = device_size(64, 64);
    let medium = device_size(500, 500);

    let keeper = insert_blank_image(&*atlas, 1, small)?;
    let removed = insert_blank_image(&*atlas, 2, medium)?;
    let kept = insert_blank_image(&*atlas, 3, medium)?;
    assert_eq!(removed.texture_id, keeper.texture_id);
    assert_eq!(kept.texture_id, keeper.texture_id);

    atlas.remove(&image_key(2));
    let replacement = insert_blank_image(&*atlas, 4, medium)?;
    assert_eq!(replacement.texture_id, keeper.texture_id);
    Ok(())
}

#[test]
fn removing_a_missing_tile_does_nothing() -> Result<()> {
    let renderer = headless_renderer()?;
    let atlas = renderer.sprite_atlas();
    atlas.remove(&image_key(1));

    let tile = insert_blank_image(&*atlas, 1, device_size(4, 4))?;
    atlas.remove(&image_key(2));
    assert_eq!(insert_blank_image(&*atlas, 1, device_size(4, 4))?, tile);
    Ok(())
}

#[test]
fn tiles_too_wide_for_a_shared_texture_get_their_own() -> Result<()> {
    let renderer = headless_renderer()?;
    let atlas = renderer.sprite_atlas();
    let wide_size = device_size(1400, 300);

    let wide = insert_blank_image(&*atlas, 1, wide_size)?;
    let small = insert_blank_image(&*atlas, 2, device_size(32, 32))?;
    assert_ne!(wide.texture_id, small.texture_id);
    assert_eq!(wide.bounds.size, wide_size);
    Ok(())
}

/// Removing many tiny tiles and adding another never hands out the place of a tile that is
/// still in the atlas.
#[test]
fn tiny_tile_churn_does_not_overlap_a_live_tile() -> Result<()> {
    let renderer = headless_renderer()?;
    let atlas = renderer.sprite_atlas();
    let total = 65_535;

    let tiny = device_size(1, 1);
    let mut keeper = None;
    for id in 1..=total {
        keeper = Some(insert_image(&*atlas, id, tiny, &bgra(BLACK))?);
    }
    let keeper = keeper.context("no tiles were added")?;
    for id in 1..total {
        atlas.remove(&image_key(id));
    }
    let replacement = insert_image(&*atlas, total + 1, tiny, &bgra(RED))?;
    assert_ne!(
        (replacement.texture_id, replacement.bounds.origin),
        (keeper.texture_id, keeper.bounds.origin)
    );

    let mono_size = device_size(1, 8);
    let mono_bytes = [255; 8];
    let svg_key = |name: String| {
        AtlasKey::Svg(RenderSvgParams {
            path: SharedString::from(name),
            size: mono_size,
        })
    };
    let insert_svg = |name: String| -> Result<AtlasTile> {
        atlas
            .get_or_insert_with(svg_key(name), &mut || {
                Ok(Some((mono_size, Cow::Borrowed(&mono_bytes))))
            })?
            .context("the glyph wasn't added to the atlas")
    };
    let mut keeper = None;
    for index in 0..total {
        keeper = Some(insert_svg(format!("g{index}"))?);
    }
    let keeper = keeper.context("no glyphs were added")?;
    for index in 0..total - 1 {
        atlas.remove(&svg_key(format!("g{index}")));
    }
    let replacement = insert_svg("replacement".to_string())?;
    assert_ne!(
        (replacement.texture_id, replacement.bounds.origin),
        (keeper.texture_id, keeper.bounds.origin)
    );
    Ok(())
}

fn device_size(width: i32, height: i32) -> Size<DevicePixels> {
    Size {
        width: DevicePixels(width),
        height: DevicePixels(height),
    }
}

fn solid_quad(x: f32, y: f32, width: f32, height: f32, color: Hsla) -> Quad {
    let bounds = Bounds {
        origin: Point {
            x: x.into(),
            y: y.into(),
        },
        size: Size {
            width: width.into(),
            height: height.into(),
        },
    };
    Quad {
        order: 0,
        border_style: BorderStyle::Solid,
        bounds,
        content_mask: ContentMask { bounds },
        background: color.into(),
        border_color: color,
        corner_radii: Corners::default(),
        border_widths: Edges::default(),
    }
}

/// A scene drawing `tile` as a square `side` pixels wide at the origin.
fn sprite_scene(tile: AtlasTile, side: f32) -> Scene {
    let bounds = Bounds {
        origin: Point::default(),
        size: Size {
            width: ScaledPixels(side),
            height: ScaledPixels(side),
        },
    };
    let mut scene = Scene::default();
    scene.insert_primitive(PolychromeSprite {
        order: 0,
        pad: 0,
        tile,
        grayscale: false.into(),
        opacity: 1.0,
        bounds,
        content_mask: ContentMask { bounds },
        corner_radii: Corners::default(),
    });
    scene.finish();
    scene
}

/// The bytes the atlas takes for an RGBA pixel.
fn bgra([red, green, blue, alpha]: [u8; 4]) -> [u8; 4] {
    [blue, green, red, alpha]
}

fn image_key(id: usize) -> AtlasKey {
    AtlasKey::Image(RenderImageParams {
        image_id: ImageId(id),
        frame_index: 0,
    })
}

fn insert_image(
    atlas: &dyn PlatformAtlas,
    id: usize,
    size: Size<DevicePixels>,
    bytes: &[u8],
) -> Result<AtlasTile> {
    atlas
        .get_or_insert_with(image_key(id), &mut || {
            Ok(Some((size, Cow::Borrowed(bytes))))
        })?
        .context("the image wasn't added to the atlas")
}

/// Adds a monochrome tile of one coverage byte per pixel, as an SVG icon would be.
fn insert_svg(
    atlas: &dyn PlatformAtlas,
    path: &'static str,
    size: Size<DevicePixels>,
    coverage: &[u8],
) -> Result<AtlasTile> {
    let key = AtlasKey::Svg(RenderSvgParams {
        path: SharedString::from(path),
        size,
    });
    atlas
        .get_or_insert_with(key, &mut || Ok(Some((size, Cow::Borrowed(coverage)))))?
        .context("the SVG wasn't added to the atlas")
}

fn insert_blank_image(
    atlas: &dyn PlatformAtlas,
    id: usize,
    size: Size<DevicePixels>,
) -> Result<AtlasTile> {
    let bytes = vec![0; size.width.0 as usize * size.height.0 as usize * 4];
    insert_image(atlas, id, size, &bytes)
}

fn rgba_pixel(image: &gpui::BgraImage, x: usize, y: usize) -> [u8; 4] {
    let [blue, green, red, alpha] = image.pixels()[y * usize::from(image.size().width) + x];
    [red, green, blue, alpha]
}

#[track_caller]
fn assert_pixel(image: &gpui::BgraImage, x: usize, y: usize, expected: [u8; 4]) {
    let actual = rgba_pixel(image, x, y);
    assert!(
        colors_match(actual, expected),
        "pixel ({x}, {y}) was {actual:?}, expected {expected:?}"
    );
}
