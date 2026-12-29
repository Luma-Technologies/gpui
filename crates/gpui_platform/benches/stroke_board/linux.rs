use anyhow::{Result, ensure};
use gpui::{
    BorderStyle, Bounds, ContentMask, Corners, DevicePixels, Edges, Hsla, LineCap, LineJoin,
    PaintedPath, PathBuilder, PathStyle, PlatformHeadlessRenderer, Point, Quad, Scene,
    StrokeOptions, point, px, size,
};
use gpui_renderer_wgpu::{WgpuHeadlessRenderer, wgpu};
use std::time::Instant;

const COUNT: usize = 5000;
type Sample = Point<f32>;

// Keep the first sample of each leaf. The caller adds the final sample once.
fn simplify(samples: &[Sample], output: &mut Vec<Sample>) {
    let a = samples[0];
    let b = samples[samples.len() - 1];
    let d = b - a;
    let mut farthest = 0.125_f32.powi(2);
    let mut split = None;
    for (i, &p) in samples.iter().enumerate().skip(1).take(samples.len() - 2) {
        let v = p - a;
        let t = ((v.x * d.x + v.y * d.y) / (d.x * d.x + d.y * d.y)).clamp(0., 1.);
        let distance = (v.x - t * d.x).powi(2) + (v.y - t * d.y).powi(2);
        if distance > farthest {
            farthest = distance;
            split = Some(i);
        }
    }
    if let Some(i) = split {
        simplify(&samples[..=i], output);
        simplify(&samples[i..], output);
    } else {
        output.push(a);
    }
}

fn samples(n: usize) -> Vec<Sample> {
    let cell = n % 1000;
    let layer = (n / 1000) as f32;
    let x = 106. + (cell % 40) as f32 * 19. + layer * 3.7;
    let y = 60. + (cell / 40) as f32 * 22. + layer * 5.1;
    let raw: [_; 64] = std::array::from_fn(|i| {
        let i = i as f32;
        point(x + 0.5 * i, y + 5. * (0.15 * i).sin())
    });
    let mut result = Vec::new();
    simplify(&raw, &mut result);
    result.push(raw[63]);
    result
}

fn overlay(x: f32, y: f32, w: f32, h: f32) -> Quad {
    let bounds = Bounds::new(point(x.into(), y.into()), size(w.into(), h.into()));
    Quad {
        order: 0,
        border_style: BorderStyle::Solid,
        bounds,
        content_mask: ContentMask { bounds },
        background: gpui::white().into(),
        border_color: gpui::white(),
        corner_radii: Corners::default(),
        border_widths: Edges::default(),
    }
}

struct Board {
    paths: Vec<Vec<Sample>>,
    round: bool,
    curves: bool,
    color: Hsla,
    zoom: f32,
    width: f32,
    mixed: bool,
    quads: bool,
}

impl Board {
    fn paint(&self, scene: &mut Scene, frame: usize, segments: bool) -> Result<()> {
        scene.clear();
        if self.quads {
            for n in 0..COUNT {
                scene.insert_primitive(overlay(
                    (n % 80) as f32 * 32.,
                    (n / 80) as f32 * 25.,
                    30.,
                    23.,
                ));
            }
            scene.finish();
            return Ok(());
        }
        let zoom = self.zoom * (1. + frame as f32 * 0.001);
        let mask = ContentMask {
            bounds: Bounds::new(Point::default(), size(px(1280.), px(800.))),
        };
        for (n, points) in self.paths.iter().enumerate() {
            if self.mixed && n % 1000 == 0 {
                scene.insert_primitive(overlay(320. + n as f32 * 0.25, 380., 120., 340.));
                scene.push_layer();
            }
            let width = if self.mixed {
                if n % 2 == 0 { 0.4 } else { 6. + (n % 9) as f32 }
            } else {
                self.width
            };
            let mut options = StrokeOptions {
                line_width: width * zoom,
                ..Default::default()
            };
            if self.round {
                options.line_cap = LineCap::Round;
                options.line_join = LineJoin::Round;
            }
            let mut path = PathBuilder::default().with_style(PathStyle::Stroke(options));
            let scaled = |p: Sample| point(px(p.x * zoom), px(p.y * zoom));
            path.move_to(scaled(points[0]));
            if self.curves {
                for pair in points[1..].windows(2) {
                    path.curve_to(scaled((pair[0] + pair[1]) * 0.5), scaled(pair[0]));
                }
                path.line_to(scaled(points[points.len() - 1]));
            } else {
                for &p in &points[1..] {
                    path.line_to(scaled(p));
                }
            }
            if self.mixed && n % 17 == 0 {
                path.line_to(scaled(points[0] + point(2., 4.)));
            }
            let paint = if segments {
                PaintedPath::with_stroke_segments
            } else {
                PaintedPath::new
            };
            scene.insert_primitive(paint(path.build()?, 2., mask, self.color.into()));
            if self.mixed && n % 1000 == 999 {
                scene.pop_layer();
            }
        }
        if self.mixed {
            scene.insert_primitive(overlay(0., 0., 2560., 172.));
        }
        scene.finish();
        Ok(())
    }
}

fn thread_ns() -> u128 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: ts is writable for the duration of the call.
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) },
        0
    );
    std::time::Duration::new(ts.tv_sec as u64, ts.tv_nsec as u32).as_nanos()
}

pub(super) fn run() -> Result<()> {
    let Some(input) = std::env::var_os("STROKE_BOARD") else {
        eprintln!("Use script/stroke-board to run this benchmark.");
        return Ok(());
    };
    let input = input.to_string_lossy();
    let [round, curves, alpha, zoom, width, mixed, frames]: [&str; 7] = input
        .split(',')
        .collect::<Vec<_>>()
        .try_into()
        .expect("board configuration");
    let frames: usize = frames.parse()?;
    let board = Board {
        paths: (0..COUNT).map(samples).collect(),
        round: round == "round",
        curves: curves == "curve",
        color: gpui::rgba(0xd6336c00 | alpha.parse::<u32>()?).into(),
        zoom: zoom.parse()?,
        width: width.parse()?,
        mixed: mixed == "mixed",
        quads: mixed == "quads",
    };
    let size = size(DevicePixels(2560), DevicePixels(1600));
    let mut scene = Scene::default();
    let start = Instant::now();
    let mut renderer = WgpuHeadlessRenderer::new()?;
    let construction = start.elapsed().as_nanos();
    let info = renderer.adapter_info();
    eprintln!("{info:?}");
    ensure!(
        info.backend == wgpu::Backend::Vulkan
            && matches!(
                info.device_type,
                wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
            )
    );
    let segments = std::env::var_os("BOARD_TILES").is_none();
    ensure!(
        !segments || renderer.draws_stroke_segments(),
        "no segment support"
    );
    if std::env::var_os("BOARD_TIMESTAMPS_ONLY").is_some() {
        renderer.timestamps_only();
    }
    let pipelined = std::env::var_os("BOARD_PIPELINED").is_some();
    let mut cpu = Vec::with_capacity(frames);
    let mut stats = gpui::GpuStats::default();
    let sequence = Instant::now();

    for frame in 0..frames {
        let thread = thread_ns();
        let start = Instant::now();
        board.paint(&mut scene, frame, segments)?;
        let build = start.elapsed().as_nanos();
        renderer.render_scene(&scene, size)?;
        let wall = start.elapsed().as_nanos();
        let thread = thread_ns() - thread;
        if !pipelined {
            let frame_stats = renderer.take_gpu_stats()?;
            ensure!(frame_stats.frame_times.len() == 1);
            stats.frame_times.extend(frame_stats.frame_times);
            stats
                .vertex_shader_invocations
                .extend(frame_stats.vertex_shader_invocations);
            stats
                .fragment_shader_invocations
                .extend(frame_stats.fragment_shader_invocations);
        }
        let complete = start.elapsed().as_nanos();
        ensure!(scene.len() == COUNT + if board.mixed { 6 } else { 0 });
        let meshes = scene.strokes.len();
        if !segments || board.quads {
            ensure!(meshes == 0);
        } else if board.mixed {
            ensure!(meshes > 0);
        } else {
            ensure!(meshes == COUNT, "only {meshes} meshes");
        }
        cpu.push((build, wall, thread, complete, meshes));
    }
    let mut intervals = Vec::new();
    if pipelined {
        (stats, intervals) = renderer.take_gpu_stats_with_intervals()?;
        ensure!(intervals.len() + 1 == frames);
    }
    let total = sequence.elapsed().as_nanos();
    ensure!(stats.frame_times.len() == frames);
    ensure!(
        stats.vertex_shader_invocations.is_empty()
            || (stats.vertex_shader_invocations.len() == frames
                && stats.fragment_shader_invocations.len() == frames)
    );
    if let Some(path) = std::env::var_os("BOARD_IMAGE") {
        let image = renderer.render_scene_to_image(&scene, size)?;
        ensure!(image.pixels().iter().any(|px| px[2] > px[1]));
        std::fs::write(path, image.as_bytes())?;
    }
    for (frame, (build, wall, thread, complete, meshes)) in cpu.into_iter().enumerate() {
        let gpu = stats.frame_times[frame].as_nanos();
        ensure!(gpu > 0);
        let vertices = stats
            .vertex_shader_invocations
            .get(frame)
            .copied()
            .unwrap_or_default();
        let fragments = stats
            .fragment_shader_invocations
            .get(frame)
            .copied()
            .unwrap_or_default();
        ensure!(stats.vertex_shader_invocations.is_empty() || (vertices > 0 && fragments > 0));
        let sync = if pipelined {
            String::new()
        } else {
            complete.to_string()
        };
        let interval = frame
            .checked_sub(1)
            .and_then(|i| intervals.get(i))
            .map(|d| d.as_nanos().to_string())
            .unwrap_or_default();
        println!(
            "{frame},{construction},{build},{wall},{thread},{gpu},{sync},{vertices},{fragments},{meshes},{total},{interval}"
        );
    }
    // Measure another renderer after all of this one's timed submissions.
    // The headless context keeps the device alive in both cases.
    if let Ok(mode) = std::env::var("BOARD_SECOND_RENDERER") {
        let first = match mode.as_str() {
            "shared" => Some(renderer),
            "reopened" => {
                drop(renderer);
                None
            }
            _ => anyhow::bail!("invalid BOARD_SECOND_RENDERER"),
        };
        let start = Instant::now();
        let mut second = WgpuHeadlessRenderer::new()?;
        let elapsed = start.elapsed().as_nanos();
        second.render_scene(&scene, size)?;
        let check = second.take_gpu_stats()?;
        ensure!(check.frame_times.len() == 1 && check.frame_times[0].as_nanos() > 0);
        eprintln!("second_renderer_ns={elapsed}");
        drop(first);
    }
    Ok(())
}
