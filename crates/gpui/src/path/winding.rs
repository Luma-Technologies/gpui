//! Path fills by per-pixel winding.
//!
//! [`PathBuilder`](crate::PathBuilder) turns contours into closed chains of
//! monotone quadratic curves. To paint the resulting [`Path`](crate::Path), we compute the
//! winding number at each pixel on the GPU, as in Eric Lengyel's Slug: we
//! cast rays leftward and upward from the pixel and count crossings with the
//! path's curves. Crossings within the pixel contribute partial winding to
//! approximate coverage across its area. Coverage is then determined by the
//! fill rule.
//!
//! To reduce the number of curves tested against each ray, we preprocess the
//! path on the CPU, binning its curves into square cells. Each cell lists the
//! curves intersecting or near it. The cell size is chosen per path to balance
//! the cost of binning against the cost of shading (see `cell_size`).
//!
//! Curves outside a cell's list cannot contribute partial winding, so the
//! binner sums their winding contributions along a leftward ray from the
//! cell's top-left corner into a *backdrop*. For each pixel, the shader starts
//! with this backdrop and adds the contributions of the listed curves. It also
//! corrects the backdrop to account for unlisted curves' contribution between the
//! corner and the pixel.
//!
//! Neighboring cells with the same curve list and backdrop are merged into
//! rectangular [`PathTile`]s, which are uploaded to and drawn by the GPU. For
//! example, a large rectangle can become nine tiles: four corners, four edges,
//! and an interior.
//!
//! Strokes that are drawn by their distance from a line (see [`stroke`](super::stroke)) are binned
//! in the same way, but have no winding. A cell lists the segments that some pixel in it could be
//! within the stroke's radius of, or none if the stroke fills it. In wide strokes, it leaves out
//! those that are never nearer than a neighbor. Some strokes also have quadrilaterals, which are
//! listed if they reach some pixel in the cell.

use super::{
    CenterCurve, Contour, StrokeOptions,
    corners::MIN_EDGE_LENGTH,
    stroke::{Flattener, Shaper},
};
use crate::{Bounds, PathCurve, PathTile, Point, ScaledPixels, point};
use std::cell::RefCell;

/// A tile lists every curve within this distance of its bounds. Any other curve
/// is more than half a pixel away from the tile, so it cannot contribute partial winding.
/// The extra 1/256 covers the rasterizer snapping tile edges to its subpixel grid.
const MARGIN: f32 = 0.5 + 1.0 / 256.0;

/// Like `MARGIN`, but in any direction: how far a pixel's corners are from its center.
pub(super) const DIAGONAL_MARGIN: f32 = std::f32::consts::FRAC_1_SQRT_2 + 1.0 / 128.0;

/// Strokes with a larger radius are wide, in device pixels. Only one of their edges can reach a pixel,
/// next to the nearest point of a segment.
const WIDE_RADIUS: f32 = 2.;

/// `f32::min`, `max` and `clamp` without IEEE-compliant NaN handling, which costs a
/// compare and blend per call on x86-64's baseline target.
trait FastFloat {
    fn fast_min(self, other: f32) -> f32;
    fn fast_max(self, other: f32) -> f32;
    fn fast_clamp(self, min: f32, max: f32) -> f32;
}

impl FastFloat for f32 {
    #[inline(always)]
    fn fast_min(self, other: f32) -> f32 {
        if self < other { self } else { other }
    }

    #[inline(always)]
    fn fast_max(self, other: f32) -> f32 {
        if self > other { self } else { other }
    }

    #[inline(always)]
    fn fast_clamp(self, min: f32, max: f32) -> f32 {
        self.fast_max(min).fast_min(max)
    }
}

/// A path's curves binned into tiles for one display scale.
#[derive(Debug, Default)]
#[cfg_attr(test, derive(PartialEq))]
pub(crate) struct PathTiles {
    /// What the path covers, without its antialiased edges.
    bounds: Bounds<ScaledPixels>,
    tiles: Vec<PathTile>,
    /// Every tile's curve list, concatenated.
    curves: Vec<PathCurve>,
    /// Whether some of the curves are quadrilaterals, or segments with a cut.
    is_shaped: bool,
}

impl PathTiles {
    pub(crate) fn bounds(&self) -> Bounds<ScaledPixels> {
        self.bounds
    }

    /// The box around what the tiles cover within `mask`, or an empty one if that is nothing.
    /// Unlike `bounds`, it is exact even for huge paths.
    pub(crate) fn painted_bounds(&self, mask: Bounds<ScaledPixels>) -> Bounds<ScaledPixels> {
        let mut min = point(f32::INFINITY, f32::INFINITY);
        let mut max = point(f32::NEG_INFINITY, f32::NEG_INFINITY);
        for tile in &self.tiles {
            // Clipped before a size is calculated from them, which could round huge ones.
            min.x = min.x.fast_min(tile.top_left.x.fast_max(mask.left().0));
            min.y = min.y.fast_min(tile.top_left.y.fast_max(mask.top().0));
            max.x = max.x.fast_max(tile.bottom_right.x.fast_min(mask.right().0));
            max.y = max
                .y
                .fast_max(tile.bottom_right.y.fast_min(mask.bottom().0));
        }
        if min.x < max.x && min.y < max.y {
            device_bounds(min, max)
        } else {
            Bounds::default()
        }
    }

    pub(crate) fn tiles(&self) -> &[PathTile] {
        &self.tiles
    }

    pub(crate) fn curves(&self) -> &[PathCurve] {
        &self.curves
    }

    pub(crate) fn is_shaped(&self) -> bool {
        self.is_shaped
    }

    /// Drops the tiles that lie entirely outside `mask`.
    pub(crate) fn retain_visible(&mut self, mask: Bounds<ScaledPixels>) {
        self.tiles.retain(|tile| {
            tile.top_left.x < mask.right().0
                && tile.top_left.y < mask.bottom().0
                && tile.bottom_right.x > mask.origin.x.0
                && tile.bottom_right.y > mask.origin.y.0
        });
    }
}

/// What the curves of a path mean.
#[derive(Clone, Copy)]
enum Shape {
    /// They enclose the area to fill.
    Fill { even_odd: bool },
    /// They are straight segments of a line, and the area to fill is within `radius` of them. Those
    /// with a sign of zero are quadrilaterals to fill.
    Stroke { radius: f32 },
}

impl Shape {
    /// How far from a curve its pixels can be, in device pixels.
    fn radius(self) -> f32 {
        match self {
            Shape::Fill { .. } => 0.,
            Shape::Stroke { radius } => radius,
        }
    }

    /// A tile lists every curve within this distance of its bounds.
    fn margin(self) -> f32 {
        self.radius() + self.pixel_margin()
    }

    fn has_quad(self, curve: &PathCurve) -> bool {
        matches!(self, Shape::Stroke { .. }) && curve.sign == 0.
    }

    /// The corners of the box around what a curve covers. They are never calculated from ones farther
    /// away, because that would be imprecise in wide strokes.
    #[inline(always)]
    fn covered_box(self, curve: &PathCurve) -> (Point<f32>, Point<f32>) {
        if self.has_quad(curve) {
            return curve.quad_box();
        }
        let (min, max) = curve.monotone_box();
        let radius = point(self.radius(), self.radius());
        (min - radius, max + radius)
    }

    /// How far outside of the shape the centers of partly covered pixels can be.
    fn pixel_margin(self) -> f32 {
        match self {
            Shape::Fill { .. } => MARGIN,
            Shape::Stroke { .. } => DIAGONAL_MARGIN,
        }
    }
}

pub(super) fn bin_fill(curves: &[PathCurve], even_odd: bool, scale: f32) -> PathTiles {
    bin(Shape::Fill { even_odd }, scale, None, |input| {
        input.extend(curves.iter().map(|curve| curve.scaled(scale)));
    })
}

/// How far from the origin strokes can be, in device pixels. Beyond that, `f64` can't tell where the
/// visible part of a segment is, and eventually, squares of distances overflow in `f32`.
const MAX_STROKE_EXTENT: f32 = (1_u64 << 40) as f32;

/// Bins the visible part of a stroke along `line`, in logical pixels. `bounds` are the corners of the
/// box around what it covers.
pub(super) fn bin_stroke(
    line: &[CenterCurve],
    contours: &[Contour],
    bounds: [Point<f32>; 2],
    options: &StrokeOptions,
    scale: f32,
    visible: Bounds<ScaledPixels>,
) -> PathTiles {
    let radius = options.line_width / 2. * scale;
    // Shaders take strokes without a radius for filled shapes, and GPUs can round one this small to
    // zero.
    if line.is_empty() || radius < f32::MIN_POSITIVE {
        return PathTiles::default();
    }
    let shape = Shape::Stroke { radius };
    let [min, max] = bounds.map(|corner| corner * scale);
    let bounds = device_bounds(min, max);
    let edges = [bounds.left(), bounds.top(), bounds.right(), bounds.bottom()];
    if !edges.iter().all(|edge| edge.0.abs() <= MAX_STROKE_EXTENT) {
        log::warn!("stroke spanning {min:?} to {max:?} device pixels is too large; skipping");
        return PathTiles::default();
    }
    let visible = visible.map(|length| length.0);
    PathTiles {
        bounds,
        ..bin(shape, scale, Some(visible), |input| {
            if !options.is_round() {
                let mut shaper = Shaper::new(options, scale, visible, input);
                let mut start = 0;
                for contour in contours {
                    let curves = line.get(start..contour.end).unwrap_or_default();
                    shaper.add_contour(curves, contour.closed);
                    start = contour.end;
                }
                shaper.finish();
                return;
            }
            let mut flattener = Flattener::new(scale, visible, shape.radius(), input);
            for curve in line {
                flattener.add(curve);
            }
        })
    }
}

fn device_bounds(min: Point<f32>, max: Point<f32>) -> Bounds<ScaledPixels> {
    let device = |p: Point<f32>| point(ScaledPixels(p.x), ScaledPixels(p.y));
    Bounds::from_corners(device(min), device(max))
}

/// Bins the curves that `add_curves` adds, in device pixels. If only `visible` matters, every curve
/// must be within the shape's margin of it.
fn bin(
    shape: Shape,
    scale: f32,
    visible: Option<Bounds<f32>>,
    add_curves: impl FnOnce(&mut Vec<PathCurve>),
) -> PathTiles {
    debug_assert!(scale > 0.0 && scale.is_finite(), "invalid scale {scale}");
    BINNER.with_borrow_mut(|binner| {
        binner.input.clear();
        add_curves(&mut binner.input);
        if binner.input.is_empty() {
            return PathTiles::default();
        }
        let (min, max, length) = binner.extent(shape);
        let count = binner.input.len();
        let Some(grid) = Grid::covering(min, max, visible, count, length, shape) else {
            log::warn!("path spanning {min:?} to {max:?} device pixels overflows; skipping");
            return PathTiles::default();
        };
        binner.find_joints(shape);
        binner.find_spans(&grid, shape);
        binner.fill_cells();
        let (tiles, curves) = binner.merge_cells(&grid, shape);
        PathTiles {
            bounds: device_bounds(min, max),
            is_shaped: matches!(shape, Shape::Stroke { .. })
                && curves.iter().any(PathCurve::is_shaped),
            tiles,
            curves,
        }
    })
}

/// Picks the power-of-two cell size that minimizes the estimated time spent
/// binning and shading. Smaller cells list each curve in more cells, which
/// costs CPU time. Larger cells make the shader evaluate each listed curve at
/// more pixels, which costs GPU time.
///
/// We estimate the binning and shading time by the following cost model,
/// expressed in terms of shader evaluations of one curve at one pixel:
///
/// ```text
/// cost = listings * (LISTING_CPU_COST + area) + empty_cells * EMPTY_CELL_CPU_COST
/// ```
///
/// A curve is listed in every cell within `radius` of it.
fn cell_size(curves: f32, length: f32, size: Point<f32>, radius: f32) -> f32 {
    // The CPU time of a listing and an empty cell, in shader evaluations,
    // measured about 634 and 207 on a desktop (RX 6600) and 68 and 21 on an
    // integrated GPU (HD 4600). Of the values in between, these lost the least
    // on either machine, measuring CPU and GPU time on realistic paths. Walking
    // a cell that lists curves has no cost: giving it one made dashed lines use
    // larger cells, which cost far more GPU time than it saved on the CPU.
    const LISTING_CPU_COST: f32 = 320.0;
    const EMPTY_CELL_CPU_COST: f32 = 95.0;
    const STROKE_GPU_COST: f32 = 2.0;
    // Smaller cells save GPU time, but on realistic paths they measured
    // costing more CPU time than they saved, on both machines.
    const MIN_CELL_SIZE: f32 = 16.0;
    // Limits the grid's memory and walking time when the estimate undercounts
    // empty cells, as when most curves crowd into a few cells of a large path.
    const MAX_GRID_CELLS: f32 = 4096.0;

    let grid_cells = |cell_size: f32| {
        ((size.x / cell_size).floor() + 1.0) * ((size.y / cell_size).floor() + 1.0)
    };
    let extent = size.x.fast_max(size.y);
    let mut cell_size = MIN_CELL_SIZE;
    while grid_cells(cell_size) > MAX_GRID_CELLS {
        cell_size *= 2.0;
    }
    let mut best = (f32::INFINITY, cell_size);
    loop {
        let listings = if cell_size >= extent {
            curves
        } else {
            // Since curves are monotone, each crosses about `(w + h) / cell_size` grid lines.
            // The radius widens what each covers, by the same number of cells in both directions.
            let widening = 2.0 * radius / cell_size;
            let listings = (curves * (1.0 + widening) + length / cell_size) * (1.0 + widening);
            if radius > 0.0 {
                listings.fast_min(curves * grid_cells(cell_size))
            } else {
                listings
            }
        };
        let mut area = cell_size.fast_min(size.x) * cell_size.fast_min(size.y) / 2.0;
        // The GPU calculates more for a segment of a stroke. This measured best on an Apple GPU, for
        // wide strokes; it makes little difference for others.
        if radius > 0.0 {
            area *= STROKE_GPU_COST;
        }
        // Wide strokes fill most cells that are much smaller than them, which then don't evaluate
        // any curves.
        if cell_size < radius {
            area *= cell_size / radius;
        }
        let empty_cells = (grid_cells(cell_size) - listings).fast_max(0.0);
        let cost = listings * (LISTING_CPU_COST + area) + empty_cells * EMPTY_CELL_CPU_COST;
        if cost < best.0 {
            best = (cost, cell_size);
        }
        if cell_size >= extent {
            return best.1;
        }
        cell_size *= 2.0;
    }
}

fn fills(winding: i32, even_odd: bool) -> bool {
    if even_odd {
        winding % 2 != 0
    } else {
        winding != 0
    }
}

#[derive(Default)]
struct Binner {
    /// The path's curves, scaled into device pixels.
    input: Vec<PathCurve>,
    spans: Vec<Span>,
    /// Per segment of a wide stroke, how it's connected to the next one.
    joints: Vec<Option<Joint>>,
    /// Per cell, where its list ends in `keys`. Reused while binning, as in a
    /// counting sort: `find_spans` stores each cell's count here, and
    /// `fill_cells` turns the counts into starts and advances them as it
    /// fills each list.
    cell_ends: Vec<usize>,
    /// Per cell, the winding steps of curves crossing its row's top to its
    /// left, other than those it lists.
    steps: Vec<i32>,
    /// Each cell's listings: a curve's leftmost x above its index.
    keys: Vec<u64>,
    /// The current row's runs.
    runs: Vec<Run>,
    /// The previous row's runs, whose tiles the current row can extend down.
    above: Vec<Run>,
}

thread_local! {
    static BINNER: RefCell<Binner> = Default::default();
}

/// Where two segments that follow each other are connected.
#[derive(Clone, Copy)]
struct Joint {
    position: Point<f32>,
    /// From the other end of each segment to the joint.
    towards: [Point<f32>; 2],
}

/// A curve's run of consecutive cells within a row.
struct Span {
    cell: usize,
    count: usize,
    key: u64,
}

impl Binner {
    /// The corners of the box around what the curves cover, and their length along both axes.
    fn extent(&self, shape: Shape) -> (Point<f32>, Point<f32>, f32) {
        let mut min = point(f32::INFINITY, f32::INFINITY);
        let mut max = point(f32::NEG_INFINITY, f32::NEG_INFINITY);
        let mut length = 0.0;
        for curve in &self.input {
            let (top_left, bottom_right) = shape.covered_box(curve);
            min.x = min.x.fast_min(top_left.x);
            min.y = min.y.fast_min(top_left.y);
            max.x = max.x.fast_max(bottom_right.x);
            max.y = max.y.fast_max(bottom_right.y);
            // The extents of a monotone curve can be computed from its endpoints.
            let (top_left, bottom_right) = if shape.has_quad(curve) {
                (top_left, bottom_right)
            } else {
                curve.monotone_box()
            };
            length += bottom_right.x - top_left.x + bottom_right.y - top_left.y;
        }
        (min, max, length)
    }

    fn find_joints(&mut self, shape: Shape) {
        self.joints.clear();
        match shape {
            Shape::Stroke { radius } if radius > WIDE_RADIUS => {}
            Shape::Stroke { .. } | Shape::Fill { .. } => return,
        }
        let joint = |pair: &[PathCurve]| {
            let [segment, next] = pair else {
                return None;
            };
            if segment.sign == 0. || next.sign == 0. {
                return None;
            }
            let (position, towards) = if segment.p1 == next.p0 {
                (segment.p1, [segment.b, next.b * -1.])
            } else if segment.p0 == next.p1 {
                (segment.p0, [segment.b * -1., next.b])
            } else if segment.p1 == next.p1 {
                (segment.p1, [segment.b, next.b])
            } else if segment.p0 == next.p0 {
                (segment.p0, [segment.b * -1., next.b * -1.])
            } else {
                return None;
            };
            Some(Joint { position, towards })
        };
        self.joints.extend(self.input.windows(2).map(joint));
    }

    fn find_spans(&mut self, grid: &Grid, shape: Shape) {
        let cells = grid.rows * grid.columns;
        self.spans.clear();
        self.cell_ends.clear();
        self.cell_ends.resize(cells, 0);
        self.steps.clear();
        self.steps.resize(cells, 0);
        for (index, curve) in self.input.iter().enumerate() {
            // This key sorts curves by leftmost x, which is used by the shader's early exit;
            // then by index, so that curves are totally ordered.
            let key = u64::from(ordered_bits(curve.min_x())) << 32 | index as u64;
            let is_quad = shape.has_quad(curve);
            let (margin, top, bottom) = if is_quad {
                let (top_left, bottom_right) = curve.quad_box();
                (shape.pixel_margin(), top_left.y, bottom_right.y)
            } else {
                (shape.margin(), curve.p0.y, curve.p1.y)
            };
            let outline = match shape {
                Shape::Fill { .. } => *curve,
                // Its `a` is the direction of a cut.
                Shape::Stroke { .. } => PathCurve {
                    a: Point::default(),
                    ..*curve
                },
            };
            for row in grid.row_of(top - margin)..=grid.row_of(bottom + margin) {
                let row_top = grid.y(row);
                let (row_start, row_end) = (row_top - margin, grid.y(row + 1) + margin);
                let (low, high) = if is_quad {
                    curve.quad_x_range(row_start, row_end)
                } else {
                    outline.x_range(row_start, row_end)
                };
                let first = grid.column_of(low - margin);
                let last = grid.column_of(high + margin);
                let cell = row * grid.columns + first;
                let count = last + 1 - first;
                self.spans.push(Span { cell, count, key });
                for listings in self
                    .cell_ends
                    .get_mut(cell..cell + count)
                    .unwrap_or_default()
                {
                    *listings += 1;
                }

                // If this curve contributes to cell backdrops, record its contribution
                // in the first cell to the right of its span.
                if matches!(shape, Shape::Fill { .. })
                    && curve.crosses(row_top)
                    && last + 1 < grid.columns
                    && let Some(step) = self.steps.get_mut(cell + count)
                {
                    *step += curve.step();
                }
            }
        }
    }

    fn fill_cells(&mut self) {
        let mut total = 0;
        for end in self.cell_ends.iter_mut() {
            let count = *end;
            *end = total;
            total += count;
        }
        self.keys.clear();
        self.keys.resize(total, 0);
        for span in &self.spans {
            for cursor in self
                .cell_ends
                .get_mut(span.cell..span.cell + span.count)
                .unwrap_or_default()
            {
                if let Some(key) = self.keys.get_mut(*cursor) {
                    *key = span.key;
                }
                *cursor += 1;
            }
        }
        let mut start = 0;
        for &end in &self.cell_ends {
            self.keys
                .get_mut(start..end)
                .unwrap_or_default()
                .sort_unstable();
            start = end;
        }
    }

    fn merge_cells(&mut self, grid: &Grid, shape: Shape) -> (Vec<PathTile>, Vec<PathCurve>) {
        let Binner {
            input,
            joints,
            steps,
            cell_ends,
            keys,
            runs,
            above,
            ..
        } = self;
        let mut tiles: Vec<PathTile> = Vec::new();
        // Each listing is copied at most once.
        let mut curves = Vec::with_capacity(keys.len());
        above.clear();
        let mut cell_start = 0;
        for row in 0..grid.rows {
            runs.clear();
            let mut backdrop = 0;
            for column in 0..grid.columns {
                let index = row * grid.columns + column;
                backdrop += steps.get(index).copied().unwrap_or(0);
                let cell_end = cell_ends.get(index).copied().unwrap_or(cell_start);
                let mut list = (cell_start, cell_end);
                cell_start = cell_end;

                let cell = grid.cell(column, row);
                let mut winding = backdrop;
                let quad = match shape {
                    Shape::Fill { even_odd } if list.0 == list.1 => {
                        fills(backdrop, even_odd).then(|| (cell.top_left(), cell.bottom_right()))
                    }
                    Shape::Fill { even_odd } => {
                        let mut measure = Measure::new(cell, backdrop);
                        for curve in listed(keys, input, list) {
                            measure.add(curve);
                        }
                        measure.quad(even_odd)
                    }
                    Shape::Stroke { radius } => {
                        // This doesn't change whether one of them covers the cell by itself.
                        if radius > WIDE_RADIUS {
                            list.1 = cell.keep_nearest(input, joints, keys, list);
                        }
                        if listed(keys, input, list).any(|segment| cell.is_within(radius, segment))
                        {
                            // Like the inside of a fill, which lists nothing either.
                            list = (cell_start, cell_start);
                            winding = 1;
                            Some((cell.top_left(), cell.bottom_right()))
                        } else {
                            cell.near(shape, listed(keys, input, list))
                        }
                    }
                };
                let Some((top_left, bottom_right)) = quad else {
                    continue;
                };
                let run = Run {
                    start: column,
                    end: column + 1,
                    backdrop: winding,
                    list,
                    top_left,
                    bottom_right,
                    tile: 0,
                };
                match runs.last_mut() {
                    Some(last) if last.end == run.start && last.shades_like(&run, keys) => {
                        last.end = run.end;
                        extend_quad(&mut last.top_left, &mut last.bottom_right, &run);
                    }
                    _ => runs.push(run),
                }
            }

            // Both rows' runs are in column order.
            let mut above_runs = above.iter().peekable();
            for run in runs.iter_mut() {
                while above_runs
                    .next_if(|other| other.start < run.start)
                    .is_some()
                {}
                let matching = above_runs.next_if(|other| {
                    other.start == run.start && other.end == run.end && other.shades_like(run, keys)
                });
                run.tile = match matching {
                    Some(above_run) => {
                        if let Some(tile) = tiles.get_mut(above_run.tile) {
                            extend_quad(&mut tile.top_left, &mut tile.bottom_right, run);
                        }
                        above_run.tile
                    }
                    None => {
                        let curve_start = curves.len();
                        curves.extend(listed(keys, input, run.list));
                        let (curves_top_left, curves_bottom_right) =
                            curve_box(shape, &curves[curve_start..]);
                        tiles.push(PathTile {
                            paint: 0,
                            curve_start: curve_start as u32,
                            curve_count: (curves.len() - curve_start) as u32,
                            top_left: run.top_left,
                            bottom_right: run.bottom_right,
                            reference: grid.cell(run.start, row).top_left(),
                            backdrop: run.backdrop,
                            curves_top_left,
                            curves_bottom_right,
                        });
                        tiles.len() - 1
                    }
                };
            }
            std::mem::swap(above, runs);
        }
        (tiles, curves)
    }
}

/// The corners of a box that contains every pixel a tile's curves affect. The path is known to fill
/// the tile outside of it.
fn curve_box(shape: Shape, curves: &[PathCurve]) -> (Point<f32>, Point<f32>) {
    // Tiles are trimmed to their curves' extents, but the rasterizer snaps tile edges to its
    // subpixel grid, so it can shade a pixel just outside a tile. Where the tile is trimmed, that
    // pixel would also be outside the box, and be wrongly filled. Dilate the box by more than the
    // largest snapping error to prevent this.
    const BOX_MARGIN: f32 = MARGIN + 1.0 / 16.0;

    let mut min = point(f32::INFINITY, f32::INFINITY);
    let mut max = point(f32::NEG_INFINITY, f32::NEG_INFINITY);
    // A stroke doesn't fill a tile outside of the segments the tile lists.
    if matches!(shape, Shape::Stroke { .. }) && !curves.is_empty() {
        return (max, min);
    }
    for curve in curves {
        min.x = min.x.fast_min(curve.min_x() - BOX_MARGIN);
        min.y = min.y.fast_min(curve.p0.y - BOX_MARGIN);
        max.x = max.x.fast_max(curve.max_x() + BOX_MARGIN);
        max.y = max.y.fast_max(curve.p1.y + BOX_MARGIN);
    }
    (min, max)
}

/// Maps finite floats to integers in the same order.
fn ordered_bits(x: f32) -> u32 {
    let bits = x.to_bits();
    if bits >> 31 == 1 {
        !bits
    } else {
        bits | 1 << 31
    }
}

/// Consecutive cells in a row, over columns `start..end`, that would be
/// shaded identically.
#[derive(Clone, Copy)]
struct Run {
    start: usize,
    end: usize,
    backdrop: i32,
    /// The cells' list, as a range of `keys`.
    list: (usize, usize),
    top_left: Point<f32>,
    bottom_right: Point<f32>,
    tile: usize,
}

impl Run {
    /// Whether the two have the same backdrop and list the same curves.
    fn shades_like(&self, other: &Run, keys: &[u64]) -> bool {
        self.backdrop == other.backdrop
            && keys.get(self.list.0..self.list.1) == keys.get(other.list.0..other.list.1)
    }
}

/// Grows a quad to cover a run's quad.
fn extend_quad(top_left: &mut Point<f32>, bottom_right: &mut Point<f32>, run: &Run) {
    top_left.x = top_left.x.fast_min(run.top_left.x);
    top_left.y = top_left.y.fast_min(run.top_left.y);
    bottom_right.x = bottom_right.x.fast_max(run.bottom_right.x);
    bottom_right.y = bottom_right.y.fast_max(run.bottom_right.y);
}

/// The curves in a range of `keys`.
fn listed<'a>(
    keys: &'a [u64],
    input: &'a [PathCurve],
    list: (usize, usize),
) -> impl Iterator<Item = &'a PathCurve> {
    keys.get(list.0..list.1)
        .unwrap_or_default()
        .iter()
        .filter_map(move |&key| input.get(key as u32 as usize))
}

struct Grid {
    left: f32,
    top: f32,
    cell_size: f32,
    columns: usize,
    rows: usize,
}

impl Grid {
    fn covering(
        min: Point<f32>,
        max: Point<f32>,
        visible: Option<Bounds<f32>>,
        curves: usize,
        length: f32,
        shape: Shape,
    ) -> Option<Self> {
        let margin = shape.pixel_margin();
        let mut left = (min.x - margin).floor();
        let mut top = (min.y - margin).floor();
        let mut end = point(max.x + margin, max.y + margin);
        if let Some(visible) = visible {
            left = left.fast_max(visible.left().floor());
            top = top.fast_max(visible.top().floor());
            end.x = end.x.fast_min(visible.right().ceil()).fast_max(left);
            end.y = end.y.fast_min(visible.bottom().ceil()).fast_max(top);
        }
        let size = end - point(left, top);
        if !(size.x.is_finite() && size.y.is_finite()) {
            return None;
        }
        let cell_size = cell_size(curves as f32, length, size, shape.radius());
        Some(Self {
            left,
            top,
            cell_size,
            columns: (size.x / cell_size) as usize + 1,
            rows: (size.y / cell_size) as usize + 1,
        })
    }

    fn column_of(&self, x: f32) -> usize {
        let column = (x - self.left) / self.cell_size;
        column.fast_clamp(0.0, (self.columns - 1) as f32) as u32 as usize
    }

    fn row_of(&self, y: f32) -> usize {
        let row = (y - self.top) / self.cell_size;
        row.fast_clamp(0.0, (self.rows - 1) as f32) as u32 as usize
    }

    fn x(&self, column: usize) -> f32 {
        self.left + column as f32 * self.cell_size
    }

    fn y(&self, row: usize) -> f32 {
        self.top + row as f32 * self.cell_size
    }

    fn cell(&self, column: usize, row: usize) -> Cell {
        Cell {
            left: self.x(column),
            top: self.y(row),
            right: self.x(column + 1),
            bottom: self.y(row + 1),
        }
    }
}

#[derive(Clone, Copy)]
struct Cell {
    left: f32,
    top: f32,
    right: f32,
    bottom: f32,
}

impl Cell {
    fn top_left(self) -> Point<f32> {
        point(self.left, self.top)
    }

    fn bottom_right(self) -> Point<f32> {
        point(self.right, self.bottom)
    }

    /// Whether every pixel is entirely within `radius` of the same segment, or in the same
    /// quadrilateral.
    fn is_within(self, radius: f32, segment: &PathCurve) -> bool {
        if segment.sign == 0. {
            let center = point((self.left + self.right) / 2., (self.top + self.bottom) / 2.);
            let half = point(self.right - center.x, self.bottom - center.y);
            return segment.quad_edges().into_iter().all(|(corner, normal)| {
                let offset = center - corner;
                let reach = normal.x.abs() * half.x + normal.y.abs() * half.y + DIAGONAL_MARGIN;
                offset.x * normal.x + offset.y * normal.y + reach <= 0.
            });
        }
        let radius = radius - DIAGONAL_MARGIN;
        let has_cut = |corner| {
            let beyond = segment.distance_beyond_cut(corner);
            beyond.is_some_and(|distance| distance > -DIAGONAL_MARGIN)
        };
        // What is within a distance of a segment is convex, so checking the corners is enough.
        radius > 0.0
            && [
                self.top_left(),
                point(self.right, self.top),
                point(self.left, self.bottom),
                self.bottom_right(),
            ]
            .into_iter()
            .all(|corner| segment.distance_squared(corner) <= radius * radius && !has_cut(corner))
    }

    /// Removes segments from the cell's list that don't matter, because one that they are connected to
    /// is at least as near to every pixel. `joints` are those after each segment. Returns the new end
    /// of the list.
    fn keep_nearest(
        self,
        input: &[PathCurve],
        joints: &[Option<Joint>],
        keys: &mut [u64],
        list: (usize, usize),
    ) -> usize {
        let half = point(self.right - self.left, self.bottom - self.top) * 0.5;
        let center = self.top_left() + half;
        // The rasterizer snaps edges of tiles to its subpixel grid.
        let half = half + point(1. / 64., 1. / 64.);
        // Whether the nearest point of a segment is the joint, for every pixel.
        let is_beyond = |joint: &Joint, side: usize| {
            let (offset, towards) = (center - joint.position, joint.towards[side]);
            let reach = towards.x.abs() * half.x + towards.y.abs() * half.y;
            offset.x * towards.x + offset.y * towards.y >= reach
        };
        // Whether a segment covers what another one with the same nearest point does. A cut leaves out
        // some of it, unless they have the same one.
        let covers_like = |segment: &PathCurve, other: &PathCurve| {
            let Some(beyond) = segment.distance_beyond_cut(center) else {
                return true;
            };
            let is_same = |other_beyond: f32| (other_beyond - beyond).abs() < 1e-3;
            other.a == segment.a && other.distance_beyond_cut(center).is_some_and(is_same)
        };
        // Whether the segment before or after a joint doesn't matter because of the other one.
        let is_hidden = |index: usize, side: usize| {
            let Some(Some(joint)) = joints.get(index) else {
                return false;
            };
            let pair = [&input[index], &input[index + 1]];
            is_beyond(joint, side) && covers_like(pair[1 - side], pair[side])
        };
        let mut end = list.0;
        for position in list.0..list.1 {
            let key = keys[position];
            let index = key as u32 as usize;
            // If two only have their joint near the cell, the second one stays.
            let is_hidden = is_hidden(index, 0)
                || index > 0 && is_hidden(index - 1, 1) && !is_hidden(index - 1, 0);
            if !is_hidden {
                keys[end] = key;
                end += 1;
            }
        }
        end
    }

    /// The part of the cell that is near what the bounds of `segments` cover, if any.
    fn near<'a>(
        self,
        shape: Shape,
        segments: impl Iterator<Item = &'a PathCurve>,
    ) -> Option<(Point<f32>, Point<f32>)> {
        let mut min = point(f32::INFINITY, f32::INFINITY);
        let mut max = point(f32::NEG_INFINITY, f32::NEG_INFINITY);
        for segment in segments {
            let (top_left, bottom_right) = shape.covered_box(segment);
            min.x = min.x.fast_min(top_left.x);
            max.x = max.x.fast_max(bottom_right.x);
            min.y = min.y.fast_min(top_left.y);
            max.y = max.y.fast_max(bottom_right.y);
        }
        let margin = shape.pixel_margin();
        let left = (min.x - margin).fast_max(self.left);
        let top = (min.y - margin).fast_max(self.top);
        let right = (max.x + margin).fast_min(self.right);
        let bottom = (max.y + margin).fast_min(self.bottom);
        (left < right && top < bottom).then(|| (point(left, top), point(right, bottom)))
    }
}

/// Accumulates the bounds and windings of a cell's curves, to trim its quad.
struct Measure {
    cell: Cell,
    backdrop: i32,
    min: Point<f32>,
    max: Point<f32>,
    /// Left of and above every curve, no correction applies, so the winding
    /// is the backdrop. Right of every curve, it is the backdrop plus the
    /// curves crossing the cell's top; below every curve, the backdrop
    /// corrected for the endpoints beside the cell's left edge.
    right_winding: i32,
    bottom_winding: i32,
}

impl Measure {
    fn new(cell: Cell, backdrop: i32) -> Self {
        Self {
            cell,
            backdrop,
            min: point(f32::INFINITY, f32::INFINITY),
            max: point(f32::NEG_INFINITY, f32::NEG_INFINITY),
            right_winding: backdrop,
            bottom_winding: backdrop,
        }
    }

    #[inline(always)]
    fn add(&mut self, curve: &PathCurve) {
        let cell = self.cell;
        self.min.x = self.min.x.fast_min(curve.min_x());
        self.max.x = self.max.x.fast_max(curve.max_x());
        self.min.y = self.min.y.fast_min(curve.p0.y);
        self.max.y = self.max.y.fast_max(curve.p1.y);
        if curve.crosses(cell.top) {
            self.right_winding += curve.step();
        }
        for (endpoint, step) in curve.endpoints() {
            if endpoint.x <= cell.left && endpoint.y > cell.top {
                self.bottom_winding -= step;
            }
        }
    }

    /// The top-left and bottom-right corners of the quad to shade, if any:
    /// the cell, trimmed to within `MARGIN` of the curves on each side where
    /// the winding beyond them leaves pixels unfilled.
    #[inline(always)]
    fn quad(&self, even_odd: bool) -> Option<(Point<f32>, Point<f32>)> {
        let cell = self.cell;
        let clamp_x = |x: f32| x.fast_clamp(cell.left, cell.right);
        let clamp_y = |y: f32| y.fast_clamp(cell.top, cell.bottom);
        let unfilled = !fills(self.backdrop, even_odd);
        let left = if unfilled {
            clamp_x(self.min.x - MARGIN)
        } else {
            cell.left
        };
        let top = if unfilled {
            clamp_y(self.min.y - MARGIN)
        } else {
            cell.top
        };
        let right = if fills(self.right_winding, even_odd) {
            cell.right
        } else {
            clamp_x(self.max.x + MARGIN)
        };
        let bottom = if fills(self.bottom_winding, even_odd) {
            cell.bottom
        } else {
            clamp_y(self.max.y + MARGIN)
        };
        (left < right && top < bottom).then(|| (point(left, top), point(right, bottom)))
    }
}

impl PathCurve {
    pub(super) fn scaled(&self, scale: f32) -> Self {
        let scale_point = |p: Point<f32>| point(p.x * scale, p.y * scale);
        Self {
            p0: scale_point(self.p0),
            p1: scale_point(self.p1),
            a: scale_point(self.a),
            b: scale_point(self.b),
            sign: self.sign,
            pad: 0,
        }
    }

    fn min_x(&self) -> f32 {
        self.p0.x.fast_min(self.p1.x)
    }

    fn max_x(&self) -> f32 {
        self.p0.x.fast_max(self.p1.x)
    }

    /// The square of how far `position` is from a straight segment.
    pub(super) fn distance_squared(&self, position: Point<f32>) -> f32 {
        let offset = self.nearest_offset(position);
        offset.x * offset.x + offset.y * offset.y
    }

    /// Where `position` is relative to the nearest point of a straight segment.
    pub(super) fn nearest_offset(&self, position: Point<f32>) -> Point<f32> {
        let offset = position - self.p0;
        let length_squared = self.b.x * self.b.x + self.b.y * self.b.y;
        let t = if length_squared > 0.0 {
            ((offset.x * self.b.x + offset.y * self.b.y) / length_squared).fast_clamp(0.0, 1.0)
        } else {
            0.0
        };
        offset - self.b * t
    }

    /// How far `position` is beyond the cut of a segment, if it has one.
    pub(super) fn distance_beyond_cut(&self, position: Point<f32>) -> Option<f32> {
        let normal = self.a;
        let offset = position - self.p0;
        (normal != Point::default()).then(|| offset.x * normal.x + offset.y * normal.y - self.sign)
    }

    /// Whether a piece of a stroke isn't a segment that is round everywhere.
    fn is_shaped(&self) -> bool {
        self.sign == 0. || self.a != Point::default()
    }

    fn quad_corners(&self) -> [Point<f32>; 4] {
        [self.p0, self.p0 + self.a, self.p1, self.p0 + self.b]
    }

    /// The corners of the box around a curve that isn't a quadrilateral.
    #[inline(always)]
    fn monotone_box(&self) -> (Point<f32>, Point<f32>) {
        (
            point(self.min_x(), self.p0.y),
            point(self.max_x(), self.p1.y),
        )
    }

    /// The corners of the box around a quadrilateral.
    fn quad_box(&self) -> (Point<f32>, Point<f32>) {
        let corners = self.quad_corners();
        let [min, max] = [f32::fast_min, f32::fast_max].map(|pick: fn(f32, f32) -> f32| {
            corners[1..]
                .iter()
                .fold(corners[0], |a, b| point(pick(a.x, b.x), pick(a.y, b.y)))
        });
        (min, max)
    }

    /// The x extent of a quadrilateral between two heights.
    fn quad_x_range(&self, top: f32, bottom: f32) -> (f32, f32) {
        let corners = self.quad_corners();
        let mut range = (f32::INFINITY, f32::NEG_INFINITY);
        for index in 0..4 {
            let edge = Self::line(corners[index], corners[(index + 1) % 4]);
            if edge.p0.y <= bottom && edge.p1.y >= top {
                let (low, high) = edge.x_range(top, bottom);
                range = (range.0.fast_min(low), range.1.fast_max(high));
            }
        }
        if range.0 > range.1 {
            // Rounding can put a cell just outside of it.
            return (self.p0.x, self.p0.x);
        }
        range
    }

    /// A corner on each edge of a quadrilateral, and the direction out of it there, or zero if the edge
    /// is too short to count.
    pub(super) fn quad_edges(&self) -> [(Point<f32>, Point<f32>); 4] {
        let corners = self.quad_corners();
        [0, 1, 2, 3].map(|index| {
            let along = corners[(index + 1) % 4] - corners[index];
            let length = along.x.hypot(along.y);
            let normal = if length >= MIN_EDGE_LENGTH as f32 {
                point(along.y / length, -along.x / length)
            } else {
                Point::default()
            };
            (corners[index], normal)
        })
    }

    fn step(&self) -> i32 {
        if self.sign < 0.0 { -1 } else { 1 }
    }

    /// Whether the curve crosses the horizontal line at `y`. It's half-open,
    /// so where two curves meet on the line, exactly one of them crosses it.
    fn crosses(&self, y: f32) -> bool {
        self.p0.y <= y && y < self.p1.y
    }

    /// Each endpoint with the step the shader corrects for it.
    fn endpoints(&self) -> [(Point<f32>, i32); 2] {
        [(self.p0, self.step()), (self.p1, -self.step())]
    }

    /// The curve's x extent between two heights.
    fn x_range(&self, top: f32, bottom: f32) -> (f32, f32) {
        let top = top.fast_max(self.p0.y);
        let bottom = bottom.fast_min(self.p1.y);
        let x_top = if top <= self.p0.y {
            self.p0.x
        } else {
            self.x_at_y(top)
        };
        let x_bottom = if bottom >= self.p1.y {
            self.p1.x
        } else {
            self.x_at_y(bottom)
        };
        // Clamped so rounding can't carry the range past the curve's extent.
        (
            x_top.fast_min(x_bottom).fast_max(self.min_x()),
            x_top.fast_max(x_bottom).fast_min(self.max_x()),
        )
    }

    fn x_at_y(&self, y: f32) -> f32 {
        if self.a.y == 0.0 {
            if self.b.y == 0.0 {
                return self.p0.x;
            }
            let t = ((y - self.p0.y) / self.b.y).fast_clamp(0.0, 1.0);
            return (self.a.x * t + self.b.x) * t + self.p0.x;
        }
        let t = monotone_quadratic_root(self.a.y, self.b.y, self.p0.y - y, 1.0);
        (self.a.x * t + self.b.x) * t + self.p0.x
    }
}

/// Solves a*t^2 + b*t + c = 0 for the root in [0, 1] on a monotone piece.
fn monotone_quadratic_root(a: f32, b: f32, c: f32, direction: f32) -> f32 {
    let discriminant = (b * b - 4.0 * a * c).fast_max(0.0);
    let denominator = b + direction * discriminant.sqrt();
    if denominator == 0.0 {
        return 0.0;
    }
    (-2.0 * c / denominator).fast_clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        ContentMask, PaintedPath, Path, PathBuilder, Pixels, Scene, black,
        path::{EVERYWHERE, Outline, PathShape},
        px, size,
    };
    use gpui_util::collections::FxHashMap;

    /// A rectangle spanning many cells is four edge strips, four corners and
    /// one interior, however many cells it covers.
    #[test]
    fn rectangle_is_nine_tiles() {
        let path = square(100., 40., 900., 600.);
        assert_eq!(path.bin(1.25, EVERYWHERE).tiles().len(), 9);
    }

    /// A path far larger than the window is binned coarsely, and painting it
    /// keeps only the tiles its clip shows.
    #[test]
    fn huge_path_paints_only_visible_tiles() {
        let path = square(-20000., -20000., 20000., 20000.);
        let tile_count = path.bin(1.5, EVERYWHERE).tiles().len();
        assert!(tile_count < 10_000, "{tile_count} tiles");

        let mask = Bounds {
            origin: point(px(300.), px(200.)),
            size: size(px(120.), px(90.)),
        };
        let mut scene = Scene::default();
        scene.insert_primitive(PaintedPath::new(
            path,
            1.5,
            ContentMask { bounds: mask },
            black().into(),
        ));
        scene.finish();
        let painted: usize = scene.paths.iter().map(PaintedPath::tile_count).sum();
        assert!(painted > 0 && painted < 20, "{painted} tiles");
    }

    /// A path whose size overflows, at some scale or at any, is skipped.
    #[test]
    fn overflowing_paths_are_skipped() {
        let radius = f32::MAX / 4.0;
        let path = square(-radius, -radius, radius, radius);
        assert!(!path.bin(1.0, EVERYWHERE).tiles().is_empty());
        assert!(path.bin(4.0, EVERYWHERE).tiles().is_empty());
        let radius = f32::MAX * 0.75;
        let path = square(-radius, -radius, radius, radius);
        assert!(path.bin(1.0, EVERYWHERE).tiles().is_empty());
    }

    /// A non-finite point fails the whole path. Dropping only its segments
    /// would leave its contour open.
    #[test]
    fn non_finite_point_fails_path() {
        // Built directly, since lyon asserts its points are finite in debug
        // builds.
        let mut outline = Outline::default();
        outline.move_to(point(0., 0.));
        outline.line_to(point(10., 0.));
        outline.line_to(point(10., 10.));
        outline.move_to(point(20., 0.));
        outline.line_to(point(f32::NAN, 5.));
        outline.line_to(point(30., 10.));
        assert!(outline.into_curves().is_err());
    }

    /// The shader's backdrop corrections need curves that meet to share
    /// bit-identical endpoints. A break shows up as streaks, not as a
    /// failure, so check it directly.
    #[test]
    fn endpoints_balance() {
        let mut curved_fill = PathBuilder::fill();
        curved_fill.move_to(point(px(450.3), px(280.7)));
        curved_fill.curve_to(point(px(530.3), px(230.7)), point(px(450.3), px(230.7)));
        curved_fill.arc_to(
            point(px(30.), px(30.)),
            px(0.),
            false,
            false,
            point(px(590.3), px(230.7)),
        );
        curved_fill.close();

        let mut cubic_fill = PathBuilder::fill();
        cubic_fill.move_to(point(px(80.3), px(500.7)));
        cubic_fill.cubic_bezier_to(
            point(px(900.), px(250.)),
            point(px(300.), px(50.)),
            point(px(700.), px(800.)),
        );

        for (name, builder) in [("curved fill", curved_fill), ("cubic fill", cubic_fill)] {
            let PathShape::Fill { curves, .. } = builder.build().unwrap().shape else {
                panic!("{name} isn't filled");
            };
            let mut balance = FxHashMap::<(u32, u32), i32>::default();
            for curve in curves.iter() {
                for (endpoint, step) in curve.endpoints() {
                    *balance
                        .entry((endpoint.x.to_bits(), endpoint.y.to_bits()))
                        .or_default() += step;
                }
            }
            assert!(!balance.is_empty(), "{name} produced no curves");
            for ((x, y), sum) in balance {
                assert_eq!(
                    sum,
                    0,
                    "{name}: endpoints at ({}, {}) do not balance",
                    f32::from_bits(x),
                    f32::from_bits(y),
                );
            }
        }
    }

    fn square(left: f32, top: f32, right: f32, bottom: f32) -> Path {
        let mut builder = PathBuilder::fill();
        let corners = [(left, top), (right, top), (right, bottom), (left, bottom)];
        let points: Vec<Point<Pixels>> =
            corners.iter().map(|&(x, y)| point(px(x), px(y))).collect();
        builder.add_polygon(&points, true);
        builder.build().unwrap()
    }

    #[test]
    fn strokes_only_fill_cells_whose_pixels_they_cover_to_the_corners() {
        let cell = Cell {
            left: 0.,
            top: 0.,
            right: 16.,
            bottom: 16.,
        };
        // The farthest pixels can be centered on the bottom edge, 16 away. Their corners are up to
        // 0.71 farther in the direction of a diagonal line, for which this would be the same.
        let line = PathCurve::line(point(-100., 0.), point(100., 0.));
        assert!(!cell.is_within(16.70, &line));
        assert!(cell.is_within(16.75, &line));
    }
}
