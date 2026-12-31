//! Strokes, by their distance from a line.
//!
//! A stroke with round caps and joins covers everything within half of its width of the line through
//! its middle. So instead of outlining it, we split the line into straight segments, and the GPU
//! calculates which parts of each pixel are that close to any of them. Parts that several segments
//! cover count once, so they don't show through each other in translucent strokes. For other caps and
//! joins, see [`corners`](super::corners).
//!
//! The segments are binned into tiles like the curves of a fill; see [`winding`](super::winding).

pub(super) use super::corners::Shaper;
use super::{
    CenterCurve, Contour, StrokeOptions,
    corners::{self, is_same},
    winding::DIAGONAL_MARGIN,
};
use crate::{Bounds, PathCurve, Point, point};
use lyon_path::geom::{Box2D, CubicBezierSegment, QuadraticBezierSegment};

/// How far a segment may be from the curve it replaces, in device pixels. Pixels at edges are off by up
/// to this share.
const FLATNESS: f64 = 0.04;

/// Like `FLATNESS`, but where the direction of a segment shows, as at ends and corners that aren't
/// round. The farther from the segment, the more pixels are off.
pub(super) const SHAPED_FLATNESS: f64 = 0.02;

impl CenterCurve {
    pub(super) fn is_point(&self) -> bool {
        match self {
            Self::Line { from, to } => from == to,
            Self::Quadratic { from, ctrl, to } => from == ctrl && from == to,
            Self::Cubic {
                from,
                ctrl1,
                ctrl2,
                to,
            } => from == ctrl1 && from == ctrl2 && from == to,
        }
    }

    const NEARLY_ZERO: f32 = 1. / 4096.;

    /// If the curve is about straight, moves control points to the ends that they are very close to.
    /// Most likely, only rounding put them elsewhere, and then the direction of the caps would depend
    /// on that. tiny-skia draws such curves as lines, too.
    fn settled(self) -> Self {
        // Tiny curves can be scaled up, so this must be tiny compared to them as well.
        const RELATIVELY_ZERO: f32 = 1. / 65536.;
        // Most curves aren't nearly straight, which this tells without a square root.
        {
            let ends = self.end().map(f64::from) - self.start().map(f64::from);
            let is_curved = |ctrl: Point<f32>| {
                let offset = ctrl.map(f64::from) - self.start().map(f64::from);
                let sideways = ends.x * offset.y - ends.y * offset.x;
                let limit = f64::from(Self::NEARLY_ZERO);
                sideways * sideways > limit * limit * (ends.x * ends.x + ends.y * ends.y)
            };
            let is_curved = match self {
                Self::Line { .. } => true,
                Self::Quadratic { ctrl, .. } => is_curved(ctrl),
                Self::Cubic { ctrl1, ctrl2, .. } => is_curved(ctrl1) || is_curved(ctrl2),
            };
            if is_curved {
                return self;
            }
        }
        let distance = |a: Point<f32>, b: Point<f32>| (a - b).x.hypot((a - b).y);
        let size = match self {
            Self::Line { from, to } => distance(from, to),
            Self::Quadratic { from, ctrl, to } => distance(from, ctrl).max(distance(from, to)),
            Self::Cubic {
                from,
                ctrl1,
                ctrl2,
                to,
            } => distance(from, ctrl1)
                .max(distance(from, ctrl2))
                .max(distance(from, to)),
        };
        let nearby = Self::NEARLY_ZERO.min(size * RELATIVELY_ZERO);
        let ends = self.end().map(f64::from) - self.start().map(f64::from);
        let is_straight = |ctrl: Point<f32>| {
            let offset = ctrl.map(f64::from) - self.start().map(f64::from);
            let sideways = ends.x * offset.y - ends.y * offset.x;
            sideways.abs() <= f64::from(nearby) * ends.x.hypot(ends.y)
        };
        let is_straight = self.start() != self.end()
            && match self {
                Self::Line { .. } => true,
                Self::Quadratic { ctrl, .. } => is_straight(ctrl),
                Self::Cubic { ctrl1, ctrl2, .. } => is_straight(ctrl1) && is_straight(ctrl2),
            };
        if !is_straight {
            return self;
        }
        let settle = |ctrl: Point<f32>, ends: [Point<f32>; 2]| {
            let is_near = |end: &Point<f32>| distance(ctrl, *end) <= nearby;
            ends.into_iter().find(is_near).unwrap_or(ctrl)
        };
        match self {
            Self::Line { .. } => self,
            Self::Quadratic { from, ctrl, to } => Self::Quadratic {
                from,
                ctrl: settle(ctrl, [from, to]),
                to,
            },
            Self::Cubic {
                from,
                ctrl1,
                ctrl2,
                to,
            } => Self::Cubic {
                from,
                ctrl1: settle(ctrl1, [from, to]),
                ctrl2: settle(ctrl2, [to, from]),
                to,
            },
        }
    }

    pub(super) fn map(&self, f: impl Fn(Point<f32>) -> Point<f32>) -> Self {
        match *self {
            Self::Line { from, to } => Self::Line {
                from: f(from),
                to: f(to),
            },
            Self::Quadratic { from, ctrl, to } => Self::Quadratic {
                from: f(from),
                ctrl: f(ctrl),
                to: f(to),
            },
            Self::Cubic {
                from,
                ctrl1,
                ctrl2,
                to,
            } => Self::Cubic {
                from: f(from),
                ctrl1: f(ctrl1),
                ctrl2: f(ctrl2),
                to: f(to),
            },
        }
    }

    pub(super) fn as_cubic(&self) -> [Point<f64>; 4] {
        let precise = |p: Point<f32>| p.map(f64::from);
        match *self {
            Self::Line { from, to } => [from, from, to, to].map(precise),
            Self::Quadratic { from, ctrl, to } => {
                let [from, ctrl, to] = [from, ctrl, to].map(precise);
                let two_thirds = |p: Point<f64>| p + (ctrl - p) * (2. / 3.);
                [from, two_thirds(from), two_thirds(to), to]
            }
            Self::Cubic {
                from,
                ctrl1,
                ctrl2,
                to,
            } => [from, ctrl1, ctrl2, to].map(precise),
        }
    }

    /// Calls `f` with where the curve turns around, and whether that's horizontally.
    pub(super) fn for_each_extremum(&self, mut f: impl FnMut(Point<f64>, bool)) {
        let at = |p: Point<f32>| lyon_path::geom::point(f64::from(p.x), f64::from(p.y));
        match *self {
            Self::Line { .. } => {}
            Self::Quadratic { from, ctrl, to } => {
                let [from, ctrl, to] = [from, ctrl, to].map(at);
                let curve = QuadraticBezierSegment { from, ctrl, to };
                for (t, is_horizontal) in [
                    (curve.local_x_extremum_t(), true),
                    (curve.local_y_extremum_t(), false),
                ] {
                    if let Some(t) = t {
                        let p = curve.sample(t);
                        f(point(p.x, p.y), is_horizontal);
                    }
                }
            }
            Self::Cubic {
                from,
                ctrl1,
                ctrl2,
                to,
            } => {
                let [from, ctrl1, ctrl2, to] = [from, ctrl1, ctrl2, to].map(at);
                let curve = CubicBezierSegment {
                    from,
                    ctrl1,
                    ctrl2,
                    to,
                };
                let steps = [ctrl1 - from, ctrl2 - ctrl1, to - ctrl2];
                for (speeds, is_horizontal) in [
                    (steps.map(|step| step.x), true),
                    (steps.map(|step| step.y), false),
                ] {
                    for t in sign_changes(speeds).into_iter().flatten() {
                        let p = curve.sample(t);
                        f(point(p.x, p.y), is_horizontal);
                    }
                }
            }
        }
    }

    pub(super) fn start(&self) -> Point<f32> {
        match *self {
            Self::Line { from, .. } | Self::Quadratic { from, .. } | Self::Cubic { from, .. } => {
                from
            }
        }
    }

    pub(super) fn end(&self) -> Point<f32> {
        match *self {
            Self::Line { to, .. } | Self::Quadratic { to, .. } | Self::Cubic { to, .. } => to,
        }
    }
}

/// Where a quadratic Bézier function with these control values changes its sign between 0 and 1, even
/// if that's only for a moment.
fn sign_changes([start, middle, end]: [f64; 3]) -> [Option<f64>; 2] {
    // It is `a * t² + 2 * b * t + start`.
    let a = start - 2. * middle + end;
    let b = middle - start;
    let root = b * b - a * start;
    // Otherwise, it stays on one side, or only touches zero.
    if root <= 1e-12 * (b * b + (a * start).abs()) {
        return [None; 2];
    }
    let sum = -(b + root.sqrt().copysign(b));
    [sum / a, start / sum].map(|t| (t > 0. && t < 1.).then_some(t))
}

/// A step along the line of a stroke.
#[derive(Clone, Copy, Debug)]
pub(super) enum LineStep {
    MoveTo(Point<f32>),
    LineTo(Point<f32>),
    QuadTo(Point<f32>, Point<f32>),
    CubicTo(Point<f32>, Point<f32>, Point<f32>),
    Close,
}

impl From<tiny_skia_path::PathSegment> for LineStep {
    fn from(segment: tiny_skia_path::PathSegment) -> Self {
        let at = |p: tiny_skia_path::Point| point(p.x, p.y);
        match segment {
            tiny_skia_path::PathSegment::MoveTo(to) => Self::MoveTo(at(to)),
            tiny_skia_path::PathSegment::LineTo(to) => Self::LineTo(at(to)),
            tiny_skia_path::PathSegment::QuadTo(ctrl, to) => Self::QuadTo(at(ctrl), at(to)),
            tiny_skia_path::PathSegment::CubicTo(ctrl1, ctrl2, to) => {
                Self::CubicTo(at(ctrl1), at(ctrl2), at(to))
            }
            tiny_skia_path::PathSegment::Close => Self::Close,
        }
    }
}

impl LineStep {
    pub(super) fn from_event(event: lyon_path::PathEvent) -> Option<Self> {
        let at = |p: lyon_path::math::Point| point(p.x, p.y);
        match event {
            lyon_path::Event::Begin { at: start } => Some(Self::MoveTo(at(start))),
            lyon_path::Event::Line { to, .. } => Some(Self::LineTo(at(to))),
            lyon_path::Event::Quadratic { ctrl, to, .. } => Some(Self::QuadTo(at(ctrl), at(to))),
            lyon_path::Event::Cubic {
                ctrl1, ctrl2, to, ..
            } => Some(Self::CubicTo(at(ctrl1), at(ctrl2), at(to))),
            lyon_path::Event::End { close, .. } => close.then_some(Self::Close),
        }
    }
}

/// Whether tiny-skia would make a path of the steps that were added: they are more than a point,
/// and the box around their points can be measured.
pub(super) struct Drawable {
    has_segment: bool,
    min: Point<f32>,
    max: Point<f32>,
    finite: bool,
}

impl Default for Drawable {
    fn default() -> Self {
        Self {
            has_segment: false,
            min: point(f32::INFINITY, f32::INFINITY),
            max: point(f32::NEG_INFINITY, f32::NEG_INFINITY),
            finite: true,
        }
    }
}

impl Drawable {
    pub(super) fn add(&mut self, step: &LineStep) {
        let mut add = |point: Point<f32>| {
            // Both axes can be reduced together. Invalid inputs are rejected
            // separately, so the comparisons need no special handling for NaN.
            self.finite &= point.x.is_finite() & point.y.is_finite();
            if point.x < self.min.x {
                self.min.x = point.x;
            }
            if point.y < self.min.y {
                self.min.y = point.y;
            }
            if point.x > self.max.x {
                self.max.x = point.x;
            }
            if point.y > self.max.y {
                self.max.y = point.y;
            }
        };
        match *step {
            LineStep::MoveTo(to) => {
                add(to);
                return;
            }
            LineStep::LineTo(to) => add(to),
            LineStep::QuadTo(ctrl, to) => {
                add(ctrl);
                add(to);
            }
            LineStep::CubicTo(ctrl1, ctrl2, to) => {
                add(ctrl1);
                add(ctrl2);
                add(to);
            }
            // Closing a point draws a dot.
            LineStep::Close => {}
        }
        self.has_segment = true;
    }

    pub(super) fn is_drawable(&self) -> bool {
        self.has_segment
            && self.finite
            && (self.max.x.max(self.max.y) - self.min.x.min(self.min.y)).is_finite()
    }
}

/// Collects the line through the middle of a stroke along `steps` and its contours. They stay
/// empty if it can't be stroked.
pub(super) fn center_line(
    steps: impl Iterator<Item = LineStep>,
    width: f32,
    line: &mut Vec<CenterCurve>,
    contours: &mut Vec<Contour>,
) {
    line.clear();
    contours.clear();
    if !(width > 0. && width.is_finite()) {
        return;
    }
    let mut start = Point::default();
    let mut from = start;
    let mut is_empty = true;
    for step in steps {
        let to = match step {
            LineStep::MoveTo(to) => {
                start = to;
                from = start;
                is_empty = true;
                continue;
            }
            LineStep::LineTo(to) => {
                line.push(CenterCurve::Line { from, to });
                to
            }
            LineStep::QuadTo(ctrl, to) => {
                let curve = CenterCurve::Quadratic { from, ctrl, to };
                // Only controls close to an endpoint can move. Most
                // quadratics need no straightness or distance tests.
                let far = |p: Point<f32>| {
                    let d = ctrl - p;
                    d.x.abs() > CenterCurve::NEARLY_ZERO || d.y.abs() > CenterCurve::NEARLY_ZERO
                };
                if far(from) && far(to) {
                    line.push(curve);
                } else {
                    line.push(curve.settled());
                }
                to
            }
            LineStep::CubicTo(ctrl1, ctrl2, to) => {
                let curve = CenterCurve::Cubic {
                    from,
                    ctrl1,
                    ctrl2,
                    to,
                };
                line.push(curve.settled());
                to
            }
            // Closing a contour without length draws a dot.
            LineStep::Close => {
                if !is_empty && let Some(contour) = contours.last_mut() {
                    contour.closed = true;
                    if from == start {
                        continue;
                    }
                }
                line.push(CenterCurve::Line { from, to: start });
                start
            }
        };

        // A point is drawable only on its own. The previous curve can
        // still be a point only if it was the first one in this contour.
        if is_empty {
            contours.push(Contour {
                end: line.len(),
                closed: false,
            });
            is_empty = false;
        } else if let Some(contour) = contours.last_mut() {
            if from == to && line.last().is_some_and(CenterCurve::is_point) {
                line.pop();
                continue;
            }
            if from == start
                && let [.., before, _] = &line[..]
                && before.is_point()
            {
                line.swap_remove(line.len() - 2);
            }
            contour.end = line.len();
        }
        from = to;
    }
}

/// The corners of the box around what a stroke covers, or zero if there is no line.
pub(super) fn covered_bounds(
    line: &[CenterCurve],
    contours: &[Contour],
    options: &StrokeOptions,
) -> [Point<f32>; 2] {
    if !options.is_round() {
        return corners::covered_bounds(line, contours, options);
    }
    let [min, max] = line_bounds(line);
    let radius = if line.is_empty() {
        0.
    } else {
        options.line_width / 2.
    };
    let radius = point(radius, radius);
    [min - radius, max + radius]
}

/// The corners of the box around `line`, or zero if there is no line.
fn line_bounds(line: &[CenterCurve]) -> [Point<f32>; 2] {
    let at = |p: Point<f32>| lyon_path::geom::point(f64::from(p.x), f64::from(p.y));
    let boxes = line.iter().map(|curve| match *curve {
        CenterCurve::Line { from, to } => Box2D::from_points([at(from), at(to)]),
        CenterCurve::Quadratic { from, ctrl, to } => QuadraticBezierSegment {
            from: at(from),
            ctrl: at(ctrl),
            to: at(to),
        }
        .bounding_box(),
        CenterCurve::Cubic {
            from,
            ctrl1,
            ctrl2,
            to,
        } => CubicBezierSegment {
            from: at(from),
            ctrl1: at(ctrl1),
            ctrl2: at(ctrl2),
            to: at(to),
        }
        .bounding_box(),
    });
    // `Box2D::union` ignores boxes without an area, such as the one around a vertical line.
    let bounds = boxes.reduce(|a, b| Box2D::new(a.min.min(b.min), a.max.max(b.max)));
    let bounds = bounds.unwrap_or_default();
    [bounds.min, bounds.max].map(|corner| point(corner.x as f32, corner.y as f32))
}

/// How much a cubic curve bends at most, as a sixth of its second derivative, only counting what moves it sideways. Pieces of it can be
/// longer where it only gets faster or slower. `bends` are how much it does at both ends.
pub(super) fn sideways_bend(
    [from, ctrl1, ctrl2, to]: &[Point<f64>; 4],
    bends: [Point<f64>; 2],
) -> f64 {
    let length = |v: Point<f64>| (v.x * v.x + v.y * v.y).sqrt();
    let bend = length(bends[0]).max(length(bends[1]));
    let along = *to - *from;
    let along_length = length(along);
    if along_length == 0. {
        return bend;
    }
    let along = along * (1. / along_length);
    let parts = |v: Point<f64>| (v.x * along.x + v.y * along.y, v.x * along.y - v.y * along.x);
    // The curve and all pieces of it go in directions between those of these three. So from any of
    // them, what bends it along the way to its end is at most this much sideways, per length.
    let mut steepest = 0_f64;
    for leg in [*ctrl1 - *from, *ctrl2 - *ctrl1, *to - *ctrl2] {
        let (forward, sideways) = parts(leg);
        if forward < 0. || forward == 0. && sideways != 0. {
            return bend;
        }
        if sideways != 0. {
            steepest = steepest.max(sideways.abs() / forward);
        }
    }
    let sine = steepest / (1. + steepest * steepest).sqrt();
    let sideways = bends.map(|bend| {
        let (forward, sideways) = parts(bend);
        sideways.abs() + forward.abs() * sine
    });
    sideways[0].max(sideways[1]).min(bend)
}

/// Splits a line into the straight segments that it is drawn as, in device pixels.
pub(super) struct Flattener<'a, S = PathCurve> {
    scale: f32,
    visible: Box2D<f64>,
    /// How far from a segment pixels can be covered. Farther ones are left out.
    reach: f64,
    /// A segment within this distance of all that is visible covers it by itself, if there can be
    /// one.
    covering_distance: Option<f64>,
    is_covered: bool,
    /// Segments end here if they would go on for much longer.
    nearby: Box2D<f64>,
    /// How much of the current curve can still be split.
    remaining: usize,
    /// How wide the stroke is at ends whose direction shows, because they aren't round.
    end_radii: [Option<f64>; 2],
    /// The radius of a stroke whose ends and corners aren't round.
    shaped_radius: Option<f64>,
    segments: &'a mut Vec<S>,
}

/// How many segments a curve is split into evenly, and at most.
const MAX_EVEN_SEGMENTS: usize = 1024;
const MAX_SEGMENTS: usize = 32 * MAX_EVEN_SEGMENTS;

/// How many times a curve can be halved. Each time, the halves need half as many segments, until
/// rounding prevents that.
const MAX_DEPTH: u32 = 64;

/// How far outside of the visible area segments can end. With ends that are much farther away, the
/// GPU could not tell neighboring pixels apart, because it calculates in `f32`.
pub(super) const NEARBY: f64 = 4096.;

impl From<[Point<f64>; 2]> for PathCurve {
    fn from(ends: [Point<f64>; 2]) -> Self {
        let [from, to] = ends.map(|p| p.map(|length| length as f32));
        Self::line(from, to)
    }
}

impl<'a> Flattener<'a, [Point<f64>; 2]> {
    /// For a stroke whose ends and corners aren't round. It covers pixels up to `reach` times its
    /// radius away. `shows_direction` is whether it does where the curve starts
    /// and ends.
    pub(super) fn for_shaping(
        scale: f32,
        visible: Bounds<f32>,
        radius: f32,
        reach: f64,
        shows_direction: [bool; 2],
        segments: &'a mut Vec<[Point<f64>; 2]>,
    ) -> Self {
        let reach = f64::from(radius) * reach + f64::from(DIAGONAL_MARGIN);
        let flattener = Self::new(scale, visible, radius, segments);
        Self {
            reach,
            covering_distance: None,
            nearby: flattener.visible.inflate(reach + NEARBY, reach + NEARBY),
            end_radii: shows_direction.map(|shows| shows.then_some(f64::from(radius))),
            shaped_radius: Some(f64::from(radius)),
            ..flattener
        }
    }
}

impl<'a, S: From<[Point<f64>; 2]>> Flattener<'a, S> {
    /// `visible` and `radius` are in device pixels.
    pub(super) fn new(
        scale: f32,
        visible: Bounds<f32>,
        radius: f32,
        segments: &'a mut Vec<S>,
    ) -> Self {
        let radius = f64::from(radius);
        let reach = radius + f64::from(DIAGONAL_MARGIN);
        let Bounds { origin, size } = visible.map(f64::from);
        let origin = lyon_path::geom::point(origin.x, origin.y);
        let visible = Box2D::new(
            origin,
            origin + lyon_path::geom::vector(size.width, size.height),
        );
        // Leaves room for the rounding of the segment and of distances to it.
        let covering_distance = radius * (1. - 1e-5) - 2.;
        let is_wide = 2. * covering_distance > size.width.hypot(size.height);
        Self {
            scale,
            visible,
            reach,
            covering_distance: is_wide.then_some(covering_distance),
            is_covered: false,
            nearby: visible.inflate(reach + NEARBY, reach + NEARBY),
            remaining: 0,
            end_radii: [None; 2],
            shaped_radius: None,
            segments,
        }
    }

    pub(super) fn add(&mut self, curve: &CenterCurve) {
        // Points on huge curves can be far closer to zero than the ones that define them.
        let scale = f64::from(self.scale);
        let scaled = |p: Point<f32>| p.map(|length| f64::from(length) * scale);
        self.remaining = MAX_SEGMENTS;
        match *curve {
            CenterCurve::Line { from, to } => self.add_segment(scaled(from), scaled(to)),
            CenterCurve::Quadratic { from, ctrl, to } => {
                let [from, ctrl, to] = [from, ctrl, to].map(scaled);
                let two_thirds = |p: Point<f64>| p + (ctrl - p) * (2. / 3.);
                self.add_cubic([from, two_thirds(from), two_thirds(to), to], MAX_DEPTH);
            }
            CenterCurve::Cubic {
                from,
                ctrl1,
                ctrl2,
                to,
            } => self.add_cubic([from, ctrl1, ctrl2, to].map(scaled), MAX_DEPTH),
        }
    }

    fn add_cubic(&mut self, curve: [Point<f64>; 4], depth: u32) {
        if self.is_covered {
            return;
        }
        // It stays between its control points.
        if self.is_hidden(&curve) {
            self.remaining = self.remaining.saturating_sub(1);
            return;
        }
        let [from, ctrl1, ctrl2, to] = curve;
        let end_radii = self.end_radii;
        // Splitting a cubic curve evenly into `n` segments leaves them at most `3 bend / 4n²` away
        // (Wang's formula).
        let bends = [from - ctrl1 * 2. + ctrl2, ctrl1 - ctrl2 * 2. + to];
        let bend = sideways_bend(&curve, bends);
        // Such strokes cover what a line across the curve sweeps over. The tighter the curve is, the
        // farther the ends of that line move, and with them what they are off by.
        let is_tight = |radius| corners::is_tighter_than(&curve, radius);
        let is_tight = self.shaped_radius.is_some_and(is_tight);
        let flatness = if is_tight { SHAPED_FLATNESS } else { FLATNESS };
        let count = (0.75 * bend / flatness).sqrt().ceil().max(1.);
        if count > MAX_EVEN_SEGMENTS as f64 && depth > 0 && self.remaining > 0 {
            let middle = |a: Point<f64>, b: Point<f64>| (a + b) * 0.5;
            let (start, center, end) =
                (middle(from, ctrl1), middle(ctrl1, ctrl2), middle(ctrl2, to));
            let (before, after) = (middle(start, center), middle(center, end));
            let split = middle(before, after);
            self.add_cubic([from, start, before, split], depth - 1);
            self.add_cubic([split, after, end, to], depth - 1);
            return;
        }

        // A single segment from a point to itself has no direction. On a curve that isn't a point, one of
        // the two points in between is always elsewhere.
        let count = if self.shaped_radius.is_some() && is_same(from, to) {
            count.max(3.)
        } else {
            count
        };
        let count = (count as usize).min(MAX_EVEN_SEGMENTS).min(self.remaining);
        let cubed = to - from + (ctrl1 - ctrl2) * 3.;
        let squared = bends[0] * 3.;
        let linear = (ctrl1 - from) * 3.;
        let at = |t: f64| ((cubed * t + squared) * t + linear) * t + from;
        let step = 1. / count as f64;
        let turns = if is_tight {
            corners::sudden_turns(&curve, step)
        } else {
            Vec::new()
        };
        let mut turns = turns.into_iter().peekable();
        let mut previous = from;
        let mut add = |t: f64| {
            while let Some(turn) = turns.next_if(|&turn| turn < t) {
                let next = at(turn);
                self.add_segment(previous, next);
                previous = next;
            }
            let next = if t == 1. { to } else { at(t) };
            self.add_segment(previous, next);
            previous = next;
        };
        let halvings = |radius: Option<f64>, end: Point<f64>, sign: f64, end_t: f64| {
            // The direction of the first segment is about halfway between that of the curve here and
            // at the other end of the segment, and halving it halves that.
            let radius = radius?;
            let near = at(end_t + sign * step * 1e-3) - end;
            let far = at(end_t + sign * step) - end;
            let turn = (near.x * far.y - near.y * far.x)
                .abs()
                .atan2(near.x * far.x + near.y * far.y);
            Some(
                (turn * radius / SHAPED_FLATNESS)
                    .log2()
                    .ceil()
                    .clamp(0., 12.) as i32,
            )
        };
        let first = halvings(end_radii[0], from, 1., 0.).unwrap_or(0);
        let last = halvings(end_radii[1], to, -1., 1.).unwrap_or(0);
        if count == 1 && (first > 0 || last > 0) {
            // Both ends are in the same one.
            (1..=first).rev().for_each(|n| add(0.5_f64.powi(n + 1)));
            add(0.5);
            (1..=last).for_each(|n| add(1. - 0.5_f64.powi(n + 1)));
            add(1.);
            return;
        }
        (1..=first).rev().for_each(|n| add(step * 0.5_f64.powi(n)));
        for index in 1..count {
            add(index as f64 / count as f64);
        }
        (1..=last).for_each(|n| add(1. - step * 0.5_f64.powi(n)));
        add(1.);
    }

    fn add_segment(&mut self, from: Point<f64>, to: Point<f64>) {
        self.remaining = self.remaining.saturating_sub(1);
        if self.is_covered || self.is_hidden(&[from, to]) {
            return;
        }
        let Some([from, to]) = self.shortened(from, to) else {
            return;
        };
        if self.covers_everything(from, to) {
            self.is_covered = true;
            self.segments.clear();
        }
        self.segments.push([from, to].into());
    }

    /// The part of a segment that is nearby.
    fn shortened(&self, from: Point<f64>, to: Point<f64>) -> Option<[Point<f64>; 2]> {
        let Box2D { min, max } = self.nearby;
        let is_nearby =
            |p: Point<f64>| p.x >= min.x && p.x <= max.x && p.y >= min.y && p.y <= max.y;
        if is_nearby(from) && is_nearby(to) {
            return Some([from, to]);
        }
        let along = to - from;
        let (mut start, mut end) = (0_f64, 1_f64);
        for (from, along, min, max) in [
            (from.x, along.x, min.x, max.x),
            (from.y, along.y, min.y, max.y),
        ] {
            // Otherwise, it's between them all the way, because it isn't hidden.
            if along != 0. {
                let (first, second) = ((min - from) / along, (max - from) / along);
                start = start.max(first.min(second));
                end = end.min(first.max(second));
            }
        }
        // The ends stay the same if they are nearby, so that they still meet other segments.
        let at = |t: f64| if t == 1. { to } else { from + along * t };
        (start <= end).then(|| [at(start), at(end)])
    }

    /// Whether the box around the points is too far away for anything in it to cover a pixel.
    fn is_hidden(&self, points: &[Point<f64>]) -> bool {
        let Box2D { min, max } = self.visible;
        let gap = |length: fn(&Point<f64>) -> f64, min: f64, max: f64| {
            let lengths = || points.iter().map(length);
            let before = min - lengths().fold(f64::NEG_INFINITY, f64::max);
            let after = lengths().fold(f64::INFINITY, f64::min) - max;
            before.max(after).max(0.)
        };
        let (x, y) = (gap(|p| p.x, min.x, max.x), gap(|p| p.y, min.y, max.y));
        x * x + y * y > self.reach * self.reach
    }

    pub(super) fn covers_everything(&self, from: Point<f64>, to: Point<f64>) -> bool {
        let Some(distance) = self.covering_distance else {
            return false;
        };
        let along = to - from;
        let length_squared = along.x * along.x + along.y * along.y;
        let Box2D { min, max } = self.visible;
        // What is within a distance of a segment is convex, so checking the corners is enough.
        [
            point(min.x, min.y),
            point(max.x, min.y),
            point(min.x, max.y),
            point(max.x, max.y),
        ]
        .into_iter()
        .all(|corner| {
            let offset = corner - from;
            let t = if length_squared > 0. {
                (offset.x * along.x + offset.y * along.y) / length_squared
            } else {
                0.
            };
            let offset = offset - along * t.clamp(0., 1.);
            offset.x * offset.x + offset.y * offset.y <= distance * distance
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::{
        Background, ContentMask, PaintedPath, PathBuilder, PathStyle, Pixels, ScaledPixels, Scene,
        StrokeOptions, black,
        path::{EVERYWHERE, Outline, PathShape},
        px, size,
    };
    use lyon_path::{LineCap, LineJoin};

    fn round(width: f32) -> StrokeOptions {
        StrokeOptions {
            line_width: width,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Default::default()
        }
    }

    fn at(x: f32, y: f32) -> Point<Pixels> {
        point(px(x), px(y))
    }

    pub(in crate::path) type Draw = fn(&mut PathBuilder);

    /// Lines with everything a stroke can have, within 100 by 100 pixels.
    pub(in crate::path) const LINES: [(&str, Draw); 9] = [
        ("polyline", |path| {
            path.move_to(at(20., 20.));
            path.line_to(at(80., 30.));
            path.line_to(at(25., 45.));
            path.line_to(at(25., 80.));
        }),
        ("dense", |path| {
            path.move_to(at(20., 50.));
            for step in 1..=200 {
                let t = step as f32 / 200.;
                path.line_to(at(20. + 60. * t, 50. + 25. * (t * 11.).sin()));
            }
        }),
        ("back over itself", |path| {
            path.move_to(at(20., 50.));
            path.line_to(at(80., 50.));
            path.line_to(at(30., 50.));
            path.line_to(at(50., 20.));
            path.line_to(at(50., 80.));
        }),
        ("quadratic", |path| {
            path.move_to(at(20., 80.));
            path.curve_to(at(80., 80.), at(50., -20.));
        }),
        ("cubic", |path| {
            path.move_to(at(20., 50.));
            path.cubic_bezier_to(at(80., 50.), at(90., -10.), at(10., 110.));
        }),
        ("closed", |path| {
            path.move_to(at(30., 30.));
            path.line_to(at(70., 35.));
            path.line_to(at(50., 75.));
            path.close();
        }),
        ("dots", |path| {
            path.move_to(at(30., 30.));
            path.line_to(at(30., 30.));
            path.move_to(at(70., 70.));
            path.line_to(at(70., 70.));
            path.close();
        }),
        ("only moved to", |path| {
            path.move_to(at(30., 30.));
            path.move_to(at(70., 70.));
        }),
        ("several", |path| {
            path.move_to(at(20., 20.));
            path.line_to(at(40., 80.));
            path.close();
            path.line_to(at(60., 20.));
            path.move_to(at(80., 20.));
            path.line_to(at(80., 80.));
        }),
    ];

    pub(in crate::path) fn build(
        draw: Draw,
        options: StrokeOptions,
        dashes: &[Pixels],
    ) -> PathBuilder {
        let mut path = PathBuilder::default().with_style(PathStyle::Stroke(options));
        if !dashes.is_empty() {
            path = path.dash_array(dashes);
        }
        draw(&mut path);
        path
    }

    fn flatten(curve: &CenterCurve, scale: f32, visible: Bounds<f32>) -> Vec<PathCurve> {
        let mut segments = Vec::new();
        Flattener::new(scale, visible, 0., &mut segments).add(curve);
        segments
    }

    /// The outline that the stroke has according to tiny-skia.
    fn stroke_outline(
        line: Option<tiny_skia_path::Path>,
        options: &StrokeOptions,
    ) -> Vec<PathCurve> {
        let outline = line.and_then(|line| {
            line.stroke(
                &tiny_skia_path::Stroke {
                    width: options.line_width,
                    miter_limit: options.miter_limit,
                    line_cap: match options.line_cap {
                        LineCap::Butt => tiny_skia_path::LineCap::Butt,
                        LineCap::Square => tiny_skia_path::LineCap::Square,
                        LineCap::Round => tiny_skia_path::LineCap::Round,
                    },
                    line_join: match options.line_join {
                        LineJoin::Miter => tiny_skia_path::LineJoin::Miter,
                        LineJoin::MiterClip => tiny_skia_path::LineJoin::MiterClip,
                        LineJoin::Round => tiny_skia_path::LineJoin::Round,
                        LineJoin::Bevel => tiny_skia_path::LineJoin::Bevel,
                    },
                    dash: None,
                },
                super::super::STROKE_RESOLUTION_SCALE,
            )
        });
        let Some(outline) = outline else {
            return Vec::new();
        };

        let mut output = Outline::default();
        let at = |p: tiny_skia_path::Point| point(p.x, p.y);
        for segment in outline.segments() {
            match segment {
                tiny_skia_path::PathSegment::MoveTo(p) => output.move_to(at(p)),
                tiny_skia_path::PathSegment::LineTo(p) => output.line_to(at(p)),
                tiny_skia_path::PathSegment::QuadTo(ctrl, p) => output.curve_to(at(p), at(ctrl)),
                tiny_skia_path::PathSegment::CubicTo(ctrl1, ctrl2, p) => {
                    output.cubic_to(at(p), at(ctrl1), at(ctrl2))
                }
                tiny_skia_path::PathSegment::Close => output.close(),
            }
        }
        output.into_curves().unwrap()
    }

    /// Whether the outline of a stroke contains a position.
    pub(in crate::path) fn outline(
        draw: Draw,
        options: &StrokeOptions,
        dashes: &[Pixels],
    ) -> impl Fn(Point<f32>) -> bool + use<> {
        // Larger outlines are more precise.
        const SCALE: f32 = 16.;
        let path = build(draw, *options, dashes).raw.build();
        let line = PathBuilder::dashed_line(&path, dashes);
        let line = line
            .and_then(|line| line.transform(tiny_skia_path::Transform::from_scale(SCALE, SCALE)));
        let options = StrokeOptions {
            line_width: options.line_width * SCALE,
            ..*options
        };
        let curves = stroke_outline(line, &options);
        move |position| {
            let position = position * SCALE;
            let winding: f32 = curves
                .iter()
                .filter(|curve| curve.p0.y <= position.y && position.y < curve.p1.y)
                .filter(|curve| {
                    // The curves are monotone, so bisecting finds where they cross.
                    let (mut low, mut high) = (0., 1.);
                    for _ in 0..24 {
                        let t = (low + high) / 2.;
                        if (curve.a.y * t + curve.b.y) * t + curve.p0.y < position.y {
                            low = t;
                        } else {
                            high = t;
                        }
                    }
                    (curve.a.x * low + curve.b.x) * low + curve.p0.x < position.x
                })
                .map(|curve| curve.sign)
                .sum();
            winding != 0.
        }
    }

    /// Like the shader function with the same name.
    fn pixel_before_edge(position: f32, normal: Point<f32>) -> f32 {
        let (larger, smaller) = (normal.x.max(normal.y), normal.x.min(normal.y));
        let reach = (larger + smaller) / 2. - position.abs();
        let part = if reach >= smaller {
            (reach - smaller / 2.) / larger
        } else if reach > 0. {
            reach * reach / (2. * larger * smaller)
        } else {
            0.
        };
        if position > 0. { 1. - part } else { part }
    }

    fn dot(a: Point<f32>, b: Point<f32>) -> f32 {
        a.x * b.x + a.y * b.y
    }

    /// Like the shader function with the same name.
    fn pixel_in_strip(position: f32, radius: f32, normal: Point<f32>) -> f32 {
        pixel_before_edge(position + radius, normal) - pixel_before_edge(position - radius, normal)
    }

    /// Like the shader function with the same name.
    fn line_ends(
        segments: &[PathCurve],
        nearest: &PathCurve,
        direction: Point<f32>,
        side: f32,
        radius: f32,
        center: Point<f32>,
    ) -> (f32, f32) {
        const TOLERANCE: f32 = 0.004;
        let ends = [nearest.p0, nearest.p1].map(|end| dot(end - center, direction));
        let mut all_ends = ends;
        let (mut continues_before, mut continues_after) = (false, false);
        for segment in segments {
            let start = segment.p0 - center;
            let to_end = segment.p1 - center - start;
            let along = dot(to_end, direction);
            if along.abs() <= 0.5 * to_end.x.hypot(to_end.y) {
                continue;
            }
            let first = dot(start, direction);
            let beside = start + to_end * (-first / along).clamp(0., 1.);
            if (dot(beside, point(-direction.y, direction.x)) - side).abs() > radius {
                continue;
            }
            let (before, after) = (first.min(first + along), first.max(first + along));
            all_ends = [all_ends[0].min(before), all_ends[1].max(after)];
            continues_before |= before < ends[0] - TOLERANCE && after >= ends[0] - TOLERANCE;
            continues_after |= after > ends[1] + TOLERANCE && before <= ends[1] + TOLERANCE;
        }
        (
            if continues_before {
                all_ends[0]
            } else {
                ends[0]
            },
            if continues_after {
                all_ends[1]
            } else {
                ends[1]
            },
        )
    }

    /// Like the shader function with the same name.
    fn stroke_coverage(segments: &[PathCurve], radius: f32, center: Point<f32>) -> f32 {
        const PIXEL_REACH: f32 = 0.7072;
        let reaches_pixel = |s: &&PathCurve| s.p0.x.min(s.p1.x) - radius < center.x + PIXEL_REACH;
        let offsets = || {
            segments.iter().take_while(reaches_pixel).map(|segment| {
                let offset = segment.nearest_offset(center);
                (offset.x.hypot(offset.y), offset, segment)
            })
        };
        let Some((mut distance, to_nearest, nearest)) =
            offsets().min_by(|(a, ..), (b, ..)| a.total_cmp(b))
        else {
            return 0.;
        };
        if distance >= radius + PIXEL_REACH {
            return 0.;
        }
        if distance <= radius - PIXEL_REACH {
            return 1.;
        }
        let nearest_length = nearest.b.x.hypot(nearest.b.y);
        let is_dot = nearest_length == 0.;
        let nearest_direction = if is_dot {
            point(0., 1.)
        } else {
            nearest.b / nearest_length
        };
        let mut normal = point(nearest_direction.y, -nearest_direction.x);
        let (start, end) = if radius < PIXEL_REACH {
            let segments = &segments[..offsets().count()];
            let side = dot(to_nearest, normal);
            line_ends(segments, nearest, nearest_direction, side, radius, center)
        } else {
            (-1e20, 1e20)
        };
        if distance > 0.01 && start <= 0. && end >= 0. {
            normal = to_nearest / distance;
        } else {
            distance = dot(to_nearest, normal);
            if distance < 0. {
                normal = normal * -1.;
            }
            distance = distance.abs();
        }
        let mut farthest = distance;
        let (mut opposite, mut farthest_opposite) = (1e20_f32, 0_f32);
        let extent = normal.map(f32::abs);
        let before = |position| pixel_before_edge(position, extent);
        let bits_before = |position| (1_u32 << (before(position) * 30. + 0.5) as u32) - 1;
        let (mut part_count, mut covered) = (0, 0_u32);
        let (mut across_coverage, mut across_ends) = (0_f32, (1_f32, 0_f32));
        for (distance, offset, segment) in offsets() {
            let along_normal = offset.x * normal.x + offset.y * normal.y;
            if distance >= radius + PIXEL_REACH {
                continue;
            }
            if along_normal > 0.5 * distance {
                farthest = farthest.max(along_normal);
            } else if along_normal < -0.5 * distance {
                opposite = opposite.min(distance);
                farthest_opposite = farthest_opposite.max(-along_normal);
            }
            let (to_start, to_end) = (center - segment.p0, center - segment.p1);
            let direction = to_start - to_end;
            let length = direction.x.hypot(direction.y);
            let across = dot(direction, normal);
            if across.abs() > 0.866 * length {
                let direction = direction / length.copysign(across);
                let extent = direction.map(f32::abs);
                let from_start = pixel_before_edge(-dot(to_start, direction), extent);
                let from_end = pixel_before_edge(-dot(to_end, direction), extent);
                if from_start != from_end {
                    let position = dot(to_start, point(direction.y, -direction.x));
                    across_coverage = across_coverage.max(pixel_in_strip(position, radius, extent));
                    across_ends = (
                        across_ends.0.min(from_start).min(from_end),
                        across_ends.1.max(from_start).max(from_end),
                    );
                }
            }
            if radius < PIXEL_REACH {
                let tangent = point(-normal.y, normal.x);
                let (start, end) = (dot(to_start, tangent), dot(to_end, tangent));
                if (start <= 0.) != (end <= 0.) && (start - end).abs() > 0.5 * length {
                    let crossing = to_start + (to_end - to_start) * (start / (start - end));
                    let position = dot(crossing, normal);
                    let bits = bits_before(position + radius) & !bits_before(position - radius);
                    part_count += u32::from(bits & !covered != 0);
                    covered |= bits;
                }
            }
        }
        farthest_opposite = farthest_opposite.max(opposite);
        let gap = |from: f32, to: f32| (before(to - radius) - before(from + radius)).max(0.);
        let mut coverage = before(farthest + radius)
            - before(-farthest_opposite - radius)
            - gap(distance, farthest)
            - gap(-opposite, distance)
            - gap(-farthest_opposite, -opposite);
        let cap = radius * if is_dot { 0.886 } else { 0.785 };
        let end_extent = nearest_direction.map(f32::abs);
        let length_share =
            pixel_before_edge(end + cap, end_extent) - pixel_before_edge(start - cap, end_extent);
        if length_share < 1. {
            let own_radius = if is_dot { cap } else { radius };
            let shortened = length_share * pixel_in_strip(distance, own_radius, extent);
            coverage += shortened - pixel_in_strip(distance, radius, extent);
        }
        if part_count > 2 {
            coverage = coverage.max(covered.count_ones() as f32 / 30.);
        }
        across_coverage *= (across_ends.1 - across_ends.0).max(0.);
        coverage + across_coverage * (1. - coverage)
    }

    /// The coverage that the shader computes for a pixel, in every tile that has it.
    fn coverages(path: &crate::Path, scale: f32, center: Point<f32>) -> Vec<f32> {
        coverages_within(path, scale, center, EVERYWHERE)
    }

    fn coverages_within(
        path: &crate::Path,
        scale: f32,
        center: Point<f32>,
        visible: Bounds<ScaledPixels>,
    ) -> Vec<f32> {
        let tiles = path.bin(scale, visible);
        let radius = path.stroke_radius() * scale;
        tiles
            .tiles()
            .iter()
            .filter(|tile| {
                tile.top_left.x <= center.x
                    && tile.top_left.y <= center.y
                    && center.x < tile.bottom_right.x
                    && center.y < tile.bottom_right.y
            })
            .map(|tile| {
                if tile.curve_count == 0 {
                    return if tile.backdrop != 0 { 1. } else { 0. };
                }
                let start = tile.curve_start as usize;
                stroke_coverage(
                    &tiles.curves()[start..start + tile.curve_count as usize],
                    radius,
                    center,
                )
            })
            .collect()
    }

    #[test]
    fn round_strokes_cover_what_their_outlines_do() {
        let dashes = [px(9.), px(14.)];
        for (name, draw) in LINES {
            for (width, dashes) in [(3., &[][..]), (14., &[]), (45., &[]), (6., &dashes)] {
                let path = build(draw, round(width), dashes).build().unwrap();
                assert!(matches!(path.shape, PathShape::Stroke { .. }));
                let covers = outline(draw, &round(width), dashes);
                for scale in [0.5, 1.25, 4.] {
                    // Beyond the pixel's corners by as much as the outline can be off.
                    let reach = 0.75 + 0.2 * scale;
                    let mut covered = 0;
                    for index in 0..1500 {
                        // Spread out evenly, at centers of pixels.
                        let x = (index as f32 * 0.618_034).fract() * 140. - 20.;
                        let y = (index as f32 * 0.414_214).fract() * 140. - 20.;
                        let center = point(x * scale, y * scale).map(|c| c.floor() + 0.5);
                        let near = [
                            (reach, 0.),
                            (-reach, 0.),
                            (0., reach),
                            (0., -reach),
                            (0., 0.),
                        ]
                        .map(|(x, y)| covers(point(center.x + x, center.y + y) / scale));
                        let coverages = coverages(&path, scale, center);
                        assert!(coverages.len() <= 1, "{name} has overlapping tiles");
                        let coverage = coverages.into_iter().sum::<f32>();
                        let what = || format!("{name}, {width} wide, {scale}x, {center:?}");
                        if near.iter().all(|&is_covered| is_covered) {
                            covered += 1;
                            // The edges are only approximate where parts of the line meet.
                            assert!(coverage >= 0.5, "{coverage} for {}", what());
                        } else if near.iter().all(|&is_covered| !is_covered) {
                            assert!(coverage < 0.05, "{coverage} for {}", what());
                        }
                    }
                    let is_empty = name == "only moved to";
                    let is_thin = width * scale < 10. || name == "dots";
                    assert!(covered > 0 || is_empty || is_thin, "{name} covers nothing");
                }
            }
        }
    }

    #[test]
    fn curves_are_smooth_at_any_scale() {
        let cubic = CenterCurve::Cubic {
            from: point(20., 50.),
            ctrl1: point(90., -10.),
            ctrl2: point(10., 110.),
            to: point(80., 50.),
        };
        let quadratic = CenterCurve::Quadratic {
            from: point(20., 80.),
            ctrl: point(50., -20.),
            to: point(80., 80.),
        };
        // Along these, more of the bend goes sideways than relative to the line between their ends.
        let [skewed, hairpin] = [
            (point(30., 60.), point(130., 50.)),
            (point(80., 70.), point(60., 50.)),
        ]
        .map(|(ctrl, to)| CenterCurve::Quadratic {
            from: point(20., 50.),
            ctrl,
            to,
        });
        for curve in [cubic, quadratic, skewed, hairpin] {
            for scale in [0.1, 1., 16., 128.] {
                let segments = flatten(&curve, scale, EVERYWHERE.map(|length| length.0));
                for step in 0..=999 {
                    let t = step as f32 / 999.;
                    let u = 1. - t;
                    let exact = match curve {
                        CenterCurve::Line { from, to } => from * u + to * t,
                        CenterCurve::Quadratic { from, ctrl, to } => {
                            from * (u * u) + ctrl * (2. * u * t) + to * (t * t)
                        }
                        CenterCurve::Cubic {
                            from,
                            ctrl1,
                            ctrl2,
                            to,
                        } => {
                            from * (u * u * u)
                                + ctrl1 * (3. * u * u * t)
                                + ctrl2 * (3. * u * t * t)
                                + to * (t * t * t)
                        }
                    };
                    let distances = segments
                        .iter()
                        .map(|segment| segment.distance_squared(exact * scale));
                    let distance = distances.fold(f32::INFINITY, f32::min).sqrt();
                    assert!(
                        f64::from(distance) < FLATNESS * 1.1,
                        "{distance} away at {scale}x"
                    );
                }
            }
        }
    }

    /// Lines used to flicker as they moved, because they were lighter between pixels than on them.
    #[test]
    fn thin_strokes_cover_the_same_area_wherever_they_are() {
        for (dx, dy) in [(1., 0.), (0., 1.), (1., 1.), (1., -1.), (3., 1.), (-1., 7.)] {
            for width in [0.25, 1., 3.] {
                for step in 0..16 {
                    let offset = step as f32 / 16.;
                    let (x, y) = (50. + offset, 50. - 0.3 * offset);
                    let mut path =
                        PathBuilder::default().with_style(PathStyle::Stroke(round(width)));
                    path.move_to(at(x - 40. * dx, y - 40. * dy));
                    path.line_to(at(x + 40. * dx, y + 40. * dy));
                    let path = path.build().unwrap();
                    // The pixels of a few whole rows or columns, whichever the line crosses.
                    let area = |across: usize| {
                        (20..80)
                            .map(|along| {
                                let [along, across] = [along, across].map(|c| c as f32 + 0.5);
                                let center = if dx.abs() > dy.abs() {
                                    point(across, along)
                                } else {
                                    point(along, across)
                                };
                                coverages(&path, 1., center).into_iter().sum::<f32>()
                            })
                            .sum::<f32>()
                    };
                    let expected = width * dx.hypot(dy) / dx.abs().max(dy.abs());
                    for across in 48..52 {
                        let area = area(across);
                        assert!(
                            (area - expected).abs() < 0.01,
                            "{area} instead of {expected} for ({dx}, {dy}), {width} wide, moved by {offset}"
                        );
                    }
                }
            }
        }
    }

    /// As when shading an area by going back and forth.
    #[test]
    fn parallel_parts_of_a_stroke_cover_pixels_together() {
        for (dx, dy) in [(1., 0.), (0., 1.), (1., 1.), (3., -1.)] {
            let length = f32::hypot(dx, dy);
            let (along_x, along_y) = (dx / length * 40., dy / length * 40.);
            for spacing in [3.75, 4., 4.5] {
                for step in 0..8 {
                    let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(4.)));
                    for line in -4..=4 {
                        let across = line as f32 * spacing + step as f32 / 8.;
                        let (x, y) = (50. - dy / length * across, 50. + dx / length * across);
                        path.move_to(at(x - along_x, y - along_y));
                        path.line_to(at(x + along_x, y + along_y));
                    }
                    let path = path.build().unwrap();
                    let mut total = 0.;
                    for index in 0..400 {
                        let center = point(40.5 + (index % 20) as f32, 40.5 + (index / 20) as f32);
                        let coverage = coverages(&path, 1., center).into_iter().sum::<f32>();
                        total += coverage;
                        if spacing <= 4. {
                            assert!(
                                (coverage - 1.).abs() < 1e-3,
                                "{coverage} at {center:?}, {spacing} apart, along ({dx}, {dy})"
                            );
                        }
                    }
                    let expected = (4. / spacing).min(1.);
                    assert!(
                        (total / 400. - expected).abs() < 0.02,
                        "{total} for {spacing}"
                    );
                }
            }
        }
    }

    /// As when shading an area while zoomed far out.
    #[test]
    fn thin_parallel_parts_of_a_stroke_cover_pixels_together() {
        for (dx, dy) in [(1., 0.), (1., 1.)] {
            let length = f32::hypot(dx, dy);
            for width in [0.25, 0.5, 0.8] {
                for step in 0..16 {
                    let mut path =
                        PathBuilder::default().with_style(PathStyle::Stroke(round(width)));
                    // Two that touch each other.
                    for line in 0..2 {
                        let across = step as f32 / 16. + line as f32 * width;
                        let (x, y) = (50. - dy / length * across, 50. + dx / length * across);
                        path.move_to(at(x - dx * 40., y - dy * 40.));
                        path.line_to(at(x + dx * 40., y + dy * 40.));
                    }
                    let path = path.build().unwrap();
                    let column = (40..60)
                        .map(|y| coverages(&path, 1., point(50.5, y as f32 + 0.5)))
                        .map(|coverages| coverages.into_iter().sum::<f32>())
                        .sum::<f32>();
                    let expected = 2. * width * length;
                    assert!(
                        (column - expected).abs() < 0.01,
                        "{column} instead of {expected} for ({dx}, {dy}), {width} wide, {step}"
                    );
                }
            }
        }
    }

    /// As when a page of handwriting or shading is zoomed out to see everything around it.
    #[test]
    fn many_parts_of_a_stroke_in_a_pixel_all_count() {
        for (dx, dy) in [(1., 0.), (0.8, 0.6)] {
            for (width, gap) in [(0.125, 0.1875), (0.2, 0.15)] {
                let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(width)));
                let mut across = -20.;
                while across < 20. {
                    let (x, y) = (50. - dy * across, 50. + dx * across);
                    path.move_to(at(x - dx * 40., y - dy * 40.));
                    // Segments of the same part count once.
                    path.line_to(at(x + dx * 0.3, y + dy * 0.3));
                    path.line_to(at(x + dx * 40., y + dy * 40.));
                    across += width + gap;
                }
                let path = path.build().unwrap();
                let pixels =
                    (0..256).map(|i| point(42.5 + (i % 16) as f32, 42.5 + (i / 16) as f32));
                let sum: f32 = pixels.flat_map(|pixel| coverages(&path, 1., pixel)).sum();
                let (mean, expected) = (sum / 256., width / (width + gap));
                assert!(
                    (mean - expected).abs() < 0.03,
                    "{mean} instead of {expected} for ({dx}, {dy}), {width} wide, {gap} apart"
                );
            }
        }
    }

    #[test]
    fn splitting_a_line_does_not_change_it() {
        let drawn = |points: &[f32]| {
            let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(0.125)));
            path.move_to(at(20., 50.625));
            path.line_to(at(80., 50.625));
            path.move_to(at(20., 50.3125));
            for x in points {
                path.line_to(at(*x, 50.3125));
            }
            coverages(&path.build().unwrap(), 1., point(50.5, 50.5))
        };
        assert_eq!(drawn(&[80.]), [0.25]);
        for x in [50.125, 50.5, 50.78125] {
            assert_eq!(drawn(&[x, 80.]), [0.25], "split at {x}");
        }
    }

    #[test]
    fn splitting_a_line_at_a_crossing_does_not_change_it() {
        for width in [0.5, 1.] {
            let drawn = |split: bool| {
                let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(width)));
                path.move_to(at(20., 50.5));
                path.line_to(at(80., 50.5));
                path.move_to(at(50.625, 20.));
                if split {
                    path.line_to(at(50.625, 50.5));
                }
                path.line_to(at(50.625, 80.));
                coverages(&path.build().unwrap(), 1., point(50.5, 50.5))
            };
            assert_eq!(drawn(true), drawn(false));
        }
    }

    #[test]
    fn crossings_are_filled() {
        for (dx, dy) in [(1., 0.), (0.8, 0.6)] {
            for width in [0.125, 0.5, 1., 3.] {
                let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(width)));
                let center = |along: f32| at(50.3 + dx * along, 50.4 + dy * along);
                path.move_to(center(-20.));
                path.line_to(center(20.));
                let center = |along: f32| at(50.3 - dy * along, 50.4 + dx * along);
                path.move_to(center(-20.));
                path.line_to(center(20.));
                let path = path.build().unwrap();
                let pixels = (0..64).map(|i| point(46.5 + (i % 8) as f32, 46.5 + (i / 8) as f32));
                let sum: f32 = pixels.flat_map(|pixel| coverages(&path, 1., pixel)).sum();
                // Without what both cover, the square spans about 8 pixels of each.
                let mut alone = 0.;
                for y in 0..8 * 32 {
                    for x in 0..8 * 32 {
                        let p = (
                            46. + (x as f32 + 0.5) / 32. - 50.3,
                            46. + (y as f32 + 0.5) / 32. - 50.4,
                        );
                        let (along, across) = (p.0 * dx + p.1 * dy, p.1 * dx - p.0 * dy);
                        if along.abs().min(across.abs()) < width / 2. {
                            alone += 1. / 1024.;
                        }
                    }
                }
                assert!(
                    (sum - alone).abs() < 0.03 * alone,
                    "{sum} instead of {alone} for ({dx}, {dy}), {width} wide"
                );
            }
        }
    }

    #[test]
    fn huge_curves_stay_in_place() {
        let cubic = CenterCurve::Cubic {
            from: point(-786432., 3145728.),
            ctrl1: point(-262144., -1048576.),
            ctrl2: point(262144., -1048576.),
            to: point(786432., 3145728.),
        };
        let quadratic = CenterCurve::Quadratic {
            from: point(-1e6, 1e6),
            ctrl: point(0., -1e6),
            to: point(1e6, 1e6),
        };
        let visible = Bounds {
            origin: Point::default(),
            size: size(1920., 1080.),
        };
        // Both are parabolas.
        for (curve, bend) in [(cubic, 4. / 786432.), (quadratic, 1e-6)] {
            for scale in [1., 8., 1000.] {
                let segments = flatten(&curve, scale, visible);
                assert!(segments.len() < 5000, "{} segments", segments.len());
                for x in 0..192 {
                    let x = f64::from(x * 10) + 0.3;
                    let y = bend * x * x / f64::from(scale);
                    if y > 1080. {
                        break;
                    }
                    let position = point(x as f32, y as f32);
                    let distances = segments.iter().map(|s| s.distance_squared(position).sqrt());
                    let distance = distances.fold(f32::INFINITY, f32::min);
                    assert!(distance < 0.2, "{distance} at {position:?}, {scale}x");
                }
            }
        }
    }

    /// Halving it doesn't make the halves need fewer segments, because of rounding.
    #[test]
    fn curves_too_large_to_split_are_cut_short() {
        let far = 2_f32.powi(80);
        let curve = CenterCurve::Cubic {
            from: point(far, 0.),
            ctrl1: point(far, 1.),
            ctrl2: point(far, -1.),
            to: point(2. * far, 0.),
        };
        for visible in [
            Bounds {
                origin: point(-2. * far, -10.),
                size: size(4. * far, 20.),
            },
            EVERYWHERE.map(|length| length.0),
        ] {
            let segments = flatten(&curve, 1., visible);
            assert!(segments.len() < 2 * MAX_SEGMENTS, "{}", segments.len());
        }
    }

    const WINDOW: Bounds<ScaledPixels> = Bounds {
        origin: Point {
            x: ScaledPixels(0.),
            y: ScaledPixels(0.),
        },
        size: crate::Size {
            width: ScaledPixels(1920.),
            height: ScaledPixels(1080.),
        },
    };

    /// Large drawings would need gigabytes for them.
    #[test]
    fn hidden_parts_are_left_out() {
        let draw: Draw = |path| {
            path.move_to(at(20000., 20000.));
            for _ in 0..1000 {
                path.cubic_bezier_to(at(20100., 20000.), at(20000., 1e5), at(20100., 1e5));
                path.line_to(at(20000., 20000.));
            }
        };
        let path = build(draw, round(2.), &[]).build().unwrap();
        let tiles = path.bin(1., WINDOW);
        assert_eq!((tiles.tiles().len(), tiles.curves().len()), (0, 0));

        // Diagonally across from the window, so that the box around everything the stroke covers
        // reaches into it.
        let (radius, corner) = (1e6, 8e5);
        let draw: Draw = |path| {
            path.move_to(at(8e5, 8e5));
            for _ in 0..1000 {
                path.cubic_bezier_to(at(9.9e5, 8e5), at(8e5, 9.9e5), at(9.9e5, 9.9e5));
                path.line_to(at(8e5, 8e5));
            }
        };
        let path = build(draw, round(2. * radius), &[]).build().unwrap();
        assert!(radius < f32::hypot(corner - 1920., corner - 1080.));
        assert!(path.bin(1., WINDOW).curves().is_empty());

        // A spiral around the window, and one line through it.
        let draw: Draw = |path| {
            path.move_to(at(-100., 500.));
            path.line_to(at(3000., 500.));
            for step in 0..10000 {
                let angle = step as f32 / 100.;
                path.line_to(at(960. + 3000. * angle.cos(), 540. + 3000. * angle.sin()));
            }
        };
        let path = build(draw, round(2.), &[]).build().unwrap();
        let visible = path.bin(1., WINDOW);
        assert!(visible.curves().len() < 500, "{}", visible.curves().len());
        // The same as without leaving anything out, for gradients.
        assert_eq!(visible.bounds(), path.bin(1., EVERYWHERE).bounds());
        for x in 0..20 {
            for y in 495..505 {
                let center = point(x as f32 * 100. + 0.5, y as f32 + 0.5);
                let expected = coverages(&path, 1., center);
                assert_eq!(
                    coverages_within(&path, 1., center, WINDOW),
                    expected,
                    "{center:?}"
                );
            }
        }
    }

    #[test]
    fn visible_pixels_do_not_depend_on_what_is_hidden() {
        for (name, draw) in LINES {
            for (width, scale) in [(0.5, 1.), (4., 3.), (60., 2.), (30., 50.)] {
                let path = build(draw, round(width), &[]).build().unwrap();
                // Around a part of the line, but not aligned to pixels.
                let Some(focus) = path
                    .bin(scale, EVERYWHERE)
                    .curves()
                    .first()
                    .map(|curve| curve.p1)
                else {
                    continue;
                };
                let visible = Bounds::new(
                    focus.map(|length| ScaledPixels(length - 20.3)),
                    size(ScaledPixels(50.6), ScaledPixels(37.9)),
                );
                for index in 0..200 {
                    let x = visible.left().0 + 0.51 + (index as f32 * 0.618_034).fract() * 49.;
                    let y = visible.top().0 + 0.51 + (index as f32 * 0.414_214).fract() * 36.;
                    let center = point(x.floor() + 0.5, y.floor() + 0.5);
                    let [expected, actual] = [EVERYWHERE, visible].map(|visible| {
                        let coverages = coverages_within(&path, scale, center, visible);
                        coverages.into_iter().sum::<f32>()
                    });
                    assert!(
                        (actual - expected).abs() < 0.01,
                        "{actual}, not {expected}: {name}, {width} wide at {scale}, {center:?}"
                    );
                }
            }
        }
    }

    /// Only the window is divided into cells, not everything around it that the stroke covers too.
    #[test]
    fn edges_of_wide_strokes_need_little_memory() {
        let radius = 1e4;
        let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(2. * radius)));
        // The edges of these arcs are close together, and halfway up the window.
        for arc in 0..10 {
            for step in 0..=1000 {
                let angle = (step as f32 / 1000. - 0.5) * 0.2;
                let distance = radius + arc as f32 * 0.1;
                let to = at(960. + distance * angle.sin(), 540. + distance * angle.cos());
                if step == 0 {
                    path.move_to(to);
                } else {
                    path.line_to(to);
                }
            }
        }
        let path = path.build().unwrap();
        let count = path.bin(1., WINDOW).curves().len();
        assert!((1..=20_000).contains(&count), "{count}");
        let coverage = |y| coverages_within(&path, 1., point(960.5, y), WINDOW);
        assert_eq!(coverage(530.5).into_iter().sum::<f32>(), 0.);
        assert_eq!(coverage(550.5), [1.]);
    }

    /// Where a curve only gets faster or slower, it's still straight.
    #[test]
    fn straight_parts_of_curves_need_few_segments() {
        let everywhere = EVERYWHERE.map(|length| length.0);
        let ends = (point(10., 10.), point(110., 60.));
        for (ctrl, most) in [(point(12., 11.), 1), (point(12., 11.1), 8)] {
            let curve = CenterCurve::Quadratic {
                from: ends.0,
                ctrl,
                to: ends.1,
            };
            let count = flatten(&curve, 2., everywhere).len();
            assert!(count <= most, "{count} segments for {ctrl:?}");
        }
    }

    /// One segment is enough if it covers all that is visible.
    #[test]
    fn covered_windows_need_one_segment() {
        let draw: Draw = |path| {
            path.move_to(at(-1200., 540.));
            for _ in 0..20 {
                path.cubic_bezier_to(at(3000., 540.), at(960., 1e4), at(960., -1e4));
                path.line_to(at(-1200., 540.));
            }
        };
        let count = |width| {
            let path = build(draw, round(width), &[]).build().unwrap();
            for x in [0.5, 960.5, 1919.5] {
                for y in [0.5, 540.5, 1079.5] {
                    let coverages = coverages_within(&path, 1., point(x, y), WINDOW);
                    assert_eq!(coverages.into_iter().sum::<f32>(), 1., "{width} wide");
                }
            }
            let PathShape::Stroke { line, .. } = &path.shape else {
                unreachable!()
            };
            let mut segments = Vec::<PathCurve>::new();
            let visible = WINDOW.map(|length| length.0);
            let mut flattener = Flattener::new(1., visible, width / 2., &mut segments);
            for curve in line.iter() {
                flattener.add(curve);
            }
            segments.len()
        };
        // Half of the window's diagonal is 1101.5.
        assert!(count(2202.) > 100);
        assert_eq!(count(2220.), 1);
        assert_eq!(count(1e6), 1);
    }

    /// Whether a wide stroke reaches the window only depends on its distance.
    #[test]
    fn edges_of_wide_strokes_are_exact() {
        for radius in [50., 1100., 1200., 20000.] {
            let draw = |path: &mut PathBuilder, distance: f32| {
                // Beyond the corner at (1920, 1080), 3 to the right for every 4 down.
                let end = at(1920. + 0.6 * distance, 1080. + 0.8 * distance);
                path.move_to(end);
                path.line_to(end + at(300., 400.));
            };
            let stroke = |distance| {
                let options = PathStyle::Stroke(round(2. * radius));
                let mut path = PathBuilder::default().with_style(options);
                draw(&mut path, distance);
                path.build().unwrap()
            };
            let corner = point(1919.5, 1079.5);
            let covered = |distance| {
                let coverages = coverages_within(&stroke(distance), 1., corner, WINDOW);
                coverages.into_iter().sum::<f32>()
            };
            // The center of the last pixel is 0.7 farther away than the corner.
            assert_eq!(covered(radius - 1.5), 1., "{radius}");
            assert!((0.2..0.8).contains(&covered(radius - 0.7)), "{radius}");
            assert_eq!(covered(radius + 0.1), 0., "{radius}");
            assert!(stroke(radius + 1.).bin(1., WINDOW).curves().is_empty());
        }
    }

    #[test]
    fn bounds_fit_around_curves() {
        for (name, draw) in LINES {
            let path = build(draw, round(2.), &[]).build().unwrap();
            let bounds = path.bin(2., WINDOW).bounds();
            let segments = path.bin(2., EVERYWHERE);
            let [mut min, mut max] = [f32::INFINITY, f32::NEG_INFINITY].map(|x| point(x, x));
            for end in segments
                .curves()
                .iter()
                .flat_map(|curve| [curve.p0, curve.p1])
            {
                min = point(min.x.min(end.x), min.y.min(end.y));
                max = point(max.x.max(end.x), max.y.max(end.y));
            }
            if segments.curves().is_empty() {
                assert_eq!(bounds, Bounds::default(), "{name}");
                continue;
            }
            let corners = [
                (bounds.left().0, min.x - 2.),
                (bounds.top().0, min.y - 2.),
                (bounds.right().0, max.x + 2.),
                (bounds.bottom().0, max.y + 2.),
            ];
            for (actual, expected) in corners {
                assert!(
                    (actual - expected).abs() < 0.11,
                    "{actual}, not {expected}: {name}"
                );
            }
        }
    }

    /// Their ends are so far away that `f32` can't tell pixels apart in relation to them.
    #[test]
    fn endless_lines_are_as_thin_as_others() {
        for (far, start) in [(28, -1.), (28, 0.), (39, -1.), (39, 0.)] {
            let far = 2_f32.powi(far);
            let (from, to) = ((far * start, far * start), (far, far));
            let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(4.)));
            path.move_to(at(from.0, from.1));
            path.line_to(at(to.0, to.1));
            let path = path.build().unwrap();
            let coverage = |x, y| {
                let coverages = coverages_within(&path, 1., point(x, y), WINDOW);
                coverages.into_iter().sum::<f32>()
            };
            assert_eq!(coverage(50.5, 60.5), 0.);
            assert_eq!(coverage(50.5, 50.5), 1.);
            assert_eq!(coverage(1000.5, 1001.5), 1.);
            // The edge is 2 pixels away, and this one's center is 2.12.
            let edge = coverage(700.5, 703.5);
            assert!((0.3..0.45).contains(&edge), "{edge}");
        }
    }

    #[test]
    fn lines_that_end_at_another_cover_the_same_from_either_side() {
        let drawn = |end: f32| {
            let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(0.5)));
            path.move_to(at(20., 50.5));
            path.line_to(at(80., 50.5));
            path.move_to(at(50.625, 50.5));
            path.line_to(at(50.625, end));
            coverages(&path.build().unwrap(), 1., point(50.5, 50.5))
        };
        assert_eq!(drawn(20.), [0.625]);
        assert_eq!(drawn(80.), [0.625]);
    }

    #[test]
    fn drawing_a_line_again_does_not_change_it() {
        for (width, steps) in [(0.5, 1), (0.5, 40), (1., 1), (1., 40)] {
            let drawn = |times: i32| {
                let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(width)));
                let position = |step: i32| at(20.625 + 30. * step as f32 / steps as f32, 50.5);
                path.move_to(position(0));
                for time in 0..times {
                    for step in 1..=steps {
                        path.line_to(position(if time % 2 == 0 { step } else { steps - step }));
                    }
                }
                let path = path.build().unwrap();
                let pixels = (0..36).map(|x| point(18.5 + x as f32, 50.5));
                pixels
                    .flat_map(|pixel| coverages(&path, 1., pixel))
                    .collect::<Vec<_>>()
            };
            let once = drawn(1);
            for times in [2, 3] {
                for (coverage, expected) in drawn(times).into_iter().zip(&once) {
                    assert!(
                        (coverage - expected).abs() < 0.01,
                        "{coverage}, not {expected}"
                    );
                }
            }
        }
    }

    /// Different estimates are used for thin and wide lines.
    #[test]
    fn dots_grow_evenly() {
        for (x, y) in [(50.5, 50.5), (50.8, 50.6), (51., 51.)] {
            let mut previous = Vec::new();
            for step in 0..300 {
                let width = 0.5 + step as f32 / 100.;
                let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(width)));
                path.move_to(at(x, y));
                path.line_to(at(x, y));
                let path = path.build().unwrap();
                let pixels = (0..64).map(|i| point(46.5 + (i % 8) as f32, 46.5 + (i / 8) as f32));
                let coverages = pixels
                    .map(|pixel| coverages(&path, 1., pixel).into_iter().sum::<f32>())
                    .collect::<Vec<_>>();
                for (coverage, previous) in coverages.iter().zip(&previous) {
                    let change: f32 = coverage - previous;
                    assert!(change.abs() < 0.12, "{change} at a width of {width}");
                }
                previous = coverages;
            }
        }
    }

    #[test]
    fn ends_only_cover_a_part_of_a_pixel() {
        for (dx, dy) in [(1., 0.), (0.8, 0.6), (-0.6, 0.8)] {
            for (width, length, steps) in [
                (0.25, 0., 1),
                (0.5, 0., 1),
                (0.5, 4.3, 1),
                (0.5, 4.3, 20),
                (1., 0., 1),
                (1., 4.3, 1),
                (1., 4.3, 20),
            ] {
                let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(width)));
                let position = |step: i32| {
                    let along = length * step as f32 / steps as f32;
                    at(50.7 + dx * along, 50.6 + dy * along)
                };
                path.move_to(position(0));
                // As when a pen hasn't moved since it was put down, or before it is lifted.
                path.line_to(position(0));
                for step in 1..=steps {
                    path.line_to(position(step));
                }
                path.line_to(position(steps));
                let path = path.build().unwrap();
                let pixels =
                    (0..256).map(|i| point(42.5 + (i % 16) as f32, 42.5 + (i / 16) as f32));
                let sum: f32 = pixels.flat_map(|pixel| coverages(&path, 1., pixel)).sum();
                let area = width * length + std::f32::consts::PI * width * width / 4.;
                assert!(
                    (sum - area).abs() < 0.04 + 0.03 * area,
                    "{sum} instead of {area} for ({dx}, {dy}), {width} wide, {length} long, {steps} steps"
                );
            }
        }
    }

    #[test]
    fn wide_strokes_are_solid_inside() {
        let draw: Draw = |path| {
            path.move_to(at(0., 0.));
            for step in 1..=1000 {
                path.line_to(at(2. * step as f32, 0.));
            }
        };
        let tiles = build(draw, round(400.), &[])
            .build()
            .unwrap()
            .bin(1., EVERYWHERE);
        let solid = tiles.tiles().iter().filter(|tile| tile.curve_count == 0);
        let area: f32 = solid
            .map(|tile| tile.bottom_right - tile.top_left)
            .map(|size| size.x * size.y)
            .sum();
        assert!(area > 0.75 * 2000. * 400., "only {area} pixels are solid");

        // Zoomed in, so that only a part of the stroke is visible.
        let draw: Draw = |path| {
            path.move_to(at(900., 1000.));
            for step in 0..20 {
                path.line_to(at(
                    900. + step as f32 * 10.,
                    1000. + (step % 2) as f32 * 20.,
                ));
            }
        };
        let path = build(draw, round(1400.), &[]).build().unwrap();
        let tiles = path.bin(1., WINDOW);
        let solid = tiles.tiles().iter().filter(|tile| tile.curve_count == 0);
        let area: f32 = solid
            .map(|tile| tile.bottom_right - tile.top_left)
            .map(|size| size.x * size.y)
            .sum();
        assert!(area > 0.25 * 1920. * 1080., "only {area} pixels are solid");
    }

    #[test]
    fn strokes_that_cannot_be_drawn_are_empty() {
        let draw = LINES[0].1;
        for width in [0., -1., f32::NAN, f32::INFINITY] {
            let path = build(draw, round(width), &[]).build().unwrap();
            assert!(path.bin(2., EVERYWHERE).tiles().is_empty(), "{width} wide");
        }
        let path = build(draw, round(f32::MAX), &[]).build().unwrap();
        assert!(path.bin(4., EVERYWHERE).tiles().is_empty());
        // The squares of these distances are infinite.
        let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(4e20)));
        path.move_to(at(1.8e20, 1.8e20));
        path.line_to(at(1.8e20, 1.8e20));
        assert!(path.build().unwrap().bin(1., WINDOW).tiles().is_empty());
        // Where it would be in the window can't be calculated.
        let far = 2_f32.powi(70);
        let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(4.)));
        path.move_to(at(-far, 220.5));
        path.line_to(at(far, 220.5));
        assert!(path.build().unwrap().bin(1., WINDOW).tiles().is_empty());
    }

    #[test]
    fn scaled_strokes_are_the_same_as_ones_drawn_at_that_scale() {
        for (name, draw) in LINES {
            let path = build(draw, round(6.), &[]).build().unwrap();
            let scaled = path.scaled(3., at(5., 7.));
            let mut builder = build(draw, round(18.), &[]);
            builder.scale(3.);
            builder.translate(at(5., 7.));
            let expected = builder.build().unwrap();
            for index in 0..300 {
                let x = (index as f32 * 0.618_034).fract() * 330.;
                let y = (index as f32 * 0.414_214).fract() * 330.;
                let center = point(x.floor() + 0.5, y.floor() + 0.5);
                let [actual, expected] = [&scaled, &expected]
                    .map(|path| coverages(path, 1., center).into_iter().sum::<f32>());
                assert!((actual - expected).abs() < 0.2, "{name} at {center:?}");
            }
        }
    }

    #[test]
    fn polylines_match_open_stroke_paths() -> anyhow::Result<()> {
        let a = at(-1.25, 3.);
        let b = at(0., 0.);
        let c = at(5., 0.25);
        for points in [
            &[][..],
            &[a],
            &[a, a],
            &[a, a, b, b, a, c, c],
            &[at(-f32::MAX, 0.), at(f32::MAX, 0.)],
        ] {
            for width in [px(0.), px(0.5), px(12.)] {
                let mut builder = PathBuilder::stroke(width);
                if let Some((&first, rest)) = points.split_first() {
                    builder.move_to(first);
                    for &p in rest {
                        builder.line_to(p);
                    }
                }
                let fields = |path: crate::Path| match path.shape {
                    PathShape::Stroke {
                        line,
                        contours,
                        options,
                        bounds: _,
                    } => (line, contours, options),
                    PathShape::Fill { .. } => panic!("expected a stroke"),
                };
                let path = crate::Path::polyline(width, points.iter().copied());
                assert_eq!(fields(path), fields(builder.build()?));
            }
        }
        // Lyon asserts on non-finite coordinates in debug builds.
        let invalid = crate::Path::polyline(px(2.), [a, at(f32::INFINITY, 3.)]);
        let PathShape::Stroke { line, contours, .. } = invalid.shape else {
            panic!("expected a stroke")
        };
        assert!(line.is_empty() && contours.is_empty());
        Ok(())
    }

    #[test]
    fn center_line_keeps_dots_and_returning_curves_separate() {
        let a = point(0., 0.);
        let b = point(32., 0.);
        let near_a = point(0.0001, 0.);
        let steps = [
            LineStep::MoveTo(a),
            LineStep::LineTo(a),
            LineStep::QuadTo(near_a, b),
            LineStep::LineTo(b),
            LineStep::QuadTo(a, b),
            LineStep::MoveTo(b),
            LineStep::LineTo(b),
            LineStep::Close,
            // Crossing the start of an open contour keeps both segments.
            LineStep::MoveTo(a),
            LineStep::LineTo(b),
            LineStep::LineTo(a),
            LineStep::LineTo(point(2., 4.)),
        ];
        let mut line = Vec::new();
        let mut contours = Vec::new();
        center_line(steps.into_iter(), 1., &mut line, &mut contours);
        assert_eq!(
            line,
            [
                CenterCurve::Quadratic {
                    from: a,
                    ctrl: a,
                    to: b
                },
                CenterCurve::Quadratic {
                    from: b,
                    ctrl: a,
                    to: b
                },
                CenterCurve::Line { from: b, to: b },
                CenterCurve::Line { from: a, to: b },
                CenterCurve::Line { from: b, to: a },
                CenterCurve::Line {
                    from: a,
                    to: point(2., 4.)
                },
            ]
        );
        assert_eq!(
            contours,
            [
                Contour {
                    end: 2,
                    closed: false
                },
                Contour {
                    end: 3,
                    closed: true
                },
                Contour {
                    end: 6,
                    closed: false
                },
            ]
        );
    }

    /// Such as in a drawing whose coordinates go from zero to one.
    #[test]
    fn tiny_curves_keep_their_shape_when_scaled() {
        let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(5e-5)));
        path.move_to(at(0., 0.));
        path.curve_to(at(5e-4, 0.), at(0., 2.4e-4));
        let path = path.build().unwrap().scaled(1e4, at(0., 0.));
        let bounds = path.bin(1., EVERYWHERE).bounds();
        let height = bounds.bottom().0;
        assert!((height - 1.45).abs() < 0.01, "{height}");
    }

    #[test]
    fn painted_bounds_contain_the_whole_stroke() {
        let draw: Draw = |path| {
            path.move_to(at(50., 50.));
            path.line_to(at(80., 50.));
        };
        let mask = Bounds::new(at(0., 0.), size(px(200.), px(200.)));
        let path = PaintedPath::with_stroke_segments(
            build(draw, round(20.), &[]).build().unwrap(),
            2.,
            ContentMask { bounds: mask },
            Background::from(black()),
        );
        let mut scene = Scene::default();
        scene.insert_primitive(path);
        scene.finish();
        let bounds = scene.strokes[0].bounds;
        assert!(bounds.origin.x.0 <= 80. && bounds.origin.y.0 <= 80.);
        assert!(bounds.right().0 >= 180. && bounds.bottom().0 >= 120.);
    }

    #[test]
    fn painted_bounds_only_depend_on_what_is_visible() {
        let painted = |from, to, mask| {
            let mut path = PathBuilder::default().with_style(PathStyle::Stroke(round(4.)));
            path.move_to(from);
            path.line_to(to);
            let mask = ContentMask { bounds: mask };
            let path =
                PaintedPath::with_stroke_segments(path.build().unwrap(), 1., mask, black().into());
            let mut scene = Scene::default();
            scene.insert_primitive(path);
            scene.finish();
            scene.strokes.first().map(|path| path.bounds)
        };

        // So long that its bounds can't tell where it ends.
        let mask = Bounds::new(at(98., 200.), size(px(100.), px(100.)));
        let from = at(-2_f32.powi(28), 220.5);
        let bounds = painted(from, at(110., 220.5), mask).unwrap();
        assert!((112. ..114.).contains(&bounds.right().0), "{bounds:?}");
        assert!((222.5..224.).contains(&bounds.bottom().0), "{bounds:?}");

        // Passes by, although its bounds contain everything that is visible.
        let mask = Bounds::new(at(16., 16.), size(px(3840.), px(2160.)));
        assert_eq!(painted(at(-20., 6100.), at(6100., -20.), mask), None);
    }
}
