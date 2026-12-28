//! Strokes whose ends or corners aren't round.
//!
//! They cover the same as round ones, except near some of their ends and corners. So we also draw
//! them by their distance from the line, but with these differences:
//!
//! - Where they cover more, as at square ends and pointed corners, we add quadrilaterals.
//! - Where they cover less, as at flat ends and beveled corners, segments nearby would cover too much
//!   if they were round. At flat ends, we cut those off. At beveled corners, we replace them with
//!   quadrilaterals.
//!
//! Hairlines have ends that are much smaller than a pixel. There, only the area counts, so we make the
//! line longer or shorter instead.

use super::{
    CenterCurve, Contour, StrokeOptions,
    stroke::{Flattener, NEARBY, SHAPED_FLATNESS, sideways_bend},
    winding::DIAGONAL_MARGIN,
};
use crate::{Bounds, PathCurve, Point, point};
use gpui_util::collections::FxHashMap;
use lyon_path::{
    LineCap, LineJoin,
    geom::{Box2D, utils::cubic_polynomial_roots},
};
use std::f64::consts::{FRAC_PI_2, PI};

/// Ends and corners that differ from round ones by less than this are drawn like them, in square
/// pixels. This is also how much pixels are off by at most.
const NEGLIGIBLE_AREA: f64 = 0.01;

/// Narrower strokes are hairlines, in device pixels.
const HAIRLINE_RADIUS: f64 = 0.15;

/// How far pieces next to each other overlap, in device pixels, so that rounding can't leave a gap.
const OVERLAP: f64 = 1. / 64.;

/// Shorter edges of quadrilaterals don't count, in device pixels. Rounding can also move two corners
/// that are the same apart.
pub(super) const MIN_EDGE_LENGTH: f64 = 1e-3;

/// How far the edges of round parts may be from a circle, in device pixels.
const ROUNDNESS: f64 = 0.02;

fn dot(a: Point<f64>, b: Point<f64>) -> f64 {
    a.x * b.x + a.y * b.y
}

fn cross(a: Point<f64>, b: Point<f64>) -> f64 {
    a.x * b.y - a.y * b.x
}

fn length(v: Point<f64>) -> f64 {
    // `hypot` is several times slower, and the squares of these can't overflow.
    dot(v, v).sqrt()
}

/// The direction of `v`, unless it has no length.
fn direction(v: Point<f64>) -> Option<Point<f64>> {
    let length = length(v);
    (length > 0.).then(|| v * (1. / length))
}

fn box_around(points: &[Point<f64>]) -> Box2D<f64> {
    Box2D::from_points(points.iter().map(|p| lyon_path::geom::point(p.x, p.y)))
}

pub(super) fn is_same(a: Point<f64>, b: Point<f64>) -> bool {
    a.x == b.x && a.y == b.y
}

impl StrokeOptions {
    /// Whether the stroke covers everything within half of its width of the line, and nothing else.
    pub(super) fn is_round(&self) -> bool {
        self.line_cap == LineCap::Round && self.line_join == LineJoin::Round
    }

    /// How far from the line the stroke can reach, as a multiple of its radius.
    pub(super) fn reach(&self) -> f64 {
        let cap = match self.line_cap {
            LineCap::Square => std::f64::consts::SQRT_2,
            LineCap::Butt | LineCap::Round => 1.,
        };
        let join = match self.line_join {
            LineJoin::Miter => f64::from(self.miter_limit).max(1.),
            // The clipped edge has a width as well.
            LineJoin::MiterClip => f64::from(self.miter_limit).max(1.).hypot(1.),
            LineJoin::Round | LineJoin::Bevel => 1.,
        };
        cap.max(join)
    }
}

/// What fills the gap on the outside of a corner.
struct Corner {
    /// Which way the corner points.
    outward: Point<f64>,
    /// The sine and cosine of half of how far the line turns.
    half_turn: [f64; 2],
    /// The normals of both segments, on the outside.
    normals: [Point<f64>; 2],
    /// Where the edge of the stroke goes from the first normal to the second, or nothing if that is
    /// around a circle. Relative to the corner, for a radius of one.
    between: Between,
}

enum Between {
    Arc,
    Straight,
    Point(Point<f64>),
    Clipped([Point<f64>; 2]),
}

impl Corner {
    /// `before` and `after` are the directions of the segments that meet.
    fn new(options: &StrokeOptions, before: Point<f64>, after: Point<f64>) -> Self {
        let (turn_sin, turn_cos) = (cross(before, after).abs(), dot(before, after));
        let (sin, cos) = if turn_cos > 0. {
            let cos = ((1. + turn_cos) / 2.).sqrt();
            (turn_sin / (2. * cos), cos)
        } else {
            let sin = ((1. - turn_cos) / 2.).sqrt();
            (sin, turn_sin / (2. * sin))
        };
        let side = if cross(before, after) < 0. { -1. } else { 1. };
        let normal = |direction: Point<f64>| point(direction.y, -direction.x) * side;
        let normals = [normal(before), normal(after)];
        // Where the line turns back, the normals cancel out.
        let outward = direction(normals[0] + normals[1])
            .filter(|_| cos > 1e-6)
            .unwrap_or(before);
        let limit = f64::from(options.miter_limit);
        let is_pointed = cos > 1e-6 && limit > 1. && 1. / cos <= limit;
        let between = match options.line_join {
            LineJoin::Round => Between::Arc,
            LineJoin::Miter | LineJoin::MiterClip if is_pointed => {
                Between::Point(outward * (1. / cos))
            }
            LineJoin::MiterClip if sin > 1e-6 && limit.is_finite() => {
                let beyond = (limit.max(1.) - cos) / sin;
                Between::Clipped([normals[0] + before * beyond, normals[1] - after * beyond])
            }
            LineJoin::Miter | LineJoin::MiterClip | LineJoin::Bevel => Between::Straight,
        };
        Self {
            outward,
            half_turn: [sin, cos],
            normals,
            between,
        }
    }

    fn between(options: &StrokeOptions, before: &Chord, after: &Chord) -> Self {
        Self::new(options, before.end_directions[1], after.end_directions[0])
    }

    /// The other side of it.
    fn inside(&self) -> Self {
        Self {
            outward: self.outward * -1.,
            half_turn: self.half_turn,
            normals: self.normals.map(|normal| normal * -1.),
            between: Between::Arc,
        }
    }

    fn round(before: Point<f64>, after: Point<f64>) -> Self {
        let options = StrokeOptions {
            line_join: LineJoin::Round,
            ..Default::default()
        };
        Self::new(&options, before, after)
    }

    /// The half circle at the end of a line that goes in this direction.
    fn round_end(direction: Point<f64>) -> Self {
        Self::round(direction, direction * -1.)
    }

    /// How far the line turns, in radians.
    fn turn(&self) -> f64 {
        let [sin, cos] = self.half_turn;
        2. * sin.atan2(cos)
    }

    fn rounded(self) -> Self {
        Self {
            between: Between::Arc,
            ..self
        }
    }

    /// How far out it goes, for a radius of one.
    fn reach(&self) -> f64 {
        match self.between {
            Between::Arc | Between::Straight => 1.,
            Between::Point(tip) => length(tip),
            Between::Clipped([from, to]) => length(from).max(length(to)),
        }
    }

    /// Makes it round if that covers about the same.
    fn simplified(self, radius: f64) -> Self {
        let [sin, cos] = self.half_turn;
        let area = radius * radius;
        // For most corners, this limit is enough, which is faster to calculate.
        let tangent = sin / cos.max(1e-6);
        let limit = tangent * tangent * tangent * 2. / 3.;
        if limit * area < NEGLIGIBLE_AREA || self.excess().abs() * area < NEGLIGIBLE_AREA {
            return self.rounded();
        }
        self
    }

    /// How much more it covers than a round one would, for a radius of one.
    fn excess(&self) -> f64 {
        let [first, last] = self.normals;
        let fan = |points: &[Point<f64>]| {
            let areas = points
                .windows(2)
                .map(|ends| cross(ends[0], ends[1]).abs() / 2.);
            areas.sum::<f64>()
        };
        let area = match self.between {
            Between::Arc => return 0.,
            Between::Straight => fan(&[first, last]),
            Between::Point(tip) => fan(&[first, tip, last]),
            Between::Clipped([from, to]) => fan(&[first, from, to, last]),
        };
        area - self.turn() / 2.
    }
}

/// A straight part of the line, in device pixels.
#[derive(Clone, Copy)]
struct Chord {
    from: Point<f64>,
    to: Point<f64>,
    direction: Point<f64>,
    /// The directions of the line where it starts and ends. If there is a corner, these are exact, even
    /// if the chord is a part of a curve that turns.
    end_directions: [Point<f64>; 2],
    /// Whether round segments cover what is between the previous one and this one, as within a curve.
    is_smooth: bool,
}

/// What is between two curves that a line consists of.
#[derive(Clone, Copy)]
enum Joint {
    /// Round segments cover what the join does, as within a curve.
    Smooth,
    Corner,
}

/// The edge of a flat end. Segments nearby don't cover anything beyond it.
#[derive(Clone, Copy)]
pub(super) struct Cut {
    pub(super) position: Point<f64>,
    /// The way out of the line.
    pub(super) normal: Point<f64>,
}

impl Cut {
    fn distance_beyond(&self, p: Point<f64>) -> f64 {
        dot(p - self.position, self.normal)
    }
}

/// How the area around a chord is drawn.
#[derive(Clone, Copy)]
enum Drawn {
    /// As everything within the radius of it.
    Round,
    /// Without what is beyond the cut. What is only beside the chord is added if some of that is.
    Cut { cut: Cut, has_box: bool },
    /// As only what is beside it.
    Box,
}

impl Drawn {
    fn has_box(self) -> bool {
        match self {
            Drawn::Round => false,
            Drawn::Cut { has_box, .. } => has_box,
            Drawn::Box => true,
        }
    }
}

/// Splits a stroke into the segments and quadrilaterals that it is drawn as.
pub(super) struct Shaper<'a> {
    options: &'a StrokeOptions,
    scale: f32,
    visible: Bounds<f32>,
    /// What pieces must touch to be visible.
    visible_box: Box2D<f64>,
    radius: f64,
    /// Whether the last piece covers all that is visible.
    is_covered: bool,
    chords: Vec<Chord>,
    drawn: Vec<Drawn>,
    pieces: &'a mut Vec<PathCurve>,
    /// Kept apart, so that connected segments are next to each other.
    quads: Vec<PathCurve>,
    /// How much more the shortest hairlines in a pixel cover than what we drew for them. It's apart for
    /// each pixel, so that it doesn't depend on what else is visible.
    missing_areas: FxHashMap<[i64; 2], f64>,
}

impl<'a> Shaper<'a> {
    /// `visible` is in device pixels.
    pub(super) fn new(
        options: &'a StrokeOptions,
        scale: f32,
        visible: Bounds<f32>,
        pieces: &'a mut Vec<PathCurve>,
    ) -> Self {
        let Bounds { origin, size } = visible.map(f64::from);
        let origin = lyon_path::geom::point(origin.x, origin.y);
        let margin = f64::from(DIAGONAL_MARGIN);
        Self {
            options,
            scale,
            visible,
            visible_box: Box2D::new(
                origin,
                origin + lyon_path::geom::vector(size.width, size.height),
            )
            .inflate(margin, margin),
            radius: f64::from(options.line_width / 2. * scale),
            is_covered: false,
            chords: Vec::new(),
            drawn: Vec::new(),
            pieces,
            quads: Vec::new(),
            missing_areas: FxHashMap::default(),
        }
    }

    pub(super) fn finish(self) {
        self.pieces.extend(self.quads);
    }

    pub(super) fn add_contour(&mut self, line: &[CenterCurve], is_closed: bool) {
        if self.is_covered {
            return;
        }
        let scale = f64::from(self.scale);
        let scaled = |p: Point<f32>| p.map(|length| f64::from(length) * scale);
        let (Some(first), Some(last)) = (line.first(), line.last()) else {
            return;
        };
        let (start, end) = (scaled(first.start()), scaled(last.end()));
        if let [curve] = line
            && curve.is_point()
        {
            // As in SVG, there is nothing to see of it otherwise.
            match self.options.line_cap {
                LineCap::Butt => {}
                LineCap::Round => self.add_segment(start, start, None),
                LineCap::Square if self.radius < HAIRLINE_RADIUS => {
                    // It has the same area. See `add_short_hairline`.
                    let along = point(self.radius * (1. - PI / 4.), 0.);
                    self.add_segment(start - along, start + along, None);
                }
                LineCap::Square => {
                    let along = point(self.radius, 0.);
                    self.add_box(start - along, start + along);
                }
            }
            return;
        }

        let mut chords = std::mem::take(&mut self.chords);
        chords.clear();
        let mut segments: Vec<[Point<f64>; 2]> = Vec::new();
        let is_loop = is_closed && is_same(start, end);
        let before_first = if is_loop { line.last() } else { None };
        let mut joint = self.joint(before_first, line.first());
        for (index, curve) in line.iter().enumerate() {
            segments.clear();
            let next = match line.get(index + 1) {
                None if is_loop => line.first(),
                next => next,
            };
            let next_joint = self.joint(Some(curve), next);
            let shows_direction = [joint, next_joint].map(|joint| match joint {
                Joint::Smooth => false,
                Joint::Corner => true,
            });
            Flattener::for_shaping(
                self.scale,
                self.visible,
                self.radius as f32,
                self.options.reach(),
                shows_direction,
                &mut segments,
            )
            .add(curve);
            self.fix_ends(curve, shows_direction, &mut segments);
            let first_chord = chords.len();
            let mut is_smooth = match joint {
                Joint::Smooth => true,
                Joint::Corner => false,
            };
            joint = next_joint;
            for &[from, to] in &segments {
                // Its direction is known as long as its ends are different.
                let Some(direction) = direction(to - from) else {
                    continue;
                };
                chords.push(Chord {
                    from,
                    to,
                    direction,
                    end_directions: [direction; 2],
                    is_smooth,
                });
                is_smooth = true;
            }
            // Parts of the curve can be out of sight.
            let cubic = curve.as_cubic();
            if let Some([first, last]) = end_directions(&cubic)
                && !matches!(curve, CenterCurve::Line { .. })
                && let [chord, ..] = &mut chords[first_chord..]
            {
                if shows_direction[0] && is_same(chord.from, cubic[0] * scale) {
                    chord.end_directions[0] = first;
                }
                if let Some(chord) = chords.last_mut()
                    && shows_direction[1]
                    && is_same(chord.to, cubic[3] * scale)
                {
                    chord.end_directions[1] = last;
                }
            }
        }

        // Parts of the line that are too far away are missing. If a closed line starts in between two of
        // those, both sides of its start still belong together.
        if is_closed
            && let Some(gap) = chords
                .windows(2)
                .position(|pair| !is_same(pair[0].to, pair[1].from))
        {
            chords.rotate_left(gap + 1);
        }
        let mut rest = &chords[..];
        while !rest.is_empty() {
            let connected = rest
                .windows(2)
                .take_while(|pair| is_same(pair[0].to, pair[1].from))
                .count();
            let (run, after) = rest.split_at(connected + 1);
            let is_loop = is_closed && run.len() == chords.len() && is_same(start, end);
            let is_loop = is_loop && is_same(run[0].from, start) && is_same(run[connected].to, end);
            let is_start = !is_closed && is_same(run[0].from, start);
            let is_end = !is_closed && is_same(run[connected].to, end);
            self.add_run(run, is_loop, [is_start, is_end]);
            rest = after;
        }
        self.chords = chords;
    }

    /// What is between two curves, or at the end of one if there is no other.
    fn joint(&self, before: Option<&CenterCurve>, after: Option<&CenterCurve>) -> Joint {
        let (Some(before), Some(after)) = (before, after) else {
            return Joint::Corner;
        };
        if let (CenterCurve::Line { .. }, CenterCurve::Line { .. }) = (before, after) {
            return Joint::Corner;
        }
        let directions = [before, after].map(|curve| end_directions(&curve.as_cubic()));
        let [Some([_, before]), Some([after, _])] = directions else {
            return Joint::Corner;
        };
        // Around corners, round segments cover what the direction of a curve changes. But near flat ends,
        // others replace them.
        let line_join = match (self.options.line_join, self.options.line_cap) {
            (LineJoin::Round, LineCap::Butt) => LineJoin::Bevel,
            (line_join, _) => line_join,
        };
        let options = StrokeOptions {
            line_join,
            ..*self.options
        };
        let corner = Corner::new(&options, before, after).simplified(self.radius);
        match corner.between {
            Between::Arc => Joint::Smooth,
            Between::Straight | Between::Point(_) | Between::Clipped(_) => Joint::Corner,
        }
    }

    /// Makes sure that segments along a curve start and end in its direction, where it shows. If a control point is very
    /// close to an end, the curve turns within much less than a segment, but caps and corners there
    /// still depend on it.
    fn fix_ends(
        &self,
        curve: &CenterCurve,
        shows_direction: [bool; 2],
        segments: &mut Vec<[Point<f64>; 2]>,
    ) {
        // So short that it doesn't matter where it is.
        const LENGTH: f64 = 1. / 256.;
        if matches!(curve, CenterCurve::Line { .. }) || shows_direction == [false; 2] {
            return;
        }
        let cubic = curve.as_cubic();
        let Some([first, last]) = end_directions(&cubic) else {
            return;
        };
        let scale = f64::from(self.scale);
        let turns = |[from, to]: [Point<f64>; 2], along: Point<f64>| {
            direction(to - from).is_some_and(|direction| {
                let turn = cross(direction, along).abs();
                dot(direction, along) < 0. || turn * self.radius > 2. * SHAPED_FLATNESS
            })
        };
        if shows_direction[0]
            && let Some(segment) = segments.first_mut()
            && is_same(segment[0], cubic[0] * scale)
            && turns(*segment, first)
        {
            let [from, to] = *segment;
            let turn = from + first * LENGTH.min(length(to - from) / 2.);
            segment[0] = turn;
            segments.insert(0, [from, turn]);
        }
        if shows_direction[1]
            && let Some(segment) = segments.last_mut()
            && is_same(segment[1], cubic[3] * scale)
            && turns(*segment, last)
        {
            let [from, to] = *segment;
            let turn = to - last * LENGTH.min(length(to - from) / 2.);
            segment[1] = turn;
            segments.push([turn, to]);
        }
    }

    /// Adds chords that each start where the previous one ends. `are_ends` is whether the line starts
    /// and ends there.
    fn add_run(&mut self, run: &[Chord], is_loop: bool, are_ends: [bool; 2]) {
        if self.radius < HAIRLINE_RADIUS {
            self.add_hairline(run, is_loop, are_ends);
            return;
        }

        let count = run.len();
        // Between each chord and the next one.
        let corners: Vec<Option<Corner>> = (0..count)
            .map(|index| {
                let next = index + 1;
                let next = if next == count && is_loop { 0 } else { next };
                let (before, after) = (run.get(index)?, run.get(next)?);
                let corner = Corner::between(self.options, before, after);
                Some(if after.is_smooth {
                    corner.rounded()
                } else {
                    corner.simplified(self.radius)
                })
            })
            .collect();

        let mut drawn = std::mem::take(&mut self.drawn);
        drawn.clear();
        drawn.resize(count, Drawn::Round);
        self.flatten_near_corners(run, &corners, is_loop, &mut drawn);
        if self.options.line_cap == LineCap::Butt {
            let (first, last) = (&run[0], &run[count - 1]);
            let is_near = |a, b| length(a - b) <= self.near_distance();
            let after_start = run[..count - 1]
                .iter()
                .take_while(|chord| is_near(chord.to, first.from));
            let before_end = run[1..]
                .iter()
                .rev()
                .take_while(|chord| is_near(chord.from, last.to));
            let ends = [
                (
                    first.from,
                    first.direction * -1.,
                    0..after_start.count() + 1,
                ),
                (
                    last.to,
                    last.direction,
                    count - 1 - before_end.count()..count,
                ),
            ];
            for ((position, normal, nearby), is_end) in ends.into_iter().zip(are_ends) {
                if !is_end {
                    continue;
                }
                let cut = Cut { position, normal };
                for index in nearby {
                    drawn[index] = match drawn[index] {
                        Drawn::Round => Drawn::Cut {
                            cut,
                            has_box: self.is_beyond(&cut, &run[index]),
                        },
                        // There can only be one cut.
                        Drawn::Cut { .. } | Drawn::Box => Drawn::Box,
                    };
                }
            }
        }

        for (index, chord) in run.iter().enumerate() {
            match drawn[index] {
                Drawn::Round => self.add_segment(chord.from, chord.to, None),
                Drawn::Cut { cut, .. } => self.add_segment(chord.from, chord.to, Some(cut)),
                Drawn::Box => {}
            }
            if drawn[index].has_box() {
                let overlap = chord.direction * OVERLAP;
                let has_previous = index > 0 || is_loop;
                let has_next = index + 1 < count || is_loop;
                let from = if has_previous {
                    chord.from - overlap
                } else {
                    chord.from
                };
                let to = if has_next {
                    chord.to + overlap
                } else {
                    chord.to
                };
                self.add_box(from, to);
            }
            if let Some(corner) = &corners[index] {
                let next = (index + 1) % count;
                // A round side covers what is around the corner, too.
                let is_flat = match [drawn[index], drawn[next]] {
                    [Drawn::Round, _] | [_, Drawn::Round] => false,
                    [Drawn::Box, _] | [_, Drawn::Box] => true,
                    sides @ [Drawn::Cut { cut, .. }, Drawn::Cut { .. }] => {
                        sides.iter().any(|side| side.has_box())
                            || self.is_corner_beyond(&cut, corner, chord.to)
                    }
                };
                self.add_corner(corner, chord.to, is_flat);
                // Where a curve is tighter than the stroke is wide, a stroke covers what a line across
                // it sweeps over. On the inside, that goes beyond what is beside the segments.
                let chord_length = |chord: &Chord| length(chord.to - chord.from);
                let shortest = chord_length(chord).min(chord_length(&run[next]));
                // How far that goes back along the segments, for a radius of one.
                let [sin, cos] = corner.half_turn;
                let depth = if sin < cos {
                    2. * sin * cos
                } else if cos > 1e-6 {
                    1.
                } else {
                    // The line turns back at once, so it doesn't sweep over anything there.
                    0.
                };
                if is_flat && run[next].is_smooth && self.radius * depth > shortest {
                    self.add_corner(&corner.inside(), chord.to, true);
                }
            }
        }
        let ends = [
            (run[0].from, run[0].direction * -1., drawn[0].has_box()),
            (
                run[count - 1].to,
                run[count - 1].direction,
                drawn[count - 1].has_box(),
            ),
        ];
        for ((position, direction, is_flat), is_end) in ends.into_iter().zip(are_ends) {
            match self.options.line_cap {
                LineCap::Square if is_end => {
                    let from = position - direction * OVERLAP;
                    self.add_box(from, position + direction * self.radius);
                }
                LineCap::Round if is_end && is_flat => {
                    self.add_corner(&Corner::round_end(direction), position, true);
                }
                _ => {}
            }
        }
        self.drawn = drawn;
    }

    /// Whether something beside a chord is beyond a cut.
    fn is_beyond(&self, cut: &Cut, chord: &Chord) -> bool {
        let across = point(-chord.direction.y, chord.direction.x) * self.radius;
        [chord.from, chord.to].into_iter().any(|end| {
            [end + across, end - across]
                .into_iter()
                .any(|corner| cut.distance_beyond(corner) > ROUNDNESS)
        })
    }

    /// Whether something around a corner is beyond a cut, even if nothing beside its chords is.
    fn is_corner_beyond(&self, cut: &Cut, corner: &Corner, position: Point<f64>) -> bool {
        // Around it, the way out of the line goes through every direction between the normals.
        dot(corner.outward, cut.normal) >= corner.half_turn[1]
            && cut.distance_beyond(position) + self.radius > ROUNDNESS
    }

    /// How far from an end or a corner chords can be that would cover something there that the stroke
    /// doesn't, if they were round.
    ///
    /// A round stroke covers more than this one only where the nearest part of the line is an end or a
    /// corner, so within the radius of it. And if another part of the line reaches a pixel there, but
    /// the line goes further away than that in between, then some part of it is nearest to the pixel
    /// that the stroke covers it beside.
    fn near_distance(&self) -> f64 {
        2. * self.radius + 0.1
    }

    /// Finds the chords near corners that cover less than round ones. `corners` are those at the end
    /// of each chord.
    fn flatten_near_corners(
        &self,
        run: &[Chord],
        corners: &[Option<Corner>],
        is_loop: bool,
        drawn: &mut [Drawn],
    ) {
        let is_flat = |corner: &Option<Corner>| corner.as_ref().is_some_and(|c| c.excess() < 0.);
        let are_flat: Vec<bool> = corners.iter().map(is_flat).collect();
        if !are_flat.contains(&true) {
            return;
        }
        let count = run.len();
        // Corners this close to each other count as one. So there are never more than a few hundred
        // that are near, however many there are.
        let merged = self.radius / 4.;
        let is_within = |a, b, distance| length(a - b) <= distance;
        let mut near: Vec<Point<f64>> = Vec::new();
        for is_forward in [true, false] {
            near.clear();
            // What is near the last corners of a loop can be after its start.
            let steps = if is_loop { 2 * count } else { count };
            for step in 0..steps {
                let step = step % count;
                let (index, corner, from, to) = if is_forward {
                    let chord = &run[step];
                    (step, (step + count - 1) % count, chord.from, chord.to)
                } else {
                    let index = count - 1 - step;
                    (index, index, run[index].to, run[index].from)
                };
                if are_flat[corner] && !near.iter().any(|&at| is_within(at, from, merged)) {
                    near.push(from);
                }
                if near.is_empty() {
                    continue;
                }
                drawn[index] = Drawn::Box;
                near.retain(|&at| is_within(at, to, self.near_distance() + merged));
            }
        }
    }

    /// Adds round segments that cover the same area as the stroke, which are more precise for lines
    /// this thin.
    fn add_hairline(&mut self, run: &[Chord], is_loop: bool, are_ends: [bool; 2]) {
        // How much longer or shorter the line must be for a difference in area.
        let radius = self.radius;
        let longer = |excess: f64| excess * radius / 2.;
        // Ends always count, because there can be many short dashes within a pixel.
        let end = match self.options.line_cap {
            LineCap::Butt => longer(-FRAC_PI_2),
            LineCap::Round => 0.,
            LineCap::Square => longer(2. - FRAC_PI_2),
        };
        let [start, end] = are_ends.map(|is_end| if is_end { end } else { 0. });
        let total: f64 = run.iter().map(|chord| length(chord.to - chord.from)).sum();
        if total <= -(start + end) {
            self.add_short_hairline(run, total);
            return;
        }

        let count = run.len();
        let mut moved = Point::default();
        if is_loop {
            moved = self.moved_corner(&run[count - 1], &run[0], &longer);
        }
        let first_moved = moved;
        let (mut skipped, mut left) = (-start, total + end);
        for (index, chord) in run.iter().enumerate() {
            let chord_length = length(chord.to - chord.from);
            let mut from = chord.from + moved;
            moved = match run.get(index + 1) {
                Some(next) if next.is_smooth => Point::default(),
                Some(next) => self.moved_corner(chord, next, &longer),
                None => first_moved * if is_loop { 1. } else { 0. },
            };
            let mut to = chord.to + moved;
            let (starts_at, ends_at) = (skipped, left);
            skipped -= chord_length;
            left -= chord_length;
            if starts_at >= chord_length || ends_at <= 0. {
                continue;
            }
            if index == 0 || starts_at > 0. {
                from += chord.direction * starts_at;
            }
            if index + 1 == count || left < 0. {
                to += chord.direction * left;
            }
            self.add_segment(from, to, None);
        }
    }

    /// Adds something with about the same area as a hairline with flat ends that is so short that even
    /// a dot covers more.
    ///
    /// Quadrilaterals would be exact, but in the same pixel, shaders would be less precise for other
    /// hairlines. So, only some of those in a pixel become dots, for the same area in total.
    fn add_short_hairline(&mut self, run: &[Chord], total: f64) {
        let square = self.radius * self.radius;
        let mut round_area = total * 2. * self.radius;
        let mut largest_tip = (0., Point::default());
        for pair in run.windows(2) {
            let corner = Corner::between(self.options, &pair[0], &pair[1]);
            let corner = if pair[1].is_smooth {
                corner.rounded()
            } else {
                corner
            };
            let excess = corner.excess() * square;
            round_area += corner.turn() / 2. * square + excess.min(0.);
            if corner.reach() * self.radius > 1. {
                // It goes on for several pixels, getting thinner and thinner.
                self.add_corner(&corner, pair[0].to, false);
            } else if excess > largest_tip.0 {
                largest_tip = (excess, corner.outward);
            }
        }
        let dot = PI * square;
        let (tip_area, outward) = largest_tip;
        let area = round_area.min(dot) + tip_area;

        let middle = &run[run.len() / 2];
        let middle = (middle.from + middle.to) * 0.5;
        let pixel = [middle.x, middle.y].map(|length| length.floor() as i64);
        let missing = self.missing_areas.entry(pixel).or_default();
        *missing += area;
        if *missing >= dot / 2. {
            let longer = (*missing - dot).clamp(0., tip_area);
            *missing -= dot + longer;
            let to = middle + outward * (longer / (2. * self.radius));
            self.add_segment(middle, to, None);
        }
    }

    /// How far to move the corner between two chords for a beveled corner. For a pointed one, this adds
    /// a segment.
    fn moved_corner(
        &mut self,
        before: &Chord,
        after: &Chord,
        longer: &impl Fn(f64) -> f64,
    ) -> Point<f64> {
        let corner = Corner::between(self.options, before, after);
        if (corner.excess() * self.radius * self.radius).abs() < NEGLIGIBLE_AREA {
            return Point::default();
        }
        if corner.reach() * self.radius > 1. {
            // It goes on for several pixels, getting thinner and thinner.
            self.add_corner(&corner, before.to, false);
            return Point::default();
        }
        let offset = corner.outward * longer(corner.excess());
        if corner.excess() > 0. {
            self.add_segment(before.to, before.to + offset, None);
            return Point::default();
        }
        offset
    }

    fn add_corner(&mut self, corner: &Corner, position: Point<f64>, is_flat: bool) {
        let radius = self.radius;
        let at = |p: Point<f64>| position + p * radius;
        let inside = position - corner.outward * OVERLAP;
        let [first, last] = corner.normals;
        // The segments go along the edge at right angles to their normals.
        let turned = |normal: Point<f64>| {
            let along = point(-normal.y, normal.x);
            along * if cross(first, last) < 0. { -1. } else { 1. }
        };
        let start = at(first) - turned(first) * OVERLAP;
        let end = at(last) + turned(last) * OVERLAP;
        match corner.between {
            // Round segments cover it.
            Between::Arc if !is_flat => {}
            Between::Arc => {
                if corner.turn() / 2. * radius * radius < NEGLIGIBLE_AREA / 10. {
                    return;
                }
                let step = (8. * ROUNDNESS / radius).sqrt().min(1.);
                let count = (corner.turn() / step).ceil().max(1.);
                let step = corner.turn() / count;
                let along = {
                    let along = cross(first, last);
                    // Half a turn goes around the outside.
                    let is_half = corner.turn() > PI - 1e-6;
                    let along = if is_half {
                        cross(first, corner.outward)
                    } else {
                        along
                    };
                    point(-first.y, first.x) * if along < 0. { -1. } else { 1. }
                };
                let normal = |angle: f64| first * angle.cos() + along * angle.sin();
                let overlap = OVERLAP / radius;
                // The wider the stroke is, the more parts there are, but only few of them matter.
                let mut ranges = vec![[0., count]];
                while let Some([from, to]) = ranges.pop() {
                    let middle = ((from + to) / 2.).floor();
                    let is_smallest = middle <= from;
                    let half = (to - from) / 2. * step;
                    if half < PI / 4. {
                        let outward = normal((from + to) / 2. * step);
                        let edge = [
                            normal(from * step - overlap),
                            outward * (1. / half.cos()),
                            normal(to * step + overlap),
                        ];
                        let edge = edge.map(at);
                        // One part is enough if nothing beyond a straight line across it is visible.
                        if is_smallest || !self.is_visible(&box_around(&edge)) {
                            let [start, tip, end] = edge;
                            self.add_quad([position - outward * OVERLAP, start, tip, end]);
                            continue;
                        }
                    }
                    ranges.extend([[middle, to], [from, middle]]);
                }
            }
            Between::Straight => self.add_quad([inside, start, end, end]),
            // Only the part beyond the round corner is missing.
            Between::Point(tip) if !is_flat => self.add_quad([start, at(tip), end, end]),
            Between::Clipped([from, to]) if !is_flat => {
                self.add_quad([start, at(from), at(to), end]);
            }
            Between::Point(tip) => self.add_quad([inside, start, at(tip), end]),
            Between::Clipped([from, to]) => {
                self.add_quad([inside, start, at(from), at(to)]);
                self.add_quad([inside, at(from), at(to), end]);
            }
        }
    }

    /// Adds everything beside a straight line.
    fn add_box(&mut self, from: Point<f64>, to: Point<f64>) {
        let Some(direction) = direction(to - from) else {
            return;
        };
        let across = point(-direction.y, direction.x) * self.radius;
        self.add_quad([from + across, from - across, to - across, to + across]);
    }

    /// Adds a convex quadrilateral, unless it's hidden or too small to see.
    fn add_quad(&mut self, corners: [Point<f64>; 4]) {
        let corners_box = box_around(&corners);
        // Shaders ignore edges without a length. If that's all of them, they would fill the pixel.
        let is_tiny = corners_box.width().max(corners_box.height()) < 4. * MIN_EDGE_LENGTH;
        if self.is_covered || is_tiny || !self.is_visible(&corners_box) {
            return;
        }
        let nearby = self.visible_box.inflate(NEARBY, NEARBY);
        if nearby.contains_box(&corners_box) {
            self.quads.push(PathCurve::quad(corners));
            return;
        }

        // Clips it, because `f32` isn't precise enough for corners that are very far away.
        let mut polygon = corners.to_vec();
        for (normal, limit) in [
            (point(1., 0.), nearby.max.x),
            (point(-1., 0.), -nearby.min.x),
            (point(0., 1.), nearby.max.y),
            (point(0., -1.), -nearby.min.y),
        ] {
            let beyond = |p: Point<f64>| dot(p, normal) - limit;
            let count = polygon.len();
            polygon = (0..count)
                .flat_map(|index| {
                    let (from, to) = (polygon[index], polygon[(index + 1) % count]);
                    let (start, end) = (beyond(from), beyond(to));
                    let crosses = start.min(end) < 0. && start.max(end) > 0.;
                    let crossing = crosses.then(|| from + (to - from) * (start / (start - end)));
                    [(start <= 0.).then_some(from), crossing]
                })
                .flatten()
                .collect();
        }
        // These overlap, so that there is no gap between them.
        for index in 3..polygon.len() {
            self.quads.push(PathCurve::quad([
                polygon[0],
                polygon[index - 2],
                polygon[index - 1],
                polygon[index],
            ]));
        }
        if let &[a, b, c] = &polygon[..] {
            self.quads.push(PathCurve::quad([a, b, c, c]));
        }
    }

    /// Adds everything within the radius of a straight line that isn't beyond a cut, unless it's
    /// hidden.
    fn add_segment(&mut self, from: Point<f64>, to: Point<f64>, mut cut: Option<Cut>) {
        if self.is_covered {
            return;
        }
        let ends = [from, to].map(|end| lyon_path::geom::point(end.x, end.y));
        let segment_box = Box2D::new(ends[0].min(ends[1]), ends[0].max(ends[1]))
            .inflate(self.radius, self.radius);
        if !self.is_visible(&segment_box) {
            return;
        }
        if let Some(edge) = cut {
            let Box2D { min, max } = self.visible_box;
            let corners = [
                point(min.x, min.y),
                point(max.x, min.y),
                point(min.x, max.y),
                point(max.x, max.y),
            ];
            let distances = corners.map(|corner| edge.distance_beyond(corner));
            if distances.iter().all(|&distance| distance > 0.) {
                return;
            }
            if distances.iter().all(|&distance| distance < 0.) {
                cut = None;
            }
        }
        let covers = Flattener::new(
            self.scale,
            self.visible,
            self.radius as f32,
            &mut Vec::<PathCurve>::new(),
        )
        .covers_everything(from, to);
        if covers && cut.is_none() {
            self.is_covered = true;
            self.pieces.clear();
            self.quads.clear();
        }
        let [from, to] = [from, to].map(|p| p.map(|length| length as f32));
        let segment = PathCurve::line(from, to);
        self.pieces.push(match cut {
            Some(cut) => segment.with_cut(cut),
            None => segment,
        });
    }

    fn is_visible(&self, piece: &Box2D<f64>) -> bool {
        let Box2D { min, max } = self.visible_box;
        piece.min.x <= max.x && piece.max.x >= min.x && piece.min.y <= max.y && piece.max.y >= min.y
    }
}

fn cubic_at([from, ctrl1, ctrl2, to]: &[Point<f64>; 4], t: f64) -> Point<f64> {
    let u = 1. - t;
    *from * (u * u * u) + *ctrl1 * (3. * u * u * t) + *ctrl2 * (3. * u * t * t) + *to * (t * t * t)
}

/// The derivative of a cubic curve, without its factor of 3.
fn cubic_speed([from, ctrl1, ctrl2, to]: &[Point<f64>; 4], t: f64) -> Point<f64> {
    let u = 1. - t;
    (*ctrl1 - *from) * (u * u) + (*ctrl2 - *ctrl1) * (2. * u * t) + (*to - *ctrl2) * (t * t)
}

/// The directions of a cubic curve at its ends, unless it's a point.
fn end_directions([from, ctrl1, ctrl2, to]: &[Point<f64>; 4]) -> Option<[Point<f64>; 2]> {
    let first = |lines: [Point<f64>; 3]| lines.into_iter().find_map(direction);
    Some([
        first([*ctrl1 - *from, *ctrl2 - *from, *to - *from])?,
        first([*to - *ctrl2, *to - *ctrl1, *to - *from])?,
    ])
}

/// Calls `f` with where the edges of a stroke along a curve could be farther out than they are nearby,
/// because the curve turns within less than `radius`, and with its direction there.
fn for_each_tight_turn(
    curve: &[Point<f64>; 4],
    radius: f64,
    mut f: impl FnMut(Point<f64>, Point<f64>),
) {
    let [from, ctrl1, ctrl2, to] = *curve;
    let bends = [ctrl1 - from, ctrl2 - ctrl1, to - ctrl2];
    let bends = [bends[1] - bends[0], bends[2] - bends[1]];
    // Whether it is that tight somewhere, and which way it turns there.
    let tight_side = |t: f64| {
        let speed = cubic_speed(curve, t);
        let bend = (bends[0] * (1. - t) + bends[1] * t) * 2.;
        let turn = cross(speed, bend) * radius;
        (turn.abs() > 3. * length(speed).powi(3)).then_some(turn > 0.)
    };
    // Edges turn back where the curve starts and stops being tight. To find all of these places, it is
    // split until it is about straight in between.
    const STEPS: u32 = 16;
    const MAX_DEPTH: u32 = 24;
    let mut splits = sudden_turns(curve, 1. / f64::from(STEPS));
    splits.extend((0..=STEPS).map(|step| f64::from(step) / f64::from(STEPS)));
    splits.sort_by(f64::total_cmp);
    let mut parts: Vec<_> = splits
        .windows(2)
        .map(|ends| ([ends[0], ends[1]], 0))
        .collect();
    while let Some(([start, end], depth)) = parts.pop() {
        let middle = (start + end) / 2.;
        let directions = [start, middle, end].map(|t| direction(cubic_speed(curve, t)));
        let is_straight = directions.windows(2).all(|pair| match pair {
            [Some(before), Some(after)] => dot(*before, *after) > 0.999,
            _ => true,
        });
        if !is_straight && depth < MAX_DEPTH {
            parts.extend([[start, middle], [middle, end]].map(|ends| (ends, depth + 1)));
            continue;
        }
        let side = tight_side(start);
        if side == tight_side(end) {
            continue;
        }
        let (mut before, mut after) = (start, end);
        for _ in 0..40 {
            let middle = (before + after) / 2.;
            if tight_side(middle) == side {
                before = middle;
            } else {
                after = middle;
            }
        }
        if let Some(direction) = direction(cubic_speed(curve, before)) {
            f(cubic_at(curve, before), direction);
        }
    }
}

/// Where to split a curve in addition to every `step`, because it turns so suddenly in between that
/// segments of that length would hide it. What a wide stroke covers there still depends on it.
pub(super) fn sudden_turns(curve: &[Point<f64>; 4], step: f64) -> Vec<f64> {
    let [from, ctrl1, ctrl2, to] = *curve;
    // The speed is `start + bend * t + change * t²`, except for a factor.
    let start = ctrl1 - from;
    let bend = (ctrl2 - ctrl1 * 2. + from) * 2.;
    let change = to - from + (ctrl1 - ctrl2) * 3.;
    // It turns the fastest where it is the slowest, so where the square of its speed changes from
    // falling to rising.
    let slowest = cubic_polynomial_roots(
        2. * dot(change, change),
        3. * dot(bend, change),
        dot(bend, bend) + 2. * dot(start, change),
        dot(start, bend),
    );
    // Rounding could change the directions of shorter segments.
    let farthest = curve.iter().map(|p| p.x.abs().max(p.y.abs()));
    let shortest = 1e-14 * farthest.fold(0., f64::max);
    let mut splits = Vec::new();
    for t in slowest {
        let speed = length(start + (bend + change * t) * t);
        let acceleration = length(bend + change * (2. * t));
        // Within this distance to both sides, it turns by up to about a right angle.
        let distance = (speed / acceleration).min((speed / length(change)).sqrt());
        if distance < step && speed * distance > shortest {
            splits.extend([-4., -1., -0.25, 0.25, 1., 4.].map(|side| t + side * distance));
        }
    }
    splits.retain(|&t| t > 0. && t < 1.);
    splits.sort_by(f64::total_cmp);
    splits
}

/// Whether a curve could turn within less than `radius` somewhere. Is only wrong if it doesn't.
pub(super) fn is_tighter_than(curve: &[Point<f64>; 4], radius: f64) -> bool {
    let [from, ctrl1, ctrl2, to] = curve;
    let steps = [*ctrl1 - *from, *ctrl2 - *ctrl1, *to - *ctrl2];
    let bends = [steps[1] - steps[0], steps[2] - steps[1]];
    let most_bend = sideways_bend(curve, bends);
    if most_bend == 0. {
        return false;
    }
    let Some(along) = direction(*to - *from) else {
        return true;
    };
    // The curvature is at most the sideways part of the second derivative, divided by the square of
    // the first.
    let slowest = steps.map(|step| dot(step, along));
    let slowest = slowest.into_iter().fold(f64::INFINITY, f64::min);
    slowest <= 0. || 6. * most_bend * radius >= 9. * slowest * slowest
}

/// The corners of the box around what the stroke covers.
pub(super) fn covered_bounds(
    line: &[CenterCurve],
    contours: &[Contour],
    options: &StrokeOptions,
) -> [Point<f32>; 2] {
    let radius = f64::from(options.line_width) / 2.;
    let mut min = point(f64::INFINITY, f64::INFINITY);
    let mut max = point(f64::NEG_INFINITY, f64::NEG_INFINITY);
    let mut add = |p: Point<f64>| {
        min = point(min.x.min(p.x), min.y.min(p.y));
        max = point(max.x.max(p.x), max.y.max(p.y));
    };
    let axes = [point(1., 0.), point(0., 1.), point(-1., 0.), point(0., -1.)];
    let mut tight_curves: Vec<[Point<f64>; 4]> = Vec::new();
    let mut start = 0;
    for contour in contours {
        let curves = line.get(start..contour.end).unwrap_or_default();
        start = contour.end;
        let mut ends: Vec<[Point<f64>; 2]> = Vec::with_capacity(curves.len());
        for curve in curves {
            let cubic = curve.as_cubic();
            let [from, _, _, to] = cubic;
            let Some([first, last]) = end_directions(&cubic) else {
                // A dot, which is at least as large as a round one if there is one.
                if options.line_cap != LineCap::Butt {
                    for axis in axes {
                        add(from + axis * radius);
                    }
                }
                continue;
            };
            ends.push([first, last]);
            for (position, direction) in [(from, first), (to, last)] {
                let across = point(-direction.y, direction.x) * radius;
                add(position + across);
                add(position - across);
            }
            // Edges are farthest out next to where the curve is.
            curve.for_each_extremum(|p, is_horizontal| {
                let offset = if is_horizontal {
                    point(radius, 0.)
                } else {
                    point(0., radius)
                };
                add(p - offset);
                add(p + offset);
            });
            let is_straight = matches!(curve, CenterCurve::Line { .. });
            if !is_straight && is_tighter_than(&cubic, radius) {
                tight_curves.push(cubic);
            }
        }

        let mut add_corner = |position: Point<f64>, corner: Corner| {
            let at = |p: Point<f64>| position + p * radius;
            match corner.between {
                Between::Straight => {}
                Between::Point(tip) => add(at(tip)),
                Between::Clipped(points) => points.into_iter().for_each(|p| add(at(p))),
                Between::Arc => {
                    let nearest = corner.half_turn[1] - 1e-9;
                    for axis in axes {
                        if dot(axis, corner.outward) >= nearest {
                            add(at(axis));
                        }
                    }
                }
            }
        };
        let to = |index: usize| curves[index].as_cubic()[3];
        if ends.len() != curves.len() {
            continue;
        }
        for (index, pair) in ends.windows(2).enumerate() {
            add_corner(to(index), Corner::new(options, pair[0][1], pair[1][0]));
        }
        let (Some(first), Some(last)) = (ends.first(), ends.last()) else {
            continue;
        };
        let end = to(curves.len() - 1);
        if contour.closed {
            add_corner(end, Corner::new(options, last[1], first[0]));
            continue;
        }
        for (position, direction) in [(curves[0].as_cubic()[0], first[0] * -1.), (end, last[1])] {
            match options.line_cap {
                LineCap::Butt => {}
                LineCap::Round => add_corner(position, Corner::round_end(direction)),
                LineCap::Square => {
                    let across = point(-direction.y, direction.x);
                    add_corner(
                        position,
                        Corner {
                            between: Between::Clipped([direction + across, direction - across]),
                            ..Corner::round_end(direction)
                        },
                    );
                }
            }
        }
    }
    for cubic in tight_curves {
        // These take the longest, but most aren't near the edge of the box.
        let reached = box_around(&cubic).inflate(radius, radius);
        let is_inside = reached.min.x >= min.x
            && reached.min.y >= min.y
            && reached.max.x <= max.x
            && reached.max.y <= max.y;
        if is_inside {
            continue;
        }
        let mut add = |p: Point<f64>| {
            min = point(min.x.min(p.x), min.y.min(p.y));
            max = point(max.x.max(p.x), max.y.max(p.y));
        };
        for_each_tight_turn(&cubic, radius, |position, direction| {
            let across = point(-direction.y, direction.x) * radius;
            add(position + across);
            add(position - across);
        });
    }
    if min.x > max.x {
        return Default::default();
    }
    [min, max].map(|corner| point(corner.x as f32, corner.y as f32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        PathBuilder, PathStyle, ScaledPixels,
        path::{
            EVERYWHERE,
            stroke::tests::{Draw, LINES, build, outline},
        },
        px,
    };

    /// Like a pen stroke, where each curve goes on in the direction of the previous one.
    const WAVE: Draw = |path| {
        let at = |step: f32| {
            let y = 50. + 14. * (step * 0.9).sin();
            // Points aren't evenly spaced.
            point(px(12. + 5. * step + (step * 2.).cos()), px(y))
        };
        path.move_to(at(0.));
        for step in 1..15 {
            let (ctrl, next) = (at(step as f32), at(step as f32 + 1.));
            path.curve_to((ctrl + next) * 0.5, ctrl);
        }
    };

    const CORNERS: [(&str, Draw); 13] = [
        ("smooth curves", WAVE),
        // The third segment is near the start, so what is beyond that is left out of it, but not out of
        // the fourth one.
        ("around the start", |path| {
            let at = |x: f32, y: f32| point(px(x), px(y));
            path.move_to(at(50., 50.));
            path.line_to(at(55., 50.));
            path.line_to(at(50., 69.));
            path.line_to(at(20., 69.));
            path.line_to(at(20., 95.));
            path.line_to(at(50., 95.));
        }),
        // So close that only rounding could have put them elsewhere.
        ("negligible control points", |path| {
            let at = |x: f32, y: f32| point(px(x), px(y));
            path.move_to(at(30., 30.));
            path.cubic_bezier_to(at(70., 30.), at(30., 30.00001), at(50., 30.));
            path.move_to(at(30., 70.));
            path.cubic_bezier_to(at(70., 70.), at(50., 70.), at(70., 70.00002));
        }),
        ("curves back to their start", |path| {
            let at = |x: f32, y: f32| point(px(x), px(y));
            path.move_to(at(30., 30.));
            path.curve_to(at(30., 30.), at(30.03, 30.));
            path.move_to(at(70., 30.));
            path.cubic_bezier_to(at(70., 30.), at(70.03, 30.02), at(69.97, 29.98));
            path.move_to(at(40., 70.));
            path.cubic_bezier_to(at(40., 70.), at(80., 60.), at(60., 90.));
        }),
        ("angles", |path| {
            let at = |x: f32, y: f32| point(px(x), px(y));
            for (index, angle) in [
                10., 40., 80., 89., 120., 140., 160., 175., 180., -30., -90., -165.,
            ]
            .into_iter()
            .enumerate()
            {
                let (row, column) = (index / 4, index % 4);
                let (x, y) = (12. + 25. * column as f32, 20. + 30. * row as f32);
                let (sin, cos) = f32::to_radians(angle).sin_cos();
                path.move_to(at(x - 9., y));
                path.line_to(at(x, y));
                path.line_to(at(x + 9. * cos, y + 9. * sin));
            }
        }),
        ("short segments", |path| {
            let at = |x: f32, y: f32| point(px(x), px(y));
            path.move_to(at(20., 50.));
            for step in 1..40 {
                let step = step as f32;
                let y = 50. + 3. * (step * 2.4).sin() + 0.2 * step;
                path.line_to(at(20. + step * 1.5, y));
            }
        }),
        ("scribble", |path| {
            let at = |x: f32, y: f32| point(px(x), px(y));
            path.move_to(at(50., 50.));
            for step in 1..70 {
                let step = step as f32;
                let (x, y) = ((step * 1.7).sin(), (step * 2.3).cos());
                path.line_to(at(50. + 25. * x, 50. + 20. * y));
            }
        }),
        ("tight curves", |path| {
            let at = |x: f32, y: f32| point(px(x), px(y));
            path.move_to(at(40., 30.));
            path.curve_to(at(44., 32.), at(46., 26.));
            path.move_to(at(20., 60.));
            path.cubic_bezier_to(at(26., 60.), at(24., 50.), at(22., 50.));
            path.line_to(at(26., 70.));
            // A cusp.
            path.move_to(at(50., 50.));
            path.cubic_bezier_to(at(70., 50.), at(80., 80.), at(40., 80.));
        }),
        // Its corner bulges out beyond the end, but what is beside its segments doesn't.
        ("hook", |path| {
            let at = |x: f32, y: f32| point(px(x), px(y));
            path.move_to(at(2., 28.));
            path.line_to(at(24., 10.));
            path.line_to(at(52., 38.));
            path.line_to(at(43., 47.));
            path.line_to(at(45., 50.));
            path.line_to(at(60., 50.));
        }),
        ("smooth", |path| {
            let at = |x: f32, y: f32| point(px(x), px(y));
            path.move_to(at(20., 30.));
            path.cubic_bezier_to(at(50., 50.), at(35., 30.), at(35., 50.));
            path.cubic_bezier_to(at(80., 70.), at(65., 50.), at(65., 70.));
            path.line_to(at(95., 70.));
        }),
        ("closed curves", |path| {
            let at = |x: f32, y: f32| point(px(x), px(y));
            path.move_to(at(50., 20.));
            path.curve_to(at(80., 60.), at(80., 20.));
            path.curve_to(at(50., 20.), at(30., 80.));
            path.close();
        }),
        ("rectangle", |path| {
            let at = |x: f32, y: f32| point(px(x), px(y));
            path.move_to(at(30., 30.));
            path.line_to(at(70., 30.));
            path.line_to(at(70., 60.));
            path.line_to(at(30., 60.));
            path.close();
        }),
        ("rectangle that starts beside a corner", |path| {
            let at = |x: f32, y: f32| point(px(x), px(y));
            path.move_to(at(31., 30.));
            // So that the other corners are too far away to matter here.
            path.line_to(at(42., 30.));
            path.line_to(at(70., 30.));
            path.line_to(at(70., 60.));
            path.line_to(at(30., 60.));
            path.line_to(at(30., 30.));
            path.close();
        }),
    ];

    fn styles() -> impl Iterator<Item = StrokeOptions> {
        let caps = [LineCap::Butt, LineCap::Round, LineCap::Square];
        let joins = [
            (LineJoin::Miter, 4.),
            (LineJoin::Miter, 1.2),
            (LineJoin::Miter, 20.),
            (LineJoin::MiterClip, 1.5),
            (LineJoin::MiterClip, 4.),
            (LineJoin::Round, 4.),
            (LineJoin::Bevel, 4.),
        ];
        caps.into_iter().flat_map(move |line_cap| {
            joins.map(|(line_join, miter_limit)| StrokeOptions {
                line_width: 1.,
                line_cap,
                line_join,
                miter_limit,
            })
        })
    }

    /// Whether the tiles cover a position, for a stroke that isn't a hairline.
    fn covers(tiles: &crate::path::PathTiles, radius: f32, position: Point<f32>) -> bool {
        tiles.tiles().iter().any(|tile| {
            let is_inside = tile.top_left.x <= position.x
                && tile.top_left.y <= position.y
                && position.x < tile.bottom_right.x
                && position.y < tile.bottom_right.y;
            let start = tile.curve_start as usize;
            let pieces = &tiles.curves()[start..start + tile.curve_count as usize];
            is_inside
                && (tile.curve_count == 0 && tile.backdrop != 0
                    || pieces.iter().any(|piece| {
                        if piece.sign != 0. {
                            return piece.distance_squared(position) <= radius * radius
                                && piece.distance_beyond_cut(position).is_none_or(|d| d <= 0.);
                        }
                        piece.quad_edges().into_iter().all(|(corner, normal)| {
                            let offset = position - corner;
                            offset.x * normal.x + offset.y * normal.y <= 0.
                        })
                    }))
        })
    }

    /// Whether a position is within the radius of a point on the line, at a right angle to it.
    fn is_beside(path: &crate::Path, position: Point<f32>) -> bool {
        const STEPS: usize = 2000;
        let crate::path::PathShape::Stroke { line, options, .. } = &path.shape else {
            unreachable!()
        };
        let position = position.map(f64::from);
        line.iter().any(|curve| {
            let cubic = curve.as_cubic();
            let points = (0..=STEPS).map(|step| {
                let t = step as f64 / STEPS as f64;
                cubic_at(&cubic, t)
            });
            let points: Vec<_> = points.collect();
            points.windows(2).any(|ends| {
                let along = ends[1] - ends[0];
                let is_beyond_start = dot(position - ends[0], along) >= 0.;
                let is_before_end = dot(position - ends[1], along) <= 0.;
                is_beyond_start
                    && is_before_end
                    && length(position - ends[0]) <= f64::from(options.line_width) / 2.
            })
        })
    }

    /// Whether a position is in the tip that the stroke has at some corner with `MiterClip`.
    fn is_in_clipped_tip(path: &crate::Path, position: Point<f32>) -> bool {
        let crate::path::PathShape::Stroke {
            line,
            contours,
            options,
            ..
        } = &path.shape
        else {
            unreachable!()
        };
        let position = position.map(f64::from);
        let radius = f64::from(options.line_width) / 2.;
        let mut start = 0;
        contours.iter().any(|contour| {
            let curves: Vec<_> = line[start..contour.end]
                .iter()
                .map(CenterCurve::as_cubic)
                .collect();
            start = contour.end;
            let count = curves.len();
            let corners = if contour.closed { count } else { count - 1 };
            (0..corners).any(|index| {
                let ([from, ctrl1, ctrl2, at], [_, next1, next2, to]) =
                    (curves[index], curves[(index + 1) % count]);
                let before = [ctrl2, ctrl1, from].map(|p| direction(at - p));
                let after = [next1, next2, to].map(|p| direction(p - at));
                let (Some(before), Some(after)) = (
                    before.into_iter().flatten().next(),
                    after.into_iter().flatten().next(),
                ) else {
                    return false;
                };
                let offset = position - at;
                // Its edges go on straight, up to where a third one clips them.
                let middle = direction(before - after).unwrap_or(before);
                dot(offset, before) >= 0.
                    && dot(offset, after) <= 0.
                    && cross(before, offset).abs() <= radius
                    && cross(after, offset).abs() <= radius
                    && dot(offset, middle) <= f64::from(options.miter_limit) * radius
            })
        })
    }

    #[test]
    fn strokes_cover_what_their_outlines_do() {
        let dashes = [px(9.), px(5.)];
        let mut failures = Vec::new();
        for (name, draw) in LINES.into_iter().chain(CORNERS) {
            for style in styles() {
                for (width, dashes) in [(2., &[][..]), (6., &[]), (20., &[]), (4., &dashes)] {
                    let options = StrokeOptions {
                        line_width: width,
                        ..style
                    };
                    let path = build(draw, options, dashes).build().unwrap();
                    let outline = outline(draw, &options, dashes);
                    for scale in [0.6, 3.] {
                        let tiles = path.bin(scale, EVERYWHERE);
                        let radius = path.stroke_radius() * scale;
                        let bounds = tiles.bounds().dilate(ScaledPixels(0.05));
                        // The difference that a few parts of a pixel make. Inside of curves that are
                        // much tighter than the stroke is wide, segments are less precise.
                        let is_tight = name == "tight curves" && width == 20.;
                        let reach = if is_tight { 0.2 } else { 0.12 } + 0.02 * scale;
                        let mut wrong = 0;
                        for index in 0..3000 {
                            let x = (index as f32 * 0.618_034).fract() * 100. * scale;
                            let y = (index as f32 * 0.414_214).fract() * 100. * scale;
                            let expected = outline(point(x, y) / scale);
                            let is_covered = covers(&tiles, radius, point(x, y));
                            if is_covered {
                                let at = point(ScaledPixels(x), ScaledPixels(y));
                                assert!(bounds.contains(&at), "{name}, {options:?}: {at:?}");
                            }
                            if is_covered == expected {
                                continue;
                            }
                            // Where a line about turns back, tiny-skia puts the clipped edge of a
                            // corner anywhere, even far away from the line.
                            if style.line_join == LineJoin::MiterClip
                                && expected
                                && !is_beside(&path, point(x, y) / scale)
                                && !is_in_clipped_tip(&path, point(x, y) / scale)
                            {
                                continue;
                            }
                            // And where curves are tighter than the stroke is wide, its outlines can
                            // cancel each other out.
                            let is_near_beside = |reach: f32| {
                                (0..8).any(|step| {
                                    let (sin, cos) =
                                        (step as f32 * std::f32::consts::PI / 4.).sin_cos();
                                    let near = point(x + cos * reach, y + sin * reach);
                                    is_beside(&path, near / scale)
                                })
                            };
                            if is_covered && (is_near_beside(0.) || is_near_beside(reach)) {
                                continue;
                            }
                            let is_at_edge = (0..16).any(|step| {
                                let (sin, cos) =
                                    (step as f32 * std::f32::consts::PI / 8.).sin_cos();
                                [reach, reach / 2.].into_iter().any(|reach| {
                                    let near = point(x + cos * reach, y + sin * reach);
                                    outline(near / scale) != expected
                                })
                            });
                            if !is_at_edge {
                                wrong += 1;
                                if wrong == 1 {
                                    failures.push(format!(
                                        "{name}, {scale}x, {options:?}, {} dashes: ({}, {}) should be {expected}",
                                        dashes.len(),
                                        x / scale,
                                        y / scale,
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} failures:\n{}",
            failures.len(),
            failures[..failures.len().min(40)].join("\n")
        );
    }
    #[test]
    fn parts_out_of_sight_do_not_change_strokes() {
        for (name, draw) in LINES.into_iter().chain(CORNERS) {
            for style in styles() {
                for width in [2., 6., 20.] {
                    let options = StrokeOptions {
                        line_width: width,
                        ..style
                    };
                    let path = build(draw, options, &[]).build().unwrap();
                    let everything = path.bin(1., EVERYWHERE);
                    for (x, y) in (0..16).map(|index| (index % 4, index / 4)) {
                        let origin = point(x as f32 * 25., y as f32 * 25.);
                        let visible = Bounds::new(origin, crate::size(25., 25.));
                        let part = path.bin(1., visible.map(ScaledPixels));
                        for index in 0..150 {
                            let offset = point(index as f32 * 0.618_034, index as f32 * 0.414_214)
                                .map(|share| share.fract() * 25.);
                            let at = origin + offset;
                            let is_covered = covers(&part, width / 2., at);
                            if is_covered == covers(&everything, width / 2., at) {
                                continue;
                            }
                            // Pieces may round differently.
                            let is_at_edge = (0..8).any(|step| {
                                let angle = step as f32 * std::f32::consts::PI / 4.;
                                let near = at + point(angle.cos(), angle.sin()) * 0.03;
                                covers(&everything, width / 2., near) == is_covered
                            });
                            assert!(is_at_edge, "{name}, {options:?}: {at:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn tiny_dashes_keep_their_size() {
        for (width, [dash, gap]) in [
            (0.14, [0.01, 0.09]),
            (0.14, [0.2, 0.2]),
            (0.02, [0.03, 0.05]),
            (0.25, [0.1, 0.3]),
        ] {
            for (line_cap, longer) in [(LineCap::Butt, 0.), (LineCap::Square, width)] {
                let options = StrokeOptions {
                    line_width: width,
                    line_cap,
                    ..Default::default()
                };
                let line: Draw = |path| {
                    path.move_to(point(px(2.), px(20.3)));
                    path.line_to(point(px(12.), px(20.3)));
                };
                let path = build(line, options, &[px(dash), px(gap)]).build().unwrap();
                let crate::path::PathShape::Stroke { line, contours, .. } = &path.shape else {
                    unreachable!()
                };
                let mut pieces = Vec::new();
                let everywhere = EVERYWHERE.map(|length| length.0);
                let mut shaper = Shaper::new(&options, 1., everywhere, &mut pieces);
                let mut start = 0;
                for contour in contours.iter() {
                    shaper.add_contour(&line[start..contour.end], contour.closed);
                    start = contour.end;
                }
                shaper.finish();
                let radius = width / 2.;
                let area = |piece: &PathCurve| {
                    assert!(piece.sign != 0., "{piece:?} hides other hairlines");
                    let along = piece.p1 - piece.p0;
                    width * along.x.hypot(along.y) + PI as f32 * radius * radius
                };
                // In each pixel, up to half of a dot can be missing or too much, and pieces on the
                // edge can count for either side.
                let half_dot = PI as f32 * radius * radius / 2.;
                let pixels = 10.;
                let covered: f32 = pieces.iter().map(area).sum();
                // The last dash can be far shorter than the others.
                let length: f32 = line.iter().map(|c| c.end().x - c.start().x).sum();
                let expected = (length + longer * contours.len() as f32) * width;
                let is_shorter_than_dot = dash + longer < PI as f32 / 2. * radius;
                let tolerance = if is_shorter_than_dot {
                    pixels * half_dot
                } else {
                    0.01 * expected
                };
                assert!(
                    (covered - expected).abs() < tolerance,
                    "{covered} instead of {expected}: {options:?}, {dash} long, {} pieces",
                    pieces.len(),
                );
                for pixel in 2..12 {
                    let is_inside = |piece: &&PathCurve| piece.p0.x.floor() == pixel as f32;
                    let covered: f32 = pieces.iter().filter(is_inside).map(area).sum();
                    let expected = (dash + longer) * width / (dash + gap);
                    let one = (dash + longer) * width;
                    assert!(
                        (covered - expected).abs() <= half_dot + one,
                        "{pixel}: {covered} instead of {expected}: {options:?}, {dash} long"
                    );
                }
            }
        }
    }

    #[test]
    fn clips_do_not_move_tiny_dashes() {
        // Each dash is followed by one that is far to the right.
        let draw: Draw = |path| {
            for index in 0..24 {
                let (x, y) = (
                    10.02 + 0.12 * (index % 8) as f32,
                    10.15 + 0.3 * (index / 8) as f32,
                );
                for x in [x, x + 30.] {
                    path.move_to(point(px(x), px(y)));
                    path.line_to(point(px(x + 0.1), px(y)));
                }
            }
        };
        let options = StrokeOptions {
            line_width: 0.28,
            ..Default::default()
        };
        let path = build(draw, options, &[]).build().unwrap();
        let dots = |width: f32| {
            let visible = Bounds::new(Point::default(), crate::size(width, 64.));
            let tiles = path.bin(1., visible.map(ScaledPixels));
            let mut dots: Vec<_> = tiles
                .curves()
                .iter()
                .map(|dot| [dot.p0.x, dot.p0.y])
                .collect();
            dots.retain(|dot| dot[0] < 20.);
            dots.sort_by(|a, b| a.partial_cmp(b).unwrap());
            dots.dedup();
            dots
        };
        // About half of a dot is as large as a dash.
        assert!((10..=12).contains(&dots(64.).len()), "{:?}", dots(64.));
        assert_eq!(dots(64.), dots(25.));
    }

    #[test]
    fn short_hairlines_keep_their_tips() {
        let draw: Draw = |path| {
            path.move_to(point(px(28.425), px(30.5)));
            path.line_to(point(px(28.5), px(30.5)));
            let (sin, cos) = 174_f32.to_radians().sin_cos();
            path.line_to(point(px(28.5 + 0.075 * cos), px(30.5 + 0.075 * sin)));
        };
        for (miter_limit, is_covered) in [(20., true), (4., false)] {
            let options = StrokeOptions {
                line_width: 0.28,
                miter_limit,
                ..Default::default()
            };
            let path = build(draw, options, &[]).build().unwrap();
            let tiles = path.bin(1., EVERYWHERE);
            for x in [29., 30.] {
                assert_eq!(covers(&tiles, 0.14, point(x, 30.45)), is_covered, "{x}");
            }
        }
    }

    #[test]
    fn square_dots_of_hairlines_keep_their_size() {
        let draw: Draw = |path| {
            path.move_to(point(px(28.5), px(30.5)));
            path.line_to(point(px(28.5), px(30.5)));
        };
        let options = StrokeOptions {
            line_width: 0.2,
            line_cap: LineCap::Square,
            ..Default::default()
        };
        let path = build(draw, options, &[]).build().unwrap();
        let tiles = path.bin(1., EVERYWHERE);
        let [dot] = tiles.curves() else {
            panic!("{:?}", tiles.curves());
        };
        assert!(dot.sign != 0., "{dot:?} hides other hairlines");
        let area = 0.2 * (dot.p1.x - dot.p0.x) + PI as f32 * 0.1 * 0.1;
        assert!((area - 0.2 * 0.2).abs() < 1e-4, "{area}");
    }

    /// The tangent of the curve is just within the miter limit, but segments along it only have about
    /// the same direction.
    #[test]
    fn miters_depend_on_the_exact_direction_of_curves() {
        let at = |x: f32, y: f32| point(px(x), px(y));
        let options = StrokeOptions {
            line_width: 20.,
            ..Default::default()
        };
        let mut path = PathBuilder::default().with_style(PathStyle::Stroke(options));
        path.move_to(at(20., 64.));
        path.curve_to(at(120., 84.), at(70., 64.));
        path.line_to(at(70.39046, 90.23642));
        let tiles = path.build().unwrap().bin(1., EVERYWHERE);
        assert!(covers(&tiles, 10., point(149.5, 88.5)));
        assert!(!covers(&tiles, 10., point(162., 88.5)));
    }

    /// However short a handle is, the curve starts in its direction.
    #[test]
    fn round_corners_after_curves_have_no_gaps_near_flat_ends() {
        let draw: Draw = |path| {
            path.move_to(point(px(30.9), px(62.8)));
            path.line_to(point(px(31.3), px(63.3)));
            path.curve_to(point(px(30.3), px(64.2)), point(px(31.1), px(64.5)));
            path.line_to(point(px(30.3), px(65.1)));
        };
        let options = StrokeOptions {
            line_width: 20.,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Round,
            miter_limit: 4.,
        };
        let path = build(draw, options, &[]).build().unwrap();
        let tiles = path.bin(3., EVERYWHERE);
        // Beside the very end of the curve, on the outside.
        let end = point(30.3, 64.2);
        let along = point(-0.8, -0.3) * (1. / 0.8f32.hypot(0.3));
        let position = end + point(along.y, -along.x) * 9.5 - along * 0.05;
        assert!(outline(draw, &options, &[])(position));
        assert!(covers(&tiles, path.stroke_radius() * 3., position * 3.));
    }

    #[test]
    fn insides_of_tight_curves_have_no_gaps() {
        // Turns around within a fraction of a pixel.
        let draw: Draw = |path| {
            path.move_to(point(px(48.228), px(71.558)));
            path.cubic_bezier_to(
                point(px(48.029), px(72.245)),
                point(px(48.237), px(70.593)),
                point(px(48.254), px(72.313)),
            );
            path.line_to(point(px(48.697), px(72.032)));
        };
        let options = StrokeOptions {
            line_width: 6.,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Bevel,
            miter_limit: 4.,
        };
        let path = build(draw, options, &[]).build().unwrap();
        let tiles = path.bin(3., EVERYWHERE);
        let position = point(45.618, 72.015);
        assert!(outline(draw, &options, &[])(position));
        assert!(covers(&tiles, path.stroke_radius() * 3., position * 3.));
    }

    #[test]
    fn strokes_without_a_radius_on_the_gpu_are_left_out() {
        for line_width in [f32::from_bits(1), f32::MIN_POSITIVE] {
            for line_cap in [LineCap::Butt, LineCap::Round] {
                let options = StrokeOptions {
                    line_width,
                    line_cap,
                    line_join: LineJoin::Round,
                    miter_limit: 4.,
                };
                let path = build(LINES[0].1, options, &[]).build().unwrap();
                assert!(path.bin(1., EVERYWHERE).tiles().is_empty(), "{options:?}");
            }
        }
    }

    #[test]
    fn tiny_loops_in_curves_turn_the_stroke_around() {
        let options = StrokeOptions {
            line_width: 20.,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Bevel,
            miter_limit: 4.,
        };
        fn draw(path: &mut PathBuilder, height: f32) {
            path.move_to(point(px(20.), px(20.)));
            path.cubic_bezier_to(
                point(px(30.), px(20.)),
                point(px(30.01), px(20. - height)),
                point(px(19.99), px(20. - height)),
            );
        }
        // The first ones make loops that are only a hundredth of a pixel wide. The last one goes back and
        // forth on a line.
        let loops: [Draw; 4] = [
            |path| draw(path, 0.05),
            |path| draw(path, -0.05),
            |path| draw(path, 0.001),
            |path| draw(path, 0.),
        ];
        for (index, draw) in loops.into_iter().enumerate() {
            let tiles = build(draw, options, &[])
                .build()
                .unwrap()
                .bin(1., EVERYWHERE);
            for position in [
                point(17.5, 18.5),
                point(17.5, 21.5),
                point(32.5, 18.5),
                point(32.5, 21.5),
            ] {
                assert!(
                    outline(draw, &options, &[])(position),
                    "{index}, {position:?}"
                );
                assert!(covers(&tiles, 10., position), "{index}, {position:?}");
            }
        }
    }

    #[test]
    fn strokes_turn_where_curves_almost_stop() {
        // Halfway, it only goes sideways for a moment.
        let draw: Draw = |path| {
            path.move_to(point(px(48.), px(50.)));
            path.cubic_bezier_to(
                point(px(52.), px(50.0001)),
                point(px(52.), px(50.)),
                point(px(48.), px(50.0001)),
            );
        };
        let options = StrokeOptions {
            line_width: 20.,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Bevel,
            miter_limit: 4.,
        };
        let tiles = build(draw, options, &[])
            .build()
            .unwrap()
            .bin(3., EVERYWHERE);
        for (x, y) in [(57.5, 47.5), (42.5, 52.5)] {
            assert!(covers(&tiles, 30., point(x, y) * 3.), "{x}, {y}");
        }
    }

    #[test]
    fn sudden_turns_are_the_same_everywhere() {
        // Goes sideways for a moment, soon after its start.
        fn draw(path: &mut PathBuilder, x: f32) {
            path.move_to(point(px(x), px(0.)));
            path.cubic_bezier_to(
                point(px(x + 122.09375), px(0.000005)),
                point(px(x + 0.03125), px(0.000005 / 3.)),
                point(px(x - 1.9375), px(0.00001 / 3.)),
            );
        }
        let options = StrokeOptions {
            line_width: 20.,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Bevel,
            miter_limit: 4.,
        };
        let draws: [(f32, Draw); 3] = [
            (20., |path| draw(path, 20.)),
            (1000., |path| draw(path, 1000.)),
            (8000., |path| draw(path, 8000.)),
        ];
        for (x, draw) in draws {
            let tiles = build(draw, options, &[])
                .build()
                .unwrap()
                .bin(1., EVERYWHERE);
            assert!(covers(&tiles, 10., point(x - 5.5, 0.5)), "{x}");
        }
    }

    #[test]
    fn caps_follow_the_shortest_handles() {
        let at = |x: f32, y: f32| point(px(x), px(y));
        let options = StrokeOptions {
            line_width: 20.,
            line_cap: LineCap::Square,
            ..Default::default()
        };
        let mut path = PathBuilder::default().with_style(PathStyle::Stroke(options));
        path.move_to(at(40., 40.));
        path.cubic_bezier_to(at(80., 40.), at(40., 40.0001), at(60., 50.));
        let tiles = path.build().unwrap().bin(1., EVERYWHERE);
        for (x, y, is_covered) in [(31.5, 31.5, true), (48.5, 31.5, true), (29., 40., false)] {
            assert_eq!(covers(&tiles, 10., point(x, y)), is_covered, "({x}, {y})");
        }
    }

    /// Where one curve goes on like the previous one, there is no corner that needs precise directions.
    /// And wide strokes list only the segments that are nearest to some pixel in a tile.
    #[test]
    fn pieces_of_smooth_curves_are_few() {
        let count = |options: StrokeOptions, scale: f32| {
            let path = build(WAVE, options, &[]).build().unwrap();
            let crate::path::PathShape::Stroke { line, .. } = &path.shape else {
                unreachable!()
            };
            let mut pieces = Vec::new();
            let visible = EVERYWHERE.map(|length| length.0);
            let mut shaper = Shaper::new(&options, scale, visible, &mut pieces);
            shaper.add_contour(line, false);
            shaper.finish();
            (pieces.len(), path.bin(scale, EVERYWHERE).curves().len())
        };
        for (line_width, scale, most_pieces, most_listed) in [
            (2., 0.5, 70, 90),
            (2., 2., 120, 250),
            (12., 0.5, 90, 180),
            (12., 2., 160, 600),
        ] {
            let options = StrokeOptions {
                line_width,
                ..Default::default()
            };
            let (pieces, listed) = count(options, scale);
            assert!(
                pieces <= most_pieces && listed <= most_listed,
                "{pieces} pieces, listed {listed} times, {line_width} wide at {scale}x"
            );
        }
    }

    #[test]
    fn pieces_of_huge_strokes_are_few() {
        let bend: Draw = |path| {
            path.move_to(point(px(8.), px(8.)));
            path.line_to(point(px(16.), px(8.)));
            path.line_to(point(px(16.), px(16.)));
        };
        for line_width in [1e4, 1e6, 2e8, 1e20] {
            let options = StrokeOptions {
                line_width,
                line_cap: LineCap::Round,
                line_join: LineJoin::Bevel,
                ..Default::default()
            };
            let path = build(bend, options, &[]).build().unwrap();
            let crate::path::PathShape::Stroke { line, .. } = &path.shape else {
                unreachable!()
            };
            // Around the line, and around the edge.
            for origin in [point(0., 0.), point(line_width / -2., 0.)] {
                let mut pieces = Vec::new();
                let visible = Bounds::new(origin, crate::size(100., 100.));
                let mut shaper = Shaper::new(&options, 1., visible, &mut pieces);
                shaper.add_contour(line, false);
                shaper.finish();
                assert!(
                    pieces.len() < 50,
                    "{} pieces, {line_width} wide, at {origin:?}",
                    pieces.len()
                );
            }
        }
    }

    #[test]
    fn huge_strokes_end_where_they_should() {
        let line: Draw = |path| {
            path.move_to(point(px(20.), px(20.)));
            path.line_to(point(px(20.), px(40.)));
        };
        let bend: Draw = |path| {
            path.move_to(point(px(20.), px(20.)));
            path.line_to(point(px(40.), px(20.)));
            path.line_to(point(px(40.), px(40.)));
        };
        let diagonal: Draw = |path| {
            path.move_to(point(px(20.2), px(20.)));
            path.line_to(point(px(40.2), px(40.)));
        };
        let is_in_line = |_: f32, y: f32| (20. ..40.).contains(&y);
        let is_in_diagonal = |x: f32, y: f32| (40.2..80.2).contains(&(x + y));
        // The bevel is far away, and so is everything between it and the corner.
        let is_in_bend = |x: f32, y: f32| {
            (20. ..40.).contains(&x) || (20. ..40.).contains(&y) || x > 40. && y < 20.
        };
        let shapes: [(&str, Draw, fn(f32, f32) -> bool); 3] = [
            ("line", line, is_in_line),
            ("diagonal", diagonal, is_in_diagonal),
            ("bend", bend, is_in_bend),
        ];
        for line_width in [1e3, 1e5, 1e7, 1e9, 1e12] {
            for (name, draw, is_inside) in shapes {
                let options = StrokeOptions {
                    line_width,
                    line_join: LineJoin::Bevel,
                    ..Default::default()
                };
                let path = build(draw, options, &[]).build().unwrap();
                let visible = Bounds::new(point(0., 0.), crate::size(64., 64.));
                let tiles = path.bin(1., visible.map(ScaledPixels));
                for (x, y) in (0..64 * 64).map(|index| (index % 64, index / 64)) {
                    let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
                    assert_eq!(
                        covers(&tiles, line_width / 2., point(x, y)),
                        is_inside(x, y),
                        "{name}, {line_width} wide: ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn bounds_fit_around_tight_curves() {
        let halfway: Draw = |path| {
            // Halfway, its cross section reaches farther than its ends do.
            path.move_to(point(px(20.), px(20.)));
            path.cubic_bezier_to(
                point(px(30.), px(30.)),
                point(px(29.), px(20.)),
                point(px(21.), px(30.)),
            );
        };
        let near_end: Draw = |path| {
            path.move_to(point(px(100.), px(100.)));
            path.cubic_bezier_to(
                point(px(2100.381), px(603.01)),
                point(px(2116.127), px(600.)),
                point(px(2100.254), px(603.)),
            );
        };
        // It turns within much less than a sixteenth of it.
        let sudden: Draw = |path| {
            path.move_to(point(px(100.), px(100.)));
            path.cubic_bezier_to(
                point(px(1099.95), px(399.99)),
                point(px(1100.08), px(399.99)),
                point(px(1099.88), px(399.99)),
            );
        };
        // It stops halfway, but doesn't turn.
        let pause: Draw = |path| {
            path.move_to(point(px(50.), px(120.)));
            path.cubic_bezier_to(
                point(px(150.), px(120.)),
                point(px(150.), px(120.)),
                point(px(50.), px(120.)),
            );
        };
        // Halfway, it goes back for much less than a thousandth of it.
        let tiny_loop: Draw = |path| {
            path.move_to(point(px(0.), px(0.)));
            path.cubic_bezier_to(
                point(px(10.), px(0.)),
                point(px(10.00001), px(0.05)),
                point(px(-0.00001), px(0.05)),
            );
        };
        // It almost stops soon after its start, and goes sideways there.
        let early: Draw = |path| {
            path.move_to(point(px(20.), px(0.)));
            path.cubic_bezier_to(
                point(px(142.09375), px(0.000005)),
                point(px(20.03125), px(0.000005 / 3.)),
                point(px(18.0625), px(0.00001 / 3.)),
            );
        };
        for (name, draw, line_width, left, right) in [
            ("tiny loop", tiny_loop, 40., -15., 25.),
            ("early", early, 20., 10., 142.09),
            ("halfway", halfway, 40., 5.06, 44.94),
            ("near end", near_end, 200., 75.94, 2200.35),
            ("sudden", sudden, 200., 71.27, 1128.17),
            ("pause", pause, 160., 50., 150.),
        ] {
            let options = StrokeOptions {
                line_width,
                ..Default::default()
            };
            let path = build(draw, options, &[]).build().unwrap();
            let bounds = path.bin(1., EVERYWHERE).bounds();
            for (actual, expected) in [(bounds.left().0, left), (bounds.right().0, right)] {
                assert!((actual - expected).abs() < 0.1_f32, "{name}: {bounds:?}");
            }
        }
    }

    #[test]
    fn ends_follow_control_points_that_are_very_close() {
        let draw: Draw = |path| {
            path.move_to(point(px(100.), px(100.)));
            path.cubic_bezier_to(
                point(px(200.), px(200.)),
                point(px(100.001), px(100.)),
                point(px(100.), px(200.)),
            );
        };
        for scale in [0.5, 1., 7.] {
            let options = |line_cap| StrokeOptions {
                line_width: 80.,
                line_cap,
                ..Default::default()
            };
            let path = build(draw, options(LineCap::Square), &[]).build().unwrap();
            let tiles = path.bin(scale, EVERYWHERE);
            let covers = |x, y| covers(&tiles, 40. * scale, point(x, y) * scale);
            for (x, y) in [(61., 61.), (65.5, 65.5), (61., 139.)] {
                assert!(covers(x, y), "({x}, {y}), {scale}x");
            }
            for (x, y) in [(59., 61.), (59., 139.), (80., 59.)] {
                assert!(!covers(x, y), "({x}, {y}), {scale}x");
            }

            let path = build(draw, options(LineCap::Butt), &[]).build().unwrap();
            let tiles = path.bin(scale, EVERYWHERE);
            let covers = |x, y| super::tests::covers(&tiles, 40. * scale, point(x, y) * scale);
            assert!(covers(101., 62.), "{scale}x");
            assert!(!covers(98., 62.), "{scale}x");
        }
    }
}
