//! Strokes as lines of points that the GPU draws by itself.
//!
//! The line through the middle of a stroke is split into straight segments. The GPU draws each of
//! them as a few triangles: a strip along its middle, which the stroke covers entirely, and one
//! along each edge, where pixels are covered in part. Where two segments meet, they either both
//! end at the line through the middle of the turn ([`StrokePoint::SHARED`]), or a fan of triangles
//! fills the gap between them on the outside of the turn. The ends of a line get such a fan for
//! their cap. [`StrokeMesh::fans`] lists the points with a fan.
//!
//! Each edge triangle carries the index of the segment's first point. The pixel shader reads
//! that point and its neighbors to measure the distance to the segment and to the lines that
//! cut it off at a flat end or a corner. Middle triangles only need the paint index.
//!
//! Parts of a stroke overlap on the inside of tight turns and where it crosses itself. The depth
//! buffer keeps them from blending with each other where that would show. The middle strips are
//! at one depth and are drawn first, so no edge is drawn over them. For a stroke that nothing
//! shows through, that is all: where two of its edges share a pixel, each covers its part of it.
//! A translucent stroke would be darker there, so its edges fall off below the middles towards
//! the outside, and are drawn twice: once for their depths only, which leaves the one that is
//! deepest inside of the stroke in each pixel, and then for their colors where the depth is
//! exactly theirs. See [`StrokeGroupKind`](crate::StrokeGroupKind).
//!
//! So unlike for tiles of curves (see [`winding`](super::winding)), neither the CPU nor the GPU
//! has more to do for wider strokes, apart from filling them.
//!
//! What that gives up: no pixel adds up what a stroke covers of it. A segment tells what it and
//! the segments next to it cover of a pixel together. Parts of a stroke that aren't next to each
//! other know nothing of each other, so where two of them have an edge in the same pixel, each
//! covers its share of what the other one left, as if both were spread evenly over the pixel
//! (or, in a stroke that shows what is below it, only the one that is deepest inside is drawn).
//! That is a little off where a stroke lies right beside or over itself, as in dense hatching
//! with one line, and a part that covers less of a pixel than the target can tell adds nothing
//! there. The tiles are exact for those.

use super::{CenterCurve, Contour, StrokeOptions, stroke::sideways_bend};
use crate::{Bounds, Point, ScaledPixels, StrokePaint, StrokePoint, point};
use lyon_path::{LineCap, LineJoin};
use std::cell::RefCell;

/// Centerline data cached with the path. The paint index belongs to a
/// particular draw and is added only when streaming points to the GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MeshPoint {
    position: Point<f32>,
    direction: Point<f32>,
    length: f32,
    kind: u32,
}

/// Which edge shaders can draw the joins that the mesh actually uses.
#[derive(Debug, Default)]
#[cfg_attr(test, derive(PartialEq))]
struct EdgeFlags {
    simple: bool,
    wide_uncut: bool,
}

/// A stroke's points for one display scale.
#[derive(Debug, Default)]
#[cfg_attr(test, derive(PartialEq))]
pub(crate) struct StrokeMesh {
    /// The box around what its segments cover.
    painted_bounds: Bounds<ScaledPixels>,
    points: Vec<MeshPoint>,
    radius: f32,
    miter_limit: f32,
    /// The cap and the join, as in [`StrokePaint::shape`].
    shape: u32,
    edges: EdgeFlags,
}

impl StrokeMesh {
    pub(crate) fn painted_bounds(&self) -> Bounds<ScaledPixels> {
        self.painted_bounds
    }

    pub(crate) fn point_count(&self) -> usize {
        self.points.len()
    }

    pub(crate) fn segment_count(&self) -> usize {
        self.points
            .iter()
            .filter(|point| point.kind & StrokePoint::SKIPPED == 0)
            .count()
    }

    pub(crate) fn write_points(
        &self,
        offset: Point<f32>,
        stroke: u32,
        mut write: impl FnMut(StrokePoint),
    ) {
        for &MeshPoint {
            position,
            direction,
            length,
            kind,
        } in &self.points
        {
            write(StrokePoint {
                position: position + offset,
                direction,
                length,
                kind,
                stroke,
            });
        }
    }

    pub(crate) fn simple_edges(&self) -> bool {
        self.edges.simple
    }

    pub(crate) fn wide_uncut(&self) -> bool {
        self.edges.wide_uncut
    }

    pub(crate) fn radius(&self) -> f32 {
        self.radius
    }

    pub(crate) fn miter_limit(&self) -> f32 {
        self.miter_limit
    }

    pub(crate) fn shape(&self) -> u32 {
        self.shape
    }

    /// Adds the parts of the fans for the caps and joins at [`StrokePoint::FANNED`] points to
    /// `fans`, in order: the index of the point after `first`, the index of the part shifted by
    /// [`StrokePoint::FAN_PART_SHIFT`], and one less than how many parts the fan has shifted by
    /// [`StrokePoint::FAN_COUNT_SHIFT`]. Only strokes that show what is below them are drawn
    /// with them, so they aren't kept.
    pub(crate) fn fans(&self, first: u32, fans: &mut Vec<u32>) {
        let widest_part = widest_fan_part(self.radius);
        let mut before = point(1., 0.);
        for (index, point) in self.points.iter().enumerate() {
            let after = point.direction;
            if point.kind & StrokePoint::FANNED != 0 {
                // Round ones have as many parts as it takes for their straight sides to be near
                // the circle. The others have three: flat caps side by side, and corners that
                // are cut off one beside each segment and one along the cut.
                let parts = match point.kind & StrokePoint::END_MASK {
                    StrokePoint::END_ROUND => (std::f32::consts::PI / widest_part).ceil(),
                    StrokePoint::END_JOIN_ROUND => {
                        let sine = before.x * after.y - before.y * after.x;
                        let cosine = before.x * after.x + before.y * after.y;
                        round_fan_parts(sine, cosine, widest_part)
                    }
                    // A short butt-capped segment can leave the next segment's end
                    // exposed on the inside of a turn. Add the strip across that end.
                    StrokePoint::END_BUTT => {
                        let last = point.kind & StrokePoint::SKIPPED != 0;
                        let joint = &self.points[if last { index - 1 } else { index + 1 }];
                        let length = if last { joint.length } else { point.length };
                        if joint.kind & StrokePoint::TIGHT != 0 && length < self.radius {
                            4.
                        } else {
                            3.
                        }
                    }
                    _ => 3.,
                };
                let parts = (parts as u32).clamp(1, StrokePoint::MAX_FAN_PARTS);
                fans.extend((0..parts).map(|part| {
                    (first + index as u32)
                        | part << StrokePoint::FAN_PART_SHIFT
                        | (parts - 1) << StrokePoint::FAN_COUNT_SHIFT
                }));
            }
            before = after;
        }
    }
}

/// Half the diagonal of a device pixel, rounded up as in the Metal shaders.
const PIXEL_REACH: f32 = 0.7072;

/// How far the triangles of a stroke with the given radius reach from its line, in device
/// pixels: past its edge by what a pixel reaches from its center, and a little more.
fn stroke_reach(radius: f32) -> f32 {
    radius + PIXEL_REACH + 1. / 16.
}

/// How far around a part of a round fan can go for its sides to be within [`FAN_FLATNESS`] of
/// the circle.
fn widest_fan_part(radius: f32) -> f32 {
    2. * (1. - FAN_FLATNESS / stroke_reach(radius)).max(0.).acos()
}

/// Many fanned joins need just two parts. For an acute turn with tangent
/// t, integrating 1/(1+x²) from zero to t bounds the angle between
/// t/(1+t²) and t. Compare without dividing by the cosine. Near either
/// subdivision boundary keep the original rounding, with a margin of
/// one hundredth of a part on each side.
fn round_fan_parts(sine: f32, cosine: f32, widest: f32) -> f32 {
    let sine = sine.abs();
    if cosine > 0.
        && sine < 1.99 * widest * cosine
        && sine * cosine > 1.01 * widest * (sine * sine + cosine * cosine)
    {
        2.
    } else {
        (sine.atan2(cosine) / widest).ceil()
    }
}

/// How far a segment may be from the curve it replaces, in device pixels. Pixels at edges are off
/// by up to this share.
const FLATNESS: f64 = 0.08;

/// How far the points of a line that goes back and forth may be from the line through its first
/// segment for it to count as straight, in device pixels, and the sine of the angle of a turn
/// that counts as turning right back.
const STRAIGHT_DISTANCE: f64 = 1e-4;
const STRAIGHT_SINE: f64 = 1e-4;
/// Even within rounding error, keep turns of about a degree or more. A very
/// short step can still set the direction of a wide cap or corner.
const MAX_ROUNDED_SINE: f64 = 1. / 64.;

/// How far a point may be from a segment that replaces the ones it was between, in device pixels.
/// Lines that are zoomed out have many more points than pixels.
const MERGE_DISTANCE: f64 = 0.04;

/// A corner that covers less than this many pixels more or less than a round one is drawn as one.
const NEGLIGIBLE_AREA: f64 = 0.01;

/// How many segments a curve is split into evenly, and at most.
const MAX_EVEN_SEGMENTS: usize = 1024;
const MAX_SEGMENTS: usize = 32 * MAX_EVEN_SEGMENTS;

/// How many times a curve can be halved. Each time, the halves need half as many segments, until
/// rounding prevents that.
const MAX_DEPTH: u32 = 64;

/// Maximum squared bend for a single segment.
const FLAT_BEND_SQUARED: f64 = (4. * FLATNESS) * (4. * FLATNESS);

/// The smallest positive n with sideways bend / (4 n²) <= FLATNESS.
/// Compare squared bends directly for common counts. Within a few ulps
/// of each threshold use the original roots to keep the same rounding.
#[inline]
fn quadratic_segments(sideways_squared: f64) -> Option<usize> {
    const ONE: f64 = FLAT_BEND_SQUARED;
    const TWO: f64 = 16. * ONE;
    const THREE: f64 = 81. * ONE;
    const SLACK: f64 = 16. * f64::EPSILON;
    if sideways_squared < ONE {
        return Some(1);
    }
    if sideways_squared > ONE * (1. + SLACK) && sideways_squared < TWO * (1. - SLACK) {
        return Some(2);
    }
    if sideways_squared > TWO * (1. + SLACK) && sideways_squared < THREE * (1. - SLACK) {
        return Some(3);
    }
    let count = (sideways_squared.sqrt() / (4. * FLATNESS)).sqrt();
    if count.is_nan() || count > MAX_EVEN_SEGMENTS as f64 {
        return None;
    }
    // Round a positive, bounded count up without a libm call.
    let whole = count as usize;
    Some(whole + usize::from(count > whole as f64))
}

/// How far outside of the visible area segments can end. With ends that are much farther away, the
/// GPU could not tell neighboring pixels apart, because it calculates in `f32`.
const NEARBY: f64 = 4096.;

/// How far from the origin strokes can be, in device pixels. See `winding::MAX_STROKE_EXTENT`.
const MAX_STROKE_EXTENT: f32 = (1_u64 << 40) as f32;

// What is at a point of a line, until `finish` tells the GPU more.
/// The line starts or ends here, with the cap of the stroke.
const CAP: u32 = 0;
/// The line goes on from here, but that part is out of sight.
const HIDDEN: u32 = 1;
/// A corner, with the join of the stroke.
const JOIN: u32 = 2;
/// The line turns here as a curve does, so the outside is round.
const SMOOTH: u32 = 3;
const KIND_MASK: u32 = 3;
/// No segment starts here.
const SKIPPED: u32 = 4;
/// The cap here is round, whatever that of the stroke is.
const ROUND: u32 = 8;
/// The cap here is flat, and at the point, whatever that of the stroke is.
const FLAT: u32 = 16;

thread_local! {
    /// The contour that is being split. Reusing it saves growing a new one for every stroke.
    static CONTOUR_SCRATCH: RefCell<Vec<Vertex>> = const { RefCell::new(Vec::new()) };
}

/// Splits the visible part of a stroke along `line`, in logical pixels, into segments.
pub(super) fn mesh_stroke(
    line: &[CenterCurve],
    contours: &[Contour],
    options: &StrokeOptions,
    scale: f32,
    visible: Bounds<ScaledPixels>,
) -> Option<StrokeMesh> {
    let radius = options.line_width / 2. * scale;
    if line.is_empty() || radius < f32::MIN_POSITIVE {
        return Some(StrokeMesh::default());
    }
    // Everything a segment draws is within this distance of it.
    let reach = f64::from(radius) * options.reach() + 1.;
    let visible = visible.map(|length| f64::from(length.0));
    let shown = [
        point(visible.origin.x - reach, visible.origin.y - reach),
        point(
            visible.origin.x + visible.size.width + reach,
            visible.origin.y + visible.size.height + reach,
        ),
    ];
    let mut points = Vec::new();
    let mut mesher = Mesher {
        scale: f64::from(scale),
        radius: f64::from(radius),
        cap: options.line_cap,
        shows_caps: options.line_cap != LineCap::Round,
        shows_joins: options.line_join != LineJoin::Round,
        straightens: options.line_join != LineJoin::MiterClip,
        shown,
        nearby: [
            shown[0] - point(NEARBY, NEARBY),
            shown[1] + point(NEARBY, NEARBY),
        ],
        max_extent: f64::from(MAX_STROKE_EXTENT) - reach,
        is_too_large: false,
        remaining: 0,
        line: CONTOUR_SCRATCH.take(),
        pending: None,
        cone: None,
        farthest: 0.,
        keeps_next: false,
        covered: [
            point(f32::INFINITY, f32::INFINITY),
            point(f32::NEG_INFINITY, f32::NEG_INFINITY),
        ],
        points: &mut points,
    };
    let mut start = 0;
    for contour in contours {
        let curves = line.get(start..contour.end).unwrap_or_default();
        mesher.add_contour(curves, contour.closed);
        start = contour.end;
    }
    let covered = mesher.covered;
    let is_too_large = mesher.is_too_large;
    CONTOUR_SCRATCH.set(std::mem::take(&mut mesher.line));
    if is_too_large {
        log::warn!(
            "stroke reaches farther than {MAX_STROKE_EXTENT} device pixels from the origin; skipping"
        );
        return Some(StrokeMesh::default());
    }

    let edges = finish(&mut points, options, radius)?;

    let corner = |p: Point<f32>| point(ScaledPixels(p.x), ScaledPixels(p.y));
    let painted_bounds = if points.is_empty() {
        Bounds::default()
    } else {
        // Simple edges have no square caps and every turn has cosine >= 0.5.
        // Even at a miter the outer edge is at most 1/cos(30°) times the
        // padded radius from the joint. Avoid using the full miter limit
        // when scheduling these strokes against their neighbors.
        let reach = if edges.simple {
            (reach as f32).min(1.16 * (radius + 1.))
        } else {
            reach as f32
        };
        Bounds::from_corners(
            corner(covered[0] - point(reach, reach)),
            corner(covered[1] + point(reach, reach)),
        )
    };
    let cap = match options.line_cap {
        LineCap::Butt => StrokePaint::CAP_BUTT,
        LineCap::Square => StrokePaint::CAP_SQUARE,
        LineCap::Round => StrokePaint::CAP_ROUND,
    };
    let join = match options.line_join {
        LineJoin::Round => StrokePaint::JOIN_ROUND,
        LineJoin::Bevel => StrokePaint::JOIN_BEVEL,
        LineJoin::Miter => StrokePaint::JOIN_MITER,
        LineJoin::MiterClip => StrokePaint::JOIN_MITER_CLIP,
    };
    Some(StrokeMesh {
        edges,
        painted_bounds,
        points,
        radius,
        miter_limit: options.miter_limit,
        shape: cap << StrokePaint::CAP_SHIFT | join << StrokePaint::JOIN_SHIFT,
    })
}

/// The cosine of the widest round turn that is [`StrokePoint::SHARED`]. The line through the
/// middle of a turn is the farther from the point on its outside the wider the turn is, and the
/// segments are drawn as far as there.
const WIDEST_ROUND_SHARED_TURN: f32 = -0.98;

/// The cosine of the widest turn that the GPU can tell the angle of, which it calculates in
/// `f32`: a twelfth of a degree short of turning right back. Wider ones are
/// [`StrokePoint::REVERSED`].
const WIDEST_SHARED_TURN: f32 = -1. + 1e-6;

/// The cosine of the widest round turn whose segments end at the line through the middle of it.
const WIDEST_ROUND_SMOOTH_TURN: f32 = -0.5;

/// How much of a pixel the tip of a pointed turn may cover beyond a round one for the GPU to
/// draw the round one as pointed.
const LARGEST_POINTED_TIP: f32 = 0.02;

/// How long each side of a segment is at least between two [`StrokePoint::SMOOTH`] turns, in
/// device pixels. A pixel there is drawn for one segment, which takes into account how the
/// stroke turns at its ends, but not at the points after those.
const SHORTEST_SMOOTH_SIDE: f32 = 0.25;

/// How far past a turn a segment that comes back along the one after it goes at least for the
/// turn to be [`StrokePoint::COVERED`], in device pixels: farther than any pixel that the turn is
/// in reaches.
const SHORTEST_PASS: f32 = 1.5;

/// How far beside such a turn that segment passes at most, in device pixels. The stroke shows
/// past its edge by as much where it goes around the point of the turn.
const WIDEST_COVERED_GAP: f32 = 1. / 64.;

/// How far the straight sides of the fans for round caps and joins may be from the circle, in
/// device pixels. Where two parts of a stroke overlap, the GPU is off by as much in telling which
/// of them covers more of a pixel.
const FAN_FLATNESS: f32 = 0.1;

/// What a pointed tip covers beyond a round turn, from the tangent of half
/// the angle. Use the same rounding test for the fast and general paths.
fn needs_round_tip(sine: f32, cosine: f32, radius: f32) -> bool {
    let tangent = sine.abs() / (1. + cosine).max(1e-6);
    let tip = radius * radius * tangent * tangent * tangent / (3. + 1.8 * tangent * tangent);
    tip > LARGEST_POINTED_TIP
}

/// Tells the GPU where the segment from each point goes and what is at the point, so that it
/// doesn't have to work that out for every vertex. Up to here, `kind` is one of [`CAP`],
/// [`HIDDEN`], [`JOIN`] and [`SMOOTH`], with [`SKIPPED`], [`ROUND`] and [`FLAT`].
///
/// Returns nothing if segments can't draw the stroke: where its line turns back by more than
/// [`WIDEST_SHARED_TURN`] at a corner with a tip, neither of the two segments there could tell
/// what the tip covers. A butt cap too close to a turn also needs tiles to antialias its edge.
/// Otherwise returns which edge shaders can draw the stroke. Simple edges
/// skip clipped corners, reversals and overlap with caps near tight turns.
/// Wide uncut edges also need no exact integration of small round caps.
fn finish(points: &mut [MeshPoint], options: &StrokeOptions, radius: f32) -> Option<EdgeFlags> {
    let mut simple_edges = true;
    // Match STROKE_WIDEST_EXACT_CAP in Metal. Check actual joins because
    // a miter can turn into a bevel at its limit. The fast path has only
    // round or unclipped miter joins.
    let mut wide_uncut = radius >= 2.5;
    let narrow = radius < StrokePaint::NARROW;
    // Fixed-size groups let the compiler normalize four directions at once.
    // The last point of each group starts the next one.
    let mut rest = &mut *points;
    while let Some(group) = rest.first_chunk_mut::<5>() {
        let offsets: [_; 4] = std::array::from_fn(|i| group[i + 1].position - group[i].position);
        let lengths = offsets.map(|offset| (offset.x * offset.x + offset.y * offset.y).sqrt());
        let scales = lengths.map(|length| 1. / length);
        for i in 0..4 {
            if lengths[i] > 0. {
                group[i].direction = offsets[i] * scales[i];
                group[i].length = lengths[i];
            }
        }
        rest = &mut rest[4..];
    }
    while let [first, second, ..] = rest {
        let offset = second.position - first.position;
        let length = (offset.x * offset.x + offset.y * offset.y).sqrt();
        if length > 0. {
            first.direction = offset * (1. / length);
            first.length = length;
        }
        rest = &mut rest[1..];
    }

    let cap = match options.line_cap {
        LineCap::Butt => StrokePoint::END_BUTT,
        LineCap::Square => StrokePoint::END_SQUARE,
        LineCap::Round => StrokePoint::END_ROUND,
    };
    let limit = options.miter_limit;
    let reach = stroke_reach(radius);
    // On the outside of a turn, the edges of the two segments meet farther from the point than
    // the stroke goes around it, by the cosine of half of the turn. Where that is far enough to
    // tell, a stroke that shows what is below it gets a fan there: this is the cosine of the
    // widest turn without one.
    let nearest_fanned = (1. - FAN_FLATNESS / reach).max(0.);
    let widest_unfanned = 2. * nearest_fanned * nearest_fanned - 1.;
    let mut before = point(1., 0.);
    let mut length_before = 0_f32;
    for index in 0..points.len() {
        let MeshPoint {
            position: _,
            direction: after,
            length,
            kind,
        } = points[index];
        let is_skipped = kind & SKIPPED != 0;
        let (sine, cosine) = (
            before.x * after.y - before.y * after.x,
            before.x * after.x + before.y * after.y,
        );
        // Whether the segments before and after the point can both end at the line through the
        // middle of the turn: their edges on the inside of the turn don't cross before the
        // middle of either.
        let shortest = length_before.min(length);
        let fits = reach * sine.abs() <= 0.5 * (shortest - SHORTEST_SMOOTH_SIDE) * (1. + cosine);
        // Otherwise, they go on to the point on the inside of the turn, and overlap there.
        let is_far_around = cosine < widest_unfanned;
        let is_reversed = cosine <= WIDEST_SHARED_TURN;
        // The interior of a gently bending curve has no caps, clipping
        // planes or reversals to check. With cosine >= 0.5 the miter
        // ratio is at most 1 / cos(30°), well inside a limit of two.
        let round = kind == SMOOTH || (kind == JOIN && options.line_join == LineJoin::Round);
        let miter = kind == JOIN && options.line_join == LineJoin::Miter && limit >= 2.;
        if (round || miter)
            && cosine >= 0.5
            && !narrow
            && (fits
                || (index > 0
                    && points[index - 1].kind & StrokePoint::END_MASK
                        >= StrokePoint::END_JOIN_ROUND
                    && index + 1 < points.len()
                    && points[index + 1].kind & KIND_MASK >= JOIN))
        {
            let shared = StrokePoint::SHARED
                | if fits {
                    StrokePoint::SMOOTH
                } else {
                    StrokePoint::TIGHT
                };
            points[index].kind = if miter {
                shared | StrokePoint::END_JOIN_MITER
            } else {
                shared
                    | StrokePoint::END_JOIN_ROUND
                    | if is_far_around && index < 1 << StrokePoint::FAN_PART_SHIFT {
                        StrokePoint::FANNED
                    } else {
                        0
                    }
                    | if needs_round_tip(sine, cosine, radius) {
                        StrokePoint::ROUNDED
                    } else {
                        0
                    }
            };
            before = after;
            length_before = length;
            continue;
        }
        // The points that only tell where a closed line goes on repeat others, and the first and
        // the last of them have nothing before or after them.
        let is_too_wide = is_reversed && !is_skipped;
        let (end, is_shared, has_fan) = match kind & KIND_MASK {
            HIDDEN => (StrokePoint::END_BUTT, false, false),
            CAP if kind & ROUND != 0 => (StrokePoint::END_ROUND, false, true),
            CAP if kind & FLAT != 0 => (StrokePoint::END_BUTT, false, true),
            CAP => (cap, false, true),
            // Along a curve, segments are too short for another join to show.
            SMOOTH | JOIN if kind & KIND_MASK == SMOOTH || options.line_join == LineJoin::Round => {
                (
                    StrokePoint::END_JOIN_ROUND,
                    cosine > WIDEST_SHARED_TURN,
                    is_far_around,
                )
            }
            _ => match options.line_join {
                // The tip is the radius divided by the cosine of half of the turn away.
                LineJoin::Miter | LineJoin::MiterClip
                    if limit > 1. && (1. + cosine) * limit * limit >= 2. =>
                {
                    if is_too_wide {
                        return None;
                    }
                    (StrokePoint::END_JOIN_MITER, true, false)
                }
                LineJoin::MiterClip if cosine < 1. - 1e-6 => {
                    if is_too_wide {
                        return None;
                    }
                    (
                        StrokePoint::END_JOIN_MITER_CLIP,
                        cosine > WIDEST_SHARED_TURN,
                        is_far_around,
                    )
                }
                LineJoin::Round | LineJoin::Bevel | LineJoin::Miter | LineJoin::MiterClip => (
                    StrokePoint::END_JOIN_BEVEL,
                    cosine > WIDEST_SHARED_TURN,
                    is_far_around,
                ),
            },
        };
        wide_uncut &= !matches!(
            end,
            StrokePoint::END_JOIN_BEVEL | StrokePoint::END_JOIN_MITER_CLIP
        );
        let is_round_join = end == StrokePoint::END_JOIN_ROUND;
        let is_rounded = is_shared && is_round_join && needs_round_tip(sine, cosine, radius);
        let has_tip = matches!(
            end,
            StrokePoint::END_JOIN_MITER | StrokePoint::END_JOIN_MITER_CLIP
        );
        // A corner that is cut off has no tip either where the line all but turns back.
        let fits = fits
            && (has_tip || cosine >= WIDEST_ROUND_SMOOTH_TURN)
            && (end != StrokePoint::END_JOIN_MITER_CLIP || cosine >= WIDEST_ROUND_SHARED_TURN);
        let is_smooth = is_shared && fits;
        // A cap is at a point where a line starts, or at the one after its last segment. The
        // points that only tell where a closed line goes on repeat others.
        let is_cap = end < StrokePoint::END_JOIN_ROUND;
        // A skipped join can be a copy used to close a contour. For narrow
        // strokes require cos >= 0.8, so tan(angle / 2) is at most 1/3.
        simple_edges &= if is_cap {
            end != StrokePoint::END_SQUARE
        } else {
            !is_skipped
                && cosine >= (if narrow { 0.8 } else { 0.5 })
                && matches!(
                    end,
                    StrokePoint::END_JOIN_ROUND | StrokePoint::END_JOIN_MITER
                )
        };
        if simple_edges && is_shared && (narrow || !fits) {
            // The previous point already has its final kind. The next one
            // still has its contour kind. Hidden ends act like butt caps.
            let starts =
                points[index - 1].kind & StrokePoint::END_MASK < StrokePoint::END_JOIN_ROUND;
            let ends = matches!(points[index + 1].kind & KIND_MASK, CAP | HIDDEN);
            if starts || ends {
                let distance = if starts && ends {
                    shortest
                } else if starts {
                    length_before
                } else {
                    length
                };
                simple_edges = if narrow {
                    // Narrow opaque edges also omit far-cap clipping. The
                    // adjacent strip extends at most reach / 3 past its joint
                    // along its axis and reach across it. Project both onto
                    // the capped segment and leave room for a whole pixel.
                    fits && distance > PIXEL_REACH + reach * (0.35 + sine.abs())
                } else {
                    // Only translucent strokes use simple wide edges. Depth
                    // chooses the owner. Project the cap's strip, padded by
                    // a pixel, onto its neighbor to rule out overlap.
                    radius >= 2.5 && (distance - 1.) * cosine > (radius + 1.) * sine.abs() + 1.
                };
            }
        }
        // At a butt cap the solid middle must start a pixel's reach inside the
        // stroke. If the next turn is closer, its own middle can cover that
        // pixel too. Let tiles integrate the cap and the turn together.
        if end == StrokePoint::END_BUTT && has_fan && radius >= StrokePaint::NARROW {
            let cap_length = if is_skipped { length_before } else { length };
            if cap_length < PIXEL_REACH {
                let joins = if is_skipped {
                    points[index - 1].kind & StrokePoint::END_MASK >= StrokePoint::END_JOIN_ROUND
                } else {
                    matches!(points[index + 1].kind & KIND_MASK, JOIN | SMOOTH)
                };
                if joins {
                    return None;
                }
            }
        }
        let has_fan =
            has_fan && (is_cap || !is_skipped) && index < 1 << StrokePoint::FAN_PART_SHIFT;
        points[index].kind = end
            | if has_fan { StrokePoint::FANNED } else { 0 }
            | if is_skipped { StrokePoint::SKIPPED } else { 0 }
            | if is_shared { StrokePoint::SHARED } else { 0 }
            | if is_shared && !fits {
                StrokePoint::TIGHT
            } else {
                0
            }
            | if is_reversed
                && matches!(
                    end,
                    StrokePoint::END_JOIN_ROUND | StrokePoint::END_JOIN_BEVEL
                )
            {
                StrokePoint::REVERSED
            } else {
                0
            }
            | if is_smooth { StrokePoint::SMOOTH } else { 0 }
            | if is_rounded { StrokePoint::ROUNDED } else { 0 };
        before = after;
        length_before = length;
    }
    let edges = EdgeFlags {
        simple: simple_edges,
        wide_uncut,
    };
    if simple_edges {
        return Some(edges);
    }
    // A reversal can expose a neighboring corner or be hidden by a later segment.
    for index in 1..points.len().saturating_sub(1) {
        let is_back = |point: &MeshPoint| {
            point.kind & (StrokePoint::REVERSED | StrokePoint::SKIPPED) == StrokePoint::REVERSED
        };
        let (way_back, pass) = (&points[index], &points[index + 1]);
        if !is_back(way_back) {
            continue;
        }
        // A bevel at a reversal cuts the stroke off flat. Where a tight turn
        // reaches past that cut, only tiles account for both ends of the overlap.
        if way_back.kind & StrokePoint::END_MASK == StrokePoint::END_JOIN_BEVEL {
            let previous = &points[index - 1];
            if (previous.kind & StrokePoint::TIGHT != 0 && previous.length < reach)
                || (pass.kind & StrokePoint::TIGHT != 0 && way_back.length < reach)
            {
                return None;
            }
        }
        // How far the turn is from the line that the last of the three segments is on.
        let gap = way_back.length
            * (way_back.direction.x * pass.direction.y - way_back.direction.y * pass.direction.x);
        // A round join can extend a full radius beyond the turn.
        let past = if way_back.kind & StrokePoint::END_MASK == StrokePoint::END_JOIN_ROUND {
            SHORTEST_PASS.max(radius + PIXEL_REACH)
        } else {
            SHORTEST_PASS
        };
        if is_back(pass) && pass.length >= way_back.length + past && gap.abs() <= WIDEST_COVERED_GAP
        {
            points[index].kind |= StrokePoint::COVERED;
        }
    }
    Some(edges)
}

/// A point of a line, and what is there: [`CAP`], [`JOIN`] or [`SMOOTH`].
#[derive(Clone, Copy, Debug)]
struct Vertex {
    position: Point<f64>,
    kind: u32,
}

/// The visible part of a segment.
struct Piece {
    from: Point<f64>,
    to: Point<f64>,
    /// Whether it starts or ends later or earlier than the segment, because that is too far away.
    is_cut: [bool; 2],
}

struct Mesher<'a> {
    scale: f64,
    /// In device pixels, like everything else here.
    radius: f64,
    cap: LineCap,
    /// Whether the direction of the line shows at its ends and corners, because they aren't round.
    shows_caps: bool,
    shows_joins: bool,
    /// Whether a line that goes back and forth over itself covers what one that only goes to
    /// its far ends does: its corners have no tips.
    straightens: bool,
    /// The corners of the box that segments have to reach into to cover a pixel.
    shown: [Point<f64>; 2],
    /// Segments end in this box if they would go on for much longer.
    nearby: [Point<f64>; 2],
    /// How far from the origin the line can be, and whether it is farther away somewhere.
    max_extent: f64,
    is_too_large: bool,
    /// How much of the current curve can still be split.
    remaining: usize,
    /// The current contour.
    line: Vec<Vertex>,
    /// The last point of the contour so far, which the next one can still replace.
    pending: Option<Vertex>,
    /// The directions from the last point of `line` between which the next point has to be for
    /// the segment to it to pass every point that `pending` replaced closely enough. They are less
    /// than half a turn apart.
    cone: Option<[Point<f64>; 2]>,
    /// How far the farthest one of those points is from the last point of `line`.
    farthest: f64,
    /// Whether the segment to the next point shows its direction where it starts.
    keeps_next: bool,
    /// The corners of the box around `points`.
    covered: [Point<f32>; 2],
    points: &'a mut Vec<MeshPoint>,
}

fn cross(a: Point<f64>, b: Point<f64>) -> f64 {
    a.x * b.y - a.y * b.x
}

fn dot(a: Point<f64>, b: Point<f64>) -> f64 {
    a.x * b.x + a.y * b.y
}

fn rounded(position: Point<f64>) -> Point<f32> {
    position.map(|length| length as f32)
}

impl Mesher<'_> {
    fn add_contour(&mut self, curves: &[CenterCurve], closed: bool) {
        let (Some(first), Some(last)) = (curves.first(), curves.last()) else {
            return;
        };
        let scale = self.scale;
        // Points on huge curves can be far closer to zero than the ones that define them.
        let scaled = |p: Point<f32>| p.map(|length| f64::from(length) * scale);
        let closing_kind = if closed { self.joint(last, first) } else { CAP };
        self.line.clear();
        self.pending = None;
        self.cone = None;
        let start = scaled(first.start());
        self.check_extent(start);
        self.line.push(Vertex {
            position: start,
            kind: closing_kind,
        });
        let mut shows_start = self.shows_direction(closing_kind);
        self.keeps_next = shows_start;
        for (index, curve) in curves.iter().enumerate() {
            let (kind, is_end) = match curves.get(index + 1) {
                Some(next) => (self.joint(curve, next), false),
                None => (closing_kind, !closed),
            };
            let shows_end = self.shows_direction(kind);
            match *curve {
                CenterCurve::Line { to, .. } => {
                    let to = scaled(to);
                    self.check_extent(to);
                    self.push(to, kind, is_end, true);
                }
                CenterCurve::Quadratic { from, ctrl, to } if !shows_start && !shows_end => {
                    let curve = [from, ctrl, to].map(scaled);
                    curve.iter().for_each(|&p| self.check_extent(p));
                    self.add_quadratic(curve, (kind, is_end));
                }
                CenterCurve::Quadratic { .. } | CenterCurve::Cubic { .. } => {
                    let cubic = curve.as_cubic().map(|p| p * scale);
                    cubic.iter().for_each(|&p| self.check_extent(p));
                    self.remaining = MAX_SEGMENTS;
                    self.add_cubic(cubic, [shows_start, shows_end], (kind, is_end), MAX_DEPTH);
                }
            }
            shows_start = shows_end;
        }
        if let Some(pending) = self.pending.take() {
            self.keep(pending);
        }
        self.finish_contour(closed);
    }

    fn check_extent(&mut self, position: Point<f64>) {
        // Also true for coordinates that aren't numbers.
        if !(position.x.abs() <= self.max_extent && position.y.abs() <= self.max_extent) {
            self.is_too_large = true;
        }
    }

    /// Whether the direction of the line shows at a point of this kind.
    fn shows_direction(&self, kind: u32) -> bool {
        match kind {
            CAP => self.shows_caps,
            JOIN => self.shows_joins,
            _ => false,
        }
    }

    /// What is between two curves that follow each other.
    fn joint(&self, before: &CenterCurve, after: &CenterCurve) -> u32 {
        // Round joins look the same for both kinds.
        if !self.shows_joins {
            return JOIN;
        }
        // Two straight segments need no search for a non-coincident
        // control point. A zero vector still gives a non-positive dot.
        if let (CenterCurve::Line { from: a, to: b }, CenterCurve::Line { from: c, to: d }) =
            (*before, *after)
        {
            return self.join_kind((b - a).map(f64::from), (d - c).map(f64::from));
        }
        let direction = |lines: [Point<f32>; 3]| {
            lines
                .into_iter()
                .find(|line| line.x != 0. || line.y != 0.)
                .map(|line| line.map(f64::from))
        };
        let before = match *before {
            CenterCurve::Line { from, to } => direction([to - from; 3]),
            CenterCurve::Quadratic { from, ctrl, to } => {
                direction([to - ctrl, to - from, to - from])
            }
            CenterCurve::Cubic {
                from,
                ctrl1,
                ctrl2,
                to,
            } => direction([to - ctrl2, to - ctrl1, to - from]),
        };
        let after = match *after {
            CenterCurve::Line { from, to } => direction([to - from; 3]),
            CenterCurve::Quadratic { from, ctrl, to } => {
                direction([ctrl - from, to - from, to - from])
            }
            CenterCurve::Cubic {
                from,
                ctrl1,
                ctrl2,
                to,
            } => direction([ctrl1 - from, ctrl2 - from, to - from]),
        };
        let (Some(before), Some(after)) = (before, after) else {
            return JOIN;
        };

        self.join_kind(before, after)
    }

    fn join_kind(&self, before: Point<f64>, after: Point<f64>) -> u32 {
        let (sine, cosine) = (cross(before, after), dot(before, after));
        if cosine <= 0. {
            return JOIN;
        }
        // For a small turn, |sin| / cos bounds tan(angle / 2) from
        // above. The area is then at most (2/3) * 0.2³,
        // less than NEGLIGIBLE_AREA, without normalizing both tangents.
        const _: () = assert!(2. * 0.2 * 0.2 * 0.2 / 3. < NEGLIGIBLE_AREA);
        if sine.abs() * self.radius.max(1.) <= cosine * 0.2 {
            return SMOOTH;
        }
        let lengths = (dot(before, before) * dot(after, after)).sqrt();
        // Both a pointed and a flat corner differ from a round one by about this much, for a
        // radius of one.
        let half_tangent = sine.abs() / (lengths + cosine);
        let difference = half_tangent * half_tangent * half_tangent * 2. / 3.;
        if difference * self.radius * self.radius < NEGLIGIBLE_AREA {
            SMOOTH
        } else {
            JOIN
        }
    }

    /// Whether the box around the points is too far away for anything in it to cover a pixel.
    fn is_hidden(&self, points: &[Point<f64>]) -> bool {
        let [min, max] = self.shown;
        points.iter().all(|p| p.x < min.x)
            || points.iter().all(|p| p.x > max.x)
            || points.iter().all(|p| p.y < min.y)
            || points.iter().all(|p| p.y > max.y)
    }

    /// Adds the segments along a curve, which ends in a point of the given kind. `shows` is whether
    /// the direction of the curve shows where it starts and ends. `is_end` is whether the contour
    /// ends there.
    fn add_cubic(
        &mut self,
        curve: [Point<f64>; 4],
        shows: [bool; 2],
        (kind, is_end): (u32, bool),
        depth: u32,
    ) {
        let [from, ctrl1, ctrl2, to] = curve;
        // It stays between its control points, and so does a segment between its ends.
        if self.is_hidden(&curve) {
            self.remaining = self.remaining.saturating_sub(1);
            self.push(to, kind, is_end, true);
            return;
        }
        // Splitting a cubic curve evenly into `n` segments leaves them at most `3 bend / 4n²` away
        // (Wang's formula).
        let bends = [from - ctrl1 * 2. + ctrl2, ctrl1 - ctrl2 * 2. + to];
        let bend = sideways_bend(&curve, bends);
        let count = (0.75 * bend / FLATNESS).sqrt().ceil().max(1.);
        if count > MAX_EVEN_SEGMENTS as f64 && depth > 0 && self.remaining > 0 {
            let middle = |a: Point<f64>, b: Point<f64>| (a + b) * 0.5;
            let (start, center, end) =
                (middle(from, ctrl1), middle(ctrl1, ctrl2), middle(ctrl2, to));
            let (before, after) = (middle(start, center), middle(center, end));
            let split = middle(before, after);
            self.add_cubic(
                [from, start, before, split],
                [shows[0], false],
                (SMOOTH, false),
                depth - 1,
            );
            self.add_cubic(
                [split, after, end, to],
                [false, shows[1]],
                (kind, is_end),
                depth - 1,
            );
            return;
        }

        // A single segment from a point to itself would leave out a loop.
        let count = if from == to { count.max(3.) } else { count };
        let count = (count as usize)
            .min(MAX_EVEN_SEGMENTS)
            .min(self.remaining)
            .max(1);
        self.remaining = self.remaining.saturating_sub(count);
        let cubed = to - from + (ctrl1 - ctrl2) * 3.;
        let squared = bends[0] * 3.;
        let linear = (ctrl1 - from) * 3.;
        let at = |t: f64| ((cubed * t + squared) * t + linear) * t + from;
        let step = 1. / count as f64;
        let radius = self.radius;
        // Where the direction shows, the first segment is halved until it has about that of the
        // curve. It is about halfway between that and the direction at its other end.
        let halvings = |shows: bool, end: Point<f64>, sign: f64, end_t: f64| {
            if !shows {
                return 0;
            }
            let near = at(end_t + sign * step * 1e-3) - end;
            let far = at(end_t + sign * step) - end;
            let turn = cross(near, far).abs().atan2(dot(near, far));
            (turn * radius / FLATNESS).log2().ceil().clamp(0., 12.) as i32
        };
        let first = halvings(shows[0], from, 1., 0.);
        let last = halvings(shows[1], to, -1., 1.);
        let mut add = |t: f64| self.push(at(t), SMOOTH, false, false);
        if count == 1 && (first > 0 || last > 0) {
            // Both ends are in the same segment.
            (1..=first).rev().for_each(|n| add(0.5_f64.powi(n + 1)));
            add(0.5);
            (1..=last).for_each(|n| add(1. - 0.5_f64.powi(n + 1)));
        } else {
            (1..=first).rev().for_each(|n| add(step * 0.5_f64.powi(n)));
            for index in 1..count {
                add(index as f64 * step);
            }
            (1..=last).for_each(|n| add(1. - step * 0.5_f64.powi(n)));
        }
        let is_whole = count == 1 && first == 0 && last == 0;
        self.push(to, kind, is_end, is_whole);
    }

    /// The directions that are close enough to the one to `offset` for a line from where that
    /// starts to pass it within [`MERGE_DISTANCE`], or nothing if every direction is.
    fn cone(offset: Point<f64>, distance: f64) -> Option<[Point<f64>; 2]> {
        if distance <= MERGE_DISTANCE {
            return None;
        }
        // Turned by the angle with this tangent. Their lengths don't matter.
        Some([
            point(
                offset.x * distance + offset.y * MERGE_DISTANCE,
                offset.y * distance - offset.x * MERGE_DISTANCE,
            ),
            point(
                offset.x * distance - offset.y * MERGE_DISTANCE,
                offset.y * distance + offset.x * MERGE_DISTANCE,
            ),
        ])
    }

    /// Adds a point to the contour. If `can_merge`, it replaces the points before it that a segment
    /// to it passes closely, and the next one can replace it, unless the direction of the line
    /// shows there.
    fn push(&mut self, position: Point<f64>, kind: u32, is_end: bool, can_merge: bool) {
        let vertex = Vertex { position, kind };
        let is_kept = match kind {
            JOIN => self.shows_joins,
            _ => is_end && self.shows_caps,
        };
        let is_fixed = is_kept || !can_merge;
        if let Some(pending) = self.pending.take() {
            let Some(anchor) = self.line.last().map(|vertex| vertex.position) else {
                return;
            };
            let offset = position - anchor;
            let distance = dot(offset, offset).sqrt();
            let is_between = self.cone.is_none_or(|[first, last]| {
                cross(first, offset) >= 0. && cross(offset, last) >= 0.
            });
            if !is_fixed && is_between && distance >= self.farthest - MERGE_DISTANCE {
                self.cone = match (self.cone, Self::cone(offset, distance)) {
                    (Some([first, last]), Some([new_first, new_last])) => Some([
                        if cross(first, new_first) > 0. {
                            new_first
                        } else {
                            first
                        },
                        if cross(last, new_last) < 0. {
                            new_last
                        } else {
                            last
                        },
                    ]),
                    (cone, None) => cone,
                    (None, cone) => cone,
                };
                self.farthest = self.farthest.max(distance);
                self.pending = Some(vertex);
                return;
            }
            self.keep(pending);
        }
        if is_fixed || self.keeps_next {
            self.keep(vertex);
            // The segment after a corner shows its direction, too.
            self.keeps_next = is_kept && !is_end;
            return;
        }
        let Some(anchor) = self.line.last().map(|vertex| vertex.position) else {
            return;
        };
        let offset = position - anchor;
        let distance = dot(offset, offset).sqrt();
        self.cone = Self::cone(offset, distance);
        self.farthest = distance;
        self.pending = Some(vertex);
    }

    /// Adds the segments along a quadratic curve whose direction doesn't show at its ends. It
    /// ends in a point of the given kind, which the contour may end at.
    fn add_quadratic(&mut self, [from, ctrl, to]: [Point<f64>; 3], (kind, is_end): (u32, bool)) {
        // The curve is `from + 2 * first * t + bend * t²`. Splitting it evenly into `n` segments
        // leaves them at most `bend / 4n²` away, but only by what of the bend is sideways. That
        // is the most where the curve is slowest. If it turns back, the segments would also be
        // shorter than it.
        let first = ctrl - from;
        let last = to - ctrl;
        let bend = last - first;
        let along = to - from;
        let bend_squared = dot(bend, bend);
        // A flat curve needs one segment even if its entire bend is
        // sideways. A hidden curve also keeps just its endpoint.
        if bend_squared < FLAT_BEND_SQUARED || self.is_hidden(&[from, ctrl, to]) {
            self.push(to, kind, is_end, true);
            return;
        }
        let mut sideways_squared = bend_squared;
        if dot(first, along) > 0. && dot(last, along) > 0. {
            let slowest = first + bend * (-dot(first, bend) / bend_squared).clamp(0., 1.);
            let slowest_squared = dot(slowest, slowest);
            let turn = cross(bend, first);
            if turn * turn < bend_squared * slowest_squared {
                sideways_squared = turn * turn / slowest_squared;
            }
        }
        let Some(count) = quadratic_segments(sideways_squared) else {
            let two_thirds = |p: Point<f64>| p + (ctrl - p) * (2. / 3.);
            self.remaining = MAX_SEGMENTS;
            self.add_cubic(
                [from, two_thirds(from), two_thirds(to), to],
                [false; 2],
                (kind, is_end),
                MAX_DEPTH,
            );
            return;
        };
        if count == 1 {
            self.push(to, kind, is_end, true);
            return;
        }
        // A split quadratic cannot merge any of its vertices. Flush the
        // pending endpoint once and append the whole run of fixed points.
        if let Some(pending) = self.pending.take() {
            self.keep(pending);
        }
        let mut split = |t: f64| {
            let position = (bend * t + first * 2.) * t + from;
            self.keep(Vertex {
                position,
                kind: SMOOTH,
            });
        };
        if count == 2 {
            split(0.5);
        } else if count == 3 {
            split(1. / 3.);
            split(2. / 3.);
        } else {
            let step = 1. / count as f64;
            for index in 1..count {
                split(index as f64 * step);
            }
        }
        self.keep(Vertex { position: to, kind });
        self.keeps_next = kind == JOIN && self.shows_joins && !is_end;
    }

    /// Adds a point to the contour for good.
    #[inline]
    fn keep(&mut self, vertex: Vertex) {
        self.cone = None;
        self.farthest = 0.;
        let count = self.line.len();
        if let Some(last) = self.line.last_mut()
            && rounded(last.position) == rounded(vertex.position)
        {
            // A segment without a length has no direction. What is at its end replaces what was
            // at its start, except where the contour starts.
            if count > 1 {
                last.kind = vertex.kind;
            }
            return;
        }
        self.line.push(vertex);
    }

    /// Which part of the segment from a point to one that is `along` away is in the box with the
    /// given corners, as shares of its length, if any is.
    fn part_within(
        from: Point<f64>,
        along: Point<f64>,
        [min, max]: [Point<f64>; 2],
    ) -> Option<(f64, f64)> {
        let (mut start, mut end) = (0_f64, 1_f64);
        for (from, along, min, max) in [
            (from.x, along.x, min.x, max.x),
            (from.y, along.y, min.y, max.y),
        ] {
            if along != 0. {
                let (first, second) = ((min - from) / along, (max - from) / along);
                start = start.max(first.min(second));
                end = end.min(first.max(second));
            } else if !(from >= min && from <= max) {
                return None;
            }
        }
        (start <= end).then_some((start, end))
    }

    /// The part of a segment that can cover pixels, if any.
    fn piece(&self, from: Point<f64>, to: Point<f64>) -> Option<Piece> {
        let along = to - from;
        // A segment can pass by what is shown with an end to either side of it.
        Self::part_within(from, along, self.shown)?;
        let [min, max] = self.nearby;
        let is_nearby =
            |p: Point<f64>| p.x >= min.x && p.x <= max.x && p.y >= min.y && p.y <= max.y;
        if is_nearby(from) && is_nearby(to) {
            return Some(Piece {
                from,
                to,
                is_cut: [false; 2],
            });
        }
        let (start, end) = Self::part_within(from, along, self.nearby)?;
        Some(Piece {
            from: from + along * start,
            // The end stays the same if it is nearby, so that it still meets the next segment.
            to: if end == 1. { to } else { from + along * end },
            is_cut: [start > 0., end < 1.],
        })
    }

    #[inline]
    fn add_point(&mut self, position: Point<f64>, kind: u32) {
        let position = rounded(position);
        let [min, max] = &mut self.covered;
        if position.x < min.x {
            min.x = position.x;
        }
        if position.y < min.y {
            min.y = position.y;
        }
        if position.x > max.x {
            max.x = position.x;
        }
        if position.y > max.y {
            max.y = position.y;
        }
        self.points.push(MeshPoint {
            position,
            direction: point(1., 0.),
            length: 0.,
            kind,
        });
    }

    /// Ends the line that the last point belongs to, if there is one.
    fn end_run(&mut self, is_open: &mut bool) {
        if !std::mem::take(is_open) {
            return;
        }
        if let Some(last) = self.points.last_mut() {
            // The line goes on, but nothing shows of that.
            if last.kind == JOIN || last.kind == SMOOTH {
                last.kind = HIDDEN;
            }
            last.kind |= SKIPPED;
        }
    }

    /// Adds the points of the contour in `line`, leaving out what is out of sight.
    fn finish_contour(&mut self, closed: bool) {
        let mut line = std::mem::take(&mut self.line);
        if closed
            && let [first, .., last] = &mut line[..]
            && rounded(first.position) == rounded(last.position)
        {
            first.kind = last.kind;
            line.pop();
        }
        if !closed && self.straightens {
            self.straighten(&mut line);
        }
        match line[..] {
            [] => {}
            // A contour without a length is a dot, unless its ends are cut off.
            [dot] => {
                let kind = if closed {
                    Some(CAP | ROUND)
                } else {
                    (self.cap != LineCap::Butt).then_some(CAP)
                };
                if let Some(kind) = kind
                    && !self.is_hidden(&[dot.position])
                {
                    self.add_point(dot.position, kind);
                    self.add_point(dot.position, kind | SKIPPED);
                }
            }
            _ => self.add_line(&line, closed),
        }
        self.line = line;
    }

    /// Where a line goes back and forth along itself, leaves out the turns that are between
    /// places it has already been to: what is left goes to its far ends, each time farther than
    /// before, and covers the same.
    ///
    /// The GPU draws each pixel for one of the two segments at a turn, and those know nothing of
    /// the ones after their neighbors. With every turn farther out than the ones before it, a
    /// segment only overlaps the one before it, which draws what both cover.
    fn straighten(&self, line: &mut Vec<Vertex>) {
        let mut index = 1;
        while index + 2 < line.len() {
            let (from, at) = (line[index - 1].position, line[index].position);
            let along = at - from;
            let back = line[index + 1].position - at;
            index += 1;
            // The first step back goes through the same rounding and angle
            // checks as every subsequent step along this line.
            if dot(along, back) >= 0. {
                continue;
            }
            // All that follows along the same line, from the segment before the turn.
            let first = index - 2;
            let length = dot(along, along).sqrt();
            let along = point(along.x / length, along.y / length);
            let place = |vertex: &Vertex| dot(vertex.position - from, along);
            // A segment that is short enough stays as near to the line in any direction, which
            // the cap or the join at its end is turned to.
            let last = (index..line.len())
                .find(|&next| {
                    let step = line[next].position - line[next - 1].position;
                    // Rounding a short step's endpoints to f32 can change its
                    // direction noticeably when the coordinates are large.
                    let at = line[next].position;
                    let rounding = (f64::from(f32::EPSILON) * at.x.abs().max(at.y.abs()))
                        .min(WIDEST_COVERED_GAP.into());
                    let sideways_squared = cross(step, along).powi(2);
                    let length_squared = dot(step, step);
                    let straight = sideways_squared <= STRAIGHT_SINE.powi(2) * length_squared;
                    let rounded = sideways_squared <= rounding.powi(2)
                        && sideways_squared <= MAX_ROUNDED_SINE.powi(2) * length_squared;
                    cross(at - from, along).abs() > STRAIGHT_DISTANCE.max(rounding)
                        || !(straight || rounded)
                })
                .unwrap_or(line.len())
                - 1;
            if last < index {
                continue;
            }
            if let Some(kept) = self.far_ends(&line[first..=last], place) {
                let kept_count = kept.len();
                line.splice(first..=last, kept);
                index = first + kept_count;
            } else {
                index = last + 1;
            }
        }
    }

    /// The points of a straight part of a line that goes back and forth, without the turns
    /// that add nothing: see [`Self::straighten`]. `place` is where a point is along it, from
    /// the first one, which the line leaves forwards. Nothing if all of them are needed, or if
    /// leaving some out would show.
    fn far_ends(&self, run: &[Vertex], place: impl Fn(&Vertex) -> f64) -> Option<Vec<Vertex>> {
        let count = run.len();
        if count < 4
            || run[2..count - 1]
                .iter()
                .any(|vertex| vertex.kind != run[1].kind)
        {
            return None;
        }
        let places: Vec<f64> = run.iter().map(place).collect();
        if places.windows(2).any(|pair| pair[0] == pair[1]) {
            return None;
        }
        // Each point that is farther out than all before it, to either side. Of those that
        // follow each other on one side, the line only turns at the last.
        let last = count - 1;
        let (mut low, mut high) = (0, 0);
        let mut kept = vec![0];
        let mut was_high = None;
        for offset in 1..count {
            let is_high = if places[offset] > places[high] {
                high = offset;
                true
            } else if places[offset] < places[low] {
                low = offset;
                false
            } else {
                continue;
            };
            if was_high == Some(is_high) {
                kept.pop();
            }
            kept.push(offset);
            was_high = Some(is_high);
        }
        // The line arrives at its last point from the side that it did before, so that what
        // is at that point stays as it was: from the turn that it last came from, if need be.
        let last_kept = kept[kept.len() - 1];
        let is_round = run[1].kind & KIND_MASK == SMOOTH || !self.shows_joins;
        // Where the line ends between its far ends, with a cap that doesn't reach past them,
        // nothing shows of the way there from the last turn: the line ends at that turn then.
        let mut ends_at_turn = false;
        if last_kept != last {
            let arrives_forwards = places[last] > places[last - 1];
            let end_kind = run[last].kind;
            let reach = if self.cap == LineCap::Butt && end_kind & ROUND == 0 {
                0.
            } else {
                self.radius
            };
            let room = if arrives_forwards {
                places[high] - places[last]
            } else {
                places[last] - places[low]
            };
            if end_kind & KIND_MASK == CAP && room >= reach {
                ends_at_turn = true;
            } else if places[last] == places[last_kept]
                || (places[last] > places[last_kept]) != arrives_forwards
            {
                let turn = (1..last)
                    .rev()
                    .find(|&offset| (places[offset] > places[offset - 1]) != arrives_forwards)?;
                if turn <= last_kept {
                    return None;
                }
                kept.push(turn);
                kept.push(last);
            } else {
                kept.push(last);
            }
        }
        if kept.len() == count {
            return None;
        }
        // The stroke goes around the point of a round turn, by half of its width. That shows
        // past the far end of the line on that side unless the line turns there as well, or
        // ends there with a cap that reaches as far.
        if is_round {
            let is_turn = |offset: usize| {
                let kind = run[offset].kind;
                (offset != 0 && offset != last)
                    || (kind & KIND_MASK == CAP && (self.cap != LineCap::Butt || kind & ROUND != 0))
            };
            let mut rest = &kept[..];
            for offset in 1..last {
                while rest.first().is_some_and(|&next| next < offset) {
                    rest = &rest[1..];
                }
                if rest.first() == Some(&offset) {
                    continue;
                }
                let (before, at, after) = (places[offset - 1], places[offset], places[offset + 1]);
                let sticks_out = if at > before && at > after {
                    places[high] - at < self.radius && !is_turn(high)
                } else if at < before && at < after {
                    at - places[low] < self.radius && !is_turn(low)
                } else {
                    false
                };
                if sticks_out {
                    return None;
                }
            }
        }
        let mut kept: Vec<_> = kept.into_iter().map(|offset| run[offset]).collect();
        // A turn right back that the line ends at is a flat end at the point, or a round one.
        if ends_at_turn && let Some(end) = kept.last_mut() {
            end.kind = CAP | if is_round { ROUND } else { FLAT };
        }
        Some(kept)
    }

    fn add_line(&mut self, line: &[Vertex], closed: bool) {
        let [min, max] = self.shown;
        let is_shown = |vertex: &Vertex| {
            let p = vertex.position;
            p.x >= min.x && p.x <= max.x && p.y >= min.y && p.y <= max.y
        };
        let count = line.len();
        self.points.reserve(count + if closed { 5 } else { 0 });
        let segment_count = if closed { count } else { count - 1 };
        let piece = |mesher: &Self, index: usize| {
            mesher.piece(line[index].position, line[(index + 1) % count].position)
        };
        // A closed line starts where it is interrupted, so that the rest is in one piece.
        let is_whole = line.iter().all(is_shown);
        let first = if closed && is_whole {
            None
        } else if closed {
            (0..segment_count).find_map(|index| match piece(self, index) {
                None => Some(index + 1),
                Some(piece) if piece.is_cut[0] => Some(index),
                Some(piece) if piece.is_cut[1] => Some(index + 1),
                Some(_) => None,
            })
        } else if is_whole {
            for vertex in line {
                self.add_point(vertex.position, vertex.kind);
            }
            self.end_run(&mut true);
            return;
        } else {
            Some(0)
        };
        let Some(first) = first else {
            // Each segment needs the two points before it and the two after its end, so some
            // come twice.
            for vertex in [line[(2 * count - 2) % count], line[count - 1]] {
                self.add_point(vertex.position, vertex.kind | SKIPPED);
            }
            for vertex in line {
                self.add_point(vertex.position, vertex.kind);
            }
            for vertex in [line[0], line[1], line[2 % count]] {
                self.add_point(vertex.position, vertex.kind | SKIPPED);
            }
            return;
        };
        let mut is_open = false;
        for index in (first..segment_count).chain(0..first) {
            let Some(piece) = piece(self, index) else {
                self.end_run(&mut is_open);
                continue;
            };
            if piece.is_cut[0] {
                self.end_run(&mut is_open);
            }
            if !is_open {
                let kind = match line[index].kind {
                    CAP if !piece.is_cut[0] => CAP,
                    _ => HIDDEN,
                };
                self.add_point(piece.from, kind);
                is_open = true;
            }
            let end = line[(index + 1) % count];
            self.add_point(piece.to, end.kind);
            if piece.is_cut[1] || end.kind == CAP {
                self.end_run(&mut is_open);
                if piece.is_cut[1]
                    && let Some(last) = self.points.last_mut()
                {
                    last.kind = HIDDEN | SKIPPED;
                }
            }
        }
        self.end_run(&mut is_open);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gentle_miters_match_the_general_join_path() {
        // Both limits admit the same tips up to 60 degrees, but only
        // the higher one enables the shortcut.
        for radius in [0.75, 1.875, 15.] {
            for length in [1., 6., 80.] {
                for rise in [0.05, 0.25, 0.55] {
                    let contour = |limit| {
                        let mut points = (0..7)
                            .map(|i| MeshPoint {
                                position: point(length * i as f32, length * rise * (i % 2) as f32),
                                direction: point(1., 0.),
                                length: 0.,
                                kind: match i {
                                    0 => CAP,
                                    6 => CAP | SKIPPED,
                                    _ => JOIN,
                                },
                            })
                            .collect::<Vec<_>>();
                        let options = StrokeOptions {
                            miter_limit: limit,
                            ..Default::default()
                        };
                        let flags = finish(&mut points, &options, radius).expect("valid contour");
                        (points, flags)
                    };
                    assert_eq!(contour(2.), contour(1.99));
                }
            }
        }
    }

    #[test]
    fn round_fan_parts_match_the_angle_at_subdivision_boundaries() {
        use std::f32::consts::PI;

        for radius in [0.01, 0.75, 2.5, 5., 15., 64., 1024., 65536.] {
            let widest = widest_fan_part(radius);
            let check = |angle: f32| {
                let (sine, cosine) = angle.sin_cos();
                let exact = (sine.abs().atan2(cosine) / widest).ceil();
                assert_eq!(
                    round_fan_parts(sine, cosine, widest),
                    exact,
                    "{radius} {angle}"
                );
            };
            for boundary in [widest, 2. * widest] {
                for bits in boundary.to_bits() - 64..=boundary.to_bits() + 64 {
                    check(f32::from_bits(bits));
                }
            }
            for i in -1024..=1024 {
                check(i as f32 * (PI / 1024.));
            }
        }
    }

    #[test]
    fn quadratic_subdivision_matches_the_roots_at_rounding_boundaries() {
        for n in [1, 2, 3, 4, MAX_EVEN_SEGMENTS] {
            let threshold = (4. * FLATNESS * (n * n) as f64).powi(2);
            for bits in threshold.to_bits() - 64..=threshold.to_bits() + 64 {
                let squared = f64::from_bits(bits);
                let count = (squared.sqrt() / (4. * FLATNESS)).sqrt().ceil() as usize;
                let expected = (count <= MAX_EVEN_SEGMENTS).then_some(count);
                assert_eq!(quadratic_segments(squared), expected, "{squared:?}");
            }
        }
        assert_eq!(quadratic_segments(0.), Some(1));
        assert_eq!(quadratic_segments(f64::INFINITY), None);
        assert_eq!(quadratic_segments(f64::NAN), None);
    }
}
