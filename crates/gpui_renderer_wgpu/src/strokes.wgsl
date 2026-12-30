// Matches the scalar alignment of gpui::StrokePoint and gpui::StrokePaint.
// vec2f or Bounds would round their array strides up from 28 and 108 bytes.
struct StrokePoint {
    position_x: f32,
    position_y: f32,
    direction_x: f32,
    direction_y: f32,
    length: f32,
    kind: u32,
    stroke: u32,
}

struct StrokePaint {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    color: Background,
    radius: f32,
    depth: f32,
    edge_depth: f32,
    miter_limit: f32,
    shape: u32,
}

@group(1) @binding(0) var<storage, read> points: array<StrokePoint>;
@group(1) @binding(1) var<storage, read> paints: array<StrokePaint>;
@group(1) @binding(2) var<storage, read> joints: array<u32>;
@group(1) @binding(0) var<storage, read> resets: array<Bounds>;

// Strokes whose segments are each drawn as a few triangles. See `gpui::path::mesh`.

// What is at an end of a segment, as in `StrokePoint::kind`. The first three are caps, and those
// from `STROKE_END_JOIN_ROUND` on are joins.
const STROKE_END_BUTT: u32 = 0u;
const STROKE_END_SQUARE: u32 = 1u;
const STROKE_END_ROUND: u32 = 2u;
const STROKE_END_JOIN_ROUND: u32 = 3u;
const STROKE_END_JOIN_BEVEL: u32 = 4u;
const STROKE_END_JOIN_MITER: u32 = 5u;
const STROKE_END_JOIN_MITER_CLIP: u32 = 6u;
const STROKE_END_KIND_MASK: u32 = 7u;
// `StrokePoint::SKIPPED`, `StrokePoint::SHARED` and `StrokePoint::TIGHT`.
const STROKE_POINT_SKIPPED: u32 = 8u;
const STROKE_POINT_SHARED: u32 = 16u;
const STROKE_POINT_TIGHT: u32 = 32u;
const STROKE_POINT_SMOOTH: u32 = 64u;
const STROKE_POINT_ROUNDED: u32 = 128u;
const STROKE_POINT_FANNED: u32 = 256u;
const STROKE_POINT_REVERSED: u32 = 512u;
const STROKE_POINT_COVERED: u32 = 1024u;

// What is at a point, for a stroke whose edges are all at one depth or not: see
// `StrokePoint::REVERSED`.
fn stroke_point_kind(kind: u32, is_flat: bool) -> u32 {
    if (!is_flat || (kind & STROKE_POINT_REVERSED) == 0u) {
        return kind;
    }
    // The stroke goes around the point of a round join there, by half of a circle.
    let rounded: u32 =
        select(0u, STROKE_POINT_ROUNDED, (kind & STROKE_END_KIND_MASK) == STROKE_END_JOIN_ROUND);
    return kind | STROKE_POINT_SHARED | STROKE_POINT_TIGHT | rounded;
}
// How far the triangles of a segment reach into what is drawn next to it, so that no pixel
// between them is left out.
const STROKE_SEAM: f32 = 1.0 / 256.0;
// `StrokePaint::NARROW`.
const STROKE_NARROW: f32 = 0.75;
// How far triangles reach beyond what a stroke can cover, so that pixels on its edges aren't
// left out.
const STROKE_PADDING: f32 = 1.0 / 16.0;
// How far a pixel reaches from its center at most. Edges are this wide on both sides of where the
// stroke ends, whichever way they go, so that the depths of all of them fall off alike.
const STROKE_PIXEL_REACH: f32 = 0.7072;
// `StrokePaint::LEVELS`, and the smallest difference between depths.
const STROKE_LEVELS: u32 = 129u;
const STROKE_DEPTH_STEP: f32 = 1.0 / 16777216.0;
// A distance to a line that cuts nothing off.
const STROKE_UNCUT: f32 = 1e9;
// Segment flags for the start and end, computed by the edge shader.
const STROKE_ROUND_START: u32 = 1u;
const STROKE_ROUND_END: u32 = 2u;
const STROKE_TIGHT_START: u32 = 4u;
const STROKE_TIGHT_END: u32 = 8u;
// Whether the corner of the turn there is pointed or cut off, and not round.
const STROKE_CORNER_START: u32 = 16u;
const STROKE_CORNER_END: u32 = 32u;
const STROKE_SMOOTH_START: u32 = 64u;
const STROKE_SMOOTH_END: u32 = 128u;

// Edges carry a point index, interiors a paint index.
struct StrokeVertex {
    @builtin(position) @invariant position: vec4f,
    @location(0) @interpolate(flat) index: u32,
}

// For wide solid edges the vertex can supply the radius and converted
// color, avoiding a dependent paint load in the fragment shader.
struct PaintedStrokeVertex {
    @builtin(position) @invariant position: vec4f,
    @location(0) @interpolate(flat) index: u32,
    @location(1) @interpolate(flat) rgba: vec4f,
    @location(2) @interpolate(flat) radius: f32,
}

struct StrokeInput {
    position: vec4f,
    flags: u32,
    // How long the segment is.
    length: f32,
    // Its direction.
    along: vec2f,
    // The tangents of half of the angles that the line turns to the left at its start and at its
    // end, or nothing where it doesn't go on: see `stroke_turns`.
    bends: vec2f,
    // How long the segments before and after it are.
    others: vec2f,
    // What cuts off the corners at its start and at its end, and the far ends of the segments
    // before and after it. See `stroke_limits` and `stroke_caps`.
    ends: u32,
    // The point at its start. See `stroke_local`.
    start_pos: vec2f,
}

// Where a place is along the line of a segment and across it, from the given point of it.
fn stroke_local(input: StrokeInput, point: vec2f) -> vec2f {
    let offset: vec2f = input.position.xy - point;
    return vec2f(dot(offset, input.along), dot(offset, vec2f(-input.along.y, input.along.x)));
}

fn stroke_nothing() -> StrokeVertex {
    return StrokeVertex(CULLED_POSITION, 0u);
}

// The depth of a vertex of a stroke. Middles are at one depth. Edges are below it, and fall off
// from where the stroke covers pixels entirely, which is level one, to their outsides. The depth
// buffer then leaves the piece in each pixel that covers the most of it.
fn stroke_depth(stroke_id: u32, is_middle: bool, is_flat: bool, level: f32) -> f32 {
    if (is_middle) {
        return paints[stroke_id].depth;
    }
    let fall: f32 = select(f32(2u * (STROKE_LEVELS - 1u)) * STROKE_DEPTH_STEP, 0.0, is_flat);
    return paints[stroke_id].edge_depth - (1.0 - level) * fall;
}

// How far past the point of a flat cap its fan starts: where pixels are covered entirely before
// the line that cuts the stroke off. At a tight turn the segment reaches the point of the
// turn. Otherwise leave at least half the segment for the triangles at the other end.
fn stroke_flat_cap_start(ending: u32, radius: f32, segment_length: f32, tight_turn: bool) -> f32 {
    let cut_at: f32 = select(0.0, radius, ending == STROKE_END_SQUARE);
    return max(cut_at - STROKE_PIXEL_REACH, -(select(0.5, 1.0, tight_turn)) * segment_length);
}

// How the segment that ends or starts at a point of the given kind is cut off straight there:
// not at all, at the point, or half of the stroke's width past it.
const STROKE_CUT_NONE: u32 = 0u;
const STROKE_CUT_BUTT: u32 = 1u;
const STROKE_CUT_SQUARE: u32 = 2u;
// The stroke ends there, and goes around the point.
const STROKE_CUT_ROUND: u32 = 3u;
// How a corner is cut off: not at all, as a flat one, or as a pointed one that is too long.
const STROKE_LIMIT_NONE: u32 = 0u;
const STROKE_LIMIT_BEVEL: u32 = 1u;
const STROKE_LIMIT_CLIP: u32 = 2u;
// Where those are in `StrokeInput::ends`, for the start. Those for the end are two bits higher.
const STROKE_ENDS_CAP_SHIFT: u32 = 0u;
const STROKE_ENDS_LIMIT_SHIFT: u32 = 4u;
// The segment itself has a square cap at its start or at its end.
const STROKE_ENDS_SQUARE_START: u32 = 256u;
const STROKE_ENDS_SQUARE_END: u32 = 512u;
// The stroke turns right back at the start or at the end of the segment, and what comes back past
// the point after the next turn covers how it ends there: see `StrokePoint::COVERED`.
const STROKE_ENDS_COVERED_START: u32 = 1024u;
const STROKE_ENDS_COVERED_END: u32 = 2048u;
// Where `stroke_far_reach` of the segments before and after this one are in `StrokeInput::ends`:
// eight bits each. Their square times `STROKE_ENDS_FAR_SCALE` is the share of half of the
// stroke's width, which is in finer steps for a short reach, and up to sixteen times.
const STROKE_ENDS_FAR_SHIFT: u32 = 16u;
const STROKE_ENDS_FAR_SCALE: f32 = 16.0 / (255.0 * 255.0);
// Half of the stroke's width.
const STROKE_ENDS_FAR_HALF: u32 = 64u;
// Less than this is a corner that is cut off near its point, where the stroke all but turns
// back: within about a quarter of half of the stroke's width. `STROKE_WIDEST_CUT_NEAR` is the
// cosine of the turn that it takes.
const STROKE_ENDS_FAR_CUT: u32 = 34u;
const STROKE_WIDEST_CUT_NEAR: f32 = -0.859;

fn stroke_cap_kind(kind: u32) -> u32 {
    let ending: u32 = kind & STROKE_END_KIND_MASK;
    if ((kind & STROKE_POINT_SHARED) != 0u) {
        return STROKE_CUT_NONE;
    }
    switch ending {
        case STROKE_END_ROUND: { return STROKE_CUT_ROUND; }
        case STROKE_END_BUTT: { return STROKE_CUT_BUTT; }
        case STROKE_END_SQUARE: { return STROKE_CUT_SQUARE; }
        default: { return STROKE_CUT_NONE; }
    }
}

fn stroke_limit_kind(kind: u32) -> u32 {
    let ending: u32 = kind & STROKE_END_KIND_MASK;
    if ((kind & STROKE_POINT_SHARED) == 0u) {
        return STROKE_LIMIT_NONE;
    }
    return select(select(STROKE_LIMIT_NONE, STROKE_LIMIT_CLIP, ending == STROKE_END_JOIN_MITER_CLIP), STROKE_LIMIT_BEVEL, ending == STROKE_END_JOIN_BEVEL);
}

// How far past their far points the segments before and after a segment are cut off straight.
// Less than nothing where they aren't: `STROKE_CAP_ROUND` where the stroke ends at the point all
// the same, and `STROKE_CAP_NONE` where it goes on.
const STROKE_CAP_NONE: f32 = -1.0;
const STROKE_CAP_ROUND: f32 = -2.0;

fn stroke_caps(ends: u32, radius: f32) -> vec2f {
    let kinds: vec2u = (vec2u(ends, ends >> 2u) >> vec2u(STROKE_ENDS_CAP_SHIFT)) & vec2u(3u);
    return select(select(select(vec2f(radius), vec2f(0.0), kinds == vec2u(STROKE_CUT_BUTT)),
                         vec2f(STROKE_CAP_ROUND), kinds == vec2u(STROKE_CUT_ROUND)),
                  vec2f(STROKE_CAP_NONE), kinds == vec2u(STROKE_CUT_NONE));
}

// How far from the points at the start and at the end of a segment corners are cut off, for the
// cosines of the turns there.
fn stroke_limits(ends: u32, radius: f32, miter_limit: f32, cosines: vec2f) -> vec2f {
    var limits: vec2f = vec2f(STROKE_UNCUT);
    if (((ends >> STROKE_ENDS_LIMIT_SHIFT) & 15u) != 0u) {
        let kinds: vec2u = (vec2u(ends, ends >> 2u) >> vec2u(STROKE_ENDS_LIMIT_SHIFT)) & vec2u(3u);
        let bevels: vec2f = radius * sqrt(max(0.5 + 0.5 * cosines, vec2f(0.0)));
        limits = select(select(vec2f(radius * max(miter_limit, 1.0)), bevels,
                               kinds == vec2u(STROKE_LIMIT_BEVEL)),
                        limits, kinds == vec2u(STROKE_LIMIT_NONE));
    }
    return limits;
}

// What the pixel shaders need to know about the segment that starts at a point, wherever they
// draw for it. The place's own position and depth are left to set.
// How far past its far point a segment still covers what is beside it, along its own line, for
// `STROKE_ENDS_FAR_SHIFT`. `point_id` is of that point, and the segment before it is the one
// that ends there.
//
// That is nothing at a butt cap, and half of the stroke's width at a square or round one, and
// where the stroke goes around the point of a turn. Where it turns back at a corner, it is
// where the segment's line leaves the corner: at the cut across one that is cut off, or else at
// the other segment's edge, whichever is nearer: the edge is far where the stroke all but turns
// right back. What is farther along than that is
// drawn for the segments there, as all past a turn that doesn't turn back is: those are many
// along a line that bends, each as short as a part of a pixel.
fn stroke_far_reach(point_id: u32, miter_limit: f32, simple: bool) -> u32 {
    let kind: u32 = points[point_id].kind;
    let ending: u32 = kind & STROKE_END_KIND_MASK;
    if (simple || ending <= STROKE_END_JOIN_ROUND) {
        return select(STROKE_ENDS_FAR_HALF, 0u, ending == STROKE_END_BUTT && (kind & STROKE_POINT_SHARED) == 0u);
    }
    // Only corners take the directions, which are in other points.
    let before_id: u32 = max(point_id, 1u) - 1u;
    let cosine: f32 = dot(vec2f(points[before_id].direction_x, points[before_id].direction_y),
                       vec2f(points[point_id].direction_x, points[point_id].direction_y));
    if (cosine >= 0.0) {
        return STROKE_ENDS_FAR_HALF;
    }
    var share: f32 = sqrt(max(1.0 + cosine, 0.0) / (1.0 - cosine));
    if (ending != STROKE_END_JOIN_BEVEL) {
        share = inverseSqrt(max(1.0 - cosine * cosine, 1e-6));
        if (ending == STROKE_END_JOIN_MITER_CLIP) {
            share = min(share, max(miter_limit, 1.0) * inverseSqrt(0.5 - 0.5 * cosine));
        }
    }
    return min(u32(sqrt(share / STROKE_ENDS_FAR_SCALE) + 0.5), 255u);
}

// The tangent of half of the angle that a line turns by, for its sine and cosine: endless
// where it turns right back, which `f32` can still tell the sine and cosine of.
const STROKE_BEND_BACK: f32 = 1e9;
// How far apart two segments are at most where the shorter one ends, in device pixels, for the
// turn between them to count as one right back. The cosine of a turn that is nearly one tells
// nothing of its angle, but the sine does, and long segments are apart by more than this.
const STROKE_BACK_GAP: f32 = 1.0 / 64.0;

fn stroke_piece(point_id: u32, miter_limit: f32, is_flat: bool, simple: bool) -> StrokeInput {
    let start_kind: u32 = stroke_point_kind(points[point_id].kind, is_flat);
    let end_kind: u32 = stroke_point_kind(points[point_id + 1u].kind, is_flat);
    let ends: vec2u = vec2u(start_kind, end_kind) & vec2u(STROKE_END_KIND_MASK);
    let is_shared: vec2<bool> = vec2<bool>((start_kind & STROKE_POINT_SHARED) != 0u,
                            (end_kind & STROKE_POINT_SHARED) != 0u);
    let is_tight: vec2<bool> = vec2<bool>((start_kind & STROKE_POINT_TIGHT) != 0u,
                           (end_kind & STROKE_POINT_TIGHT) != 0u);
    let is_round: vec2<bool> = vec2<bool>(!is_shared.x && (ends.x == STROKE_END_ROUND || ends.x == STROKE_END_JOIN_ROUND),
                           !is_shared.y && (ends.y == STROKE_END_ROUND || ends.y == STROKE_END_JOIN_ROUND));
    let start_pos: vec2f = vec2f(points[point_id].position_x, points[point_id].position_y);
    let along: vec2f = vec2f(points[point_id].direction_x, points[point_id].direction_y);
    let previous: vec2f = vec2f(points[max(point_id, 1u) - 1u].direction_x,
                             points[max(point_id, 1u) - 1u].direction_y);
    let next: vec2f = vec2f(points[point_id + 1u].direction_x, points[point_id + 1u].direction_y);
    let segment_length: f32 = points[point_id].length;

    var output: StrokeInput;
    output.position = vec4f(0.0, 0.0, 0.0, 1.0);
    output.length = segment_length;
    output.start_pos = start_pos;
    output.others = vec2f(points[max(point_id, 1u) - 1u].length, points[point_id + 1u].length);
    output.ends = stroke_cap_kind(stroke_point_kind(points[max(point_id, 1u) - 1u].kind, is_flat))
                      << STROKE_ENDS_CAP_SHIFT |
                  stroke_cap_kind(stroke_point_kind(points[point_id + 2u].kind, is_flat))
                      << (STROKE_ENDS_CAP_SHIFT + 2u) |
                  stroke_far_reach(max(point_id, 1u) - 1u, miter_limit, simple)
                      << STROKE_ENDS_FAR_SHIFT |
                  stroke_far_reach(point_id + 2u, miter_limit, simple)
                      << (STROKE_ENDS_FAR_SHIFT + 8u);
    // Simple strokes never reverse and have no square caps or cut corners.
    if (!simple) {
        output.ends |= stroke_limit_kind(start_kind) << STROKE_ENDS_LIMIT_SHIFT |
                       stroke_limit_kind(end_kind) << (STROKE_ENDS_LIMIT_SHIFT + 2u) |
                       (select(0u, STROKE_ENDS_SQUARE_START, !is_shared.x && ends.x == STROKE_END_SQUARE)) |
                       (select(0u, STROKE_ENDS_SQUARE_END, !is_shared.y && ends.y == STROKE_END_SQUARE)) |
                       (select(0u, STROKE_ENDS_COVERED_START, is_flat && (start_kind & STROKE_POINT_COVERED) != 0u)) |
                       (select(0u, STROKE_ENDS_COVERED_END, is_flat && (end_kind & STROKE_POINT_COVERED) != 0u));
    }
    output.along = along;
    let sines: vec2f = vec2f(previous.x * along.y - previous.y * along.x,
                          along.x * next.y - along.y * next.x);
    let cosines: vec2f = vec2f(dot(previous, along), dot(along, next));
    let is_back: vec2<bool> = abs(sines) * min(output.others, vec2f(segment_length)) <= vec2f(STROKE_BACK_GAP);
    let bends: vec2f = select(sines / max(1.0 + cosines, vec2f(1e-6)),
                          select((1.0 - cosines) / select(sines, vec2f(1.0), is_back),
                                 select(vec2f(-STROKE_BEND_BACK), vec2f(STROKE_BEND_BACK),
                                        sines >= vec2f(0.0)),
                                 is_back),
                          vec2<bool>(!simple) & (1.0 + cosines <= vec2f(1e-6)));
    output.bends = select(vec2f(0.0), bends, is_shared);
    let is_rounded: vec2<bool> = vec2<bool>(is_shared.x && (start_kind & STROKE_POINT_ROUNDED) != 0u,
                             is_shared.y && (end_kind & STROKE_POINT_ROUNDED) != 0u);
    let flags: u32 = (select(0u, STROKE_ROUND_START, is_round.x || is_rounded.x)) |
                 (select(0u, STROKE_ROUND_END, is_round.y || is_rounded.y)) |
                 (select(0u, STROKE_TIGHT_START, is_tight.x)) | (select(0u, STROKE_TIGHT_END, is_tight.y)) |
                 (select(0u, STROKE_CORNER_START, is_shared.x && ends.x > STROKE_END_JOIN_ROUND)) |
                 (select(0u, STROKE_CORNER_END, is_shared.y && ends.y > STROKE_END_JOIN_ROUND)) |
                 (select(0u, STROKE_SMOOTH_START, (start_kind & STROKE_POINT_SMOOTH) != 0u)) |
                 (select(0u, STROKE_SMOOTH_END, (end_kind & STROKE_POINT_SMOOTH) != 0u));
    output.flags = flags;
    return output;
}

// A segment of a stroke: a strip along its line that is as wide as the stroke, and ends at a
// line across each end, or goes around the point there. Eight vertices: four around what the
// stroke covers entirely, and four around all pixels that the piece reaches into. Triangles
// between those are for the pixels that are covered in part.
//
// Where two segments meet at a `StrokePoint::SHARED` turn, both end at the line through the
// middle of the turn, so what they cover fits together. Their triangles go on past it, because
// each of them covers a part of the pixels there. Where the segments are too short for their
// edges on the inside of the turn to meet before that line (`StrokePoint::TIGHT`), they go on to
// the point on that side instead, and overlap. Each pixel there is drawn for the segment that
// is nearest to it, so nothing counts twice: see `stroke_owned`.
// The direction away from a turn on its outside, along the line through its middle.
fn stroke_outward(before: vec2f, after: vec2f) -> vec2f {
    let cosine: f32 = dot(before, after);
    if (cosine < 0.0) {
        return (before - after) * inverseSqrt(max(2.0 - 2.0 * cosine, 1e-6));
    }
    let outside: f32 = select(1.0, -1.0, before.x * after.y - before.y * after.x > 0.0);
    let middle: vec2f = vec2f(-before.y, before.x) + vec2f(-after.y, after.x);
    return middle * (outside * inverseSqrt(max(2.0 + 2.0 * cosine, 1e-6)));
}

// How far from the point a corner is cut off, on the outside of the turn: at the limit for a
// miter, and through the ends of the edges of both segments for a bevel.
fn stroke_cut_limit(ending: u32, radius: f32, miter_limit: f32, cosine: f32) -> f32 {
    return select(radius * max(miter_limit, 1.0), radius * sqrt(max(0.5 + 0.5 * cosine, 0.0)), ending == STROKE_END_JOIN_BEVEL);
}

// How far from the point of a corner that is cut off the vertex is that both of its segments
// share on the inside of the turn, on the line through its middle. Pixels are only covered
// entirely if all of them is before the cut, and that is farther into a narrow stroke than they
// are from its sides. `inset` is how far from the line through a segment pixels are covered
// entirely beside it.
fn stroke_cut_inside(limit: f32, inset: f32, cosine: f32) -> f32 {
    let half_cosine: f32 = sqrt(max(0.5 + 0.5 * cosine, 0.0));
    return clamp(STROKE_PIXEL_REACH - limit, inset, inset / max(half_cosine, 0.25));
}

// Where a vertex goes that is `offset` from the point of a corner that is cut off, and that the
// stroke covers pixels entirely at: back along its segment, which ends in the direction `away`
// there, until all of a pixel there is before the cut. Both the segment and the fan at the
// point work it out from the same numbers, so that they get exactly the same.
fn stroke_before_cut(offset: vec2f, away: vec2f, before: vec2f, after: vec2f, limit: f32, segment_length: f32) -> vec2f {
    let half_sine: f32 = sqrt(max(0.5 - 0.5 * dot(before, after), 0.0));
    let over: f32 = dot(offset, stroke_outward(before, after)) - (limit - STROKE_PIXEL_REACH);
    return offset - away * clamp(over / max(half_sine, 1e-3), 0.0, 0.5 * segment_length);
}

// Matches the fourth part of a butt cap in StrokeMesh::fans. The segment and
// the fan at the turn must agree on where the exposed edge starts.
fn stroke_exposed(tight: bool, far_kind: u32, other_length: f32, radius: f32) -> bool {
    return tight && (far_kind & STROKE_POINT_FANNED) != 0u &&
           stroke_cap_kind(far_kind) == STROKE_CUT_BUTT && other_length < radius;
}

// The cosine of the widest turn at a corner whose tip is cut off that the segments are drawn up
// to the tip of. `mesh.rs` has them overlap at wider ones: see `WIDEST_ROUND_SHARED_TURN`.
const STROKE_WIDEST_POINTED_CLIP: f32 = -0.98;

fn stroke_segment(vertex_id: u32, is_middle: bool, is_flat: bool) -> StrokeVertex {
    let point_id: u32 = vertex_id >> 3u;
    let is_end: bool = (vertex_id & 4u) != 0u;
    let column: u32 = vertex_id & 3u;
    var start_kind: u32 = points[point_id].kind;
    if ((start_kind & STROKE_POINT_SKIPPED) != 0u) {
        return stroke_nothing();
    }
    let stroke_id: u32 = points[point_id].stroke;
    start_kind = stroke_point_kind(start_kind, is_flat);
    let end_kind: u32 = stroke_point_kind(points[point_id + 1u].kind, is_flat);
    let ends: vec2u = vec2u(start_kind, end_kind) & vec2u(STROKE_END_KIND_MASK);
    let is_shared: vec2<bool> = vec2<bool>((start_kind & STROKE_POINT_SHARED) != 0u,
                            (end_kind & STROKE_POINT_SHARED) != 0u);
    let is_tight: vec2<bool> = vec2<bool>((start_kind & STROKE_POINT_TIGHT) != 0u,
                           (end_kind & STROKE_POINT_TIGHT) != 0u);
    let is_round: vec2<bool> = vec2<bool>(!is_shared.x && (ends.x == STROKE_END_ROUND || ends.x == STROKE_END_JOIN_ROUND),
                           !is_shared.y && (ends.y == STROKE_END_ROUND || ends.y == STROKE_END_JOIN_ROUND));
    let start_pos: vec2f = vec2f(points[point_id].position_x, points[point_id].position_y);
    let to: vec2f = vec2f(points[point_id + 1u].position_x, points[point_id + 1u].position_y);
    let along: vec2f = vec2f(points[point_id].direction_x, points[point_id].direction_y);
    let previous: vec2f = vec2f(points[max(point_id, 1u) - 1u].direction_x,
                             points[max(point_id, 1u) - 1u].direction_y);
    let next: vec2f = vec2f(points[point_id + 1u].direction_x, points[point_id + 1u].direction_y);
    let segment_length: f32 = points[point_id].length;
    let normal: vec2f = vec2f(-along.y, along.x);
    let radius: f32 = paints[stroke_id].radius;

    let side: f32 = select(1.0, -1.0, column < 2u);
    let is_outer: bool = column == 0u || column == 3u;
    // A stroke that is too narrow to cover any pixel entirely has no middle.
    let has_middle: bool = radius >= STROKE_NARROW;
    let margin: f32 = STROKE_PIXEL_REACH + STROKE_PADDING;
    let across: f32 = select(select(0.0, radius - STROKE_PIXEL_REACH, has_middle), radius + margin, is_outer);

    // The end that the vertex is at: the point there, and the segments before and after it. One of
    // them is this one. `away` is the direction in which this one ends there.
    let joint: vec2f = select(start_pos, to, is_end);
    let before: vec2f = select(previous, along, is_end);
    let after: vec2f = select(along, next, is_end);
    let away: vec2f = select(-along, along, is_end);
    let ending: u32 = select(ends.x, ends.y, is_end);
    let turn: f32 = before.x * after.y - before.y * after.x;
    let cosine: f32 = dot(before, after);
    let is_inside: bool = side * turn > 0.0;
    var offset: vec2f = normal * (side * across);
    let is_tight_end: bool = select(is_tight.x, is_tight.y, is_end);
    // At a tight turn, the segments overlap on its inside, so each has its own vertices there. What
    // is within the inner vertices' distance of the point is covered entirely where the stroke
    // goes around the point. Elsewhere, that depends on where the stroke goes on.
    let is_shared_end: bool = select(is_shared.x, is_shared.y, is_end);
    let is_round_join: bool = ending == STROKE_END_JOIN_ROUND;
    let is_cut_join: bool = ending == STROKE_END_JOIN_BEVEL || ending == STROKE_END_JOIN_MITER_CLIP;
    // How far from the point a corner is cut off, on the outside of the turn.
    let limit: f32 = stroke_cut_limit(ending, radius, paints[stroke_id].miter_limit, cosine);
    // A tight turn that is wide, and has no tip far from the point: the segment is drawn as far
    // around the point as the stroke reaches. Otherwise, as far as the line through the middle of
    // the turn on its outside, and as the point on its inside.
    // Where a fan is drawn at the point, the segment ends at the line across it: all of it at a
    // cap, and its outside at a turn. See `stroke_fan`.
    let is_fanned: bool = !is_flat && ((select(start_kind, end_kind, is_end)) & STROKE_POINT_FANNED) != 0u;
    // What is cut off of a corner isn't covered entirely, and neither are the pixels that the cut
    // goes through. A stroke that shows what is below it has something around what it covers
    // entirely there if it has a fan. Without one, the turn is too slight to tell.
    var is_cut_back: bool = is_cut_join && !is_outer && (is_flat || is_fanned);
    // A corner whose tip is cut off has its two edges meet far from the point where the line all
    // but turns right back, and is drawn as far as the cut instead.
    let is_clipped: bool = ending == STROKE_END_JOIN_MITER_CLIP && cosine < STROKE_WIDEST_POINTED_CLIP;
    let is_capped: bool = !is_fanned && is_shared_end && is_tight_end &&
                     ((cosine < -0.5 && (is_round_join || ending == STROKE_END_JOIN_BEVEL)) ||
                      is_clipped);
    // What is covered entirely between the two segments is so because the other one goes on
    // past it. Where that one ends at a flat cap before it is as far from the point as this
    // vertex, it doesn't, and the segment's edge shader tells what is covered there. A stroke
    // that shows what is below it needs what it covers entirely to tell its pieces apart.
    let other_id: u32 = select(max(point_id, 1u) - 1u, point_id + 1u, is_end);
    let far_kind: u32 = stroke_point_kind(points[select(other_id, point_id + 2u, is_end)].kind, is_flat);
    let far_cap: u32 = stroke_cap_kind(far_kind);
    let is_cut_short: bool = select(stroke_exposed(is_tight_end, far_kind, points[other_id].length, radius), ending >= STROKE_END_JOIN_ROUND &&
              (far_cap == STROKE_CUT_BUTT || far_cap == STROKE_CUT_SQUARE) &&
              points[other_id].length + (select(0.0, radius, far_cap == STROKE_CUT_SQUARE)) < across, is_flat);
    // A slight bevel without a fan has no triangles across the end. Its inner
    // vertices on the outside of the turn must meet on the same line as the outer ones.
    let is_on_line: bool = !is_tight_end ||
                      (!is_inside && !is_capped && (is_outer || (!is_cut_back && !is_cut_short)));
    let opposite_tight: bool = select(is_tight.y, is_tight.x, is_end);
    if (is_fanned && (!is_shared_end || !is_inside)) {
        // The line across the segment at the point. Before a flat cap, it is where pixels are
        // covered entirely.
        if (ending == STROKE_END_BUTT || ending == STROKE_END_SQUARE) {
            offset += away * stroke_flat_cap_start(ending, radius, segment_length, opposite_tight);
        }
    } else if (is_shared_end && is_on_line) {
        // On the line through the middle of the turn. The outer vertices are where the edges of both
        // segments meet, and the inner ones are as far from the point as from the segments, so that
        // all between them is covered entirely. Both segments work this out from the same numbers,
        // and get exactly the same, so each pixel there is in one of them.
        let middle: vec2f = vec2f(-before.y, before.x) + vec2f(-after.y, after.x);
        // What is cut off of a corner isn't covered entirely: only what is a pixel before the cut.
        var covered: f32 = across;
        if (is_cut_join && !is_outer) {
            let inward: f32 = stroke_cut_inside(limit, across, cosine);
            covered = select(clamp(limit - STROKE_PIXEL_REACH, -inward, across), inward, is_inside);
        }
        is_cut_back = false;
        // Where two pointed joins overlap, depth must prefer a fully covered
        // miter over the other tip's fringe. On the outside of an uncut
        // miter the two inset edges meet on the same bisector as the edges.
        let inset_miter = !is_flat && !is_inside && ending == STROKE_END_JOIN_MITER &&
                          cosine < 0.0 && radius >= 2.0 * STROKE_PIXEL_REACH;
        offset = middle * (side * select(covered / sqrt(2.0 + 2.0 * cosine),
                                        across / (1.0 + cosine), is_outer || inset_miter));
    } else if (((select(is_round.x, is_round.y, is_end)) || (is_capped && (is_outer || is_round_join))) &&
               (is_outer || !is_cut_short)) {
        // Around the point. What is within the inner vertices' distance of it is covered entirely,
        // so they are on that circle, an eighth of the way around from the line.
        offset = select((normal * side + away) * (0.7071 * across), offset + away * ((select(0.0, limit, is_clipped)) + radius + margin), is_outer);
    } else {
        // A line across the segment: at the point, or beyond it by half of the width for a square
        // cap. Pixels are only covered entirely if all of them is before it.
        let cut_at: f32 = select(0.0, radius, ending == STROKE_END_SQUARE);
        // At a turn, the stroke goes on past the line, unless the other segment ends before it
        // gets there.
        let back: f32 = select(stroke_flat_cap_start(ending, radius, segment_length,
                                                 ending == STROKE_END_BUTT && opposite_tight), 0.0, is_shared_end && !is_cut_short);
        offset += away * (select(back, cut_at + margin, is_outer));
    }
    if (is_cut_back) {
        offset = stroke_before_cut(offset, away, before, after, limit, segment_length);
    }
    let position: vec2f = joint + offset;

    var output: StrokeVertex;
    output.index = select(point_id, stroke_id, is_middle);
    output.position = to_device_position_impl(position);
    // A stroke that is narrower than a pixel covers none entirely.
    let level: f32 = select(min(radius / STROKE_PIXEL_REACH, 1.0), -1.0 / 16.0, is_outer);
    output.position.z = stroke_depth(stroke_id, is_middle, is_flat, level);
    return output;
}

// Where the triangles in the middle of the fan at a turn start, from the point. `outside` is one
// if the turn is to the left, or else minus one, and `inset` is how far from the line the stroke
// covers pixels entirely.
fn stroke_fan_center(kind: u32, before: vec2f, after: vec2f, outside: f32, inset: f32) -> vec2f {
    if ((kind & STROKE_POINT_SHARED) != 0u && (kind & STROKE_POINT_TIGHT) == 0u) {
        // Both segments end at the line through the middle of the turn on its inside, and what they
        // cover entirely ends short of the point. Their vertex there is worked out in the same way
        // in `stroke_segment`, so that nothing is left out between them and the fan.
        let middle: vec2f = vec2f(-before.y, before.x) + vec2f(-after.y, after.x);
        return middle * (-outside * (inset / sqrt(2.0 + 2.0 * dot(before, after))));
    }
    // The segments end at the lines across them, which go through the point, and it is on the
    // side of a triangle of each. So the fan reaches a little into them instead.
    let first: vec2f = vec2f(-before.y, before.x) * outside;
    let last: vec2f = vec2f(-after.y, after.x) * outside;
    return (after - before - first - last) * STROKE_SEAM;
}

// What is around a `StrokePoint::FANNED` point of a stroke that shows what is below it, where its
// segments end at the lines across them: a cap, or the outside of a wide turn. It is a fan of
// parts around the point, and this is one of them: a triangle in the middle, which the stroke
// covers entirely, and a quadrilateral beyond it for the edge. Five vertices: the point, two on
// the middle's side of the edge, and two outside. Its pixels are drawn for one of the segments
// that meet at the point, as that segment's own are.
//
// A flat cap has no middle. Its parts are side by side across the end of the segment, from where
// pixels are covered entirely to where none is covered.
//
// `fan` is the index of the point, the index of the part from bit 24 on, and one less than how
// many parts the fan has from bit 28 on. Round ones have as many as it takes for their straight
// sides to be near the circle, so that the depths of their edges fall off as the stroke does
// around the point.
fn stroke_fan(vertex_id: u32, fan: u32, is_middle: bool) -> StrokeVertex {
    let point_id: u32 = fan & 0xffffffu;
    let part: u32 = (fan >> 24u) & 15u;
    let part_count: u32 = ((fan >> 28u) & 15u) + 1u;
    let is_center: bool = vertex_id == 0u;
    let is_outer: bool = vertex_id >= 3u;
    // Which of the lines from the point between the parts the vertex is on.
    let ring: u32 = part + u32(vertex_id == 2u || vertex_id == 4u);
    let kind: u32 = points[point_id].kind;
    let ending: u32 = kind & STROKE_END_KIND_MASK;
    let stroke_id: u32 = points[point_id].stroke;
    let before_id: u32 = max(point_id, 1u) - 1u;
    let joint: vec2f = vec2f(points[point_id].position_x, points[point_id].position_y);
    let before: vec2f = vec2f(points[before_id].direction_x, points[before_id].direction_y);
    let after: vec2f = vec2f(points[point_id].direction_x, points[point_id].direction_y);
    let radius: f32 = paints[stroke_id].radius;
    let has_middle: bool = radius >= STROKE_NARROW;
    let reach: f32 = radius + STROKE_PIXEL_REACH + STROKE_PADDING;
    let inset: f32 = select(0.0, radius - STROKE_PIXEL_REACH, has_middle);

    var offset: vec2f = vec2f(0.0);
    // Whether the stroke covers pixels entirely at the vertex.
    var is_inner: bool = !is_outer;
    // The segment that the part is drawn for: the nearer one.
    var segment_id: u32 = select(point_id, before_id, 2u * part + 1u < part_count);
    // Where the triangle in the middle starts: a little way from the point into what the
    // segments beside it cover, or where those both end on the inside of the turn.
    var into_stroke: vec2f = vec2f(0.0);
    if (ending == STROKE_END_ROUND || ending == STROKE_END_JOIN_ROUND) {
        // A part of a disc: where the fan starts, which way it goes on from there, how far around,
        // and where it ends.
        var first: vec2f;
        var onward: vec2f;
        var turned: f32;
        var last: vec2f;
        if (ending == STROKE_END_ROUND) {
            // A cap. The line ends here if no segment starts here.
            let is_last: bool = (kind & STROKE_POINT_SKIPPED) != 0u;
            onward = select(-after, before, is_last);
            first = vec2f(-onward.y, onward.x);
            turned = M_PI_F;
            last = -first;
            into_stroke = -onward * (2.0 * STROKE_SEAM);
            segment_id = select(point_id, before_id, is_last);
        } else {
            // A join: what is between the lines across the ends of both segments, on the outside of
            // the turn.
            let turn: f32 = before.x * after.y - before.y * after.x;
            let outside: f32 = select(1.0, -1.0, turn > 0.0);
            first = vec2f(-before.y, before.x) * outside;
            last = vec2f(-after.y, after.x) * outside;
            onward = before;
            // A dot product of negative zero can give the wrong quadrant with fast atan2.
            let cosine: f32 = dot(before, after);
            turned = select(atan2(abs(turn), cosine), 0.5 * M_PI_F, cosine == 0.0);
            into_stroke = stroke_fan_center(kind, before, after, outside, inset);
        }
        // The outer vertices are far enough away for the side between them to be outside of the
        // circle.
        let angle: f32 = turned / f32(part_count);
        var direction: vec2f = first * cos(f32(ring) * angle) + onward * sin(f32(ring) * angle);
        var outer: f32 = reach / cos(0.5 * angle);
        // Its first and last vertices are the ones that the segments beside it end at, worked out
        // in the same way, so that each pixel on the edges is in one of them.
        let is_first: bool = ring == 0u;
        let is_last_ring: bool = ring == part_count;
        if (is_first || is_last_ring) {
            direction = select(last, first, is_first);
            outer = reach;
        }
        offset = select(direction * (select(inset, outer, is_outer)), vec2f(0.0), is_center);
    } else if (ending == STROKE_END_JOIN_BEVEL || ending == STROKE_END_JOIN_MITER_CLIP) {
        // Between the edges of both segments, cut off by a line across the middle of the turn: at
        // the limit for a miter, and through the ends of the edges for a bevel. Three parts: one
        // beside each segment, and one along the cut.
        let turn: f32 = before.x * after.y - before.y * after.x;
        let cosine: f32 = dot(before, after);
        let outside: f32 = select(1.0, -1.0, turn > 0.0);
        var first: vec2f = vec2f(-before.y, before.x) * outside;
        var last: vec2f = vec2f(-after.y, after.x) * outside;
        let half_cosine: f32 = sqrt(max(0.5 + 0.5 * cosine, 0.0));
        let half_sine: f32 = sqrt(max(0.5 - 0.5 * cosine, 0.0));
        let limit: f32 = stroke_cut_limit(ending, radius, paints[stroke_id].miter_limit, cosine);
        // Pixels are covered entirely if all of them is before the cut.
        let covered: f32 = limit - STROKE_PIXEL_REACH;
        // Whether each segment has its own vertices on the inside of the turn, on the line across
        // it at the point.
        let is_apart: bool = (kind & STROKE_POINT_SHARED) == 0u || (kind & STROKE_POINT_TIGHT) != 0u;
        into_stroke =
            stroke_fan_center(kind, before, after, outside, stroke_cut_inside(limit, inset, cosine));
        if (is_apart) {
            let outward: vec2f = stroke_outward(before, after);
            into_stroke = outward * min(dot(into_stroke, outward), covered);
        }
        // The vertices of the first part are the other way around, so that the two triangles of
        // its edge are split from the second line: see below.
        let line: u32 = select(ring, 1u - ring, part == 0u);
        let is_first: bool = line < 2u;
        let beside: vec2f = (select(last, first, is_first)) * (select(inset, reach, is_outer));
        let away: vec2f = select(-after, before, is_first);
        let segment_length: f32 = points[select(point_id, before_id, is_first)].length;
        // How far along the edge of each segment the corners of the cut are from the line across it
        // at the point.
        let cut_at: f32 = select(covered, limit + STROKE_PIXEL_REACH + STROKE_PADDING, is_outer);
        let along_edge: f32 =
            select(0.0, (cut_at - (select(inset, reach, is_outer)) * half_cosine) / max(half_sine, 1e-4), half_sine > 1e-4);
        let is_corner: bool = line == 1u || line == 2u;
        if (is_outer || along_edge >= 0.0) {
            // The cut is beyond the lines across the segments, which end at the first and last lines.
            offset = beside + (select(vec2f(0.0), away * max(along_edge, 0.0), is_corner));
        } else if (is_corner) {
            // The cut goes through what the segments cover entirely, so they end at it: these are
            // their vertices on the outside of the turn, worked out in the same way.
            offset = stroke_before_cut(beside, away, before, after, limit, segment_length);
        } else if (is_apart) {
            // And these are the ones on the inside. The triangles from there to the outside are what
            // is left of the segments between the cut and the lines across them.
            let far_kind: u32 = points[select(before_id, point_id + 1u, is_first)].kind;
            let exposed: bool = stroke_exposed((kind & STROKE_POINT_TIGHT) != 0u, far_kind,
                                          points[select(before_id, point_id, is_first)].length, radius);
            let back: f32 = select(0.0, min(STROKE_PIXEL_REACH, 0.5 * segment_length), exposed);
            offset = stroke_before_cut(-beside - away * back, away, before, after, limit, segment_length);
        } else {
            offset = into_stroke;
        }
        if (is_center) {
            offset = vec2f(0.0);
        }
    } else if (ending == STROKE_END_BUTT || ending == STROKE_END_SQUARE) {
        if (is_middle) {
            return stroke_nothing();
        }
        // The line ends here if no segment starts here.
        let is_last: bool = (kind & STROKE_POINT_SKIPPED) != 0u;
        segment_id = select(point_id, before_id, is_last);
        let away: vec2f = select(-after, before, is_last);
        let normal: vec2f = select(vec2f(-after.y, after.x), vec2f(-before.y, before.x), is_last);
        let cut_at: f32 = select(0.0, radius, ending == STROKE_END_SQUARE);
        // It starts at the vertices that the segment ends at, worked out in the same way, so that
        // each pixel is in one of them.
        let across: f32 = select(inset, reach, ring == 0u || ring == 3u);
        let side: f32 = select(1.0, -1.0, ring < 2u);
        is_inner = !is_outer && (ring == 1u || ring == 2u);
        offset = normal * (side * across);
        let opposite_tight: bool = (points[select(point_id + 1u, before_id, is_last)].kind & STROKE_POINT_TIGHT) != 0u;
        offset += away * (select(stroke_flat_cap_start(ending, radius, points[segment_id].length,
                                                           opposite_tight), cut_at + STROKE_PIXEL_REACH + STROKE_PADDING, is_outer));
    } else {
        return stroke_nothing();
    }
    var output: StrokeVertex;
    output.index = select(segment_id, stroke_id, is_middle);
    // What is covered entirely has no vertex of a segment at the point. No pixel is drawn twice
    // for it.
    let position: vec2f = joint + (select(offset, into_stroke, is_middle && is_center));
    output.position = to_device_position_impl(position);
    // A stroke that is narrower than a pixel covers none entirely.
    let level: f32 = select(-1.0 / 16.0, min(radius / STROKE_PIXEL_REACH, 1.0), is_inner);
    output.position.z = stroke_depth(stroke_id, is_middle, false, level);
    return output;
}

fn stroke_color(stroke_id: u32, position: vec2f) -> vec4f {
    if (paints[stroke_id].color.tag == 0u) {
        return hsla_to_rgba(paints[stroke_id].color.solid);
    }
    let paint: StrokePaint = paints[stroke_id];
    return background_color(prepare_background(paint.color), paint.color, Bounds(vec2f(paint.x, paint.y), vec2f(paint.width, paint.height)), position);
}


// How much of a pixel is on the inside of a straight edge with this normal, if its center is
// `inside` away from the edge on that side. A negative distance is on the outside.
fn stroke_edge(inside: f32, normal: vec2f) -> f32 {
    let slopes: vec2f = abs(normal);
    let wide: f32 = max(slopes.x, slopes.y);
    let narrow: f32 = min(slopes.x, slopes.y);
    // The edge crosses the whole pixel up to the first distance, and cuts off a corner up to the
    // second one.
    let crossing: f32 = 0.5 * (wide - narrow);
    let corner: f32 = 0.5 * (wide + narrow);
    let distance: f32 = abs(inside);
    let cut: f32 = max(corner - distance, 0.0);
    let share: f32 = select(1.0 - cut * cut / max(2.0 * wide * narrow, 1e-9), 0.5 + distance / wide, distance <= crossing);
    return select(1.0 - share, share, inside >= 0.0);
}

// How much of a pixel a strip covers that is twice the radius wide, for a pixel center that is
// `across` from its middle.
fn stroke_strip(across: f32, radius: f32, normal: vec2f) -> f32 {
    return saturate(stroke_edge(radius - across, normal) + stroke_edge(radius + across, normal) -
                    1.0);
}

// A segment of a stroke as a pixel sees it, relative to the pixel's center: where the center is
// along the segment's line and across it, the directions in which both go up by one for each
// pixel, and half of the stroke's width.
struct StrokePiece {
    local: vec2f,
    along: vec2f,
    across: vec2f,
    radius: f32,
}

// The widest turn that is taken for slight, as its cosine: the segments that meet there are
// taken for one whose edges bend a little. Wider ones take `stroke_joined`.
const STROKE_SLIGHT_TURN: f32 = 0.9394;

// How much of a pixel is inside of all of three lines, exactly. Each has a direction to its
// inside, and how far inside of it the pixel's center is. The first two must not be parallel. The
// third one can be `STROKE_UNCUT` away.
//
// What they leave of the pixel has straight sides: parts of the pixel's own, and parts of the
// lines. Each side spans a triangle with the point where the first two lines cross, and those
// add up to the area. The parts of those two lines span nothing with it.
fn stroke_within(first: vec2f, first_inside: f32, second: vec2f, second_inside: f32, third: vec2f, third_inside: f32) -> f32 {
    let cross: f32 = first.x * second.y - first.y * second.x;
    let apex: vec2f = vec2f(second_inside * first.y - first_inside * second.y,
                         first_inside * second.x - second_inside * first.x) / cross;
    // The pixel's sides: the lower and the upper one, then the left and the right one. Each line
    // leaves a part of each, from `low` to `high` along it.
    let at: vec4f = vec4f(-0.5, 0.5, -0.5, 0.5);
    var low: vec4f = vec4f(-0.5);
    var high: vec4f = vec4f(0.5);
    var safe: vec2f = select(first, vec2f(1e-6), abs(first) < vec2f(1e-6));
    var edge: vec4f = -(first_inside + first.yyxx * at) / safe.xxyy;
    var is_up: vec4<bool> = safe.xxyy > vec4f(0.0);
    low = select(low, max(low, edge), is_up);
    high = select(min(high, edge), high, is_up);
    safe = select(second, vec2f(1e-6), abs(second) < vec2f(1e-6));
    edge = -(second_inside + second.yyxx * at) / safe.xxyy;
    is_up = safe.xxyy > vec4f(0.0);
    low = select(low, max(low, edge), is_up);
    high = select(min(high, edge), high, is_up);
    safe = select(third, vec2f(1e-6), abs(third) < vec2f(1e-6));
    edge = -(third_inside + third.yyxx * at) / safe.xxyy;
    is_up = safe.xxyy > vec4f(0.0);
    low = select(low, max(low, edge), is_up);
    high = select(min(high, edge), high, is_up);
    let heights: vec4f = vec4f(0.5 + apex.y, 0.5 - apex.y, 0.5 + apex.x, 0.5 - apex.x);
    var doubled: f32 = dot(heights, max(high - low, vec4f(0.0)));
    if (third_inside < STROKE_PIXEL_REACH) {
        // The part of the third line that is in the pixel and inside of the other two.
        let origin: vec2f = -third_inside * third;
        let direction: vec2f = vec2f(third.y, -third.x);
        let inverse: vec2f = vec2f(1.0, -1.0) / safe.yx;
        let one: vec2f = (-0.5 - origin) * inverse;
        let other: vec2f = (0.5 - origin) * inverse;
        var start_pos: vec2f = vec2f(max(min(one.x, other.x), min(one.y, other.y)),
                             min(max(one.x, other.x), max(one.y, other.y)));
        var slopes: vec2f = vec2f(dot(first, direction), dot(second, direction));
        let rests: vec2f = vec2f(dot(first, origin) + first_inside, dot(second, origin) + second_inside);
        slopes = select(slopes, vec2f(1e-6), abs(slopes) < vec2f(1e-6));
        let edges: vec2f = -rests / slopes;
        start_pos.x = max(start_pos.x, max(select(start_pos.x, edges.x, slopes.x > 0.0), select(start_pos.x, edges.y, slopes.y > 0.0)));
        start_pos.y = min(start_pos.y, min(select(edges.x, start_pos.y, slopes.x > 0.0), select(edges.y, start_pos.y, slopes.y > 0.0)));
        doubled += (dot(third, apex) + third_inside) * max(start_pos.y - start_pos.x, 0.0);
    }
    return 0.5 * doubled;
}

// The same, for lines of which most leave all of a pixel inside, as around the middle of a wide
// stroke: only those that go through the pixel are looked at.
fn stroke_inside(
    first: vec2f, first_inside: f32, initial_second: vec2f, initial_second_inside: f32,
    initial_third: vec2f, initial_third_inside: f32, simple: bool) -> f32 {
    var third_inside = initial_third_inside;
    var third = initial_third;
    var second_inside = initial_second_inside;
    var second = initial_second;
    let least: f32 = min(min(first_inside, second_inside), third_inside);
    if (least >= STROKE_PIXEL_REACH) {
        return 1.0;
    }
    if (least <= -STROKE_PIXEL_REACH) {
        return 0.0;
    }
    let is_through: vec3<bool> = vec3f(first_inside, second_inside, third_inside) < vec3f(STROKE_PIXEL_REACH);
    if (u32(is_through.x) + u32(is_through.y) + u32(is_through.z) == 1u) {
        let normal: vec2f = select(select(third, second, is_through.y), first, is_through.x);
        return stroke_edge(least, normal);
    }
    // With simple edges the two lines are perpendicular at a cap, or
    // meet at an angle between the slight-turn threshold and 60 degrees.
    if (!simple && abs(first.x * second.y - first.y * second.x) < 1.0 / 64.0) {
        if (is_through.z && abs(first.x * third.y - first.y * third.x) >= 1.0 / 64.0) {
            // Use the crossing pair for the apex and share one copy of stroke_within.
            let prior: vec2f = second;
            let prior_inside: f32 = second_inside;
            second = third;
            second_inside = third_inside;
            third = prior;
            third_inside = prior_inside;
        } else {
            // Otherwise, what the one that leaves the least does, or what is between the two where
            // their insides face each other, as the edges of a stroke that turns right back do.
            let edges: vec2f = vec2f(stroke_edge(first_inside, first), stroke_edge(second_inside, second));
            let both: f32 = select(min(edges.x, edges.y), max(edges.x + edges.y - 1.0, 0.0), dot(first, second) < 0.0);
            return min(both, stroke_edge(third_inside, third));
        }
    }
    return stroke_within(first, first_inside, second, second_inside, third, third_inside);
}

// How much of a pixel is inside of a circle and past the line through its middle: half of a
// disc. `center` is where the middle is from the pixel's center, `ahead` is the direction past
// the line, and `across` the one along it.
//
// Added up along lines in the direction `ahead`, at four places across them.
fn stroke_half_disc(center: vec2f, radius: f32, ahead: vec2f, across: vec2f) -> f32 {
    let reach: f32 = 0.5 * (abs(across.x) + abs(across.y));
    let middle: f32 = -dot(center, across);
    let low: f32 = max(-radius, middle - reach);
    let high: f32 = min(radius, middle + reach);
    if (high <= low) {
        return 0.0;
    }
    let inverse: vec2f = 1.0 / select(ahead, vec2f(1e-6), abs(ahead) < vec2f(1e-6));
    var sum: f32 = 0.0;
    for (var place: u32 = 0u; place < 4u; place++) {
        let node: f32 = select(0.3399810, 0.8611363, (place & 2u) != 0u);
        let weight: f32 = select(0.6521452, 0.3478548, (place & 2u) != 0u);
        let at: f32 = 0.5 * (low + high) + 0.5 * (high - low) * (select(-node, node, (place & 1u) != 0u));
        let start_pos: vec2f = center + across * at;
        let one: vec2f = (-0.5 - start_pos) * inverse;
        let other: vec2f = (0.5 - start_pos) * inverse;
        let enter: vec2f = min(one, other);
        let leave: vec2f = max(one, other);
        let first: f32 = max(max(enter.x, enter.y), 0.0);
        let last: f32 = min(min(leave.x, leave.y), sqrt(max(radius * radius - at * at, 0.0)));
        sum += weight * max(last - first, 0.0);
    }
    return 0.5 * (high - low) * sum;
}

// The widest round cap that is worked out as half of a disc. For wider ones, the edge is taken
// for straight within a pixel, which is closer then, and takes less.
const STROKE_WIDEST_EXACT_CAP: f32 = 2.5;

// The sines of the angles that a line turns to the left at the start and at the end of a
// segment, and then their cosines, from the tangents of half of the angles.
fn stroke_turns(bends: vec2f) -> vec4f {
    let scales: vec2f = 1.0 / (1.0 + bends * bends);
    return vec4f(2.0 * bends * scales, (1.0 - bends * bends) * scales);
}

// How far a pixel's center is inside of the two lines that cut a segment off, at its start and
// at its end: the line through the middle of a turn, or the one across a flat cap. `local` is
// where the center is from the start. Worked out from the center's exact place, the segments
// to both sides of a turn get the same but for the sign.
fn stroke_cuts(input: StrokeInput, turns: vec4f, local: vec2f, radius: f32) -> vec2f {
    let flags: u32 = input.flags;
    let is_round: vec2<bool> = vec2<bool>((flags & STROKE_ROUND_START) != 0u, (flags & STROKE_ROUND_END) != 0u);
    let is_joint: vec2<bool> = vec2<bool>((flags & (STROKE_SMOOTH_START | STROKE_TIGHT_START)) != 0u,
                           (flags & (STROKE_SMOOTH_END | STROKE_TIGHT_END)) != 0u);
    let is_square: vec2<bool> = vec2<bool>((input.ends & STROKE_ENDS_SQUARE_START) != 0u,
                            (input.ends & STROKE_ENDS_SQUARE_END) != 0u);
    let to_ends: vec2f = vec2f(local.x, input.length - local.x);
    // At a turn, along what is halfway between the directions of the two segments.
    // From the tangents of half of the turns, which also tell where the line turns right back.
    let turned: vec2f = (to_ends - local.y * input.bends) * inverseSqrt(1.0 + input.bends * input.bends);
    let flat_cut: vec2f = to_ends + select(vec2f(0.0), vec2f(radius), is_square);
    return select(select(flat_cut, vec2f(STROKE_UNCUT), is_round), turned, is_joint);
}

// At a `StrokePoint::TIGHT` turn, the pixels of two segments overlap, and the one that is nearer
// draws each. Where both are as near, that is the one on the pixel's side of the line through
// the middle of the turn: within `STROKE_OWN` of the line, its side counts for up to
// `STROKE_NEARER`.
//
// Both segments work that out for themselves, from where the center is from the point of the
// turn. That is the same for both, and exact, so what they get differs by far less than
// `STROKE_UNSURE`. The segment that starts at the point draws the pixel unless the other one is
// nearer by that much, and the other one draws it only if it is nearer by as much itself. So
// one of them draws a pixel whose center is right on the line, as at a corner on a pixel's edge
// that is as steep to both sides.
const STROKE_OWN: f32 = 1.0 / 128.0;
const STROKE_NEARER: f32 = 1.0 / 64.0;
const STROKE_UNSURE: f32 = 1.0 / 256.0;

// How much nearer to a pixel's center a segment is than the one that it meets at a turn: less
// than nothing if the other one is. `offset` is where the center is from the point of the turn,
// along the segment and across it, `sine` and `cosine` are of the angle from the segment to the
// other one, `range` is where the other one is along its own line, `cap` is how far past its far
// end it is cut off straight, or less than nothing, `distance` is how far the segment is, and
// `inside` how far the center is on its side of the line through the middle of the turn.
//
// A segment is as far as its line, or as its point where the center is past the end of the
// line. Where it is cut off straight, the line goes on as far as that, and it draws nothing
// that is too far past it, so it isn't nearer there.
//
// Where the stroke ends at the far point of one of the two, in a pixel that is beside the other
// one, between its ends, the one that ends draws the pixel whichever is nearer
// (`STROKE_ENDS`), and tells what both cover of it: see `stroke_edge_color`. The other one
// leaves it out (`STROKE_YIELDS`). `is_within` is whether the pixel is that far from this
// segment's ends, `is_ending` whether its own far end is in it, and `reach` how far from its
// line a segment draws.
const STROKE_YIELDS: f32 = -2.0;
const STROKE_ENDS: f32 = 2.0;

//
// Where the two are as near, the pixel is on one side of the line through the middle of the
// turn, and that tells whose it is. Two things come before that:
//
// - Where the stroke all but turns back at the far point of one of them, at a corner that is
//   cut off, nothing is past the cut, however near the point is. So past that point, and
//   beside the other one, the other one draws the pixel whatever else does, and the one whose
//   point it is only if it is nearer for sure. Farther past the point than the corner reaches,
//   being nearer to it tells nothing at all. `own_far` and `own_near` are how far past this
//   segment's own far point and past the point of the turn the center is, `cut_far` is how far
//   past the other one's far point the cut is along its line, or less than nothing if it
//   doesn't end at such a corner, and `is_own_cut_far` whether this one does.
// - Where the line turns right back, both are on the same line, and all of what is beside both
//   is as near to both. The one that comes first draws it then, so that of any number of
//   segments that go back and forth over each other, only one does. `order` is one for the
//   first of the two there, minus one for the second, and nothing at other turns.
fn stroke_nearer(
    offset: vec2f, sine: f32, cosine: f32, range: vec2f, cap: f32, distance: f32, inside: f32,
    reach: f32, is_within: bool, is_ending: bool, own_far: f32, own_near: f32, order: f32, cut_far: f32,
    is_own_cut_far: bool) -> f32 {
    let other: vec2f = vec2f(offset.x * cosine + offset.y * sine, offset.y * cosine - offset.x * sine);
    var past: f32 = other.x - clamp(other.x, range.x, range.y);
    // Both segments work out where the other one is, each from where the center is from itself,
    // so what they get differs a little. The one that ends draws wherever the other one may
    // leave the pixel out, and a pixel right where that starts may be drawn for both.
    let along: f32 = select(other.x, -other.x, range.x < 0.0);
    if (is_ending && along > STROKE_PIXEL_REACH &&
        along < abs(range.x + range.y) - STROKE_PIXEL_REACH) {
        return STROKE_ENDS;
    }
    // How far the center is past the other one's far point.
    let far: f32 = select(other.x - range.y, range.x - other.x, range.x < 0.0);
    let near: f32 = STROKE_PIXEL_REACH - STROKE_UNSURE;
    // The other one's triangles start at the line across it at the point of the turn, so it has
    // nothing to draw for what is before that, however short it is.
    let is_beside: bool = is_within && along > STROKE_UNSURE;
    if (cap >= 0.0) {
        if (far >= cap + STROKE_PIXEL_REACH) {
            return 1.0;
        }
        if (is_beside && far > -near && far - cap < near && abs(other.y) < reach - STROKE_UNSURE) {
            return STROKE_YIELDS;
        }
        if (far > 0.0) {
            // Past the cut, the other one has next to nothing, and this one draws what is on its own
            // side of the turn.
            let is_on_side: bool = select(offset.x <= 0.0, offset.x >= 0.0, range.x < 0.0);
            if (is_on_side && far >= cap) {
                return 1.0;
            }
            past = max(far - cap, 0.0);
        }
    } else if (cap == STROKE_CAP_ROUND && is_beside && far > -near &&
               length(vec2f(max(far, 0.0), other.y)) < reach - STROKE_UNSURE) {
        return STROKE_YIELDS;
    }
    var side: f32 = clamp(inside / STROKE_OWN, -1.0, 1.0);
    // Both segments tell how far past a far point the center is, each from itself. The one that
    // is beside takes the pixel a little before the other one lets go of it.
    let is_past_far: bool = cap == STROKE_CAP_NONE && far > 0.5 * STROKE_UNSURE;
    // Past the point of this turn, what this segment tells of the pixel is what the turn covers,
    // which takes the other one to go on straight.
    if (is_past_far && cut_far >= 0.0 && own_near <= 0.5 * STROKE_UNSURE &&
        (own_far <= 0.5 * STROKE_UNSURE || far > 2.0 * cut_far + 0.5 * STROKE_UNSURE)) {
        return 1.0;
    }
    let is_beside_other: bool = other.x >= min(range.x, range.y) && other.x <= max(range.x, range.y);
    if (order != 0.0) {
        // Past the far point of one of them, the other one is the one that is beside.
        side = select(select(order, -1.0, own_far > STROKE_UNSURE && far <= 0.0), 1.0, is_past_far && own_far <= 0.5 * STROKE_UNSURE);
    } else if (is_own_cut_far && own_far > STROKE_UNSURE && is_beside_other) {
        side = -1.0;
    }
    return length(vec2f(past, other.y)) - distance + STROKE_NEARER * side;
}

// At tight turns away from the caps, both neighbors continue through
// their far endpoints. Compare distances to the two finite segments with
// the same tie break as stroke_nearer. The start and end use opposite signs.
fn stroke_owns_simple(local: vec2f, length_along: f32, turns: vec4f, cuts: vec2f, others: vec2f, tight: vec2<bool>) -> bool {
    let past: vec2f = vec2f(-local.x, local.x - length_along);
    let unsure: vec2<bool> = tight & (cuts < vec2f(STROKE_OWN) | vec2<bool>(any(past > vec2f(0.0))));
    if (!any(unsure)) {
        return true;
    }
    let distance: f32 = length(vec2f(max(max(past.x, past.y), 0.0), local.y));
    let along: vec2f = past * turns.zw + local.y * turns.xy;
    let across: vec2f = local.y * turns.zw - past * turns.xy;
    let beyond: vec2f = along - clamp(along, vec2f(0.0), others);
    let side: vec2f = clamp(cuts / STROKE_OWN, vec2f(-1.0), vec2f(1.0));
    let nearer: vec2f = sqrt(beyond * beyond + across * across) - distance + STROKE_NEARER * side;
    return !any(unsure & nearer < vec2f(-STROKE_UNSURE, STROKE_UNSURE));
}

// Whether a segment draws a pixel, and what both of the stroke's edge shaders need to tell.
struct StrokeOwned {
    is_drawn: bool,
    // Whether the pixel's center is past the line through the middle of the turn at the start
    // and at the end of the segment.
    is_past: vec2<bool>,
    keep_tip: vec2<bool>,
}

fn stroke_in_range(input: StrokeInput, local: vec2f, cuts: vec2f, radius: f32, is_round: vec2<bool>, is_joint: vec2<bool>) -> bool {
    // Too far from the stroke: past a flat end, or from the segment and what goes around its
    // points. Past a pointed turn, the segment goes on straight as far as this can tell.
    let ends: vec2f = select(vec2f(STROKE_UNCUT), cuts, !is_round & !is_joint);
    let around: f32 = clamp(local.x, select(-STROKE_UNCUT, 0.0, is_round.x), select(STROKE_UNCUT, input.length, is_round.y));
    let distance: f32 = length(vec2f(local.x - around, local.y));
    return min(min(ends.x, ends.y), radius - distance) > -STROKE_PIXEL_REACH;
}

// Each pixel is drawn for one segment: the one that its center is nearest to. Where two segments
// meet at a turn, that is the one on the pixel's side of the line through the middle of the
// turn. At a `StrokePoint::SMOOTH` turn, the triangles of both end at that line. At a
// `StrokePoint::TIGHT` one, they overlap, and each segment leaves out the pixels that the other
// one is nearer to.
fn stroke_owned(input: StrokeInput, turns: vec4f, local: vec2f, cuts: vec2f, radius: f32, is_alone: bool, simple: bool) -> StrokeOwned {
    let flags: u32 = input.flags;
    let is_round: vec2<bool> = vec2<bool>((flags & STROKE_ROUND_START) != 0u, (flags & STROKE_ROUND_END) != 0u);
    let is_smooth: vec2<bool> = vec2<bool>((flags & STROKE_SMOOTH_START) != 0u, (flags & STROKE_SMOOTH_END) != 0u);
    let is_tight: vec2<bool> = vec2<bool>((flags & STROKE_TIGHT_START) != 0u, (flags & STROKE_TIGHT_END) != 0u);
    let is_joint: vec2<bool> = is_smooth | is_tight;
    let local_end: vec2f = vec2f(local.x - input.length, local.y);
    var owned: StrokeOwned;
    owned.is_drawn = false;
    owned.keep_tip = vec2<bool>(false);
    // Where the line turns right back, the line through the middle of the turn is the segment's
    // own, and has it on both sides.
    let is_reversed: vec2<bool> = vec2<bool>(!simple) & is_tight & abs(input.bends) > vec2f(0.5 * STROKE_BEND_BACK);
    owned.is_past = is_tight & !is_reversed & cuts < vec2f(-STROKE_OWN);
    if (simple) {
        let pixel_reach: f32 = 0.5 * (abs(input.along.x) + abs(input.along.y));
        if (!is_alone && min(min(local.x, -local_end.x), radius - abs(local.y)) >= pixel_reach) {
            owned.is_drawn = true;
            return owned;
        }
        owned.is_drawn = (is_alone || stroke_owns_simple(local, input.length, turns, cuts,
                                                         input.others, is_tight)) &&
                         stroke_in_range(input, local, cuts, radius, is_round, is_joint);
        return owned;
    }
    // Past a turn that is covered, the segment that comes back past it draws.
    let is_covered: vec2<bool> = vec2<bool>((input.ends & STROKE_ENDS_COVERED_START) != 0u,
                             (input.ends & STROKE_ENDS_COVERED_END) != 0u);
    if ((is_covered.x && local.x < -STROKE_UNSURE) ||
        (is_covered.y && local_end.x > STROKE_UNSURE)) {
        return owned;
    }
    // Where the stroke ends at a flat cap less than half of its width from a tight turn, the
    // segment that it turns to has its own end showing on the inside of the turn: the short one
    // doesn't reach as far as that one's edge. The pixels that the line across that end is in
    // are drawn for that segment, which tells what the short one covers of them: see
    // `stroke_edge_color`. `claims` is where this segment turns to such a one.
    let caps: vec2f = stroke_caps(input.ends, radius);
    let reach: f32 = radius + STROKE_PIXEL_REACH;
    let is_square: vec2<bool> = vec2<bool>((input.ends & STROKE_ENDS_SQUARE_START) != 0u,
                            (input.ends & STROKE_ENDS_SQUARE_END) != 0u);
    var is_other_stub: vec2<bool> = vec2<bool>(!is_alone) & is_tight & caps == vec2f(0.0) & input.others < vec2f(radius);
    // If both segments are short, neither can yield to the other unconditionally.
    var is_stub: vec2<bool> = vec2<bool>(!is_alone) & is_tight & !is_round.yx & !is_joint.yx & !is_square.yx &
                    vec2<bool>(input.length < radius);
    let both_short: vec2<bool> = is_stub & is_other_stub;
    is_stub = is_stub & !both_short;
    is_other_stub = is_other_stub & !both_short;
    // Only beside the short one: past the point of the turn, there is the corner.
    let beside_others: vec2f = vec2f(local.y * turns.x - local.x * turns.z,
                                  local_end.x * turns.w + local_end.y * turns.y);
    let claims: vec2<bool> = is_other_stub & vec2f(local.y, local_end.y) * turns.xy > vec2f(0.0) &
                   vec2f(local.x, -local_end.x) > vec2f(-STROKE_PIXEL_REACH - STROKE_UNSURE) &
                   beside_others > vec2f(-STROKE_UNSURE);
    for (var at: u32 = select(1u, 0u, is_stub.x); at < (select(1u, 2u, is_stub.y)); at++) {
        let is_end: bool = at == 1u;
        let offset: vec2f = select(local, local_end, is_end);
        let sine: f32 = select(-turns.x, turns.y, is_end);
        let cosine: f32 = select(turns.z, turns.w, is_end);
        let other: vec2f =
            vec2f(offset.x * cosine + offset.y * sine, offset.y * cosine - offset.x * sine);
        let along: f32 = select(-other.x, other.x, is_end);
        if (other.y * (select(turns.x, turns.y, is_end)) > 0.0 &&
            along > -STROKE_PIXEL_REACH + STROKE_UNSURE && abs(other.y) < reach - STROKE_UNSURE &&
            (select(offset.x, -offset.x, is_end)) > STROKE_UNSURE) {
            return owned;
        }
    }
    // A pixel that is all between the segment's edges and its ends is all in the stroke, whatever
    // else is near: another segment may be nearer and cover less of it, where the stroke ends at
    // a flat cap a little farther along.
    let pixel_reach: f32 = 0.5 * (abs(input.along.x) + abs(input.along.y));
    if (!is_alone && min(min(local.x, -local_end.x), radius - abs(local.y)) >= pixel_reach) {
        owned.is_drawn = true;
        return owned;
    }
    // This segment is the nearest one for sure where the center is beside it, and on its side of
    // the lines through the middles of its turns.
    let is_beside: bool = local.x >= 0.0 && local_end.x <= 0.0;
    let is_flat: vec2<bool> = !is_round & !is_joint;
    // How far it is: see `stroke_nearer`.
    let flat_cuts: vec2f = select(vec2f(STROKE_UNCUT), cuts, is_flat);
    let past: f32 = max(-min(flat_cuts.x, flat_cuts.y), 0.0);
    let beyond: f32 = max(select(-local.x, 0.0, is_flat.x), select(local_end.x, 0.0, is_flat.y));
    let outside: f32 = max(max(beyond, 0.0), past);
    // Past its own flat end, a segment draws what its cap covers whatever else is near: the
    // segment that it turns to at its other end may be nearer, but with a flat corner at its far
    // point, that one may not reach as far.
    let is_in_cap: bool = (is_flat.x && local.x < 0.0) || (is_flat.y && local_end.x > 0.0);
    // The stroke ends at an end of this segment, in this pixel or before it: it is past where
    // the cap starts. Where the stroke ends at the far point of the segment that this one turns
    // to, that one may draw the pixel instead. See `stroke_nearer`.
    let is_ending: vec2<bool> = !is_joint & vec2f(local.x, -local_end.x) < vec2f(STROKE_PIXEL_REACH);
    let is_unsure: vec2<bool> = vec2<bool>(!is_alone) & is_tight & !claims &
                      (is_ending.yx | is_reversed |
                       (vec2<bool>(!is_in_cap) & (cuts < vec2f(STROKE_OWN) | vec2<bool>(!is_beside) |
                                                       caps != vec2f(STROKE_CAP_NONE))));
    // The segments before and after this one end at corners where the stroke all but turns
    // back, and that are cut off near the point: see `stroke_far_reach`. And so does this one,
    // at its start and at its end.
    let reaches: vec2f = vec2f((vec2u(input.ends, input.ends >> 8u) >> vec2u(STROKE_ENDS_FAR_SHIFT)) & vec2u(255u));
    let cuts_far: vec2f = select(vec2f(-1.0), (radius * STROKE_ENDS_FAR_SCALE) * reaches * reaches,
                             reaches < vec2f(f32(STROKE_ENDS_FAR_CUT)));
    let limits = (vec2u(input.ends, input.ends >> 2u) >> vec2u(STROKE_ENDS_LIMIT_SHIFT)) & vec2u(3u);
    let is_own_cut = (limits == vec2u(STROKE_LIMIT_BEVEL)) & (turns.zw < vec2f(STROKE_WIDEST_CUT_NEAR));
    // Beyond either the end or the side of the returning arm of a hairpin,
    // keep the outer miter for its own join to shade.
    let corner = vec2<bool>((flags & STROKE_CORNER_START) != 0u, (flags & STROKE_CORNER_END) != 0u);
    let on_tip = corner & (limits == vec2u(STROKE_LIMIT_NONE)) &
                 (local.y * turns.xy < vec2f(0.0)) &
                 (vec2f(-local.x, local_end.x) > vec2f(STROKE_UNSURE));
    let across_others = abs(local.y * turns.zw + vec2f(local.x, -local_end.x) * turns.xy);
    // Flat strokes must keep the tip through the other arm's fringe.
    // With depth, the winning edge still needs the turn until it clears it.
    let side_limit = select(radius - STROKE_PIXEL_REACH - STROKE_UNSURE,
                            reach + STROKE_UNSURE, is_alone);
    owned.keep_tip = is_own_cut & on_tip.yx &
                     ((beside_others > input.others + vec2f(STROKE_UNSURE)) |
                      (across_others > vec2f(side_limit)));
    let within: f32 = STROKE_PIXEL_REACH + STROKE_UNSURE;
    let is_within: bool = local.x > within && local_end.x < -within;
    if (is_unsure.x && !owned.keep_tip.x) {
        let nearer: f32 = stroke_nearer(
            local, -turns.x, turns.z, vec2f(-input.others.x, 0.0), caps.x, length(vec2f(outside, local.y)),
            cuts.x, reach, is_within, is_ending.y, local_end.x, -local.x, select(0.0, -1.0, is_reversed.x),
            cuts_far.x, is_own_cut.y);
        if (nearer != STROKE_ENDS && !is_in_cap && nearer < -STROKE_UNSURE) {
            return owned;
        }
    }
    if (is_unsure.y && !owned.keep_tip.y) {
        let nearer: f32 = stroke_nearer(
            local_end, turns.y, turns.w, vec2f(0.0, input.others.y), caps.y, length(vec2f(outside,
            local_end.y)), cuts.y, reach, is_within, is_ending.x, -local.x, local_end.x, select(0.0, 1.0,
            is_reversed.y), cuts_far.y, is_own_cut.x);
        if (nearer != STROKE_ENDS && !is_in_cap && nearer < STROKE_UNSURE) {
            return owned;
        }
    }
    owned.is_drawn = stroke_in_range(input, local, cuts, radius, is_round, is_joint);
    return owned;
}

// What is at one end of a segment, for `stroke_ended`.
struct StrokeEnd {
    // Where it is along the segment, and one if the segment ends there, or minus one if it starts
    // there.
    joint: f32,
    away: f32,
    // The sine and cosine of the angle that the line turns to the left there, and the tangent of
    // half of it.
    sine: f32,
    cosine: f32,
    bend: f32,
    // A turn that is too wide to take for slight, or else a cap: a round one, or else a flat one.
    is_wide: bool,
    is_cap: bool,
    // Whether the stroke goes around the point.
    is_round: bool,
    // How far from the point a corner is cut off, and how far the pixel's center is inside of a
    // flat cap.
    limit: f32,
    before: f32,
    // How far from the point the other segment of a turn goes, along its line: see
    // `stroke_far_reach`. Only strokes that show what is below them tell.
    far: f32,
}

// How much more of a pixel a stroke covers around an end of a segment than the segment tells by
// itself: `straight` if its edges went on straight, or on the outside of a turn that the stroke
// goes around, as far from the point as the stroke is wide.
//
// At a turn, the other segment tells the rest. On the inside, what is past this segment's edge
// is still in the stroke where it is before the other one's, as far as the other one goes: the
// edges of a wide stroke are in pixels that are far from the point, and a short segment doesn't
// reach those. On the outside, a corner ends where
// the other one's edge crosses, or where it is cut off. At a cap, the stroke ends at a line, and
// a round one has half of a disc past it.
//
// Each of those is what a few lines leave of the pixel, less what one of them leaves.
fn stroke_ended(piece: StrokePiece, ending: StrokeEnd, straight: f32, is_alone: bool, simple: bool) -> f32 {
    let offset: vec2f = vec2f(piece.local.x - ending.joint, piece.local.y);
    let turned: f32 = ending.away * ending.sine;
    let inner: f32 = select(-1.0, 1.0, ending.sine > 0.0);
    // The outer edges of this segment and of the other one, and what cuts the corner between them
    // off: a line across the middle of the turn.
    var first: vec2f = inner * piece.across;
    var second: vec2f = inner * (piece.across * ending.cosine - piece.along * turned);
    var third: vec2f = vec2f(1.0, 0.0);
    var insides: vec3f = vec3f(piece.radius + inner * offset.y,
                            piece.radius + inner * (offset.y * ending.cosine - offset.x * turned),
                            STROKE_UNCUT);
    if (!simple && ending.limit < STROKE_UNCUT) {
        // Halfway between the two, from the tangent of half of the turn: that also tells where
        // the line turns right back.
        third = (piece.across - piece.along * (ending.away * ending.bend)) *
                (inner * inverseSqrt(1.0 + ending.bend * ending.bend));
        insides.z = ending.limit + dot(piece.along * offset.x + piece.across * offset.y, third);
    }
    // The outside of a turn is all past the line across the segment's end. Beside the segment,
    // the other one's outer edge is only near where the line all but turns back, and is on the
    // inside of the turn there.
    var is_outside: bool = ending.is_wide && !ending.is_round &&
                      ending.away * offset.x > -STROKE_PIXEL_REACH &&
                      insides.x > -STROKE_PIXEL_REACH &&
                      min(insides.y, insides.z) < STROKE_PIXEL_REACH;
    // How far past the inner edges.
    let past: vec2f = insides.xy - 2.0 * piece.radius;
    let is_inside: bool =
        ending.is_wide && past.x > -STROKE_PIXEL_REACH && past.y < STROKE_PIXEL_REACH;
    if (!ending.is_wide) {
        // Between the edges, and before the line across the end.
        first = -piece.across;
        second = -ending.away * piece.along;
        third = piece.across;
        insides = vec3f(
            piece.radius - piece.local.y, select(ending.before, ending.away * (ending.joint - piece.local.x),
            ending.is_cap), piece.radius + piece.local.y);
        is_outside = true;
    }
    // On the inside, the other segment only covers what is before the line across its far end:
    // as much of the pixel as that line leaves, of what its edges do.
    var reached: f32 = 1.0;
    let other: vec2f = vec2f(ending.away * ending.cosine, ending.sine);
    let before_far: f32 = ending.far - dot(offset, other);
    if ((!simple || is_alone) && is_inside && before_far < STROKE_PIXEL_REACH) {
        reached = stroke_edge(before_far, piece.along * other.x + piece.across * other.y);
    }
    var change: f32 = 0.0;
    // The outside of a turn or a cap, and then the inside of a turn.
    for (var side: u32 = select(1u, 0u, is_outside); side < (select(1u, 2u, is_inside)); side++) {
        let is_inner: bool = side == 1u;
        let within: vec3f = select(insides, vec3f(past, STROKE_UNCUT), is_inner);
        let left: f32 = stroke_inside(first, within.x, second, within.y, third, within.z, simple);
        var alone: f32 = stroke_edge(within.x, first);
        if (is_inner && !is_outside && insides.y < STROKE_PIXEL_REACH) {
            // Where the line all but turns back, the other segment's outer edge is past this one's
            // inner edge beside it, and what is between the two is as much as both leave. Past the
            // end, the outside of the turn takes that edge into account.
            alone = max(alone + stroke_edge(insides.y, second) - 1.0, left);
        }
        change += select(select(left - straight, left - alone, ending.is_wide), (alone - left) * reached, is_inner);
    }
    if (ending.is_cap) {
        let center: vec2f = piece.along * (ending.joint - piece.local.x) - piece.across * piece.local.y;
        change += stroke_half_disc(center, piece.radius, ending.away * piece.along, piece.across);
    }
    return change;
}

// The edges of a stroke.
//
// Each pixel is drawn for one segment: see `stroke_owned`. That segment works out how much of
// the pixel the stroke covers around it: between its own edges, and where it ends or turns in
// the pixel, with what is there. So no pixel has to keep what was drawn of a stroke before.
//
// Only parts of a stroke that are not next to each other can be drawn for the same pixel: where
// it crosses itself, and where it turns so tightly that it meets itself again. Each of them
// then covers its share of what the others left.
fn stroke_edge_color(edge: PaintedStrokeVertex, is_alone: bool, simple: bool, wide_solid: bool) -> vec4f {
    let stroke_id: u32 = points[edge.index].stroke;
    var input: StrokeInput = stroke_piece(edge.index, paints[stroke_id].miter_limit,
                                     !is_alone && !simple, simple);
    input.position = edge.position;
    let flags: u32 = input.flags;
    let is_round: vec2<bool> = vec2<bool>((flags & STROKE_ROUND_START) != 0u, (flags & STROKE_ROUND_END) != 0u);
    let is_smooth: vec2<bool> = vec2<bool>((flags & STROKE_SMOOTH_START) != 0u, (flags & STROKE_SMOOTH_END) != 0u);
    let is_tight: vec2<bool> = vec2<bool>((flags & STROKE_TIGHT_START) != 0u, (flags & STROKE_TIGHT_END) != 0u);
    let is_joint: vec2<bool> = is_smooth | is_tight;
    let local: vec2f = stroke_local(input, input.start_pos);
    var piece: StrokePiece;
    piece.local = local;
    piece.along = input.along;
    piece.across = vec2f(-input.along.y, input.along.x);
    piece.radius = select(paints[stroke_id].radius, edge.radius, wide_solid);
    let turns: vec4f = stroke_turns(input.bends);
    let cuts: vec2f = stroke_cuts(input, turns, local, piece.radius);
    let owned: StrokeOwned = stroke_owned(input, turns, local, cuts, piece.radius, is_alone, simple);
    if (!owned.is_drawn) {
        return vec4f(0.0);
    }

    // What is in the pixel besides the segment's own edges: turns and ends.
    let to_ends: vec2f = vec2f(local.x, input.length - local.x);
    // Where the depth buffer tells which segment draws a pixel, that can be one whose triangles
    // reach past the line through the middle of a wide turn, on its inside. Near the point of a
    // corner, the edges of both segments are in the pixel all the same.
    let is_corner: vec2<bool> = vec2<bool>((flags & STROKE_CORNER_START) != 0u, (flags & STROKE_CORNER_END) != 0u);
    // Nothing shows of a turn that is covered: the segment's edges go on straight there.
    let is_covered: vec2<bool> = vec2<bool>((input.ends & STROKE_ENDS_COVERED_START) != 0u,
                             (input.ends & STROKE_ENDS_COVERED_END) != 0u);
    let is_turn: vec2<bool> = is_joint & !is_covered & !owned.keep_tip &
                    (!owned.is_past | (vec2<bool>(is_alone) & is_corner & turns.zw < vec2f(STROKE_SLIGHT_TURN)));
    let limits: vec2f = select(stroke_limits(input.ends, piece.radius, paints[stroke_id].miter_limit,
                                               turns.zw), vec2f(STROKE_UNCUT), simple);
    let has_limit: vec2<bool> = limits < vec2f(STROKE_UNCUT);
    let is_near: vec2<bool> = is_turn & cuts < vec2f(STROKE_PIXEL_REACH);
    let is_cut_off: vec2<bool> = is_turn & has_limit & to_ends < vec2f(STROKE_PIXEL_REACH);
    // A corner that is cut off counts as a wide turn if that takes a tip off of it.
    let sines: vec2f = turns.xy;
    let cosines: vec2f = turns.zw;
    let tips: vec2f = piece.radius * (1.0 + 0.25 * (1.0 - cosines)) - limits;
    // Where the line turns right back, a stroke that goes around the point ends as with a round
    // cap there.
    let is_reversed: vec2<bool> = vec2<bool>(!simple) & is_tight & !is_covered & abs(input.bends) > vec2f(0.5 * STROKE_BEND_BACK);
    let is_cap: vec2<bool> = (!is_joint | is_reversed) & is_round & to_ends < vec2f(STROKE_PIXEL_REACH) &
                   vec2<bool>(!wide_solid && piece.radius < STROKE_WIDEST_EXACT_CAP);
    let is_wide: vec2<bool> = (is_near | is_cut_off) & !is_cap &
                    (cosines < vec2f(STROKE_SLIGHT_TURN) | (has_limit & tips > vec2f(0.05)));
    let is_slight: vec2<bool> = is_near & !is_wide & !is_cap;
    let is_cut: vec2<bool> = !is_joint & !is_round & cuts < vec2f(STROKE_PIXEL_REACH);
    let is_exact: vec2<bool> = is_wide | is_cap | is_cut;
    // The stroke goes around the points of round caps and joins.
    let is_around: vec2<bool> = is_round & !is_cap;
    let nearest: f32 = clamp(local.x, select(-STROKE_UNCUT, 0.0, is_around.x), select(STROKE_UNCUT, input.length, is_around.y));
    let offset: vec2f = vec2f(local.x - nearest, local.y);
    var share: f32 = 1.0;
    if (offset.x == 0.0) {
        // Beside the segment, between its edges. Past a slight turn, the other segment's edges go
        // on at an angle from where this one's would cross the line through the middle of the turn:
        // before the point on the inside of the turn, and after it on its outside. That moves the
        // edges in the pixel by as much as they are apart there on average, with the pixel taken
        // for a square along the segment.
        let tangents: vec2f = select(vec2f(0.0), sines / max(cosines, vec2f(0.5)), is_slight);
        let shifts: vec2f = piece.radius * sines / (1.0 + max(cosines, vec2f(0.5)));
        let reach: f32 = 0.5 * (abs(piece.along.x) + abs(piece.along.y));
        let left: vec2f = max(shifts - to_ends + reach, vec2f(0.0));
        let left_rest: vec2f = max(shifts - to_ends - reach, vec2f(0.0));
        let right: vec2f = max(-shifts - to_ends + reach, vec2f(0.0));
        let right_rest: vec2f = max(-shifts - to_ends - reach, vec2f(0.0));
        // On the inside of a turn, the edges only meet if both segments are long enough. On its
        // outside, a stroke that goes around the point is already that far from it.
        let has_corner: vec2<bool> = abs(shifts) <= min(vec2f(input.length), input.others);
        let is_inner_left: vec2<bool> = sines > vec2f(0.0);
        let scale: vec2f = tangents / (4.0 * reach);
        let moved_left: vec2f = select(vec2f(0.0), scale * (left * left - left_rest * left_rest),
                                   select(!is_round, has_corner, is_inner_left));
        let moved_right: vec2f = select(vec2f(0.0), scale * (right * right - right_rest * right_rest),
                                    select(has_corner, !is_round, is_inner_left));
        let insides: vec2f = piece.radius + vec2f(-local.y + moved_left.x + moved_left.y,
                                               local.y - moved_right.x - moved_right.y);
        share = stroke_edge(insides.x, piece.across);
        if (insides.y < STROKE_PIXEL_REACH) {
            share += stroke_edge(insides.y, piece.across) - 1.0;
        }
    } else {
        // Around a point.
        let distance: f32 = length(offset);
        let outward: vec2f = (piece.along * offset.x + piece.across * offset.y) / distance;
        share = stroke_edge(piece.radius - distance, outward);
        if (piece.radius + distance < STROKE_PIXEL_REACH) {
            share += stroke_edge(piece.radius + distance, outward) - 1.0;
        }
    }
    if (any(is_exact)) {
        let straight: f32 = select(stroke_strip(local.y, piece.radius, piece.across), share, offset.x == 0.0);
        let reaches: vec2f =
            vec2f((vec2u(input.ends, input.ends >> 8u) >> vec2u(STROKE_ENDS_FAR_SHIFT)) & vec2u(255u));
        var fars: vec2f = input.others + (piece.radius * STROKE_ENDS_FAR_SCALE) * reaches * reaches;
        if (!is_alone) {
            // The pixel is drawn for the segment that is nearest to it. Where the stroke goes on past
            // the other one's far point, the segments there are farther away, and still cover what
            // is on the inside of this turn.
            fars = select(fars, vec2f(STROKE_UNCUT),
                          stroke_caps(input.ends, piece.radius) == vec2f(STROKE_CAP_NONE));
        }
        // The start, and then the end.
        for (var at: u32 = select(1u, 0u, is_exact.x); at < (select(1u, 2u, is_exact.y)); at++) {
            let is_end: bool = at == 1u;
            var ending: StrokeEnd;
            ending.joint = select(0.0, input.length, is_end);
            ending.away = select(-1.0, 1.0, is_end);
            ending.sine = select(sines.x, sines.y, is_end);
            ending.cosine = select(cosines.x, cosines.y, is_end);
            ending.bend = select(input.bends.x, input.bends.y, is_end);
            ending.is_wide = select(is_wide.x, is_wide.y, is_end);
            ending.is_cap = select(is_cap.x, is_cap.y, is_end);
            ending.is_round = select(is_round.x, is_round.y, is_end);
            ending.limit = select(limits.x, limits.y, is_end);
            ending.before = select(cuts.x, cuts.y, is_end);
            ending.far = select(fars.x, fars.y, is_end);
            share += stroke_ended(piece, ending, straight, is_alone, simple);
        }
    }
    // For simple opaque strokes the mesh bounds the projection of the
    // adjacent strip, so no pixel here can reach the far cap.
    // Past a turn, what a segment tells of the pixel takes the other one to go on for as long as
    // it takes. Where that one ends at a flat cap instead, nothing is past the cut across it: of
    // what is past this segment's end in the pixel, only as much as the cut leaves.
    let flat_caps: vec2f = stroke_caps(input.ends, piece.radius);
    let is_cut_short: vec2<bool> =
        vec2<bool>(!simple || is_alone) & is_joint & !is_covered & flat_caps >= vec2f(0.0) &
        to_ends < vec2f(STROKE_PIXEL_REACH);
    for (var at: u32 = select(1u, 0u, is_cut_short.x); at < (select(1u, 2u, is_cut_short.y)); at++) {
        let is_end: bool = at == 1u;
        let from_turn: vec2f = vec2f(select(local.x, -to_ends.y, is_end), local.y);
        let other: vec2f = select(vec2f(-cosines.x, sines.x), vec2f(cosines.y, sines.y), is_end);
        let before_far: f32 = (select(input.others.x + flat_caps.x, input.others.y + flat_caps.y, is_end)) -
                           dot(from_turn, other);
        if (before_far < STROKE_PIXEL_REACH) {
            let reached: f32 = stroke_edge(before_far, piece.along * other.x + piece.across * other.y);
            let past: f32 = stroke_edge(select(-to_ends.x, -to_ends.y, is_end), piece.along);
            share *= 1.0 - past * (1.0 - reached);
        }
    }
    // Where the line turns back tightly at one end of the segment, its other end can be beside
    // the segment that it turns to. The pixels that this one ends in are drawn for it all the
    // same: see `stroke_owned`. The other one covers them as far as its edges go, and this one
    // what is past the nearer of those: before its own edge there, and before its flat end.
    let is_ended: vec2<bool> = !is_joint & to_ends < vec2f(STROKE_PIXEL_REACH);
    let is_beside: vec2<bool> = is_tight & is_ended.yx;
    if (!simple && any(is_beside)) {
        let is_after: bool = is_beside.y;
        let sine: f32 = select(-sines.x, sines.y, is_after);
        let cosine: f32 = select(cosines.x, cosines.y, is_after);
        let from_turn: vec2f = vec2f(select(local.x, -to_ends.y, is_after), local.y);
        let other: vec2f = vec2f(from_turn.x * cosine + from_turn.y * sine,
                              from_turn.y * cosine - from_turn.x * sine);
        let along: f32 = select(-other.x, other.x, is_after);
        let other_length: f32 = select(input.others.x, input.others.y, is_after);
        // A pixel cut by both the butt cap and the start of the next segment
        // also contains the part beyond the cap that lies in that segment.
        let cap: f32 = select(cuts.y, cuts.x, is_after);
        let butt: bool = !((select(is_round.y, is_round.x, is_after)) ||
                      (input.ends & (select(STROKE_ENDS_SQUARE_END, STROKE_ENDS_SQUARE_START, is_after))) != 0u);
        if (is_alone && butt && input.length < piece.radius && cap < STROKE_PIXEL_REACH &&
            abs(along) <= STROKE_PIXEL_REACH && along < other_length - STROKE_PIXEL_REACH &&
            abs(local.y) < piece.radius - STROKE_PIXEL_REACH &&
            abs(other.y) < piece.radius - STROKE_PIXEL_REACH) {
            let into_other: vec2f = (piece.along * cosine + piece.across * sine) * (select(-1.0, 1.0, is_after));
            let past_cap: vec2f = piece.along * (select(1.0, -1.0, is_after));
            share += stroke_inside(into_other, along, past_cap, -cap, piece.across, STROKE_UNCUT, false);
        } else if (along > STROKE_PIXEL_REACH && along < other_length - STROKE_PIXEL_REACH) {
            let normal: vec2f = (piece.across * cosine - piece.along * sine) * (select(1.0, -1.0, other.y < 0.0));
            let covered: f32 = stroke_strip(other.y, piece.radius, normal);
            // This segment's own edge in the pixel: around the point that it ends at, or else beside
            // it.
            let is_round_end: bool = select(is_round.y, is_round.x, is_after);
            let beyond: f32 = select(max(-to_ends.y, 0.0), min(local.x, 0.0), is_after);
            let from_end: vec2f = vec2f(select(0.0, beyond, is_round_end), local.y);
            let distance: f32 = length(from_end);
            let inward: vec2f = select(piece.across, -(piece.along * from_end.x + piece.across * from_end.y) / max(distance, 1e-6), distance > 1e-6);
            let before: f32 = select((select(cuts.y, cuts.x, is_after)), STROKE_UNCUT, is_round_end);
            let past: f32 = stroke_inside(normal, abs(other.y) - piece.radius, inward,
                                       piece.radius - distance, piece.along * (select(-1.0, 1.0, is_after)),
                                       before, false);
            share = max(share, min(covered + past, covered + share));
        }
    }
    share = saturate(share);
    if (share <= 0.0) {
        return vec4f(0.0);
    }
    if wide_solid {
        return blend_color(edge.rgba, share);
    }
    if simple {
        return blend_color(hsla_to_rgba(paints[stroke_id].color.solid), share);
    }
    let color = stroke_color(stroke_id, input.position.xy);
    return blend_color(color, share);
}

// Both edge passes compute the same invariant position through stroke_vertex.
// The first instance selects the array indexed by the high bits of the vertex.
fn stroke_vertex(vertex: u32, instance: u32, middle: bool) -> StrokeVertex {
    var segment = vertex;
    if instance != 0u {
        let fan = joints[vertex >> 3u];
        let point_id = fan & 0xffffffu;
        let kind = points[point_id].kind;
        let ending = kind & STROKE_END_KIND_MASK;
        let part = (fan >> 24u) & 15u;
        if middle || part != 3u || (ending != STROKE_END_BUTT && ending != STROKE_END_SQUARE) {
            return stroke_fan(vertex & 7u, fan, middle);
        }
        // Extra strip across the adjacent segment's exposed end. Reuse
        // its vertices so the edges meet exactly, without inlining the
        // whole segment shader a second time in the fan shader.
        let is_last = (kind & STROKE_POINT_SKIPPED) != 0u;
        let other = select(point_id + 1u, point_id - 2u, is_last);
        let column = vec4u(1u, 2u, 0u, 3u)[(vertex & 7u) - 1u];
        segment = 8u * other + select(0u, 4u, is_last) + column;
    }
    return stroke_segment(segment, middle, false);
}

// The first two instances paint interiors. Instances 2 and 3 draw edges:
// the first pass records depth, the second colors the winning fragments.
// The marker is above any point index (eight vertices per point, i32 base).
const STROKE_MIDDLE: u32 = 0x80000000u;

fn stroke_mark(vertex: u32, instance: u32) -> StrokeVertex {
    let middle = instance < 2u;
    var out = stroke_vertex(vertex, instance & 1u, middle);
    if middle {
        out.index |= STROKE_MIDDLE;
    }
    return out;
}

@vertex
fn vs_stroke_mark(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> StrokeVertex {
    return stroke_mark(vertex, instance);
}

// The edge depth and color passes must use the same vertex entry point.
// Only the wide solid edge shader consumes the extra outputs.
@vertex
fn vs_stroke_painted_mark(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> PaintedStrokeVertex {
    let vertex_data = stroke_mark(vertex, instance);
    var out = PaintedStrokeVertex(vertex_data.position, vertex_data.index, vec4f(0.0), 0.0);
    if instance >= 2u {
        let paint = points[out.index].stroke;
        out.radius = paints[paint].radius;
        out.rgba = hsla_to_rgba(paints[paint].color.solid);
    }
    return out;
}

@fragment
fn fs_stroke_mark(input: StrokeVertex) -> @location(0) vec4f {
    if (input.index & STROKE_MIDDLE) == 0u {
        // Transparent black preserves the destination under both straight
        // and premultiplied source-over blending.
        return vec4f(0.0);
    }
    return blend_color(stroke_color(input.index & ~STROKE_MIDDLE, input.position.xy), 1.0);
}

// Opaque and blended strokes use flat depth and have no fans. Keep the
// fan geometry out of these pipelines, including the hairline variant.
@vertex
fn vs_stroke_middle(@builtin(vertex_index) vertex: u32) -> StrokeVertex {
    return stroke_segment(vertex, true, true);
}

@vertex
fn vs_stroke_edge(@builtin(vertex_index) vertex: u32) -> StrokeVertex {
    return stroke_segment(vertex, false, true);
}

@vertex
fn vs_stroke_reset(@builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> @builtin(position) vec4f {
    let unit = vec2f(f32(vertex & 1u), f32(vertex >> 1u));
    let bounds = resets[instance];
    return to_device_position_impl(bounds.origin - 1.0 + unit * (bounds.size + 2.0));
}

@fragment
fn fs_stroke_depth() -> @location(0) vec4f {
    return vec4f(0.0);
}

@fragment
fn fs_stroke_middle(input: StrokeVertex) -> @location(0) vec4f {
    return blend_color(stroke_color(input.index, input.position.xy), 1.0);
}

fn stroke_unpainted_edge(input: StrokeVertex, is_alone: bool, simple: bool) -> vec4f {
    let edge = PaintedStrokeVertex(input.position, input.index, vec4f(0.0), 0.0);
    return stroke_edge_color(edge, is_alone, simple, false);
}

@fragment
fn fs_stroke_edge(input: StrokeVertex) -> @location(0) vec4f {
    return stroke_unpainted_edge(input, false, false);
}

@fragment
fn fs_stroke_alone(input: StrokeVertex) -> @location(0) vec4f {
    return stroke_unpainted_edge(input, true, false);
}

@fragment
fn fs_stroke_narrow(input: StrokeVertex) -> @location(0) vec4f {
    return stroke_unpainted_edge(input, false, true);
}

@fragment
fn fs_stroke_simple_alone(input: StrokeVertex) -> @location(0) vec4f {
    return stroke_unpainted_edge(input, true, true);
}

// StrokeGroup::wide_uncut excludes exact round caps (radius below 2.5).
@fragment
fn fs_stroke_painted_alone(input: PaintedStrokeVertex) -> @location(0) vec4f {
    return stroke_edge_color(input, true, true, true);
}
