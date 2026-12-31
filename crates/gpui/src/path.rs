mod corners;
mod mesh;
mod stroke;
mod winding;

pub(crate) use mesh::StrokeMesh;
pub(crate) use winding::PathTiles;

use anyhow::{Error, bail};
use etagere::euclid::{Point2D, Vector2D};
use lyon_path::geom::{Angle, CubicBezierSegment, QuadraticBezierSegment};
use lyon_path::math::{Transform, Vector, vector};
use lyon_path::traits::SvgPathBuilder;
use lyon_path::{ArcFlags, Event, FillRule, LineCap, LineJoin, Polygon};

use crate::{Bounds, Pixels, Point, ScaledPixels, point, px};
use std::cell::RefCell;
use std::sync::{Arc, OnceLock};

#[cfg(test)]
const EVERYWHERE: Bounds<ScaledPixels> = Bounds {
    origin: Point {
        x: ScaledPixels(-1e30),
        y: ScaledPixels(-1e30),
    },
    size: crate::Size {
        width: ScaledPixels(2e30),
        height: ScaledPixels(2e30),
    },
};

/// Style of the PathBuilder
pub enum PathStyle {
    /// Stroke style
    Stroke(StrokeOptions),
    /// Fill style
    Fill(FillOptions),
}

/// How to stroke a path.
///
/// Strokes with both [`LineCap::Round`] and [`LineJoin::Round`] are the cheapest to draw. Prefer them
/// for freehand drawing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrokeOptions {
    /// Width of the stroke.
    pub line_width: f32,
    /// Shape of the ends of open subpaths and dashes.
    pub line_cap: LineCap,
    /// Shape of corners.
    pub line_join: LineJoin,
    /// How long a miter join may get, as a multiple of the line width,
    /// before it is beveled instead.
    pub miter_limit: f32,
}

impl Default for StrokeOptions {
    fn default() -> Self {
        Self {
            line_width: 1.0,
            line_cap: LineCap::Butt,
            line_join: LineJoin::Miter,
            miter_limit: 4.0,
        }
    }
}

/// How to fill a path.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FillOptions {
    /// How overlapping contours combine into the filled region.
    pub fill_rule: FillRule,
}

impl Default for FillOptions {
    fn default() -> Self {
        Self {
            fill_rule: FillRule::EvenOdd,
        }
    }
}

/// A [`Path`] builder.
pub struct PathBuilder {
    raw: lyon_path::builder::WithSvg<lyon_path::BuilderImpl>,
    transform: Option<lyon_path::math::Transform>,
    /// PathStyle of the PathBuilder
    pub style: PathStyle,
    dash_array: Option<Vec<Pixels>>,
}

impl From<lyon_path::Builder> for PathBuilder {
    fn from(builder: lyon_path::Builder) -> Self {
        Self {
            raw: builder.with_svg(),
            ..Default::default()
        }
    }
}

impl From<lyon_path::builder::WithSvg<lyon_path::BuilderImpl>> for PathBuilder {
    fn from(raw: lyon_path::builder::WithSvg<lyon_path::BuilderImpl>) -> Self {
        Self {
            raw,
            ..Default::default()
        }
    }
}

impl From<lyon_path::math::Point> for Point<Pixels> {
    fn from(p: lyon_path::math::Point) -> Self {
        point(px(p.x), px(p.y))
    }
}

impl From<Point<Pixels>> for lyon_path::math::Point {
    fn from(p: Point<Pixels>) -> Self {
        lyon_path::math::point(p.x.0, p.y.0)
    }
}

impl From<Point<Pixels>> for Vector {
    fn from(p: Point<Pixels>) -> Self {
        vector(p.x.0, p.y.0)
    }
}

impl From<Point<Pixels>> for Point2D<f32, Pixels> {
    fn from(p: Point<Pixels>) -> Self {
        Point2D::new(p.x.0, p.y.0)
    }
}

impl Default for PathBuilder {
    fn default() -> Self {
        Self {
            // Most paths have a few dozen points. Growing to that step by step takes longer than
            // adding them.
            raw: lyon_path::BuilderImpl::with_capacity(64, 32).with_svg(),
            style: PathStyle::Fill(FillOptions::default()),
            transform: None,
            dash_array: None,
        }
    }
}

thread_local! {
    /// The line and the contours of the stroke that is being built. Reusing them saves growing new
    /// ones for every stroke.
    static LINE_SCRATCH: RefCell<(Vec<CenterCurve>, Vec<Contour>)> =
        const { RefCell::new((Vec::new(), Vec::new())) };
}

impl PathBuilder {
    /// Creates a new [`PathBuilder`] to build a Stroke path.
    pub fn stroke(width: Pixels) -> Self {
        Self {
            style: PathStyle::Stroke(StrokeOptions {
                line_width: width.0,
                ..Default::default()
            }),
            ..Self::default()
        }
    }

    /// Creates a new [`PathBuilder`] to build a Fill path.
    pub fn fill() -> Self {
        Self::default()
    }

    /// Sets the style of the [`PathBuilder`].
    pub fn with_style(self, style: PathStyle) -> Self {
        Self { style, ..self }
    }

    /// Sets the dash array of the [`PathBuilder`]. Fills ignore it.
    ///
    /// [MDN](https://developer.mozilla.org/en-US/docs/Web/SVG/Reference/Attribute/stroke-dasharray)
    pub fn dash_array(mut self, dash_array: &[Pixels]) -> Self {
        // If an odd number of values is provided, then the list of values is repeated to yield an even number of values.
        // Thus, 5,3,2 is equivalent to 5,3,2,5,3,2.
        let array = if dash_array.len() % 2 == 1 {
            let mut new_dash_array = dash_array.to_vec();
            new_dash_array.extend_from_slice(dash_array);
            new_dash_array
        } else {
            dash_array.to_vec()
        };

        self.dash_array = Some(array);
        self
    }

    /// Move the current point to the given point.
    #[inline]
    pub fn move_to(&mut self, to: Point<Pixels>) {
        self.raw.move_to(to.into());
    }

    /// Draw a straight line from the current point to the given point.
    #[inline]
    pub fn line_to(&mut self, to: Point<Pixels>) {
        self.raw.line_to(to.into());
    }

    /// Draw a curve from the current point to the given point, using the given control point.
    #[inline]
    pub fn curve_to(&mut self, to: Point<Pixels>, ctrl: Point<Pixels>) {
        self.raw.quadratic_bezier_to(ctrl.into(), to.into());
    }

    /// Adds a cubic Bézier to the [`Path`] given its two control points
    /// and its end point.
    #[inline]
    pub fn cubic_bezier_to(
        &mut self,
        to: Point<Pixels>,
        control_a: Point<Pixels>,
        control_b: Point<Pixels>,
    ) {
        self.raw
            .cubic_bezier_to(control_a.into(), control_b.into(), to.into());
    }

    /// Adds an elliptical arc.
    pub fn arc_to(
        &mut self,
        radii: Point<Pixels>,
        x_rotation: Pixels,
        large_arc: bool,
        sweep: bool,
        to: Point<Pixels>,
    ) {
        self.raw.arc_to(
            radii.into(),
            Angle::degrees(x_rotation.into()),
            ArcFlags { large_arc, sweep },
            to.into(),
        );
    }

    /// Equivalent to `arc_to` in relative coordinates.
    pub fn relative_arc_to(
        &mut self,
        radii: Point<Pixels>,
        x_rotation: Pixels,
        large_arc: bool,
        sweep: bool,
        to: Point<Pixels>,
    ) {
        self.raw.relative_arc_to(
            radii.into(),
            Angle::degrees(x_rotation.into()),
            ArcFlags { large_arc, sweep },
            to.into(),
        );
    }

    /// Adds a polygon.
    pub fn add_polygon(&mut self, points: &[Point<Pixels>], closed: bool) {
        let points = points.iter().copied().map(|p| p.into()).collect::<Vec<_>>();
        self.raw.add_polygon(Polygon {
            points: points.as_ref(),
            closed,
        });
    }

    /// Close the current sub-path.
    #[inline]
    pub fn close(&mut self) {
        self.raw.close();
    }

    /// Applies a transform to the path.
    #[inline]
    pub fn transform(&mut self, transform: Transform) {
        self.transform = Some(transform);
    }

    /// Applies a translation to the path.
    #[inline]
    pub fn translate(&mut self, to: Point<Pixels>) {
        if let Some(transform) = self.transform {
            self.transform = Some(transform.then_translate(Vector2D::new(to.x.0, to.y.0)));
        } else {
            self.transform = Some(Transform::translation(to.x.0, to.y.0))
        }
    }

    /// Applies a scale to the path.
    #[inline]
    pub fn scale(&mut self, scale: f32) {
        if let Some(transform) = self.transform {
            self.transform = Some(transform.then_scale(scale, scale));
        } else {
            self.transform = Some(Transform::scale(scale, scale));
        }
    }

    /// Applies a rotation to the path.
    ///
    /// The `angle` is in degrees value in the range 0.0 to 360.0.
    #[inline]
    pub fn rotate(&mut self, angle: f32) {
        let radians = angle.to_radians();
        if let Some(transform) = self.transform {
            self.transform = Some(transform.then_rotate(Angle::radians(radians)));
        } else {
            self.transform = Some(Transform::rotation(Angle::radians(radians)));
        }
    }

    /// Builds into a [`Path`].
    pub fn build(self) -> Result<Path, Error> {
        let path = if let Some(transform) = self.transform {
            self.raw.build().transformed(&transform)
        } else {
            self.raw.build()
        };

        let shape = match self.style {
            PathStyle::Stroke(options) => LINE_SCRATCH.with_borrow_mut(|(line, contours)| {
                match self.dash_array.as_deref() {
                    Some(dash_array) => {
                        let dashed = Self::dashed_line(&path, dash_array);
                        stroke::center_line(
                            dashed
                                .iter()
                                .flat_map(|dashed| dashed.segments())
                                .map(Into::into),
                            options.line_width,
                            line,
                            contours,
                        )
                    }
                    // What tiny-skia would make of the path, without building one.
                    None => {
                        Path::undashed_line(
                            options,
                            path.iter().filter_map(stroke::LineStep::from_event),
                            line,
                            contours,
                        );
                    }
                }
                PathShape::Stroke {
                    line: line.as_slice().into(),
                    contours: contours.as_slice().into(),
                    bounds: OnceLock::new(),
                    options,
                }
            }),
            PathStyle::Fill(options) => PathShape::Fill {
                curves: Self::fill_outline(&path)?.into(),
                even_odd: matches!(options.fill_rule, FillRule::EvenOdd),
            },
        };
        Ok(Path { shape })
    }

    /// The line to stroke, cut into dashes. Returns [`None`] for empty geometry.
    fn dashed_line(path: &lyon_path::Path, dash_array: &[Pixels]) -> Option<tiny_skia_path::Path> {
        let line = skia_path(path)?;
        let array = dash_array.iter().map(|length| length.0).collect();
        Some(match tiny_skia_path::StrokeDash::new(array, 0.0) {
            Some(dash) => line.dash(&dash, STROKE_RESOLUTION_SCALE).unwrap_or(line),
            // An invalid dash array strokes undashed, as in SVG.
            None => line,
        })
    }

    /// Convert a lyon path into a fill, closing every subpath.
    fn fill_outline(path: &lyon_path::Path) -> Result<Vec<PathCurve>, Error> {
        let mut output = Outline::default();
        let at = |p: lyon_path::math::Point| point(p.x, p.y);
        for event in path.iter() {
            match event {
                Event::Begin { at: p } => output.move_to(at(p)),
                Event::Line { to, .. } => output.line_to(at(to)),
                Event::Quadratic { ctrl, to, .. } => output.curve_to(at(to), at(ctrl)),
                Event::Cubic {
                    ctrl1, ctrl2, to, ..
                } => output.cubic_to(at(to), at(ctrl1), at(ctrl2)),
                Event::End { .. } => output.close(),
            }
        }
        output.into_curves()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathCurve {
    // Strokes use straight segments, where `a` and `sign` have another meaning. If the sign is zero,
    // these are the corners of a quadrilateral instead. Otherwise, `a` is the direction of a cut, or
    // zero. See `quad` and `with_cut`.
    pub p0: Point<f32>,
    pub p1: Point<f32>,
    pub a: Point<f32>,
    pub b: Point<f32>,
    pub sign: f32,
    pub pad: u32, // align to 8 bytes
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct PathTile {
    pub paint: u32,
    pub curve_start: u32,
    pub curve_count: u32,
    pub backdrop: i32,
    pub top_left: Point<f32>,
    pub bottom_right: Point<f32>,
    pub reference: Point<f32>,
    pub curves_top_left: Point<f32>,
    pub curves_bottom_right: Point<f32>,
}

/// A point on the line through the middle of a stroke, in device pixels. The GPU draws the segment
/// from each point to the next one by itself, and what is around the point where two of them meet.
/// See [`mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
#[expect(missing_docs)]
pub struct StrokePoint {
    pub position: Point<f32>,
    /// Where the next point is from here, as a direction with a length of one, and how far away.
    /// Without a way to it, the direction is that of the first axis.
    pub direction: Point<f32>,
    pub length: f32,
    /// What is at the point, as one of the `END` constants, with [`StrokePoint::SKIPPED`],
    /// [`StrokePoint::SHARED`] and [`StrokePoint::TIGHT`].
    pub kind: u32,
    /// The index of the stroke's [`StrokePaint`].
    pub stroke: u32,
}

impl Default for StrokePoint {
    fn default() -> Self {
        Self {
            position: Point::default(),
            direction: point(1., 0.),
            length: 0.,
            kind: Self::END_BUTT | Self::SKIPPED,
            stroke: 0,
        }
    }
}

#[expect(missing_docs)]
impl StrokePoint {
    /// The line starts or ends here and is cut off straight, or it goes on out of sight.
    pub const END_BUTT: u32 = 0;
    /// It starts or ends here and goes on straight for half of its width.
    pub const END_SQUARE: u32 = 1;
    /// It starts or ends here with a half circle.
    pub const END_ROUND: u32 = 2;
    /// It turns here, and the outside of the turn is round.
    pub const END_JOIN_ROUND: u32 = 3;
    /// The outside of the turn is cut off straight.
    pub const END_JOIN_BEVEL: u32 = 4;
    /// The edges go on until they meet.
    pub const END_JOIN_MITER: u32 = 5;
    /// They go on until the miter limit.
    pub const END_JOIN_MITER_CLIP: u32 = 6;
    pub const END_MASK: u32 = 7;
    /// No segment starts here. The next point belongs to another line, or only tells where a
    /// closed one goes on.
    pub const SKIPPED: u32 = 1 << 3;
    /// At a turn: the segments before and after it both end at the line through the middle of the
    /// turn, so nothing else has to be drawn for the join.
    pub const SHARED: u32 = 1 << 4;
    /// At a [`StrokePoint::SHARED`] turn: on the inside of it, the edges of the two segments cross
    /// each other past the middle of one of them. So they can't end where their edges meet
    /// there, and overlap instead.
    pub const TIGHT: u32 = 1 << 5;
    /// At a [`StrokePoint::SHARED`] turn: it is slight, and both segments are longer than a pixel
    /// is wide. Each pixel there is drawn for the segment that its center is in, which takes into
    /// account how the other one goes on. At any other point, the segments are cut off, and
    /// both are drawn for the pixels around it.
    pub const SMOOTH: u32 = 1 << 6;
    /// At a [`StrokePoint::SHARED`] turn: the stroke goes around the point on the outside of it,
    /// and that is far enough from where the edges of the two segments would meet to show.
    pub const ROUNDED: u32 = 1 << 7;
    /// A cap, or a turn whose outside is far from where the edges of the two segments would
    /// meet: [`StrokeMesh::fans`](crate::path::mesh::StrokeMesh) has a fan of triangles for
    /// it. Only strokes that show what is below them are drawn with it, which are the ones
    /// without [`StrokePaint::FLAT`]: their segments end at the lines across them there. Where
    /// parts of such a stroke overlap, the depths of their edges tell which covers more of a
    /// pixel, and those of a segment's own triangles can't fall off as a stroke does around a
    /// point or towards a line across it.
    pub const FANNED: u32 = 1 << 8;
    /// At a round turn or one that is cut off straight: the line turns right back, as far as
    /// the cosine of the turn can tell in `f32`, so the segments before and after it lie on top
    /// of each other. For a stroke with [`StrokePaint::FLAT`], it counts as a
    /// [`StrokePoint::TIGHT`] turn, so that each pixel beside both is drawn for one of them: of
    /// half a circle where the two are next to no distance apart, and else of the angle that
    /// the sine tells, as long segments are apart by some of a pixel. Any other stroke leaves
    /// one piece in each pixel anyway, and has each of the two end at the point.
    pub const REVERSED: u32 = 1 << 9;
    /// At a [`StrokePoint::REVERSED`] point: the line turns right back again at the next point,
    /// and comes back past this one, so that nothing shows of how the stroke ends here. The
    /// segment that comes back draws what is past the point.
    pub const COVERED: u32 = 1 << 10;
    /// The parts of the fan of triangles for a cap or a join are listed as the index of the
    /// point, the index of the part shifted by this, and one less than how many parts the fan has
    /// shifted by [`StrokePoint::FAN_COUNT_SHIFT`].
    pub const FAN_PART_SHIFT: u32 = 24;
    pub const FAN_COUNT_SHIFT: u32 = 28;
    pub const MAX_FAN_PARTS: u32 = 16;
    /// Number of bits the scene reserves for [`StrokePoint::stroke`] in the paint table.
    pub const STROKE_BITS: u32 = 24;
}

/// How the segments of a stroke are drawn.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[expect(missing_docs)]
pub struct StrokePaint {
    /// The stroke's bounds, in device pixels. Gradients span them.
    pub bounds: Bounds<ScaledPixels>,
    pub color: crate::Background,
    /// Half of the stroke's width, in device pixels.
    pub radius: f32,
    /// The depth of what the stroke covers entirely. Later strokes have greater ones.
    pub depth: f32,
    /// The greatest depth of its edges, which is below `depth`. Unless they are
    /// [`StrokePaint::FLAT`], they fall off from there towards the outside of the stroke, by two
    /// depth steps for each of [`StrokePaint::LEVELS`], and end a sixteenth of that farther down.
    pub edge_depth: f32,
    pub miter_limit: f32,
    /// The cap, shifted by [`StrokePaint::CAP_SHIFT`], the join, shifted by
    /// [`StrokePaint::JOIN_SHIFT`], and [`StrokePaint::FLAT`].
    pub shape: u32,
}

#[expect(missing_docs)]
impl StrokePaint {
    pub const CAP_SHIFT: u32 = 0;
    pub const CAP_BUTT: u32 = 0;
    pub const CAP_SQUARE: u32 = 1;
    pub const CAP_ROUND: u32 = 2;
    pub const JOIN_SHIFT: u32 = 2;
    pub const JOIN_ROUND: u32 = 0;
    pub const JOIN_BEVEL: u32 = 1;
    pub const JOIN_MITER: u32 = 2;
    pub const JOIN_MITER_CLIP: u32 = 3;
    /// The edges are at `edge_depth` everywhere: nothing shows through the stroke, or the depths
    /// ran out. See [`StrokeGroupKind::Opaque`](crate::StrokeGroupKind::Opaque) and
    /// [`StrokeGroupKind::Blended`](crate::StrokeGroupKind::Blended).
    /// Metal reads this bit. WGSL selects the same mode through its vertex entry point.
    pub const FLAT: u32 = 1 << 4;
    /// How many levels the depths of the edges of a stroke have room for, between where it
    /// covers a pixel entirely and where it ends.
    pub const LEVELS: u32 = 129;
    /// Strokes with a smaller radius, in device pixels, cover no pixel entirely whichever way
    /// they go, so they are edges only.
    pub const NARROW: f32 = 0.75;
}

/// A filled or stroked path, ready to paint. Build one with [`PathBuilder`].
#[derive(Clone, Debug)]
pub struct Path {
    shape: PathShape,
}

/// What a path covers, in logical pixels.
#[derive(Clone, Debug)]
enum PathShape {
    /// The inside of closed contours of monotone curves.
    Fill {
        curves: Arc<[PathCurve]>,
        even_odd: bool,
    },
    /// What is beside a line, and what its ends and corners add.
    Stroke {
        line: Arc<[CenterCurve]>,
        contours: Arc<[Contour]>,
        /// The corners of the box around what the stroke covers, once something asked for them.
        /// Finding them takes longer than building the rest.
        bounds: OnceLock<[Point<f32>; 2]>,
        options: StrokeOptions,
    },
}

/// A connected part of a line.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Contour {
    /// The index after its last curve.
    end: usize,
    /// Whether it has a corner instead of ends where it started.
    closed: bool,
}

/// A piece of the line through the middle of a stroke.
#[derive(Clone, Copy, Debug, PartialEq)]
enum CenterCurve {
    Line {
        from: Point<f32>,
        to: Point<f32>,
    },
    Quadratic {
        from: Point<f32>,
        ctrl: Point<f32>,
        to: Point<f32>,
    },
    Cubic {
        from: Point<f32>,
        ctrl1: Point<f32>,
        ctrl2: Point<f32>,
        to: Point<f32>,
    },
}

impl Path {
    /// Strokes an open sequence of points with the default butt caps and miter joins.
    /// This is equivalent to a single move followed by line commands on
    /// [`PathBuilder::stroke`], without allocating an intermediate command buffer.
    pub fn polyline(width: Pixels, points: impl IntoIterator<Item = Point<Pixels>>) -> Self {
        let steps = points.into_iter().enumerate().map(|(i, p)| {
            let p = p.map(|v| v.0);
            if i == 0 {
                stroke::LineStep::MoveTo(p)
            } else {
                stroke::LineStep::LineTo(p)
            }
        });
        let options = StrokeOptions {
            line_width: width.0,
            ..Default::default()
        };
        // The point iterator may itself build paths. Don't hold a borrow
        // on the per-thread scratch buffers while running caller code.
        let (mut line, mut contours) = LINE_SCRATCH.take();
        Self::undashed_line(options, steps, &mut line, &mut contours);
        let shape = PathShape::Stroke {
            line: line.as_slice().into(),
            contours: contours.as_slice().into(),
            bounds: OnceLock::new(),
            options,
        };
        LINE_SCRATCH.set((line, contours));
        Self { shape }
    }

    fn undashed_line(
        options: StrokeOptions,
        steps: impl Iterator<Item = stroke::LineStep>,
        line: &mut Vec<CenterCurve>,
        contours: &mut Vec<Contour>,
    ) {
        let mut drawable = stroke::Drawable::default();
        stroke::center_line(
            steps.inspect(|step| drawable.add(step)),
            options.line_width,
            line,
            contours,
        );
        if !drawable.is_drawable() {
            line.clear();
            contours.clear();
        }
    }

    /// Scales the path around the zero point, then moves it by `offset`.
    pub(crate) fn scaled(&self, scale: f32, offset: Point<Pixels>) -> Self {
        let offset = offset.map(|offset| offset.0);
        let shape = match &self.shape {
            PathShape::Fill { curves, even_odd } => PathShape::Fill {
                curves: curves
                    .iter()
                    .map(|curve| {
                        let curve = curve.scaled(scale);
                        PathCurve {
                            p0: curve.p0 + offset,
                            p1: curve.p1 + offset,
                            ..curve
                        }
                    })
                    .collect(),
                even_odd: *even_odd,
            },
            PathShape::Stroke {
                line,
                contours,
                bounds,
                options,
            } => {
                let transform = |p: Point<f32>| p * scale + offset;
                PathShape::Stroke {
                    line: line.iter().map(|curve| curve.map(transform)).collect(),
                    contours: contours.clone(),
                    bounds: bounds
                        .get()
                        .map(|bounds| OnceLock::from(bounds.map(transform)))
                        .unwrap_or_default(),
                    options: StrokeOptions {
                        line_width: options.line_width * scale,
                        ..*options
                    },
                }
            }
        };
        Self { shape }
    }

    pub(crate) fn even_odd(&self) -> bool {
        match self.shape {
            PathShape::Fill { even_odd, .. } => even_odd,
            PathShape::Stroke { .. } => false,
        }
    }

    /// Half of the width of a stroke, in logical pixels, or zero for a fill.
    pub(crate) fn stroke_radius(&self) -> f32 {
        match self.shape {
            PathShape::Fill { .. } => 0.,
            PathShape::Stroke { options, .. } => options.line_width / 2.,
        }
    }

    /// The points of a stroke in device pixels, for painting at the given display scale. Parts
    /// outside of `visible` are left out. Nothing for a fill, and for a stroke that can't be drawn
    /// as segments, such as a sharp reversal with a pointed join or a butt cap too close to a turn.
    pub(crate) fn mesh(&self, scale: f32, visible: Bounds<ScaledPixels>) -> Option<StrokeMesh> {
        match &self.shape {
            PathShape::Fill { .. } => None,
            PathShape::Stroke {
                line,
                contours,
                bounds: _,
                options,
            } => mesh::mesh_stroke(line, contours, options, scale, visible),
        }
    }

    /// The box around what a stroke covers at the given display scale, including what is out of
    /// sight, or nothing for a fill.
    pub(crate) fn stroke_bounds(&self, scale: f32) -> Option<Bounds<ScaledPixels>> {
        match &self.shape {
            PathShape::Fill { .. } => None,
            PathShape::Stroke {
                line,
                contours,
                bounds,
                options,
            } => {
                let bounds = bounds.get_or_init(|| stroke::covered_bounds(line, contours, options));
                let [min, max] =
                    bounds.map(|corner| point(ScaledPixels(corner.x), ScaledPixels(corner.y)));
                Some(Bounds::from_corners(min * scale, max * scale))
            }
        }
    }

    /// Bin the path into tiles in device pixels, for painting at the given
    /// display scale. Parts of strokes outside of `visible` are left out.
    pub(crate) fn bin(&self, scale: f32, visible: Bounds<ScaledPixels>) -> PathTiles {
        match &self.shape {
            PathShape::Fill { curves, even_odd } => winding::bin_fill(curves, *even_odd, scale),
            PathShape::Stroke {
                line,
                contours,
                bounds,
                options,
            } => {
                let bounds = bounds.get_or_init(|| stroke::covered_bounds(line, contours, options));
                winding::bin_stroke(line, contours, *bounds, options, scale, visible)
            }
        }
    }
}

/// A path's contours as monotone curves, collected by [`PathBuilder`].
#[derive(Default)]
struct Outline {
    curves: Vec<PathCurve>,
    start: Point<f32>,
    current: Point<f32>,
    non_finite: bool,
}

impl Outline {
    /// Whether segments through these points can be added.
    fn accepts(&mut self, points: &[Point<f32>]) -> bool {
        self.non_finite |= !points
            .iter()
            .all(|point| point.x.is_finite() && point.y.is_finite());
        !self.non_finite
    }

    /// Close the current contour and start a new one at the given point.
    fn move_to(&mut self, to: Point<f32>) {
        if !self.accepts(&[to]) {
            return;
        }
        self.close();
        self.start = to;
        self.current = to;
    }

    fn line_to(&mut self, to: Point<f32>) {
        if self.accepts(&[to]) && to != self.current {
            self.curves.push(PathCurve::line(self.current, to));
            self.current = to;
        }
    }

    fn curve_to(&mut self, to: Point<f32>, ctrl: Point<f32>) {
        if !self.accepts(&[to, ctrl]) || (to == self.current && ctrl == self.current) {
            return;
        }
        PathCurve::push_monotone(&mut self.curves, self.current, ctrl, to);
        self.current = to;
    }

    fn cubic_to(&mut self, to: Point<f32>, ctrl1: Point<f32>, ctrl2: Point<f32>) {
        /// Maximum error, in logical pixels.
        const TOLERANCE: f32 = 0.25;
        if !self.accepts(&[to, ctrl1, ctrl2]) {
            return;
        }
        let lyon_point = |p: Point<f32>| lyon_path::math::point(p.x, p.y);
        let cubic = CubicBezierSegment {
            from: lyon_point(self.current),
            ctrl1: lyon_point(ctrl1),
            ctrl2: lyon_point(ctrl2),
            to: lyon_point(to),
        };
        cubic.for_each_quadratic_bezier(TOLERANCE, &mut |quadratic| {
            self.curve_to(
                point(quadratic.to.x, quadratic.to.y),
                point(quadratic.ctrl.x, quadratic.ctrl.y),
            );
        });
    }

    /// Close the current contour with a straight line back to its start.
    fn close(&mut self) {
        let start = self.start;
        self.line_to(start);
    }

    /// The curves, with every contour closed.
    fn into_curves(mut self) -> Result<Vec<PathCurve>, Error> {
        if self.non_finite {
            bail!("path has a non-finite point");
        }
        self.close();
        Ok(self.curves)
    }
}

impl PathCurve {
    fn new(p0: Point<f32>, ctrl: Point<f32>, p1: Point<f32>, sign: f32) -> Self {
        Self {
            p0,
            p1,
            a: point(p0.x - 2.0 * ctrl.x + p1.x, p0.y - 2.0 * ctrl.y + p1.y),
            b: point(2.0 * (ctrl.x - p0.x), 2.0 * (ctrl.y - p0.y)),
            sign,
            pad: 0,
        }
    }

    /// A line, with exactly zero quadratic terms.
    fn line(from: Point<f32>, to: Point<f32>) -> Self {
        let (p0, p1, sign) = downward(from, to);
        Self {
            p0,
            p1,
            a: point(0.0, 0.0),
            b: point(p1.x - p0.x, p1.y - p0.y),
            sign,
            pad: 0,
        }
    }

    /// Leaves out what is beyond a cut from what a segment of a stroke covers.
    ///
    /// Segments don't have a use for `a` and `sign` otherwise. They become the direction of the cut and
    /// how far it is from the first point in that direction.
    fn with_cut(self, cut: corners::Cut) -> Self {
        let offset = cut.position - self.p0.map(f64::from);
        let distance = (offset.x * cut.normal.x + offset.y * cut.normal.y) as f32;
        Self {
            a: cut.normal.map(|length| length as f32),
            // Zero is for quadrilaterals.
            sign: if distance == 0. { 1e-6 } else { distance },
            ..self
        }
    }

    /// A convex quadrilateral, for strokes. Two of its corners can be the same.
    ///
    /// The other points are relative to the first corner, which is the leftmost one. The shader relies
    /// on that. The corners are in the order `p0`, `a`, `p1`, `b`, and clockwise if y points down.
    fn quad(mut corners: [Point<f64>; 4]) -> Self {
        let diagonals = [corners[2] - corners[0], corners[3] - corners[1]];
        if diagonals[0].x * diagonals[1].y < diagonals[0].y * diagonals[1].x {
            corners.reverse();
        }
        let mut corners = corners.map(|corner| corner.map(|length| length as f32));
        let leftmost = (1..4).fold(0, |leftmost, index| {
            if corners[index].x < corners[leftmost].x {
                index
            } else {
                leftmost
            }
        });
        corners.rotate_left(leftmost);
        let [p0, a, p1, b] = corners;
        Self {
            p0,
            p1,
            a: a - p0,
            b: b - p0,
            sign: 0.,
            pad: 0,
        }
    }

    /// Split a quadratic segment at its extrema into xy-monotone curves.
    fn push_monotone(curves: &mut Vec<Self>, p0: Point<f32>, ctrl: Point<f32>, p1: Point<f32>) {
        let curve = QuadraticBezierSegment {
            from: lyon_path::math::point(p0.x, p0.y),
            ctrl: lyon_path::math::point(ctrl.x, ctrl.y),
            to: lyon_path::math::point(p1.x, p1.y),
        };
        // Unlike `split_range`, this also clamps each piece's control point
        // back into its endpoint box when rounding pushes it out.
        curve.for_each_monotonic(&mut |monotone| {
            let from = point(monotone.from.x, monotone.from.y);
            let to = point(monotone.to.x, monotone.to.y);
            if from == to {
                return;
            }
            // Horizontal curves are kept: upward rays cross them.
            let (p0, p1, sign) = downward(from, to);
            let ctrl = point(
                monotone.ctrl.x.clamp(p0.x.min(p1.x), p0.x.max(p1.x)),
                monotone.ctrl.y.clamp(p0.y, p1.y),
            );
            curves.push(Self::new(p0, ctrl, p1, sign));
        });
    }
}

fn downward(from: Point<f32>, to: Point<f32>) -> (Point<f32>, Point<f32>, f32) {
    if from.y > to.y {
        (to, from, -1.0)
    } else {
        (from, to, 1.0)
    }
}

/// Lines are divided into dashes in logical pixels. To measure curves for that,
/// tiny-skia flattens them to within `0.5 / STROKE_RESOLUTION_SCALE`, a quarter
/// logical pixel.
const STROKE_RESOLUTION_SCALE: f32 = 2.0;

/// Returns [`None`] for empty geometry.
fn skia_path(path: &lyon_path::Path) -> Option<tiny_skia_path::Path> {
    let mut builder = tiny_skia_path::PathBuilder::new();
    for event in path.iter() {
        match event {
            Event::Begin { at } => builder.move_to(at.x, at.y),
            Event::Line { to, .. } => builder.line_to(to.x, to.y),
            Event::Quadratic { ctrl, to, .. } => builder.quad_to(ctrl.x, ctrl.y, to.x, to.y),
            Event::Cubic {
                ctrl1, ctrl2, to, ..
            } => builder.cubic_to(ctrl1.x, ctrl1.y, ctrl2.x, ctrl2.y, to.x, to.y),
            Event::End { close, .. } => {
                if close {
                    builder.close();
                }
            }
        }
    }
    builder.finish()
}
