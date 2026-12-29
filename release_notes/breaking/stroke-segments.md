gpui: `PrimitiveBatch::Strokes` is new, and so are
`PlatformWindow::draws_stroke_segments` and
`PlatformHeadlessRenderer::draws_stroke_segments`, which return false unless
overridden. This only affects code that renders a `Scene` itself or implements a
platform. A window paints strokes with `PaintedPath::with_stroke_segments` only
if its platform window returns true, so a renderer that leaves it at false gets
no such batch from a window and can ignore that variant. A renderer that returns
true draws each `StrokeGroup` from `Scene::stroke_points` as its
`StrokeGroupKind` says, after setting back the depths that `StrokeGroup::resets`
lists; see `stroke_segment_vertex`, `stroke_edge_fragment` and
`stroke_reset_vertex` in the Metal renderer's shaders.
