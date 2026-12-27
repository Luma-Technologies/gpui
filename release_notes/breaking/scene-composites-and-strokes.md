gpui: `Primitive::Composite` and `PrimitiveBatch::Composites` are new, and
`PathPaint` replaces its `pad` field with `stroke_radius`. This only affects
code that renders a `Scene` itself. To draw one of `Scene::composites()`, first
draw its `Scene::composited_scene` into a texture, then draw that with the
composite's opacity and blend mode; `CompositeTargets` keeps the textures. If
`stroke_radius` isn't 0, the curves of the path's tiles are straight segments,
and the tiles cover what is within that many device pixels of them. Set it to 0
for fills. If `PaintedPath::is_shaped` returns true, some segments are cut off,
and some curves are quadrilaterals instead; see `shaped_stroke_coverage` in the
shaders of gpui's renderers.
