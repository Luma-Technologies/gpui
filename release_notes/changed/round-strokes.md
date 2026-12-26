gpui: Strokes with `LineCap::Round` and `LineJoin::Round` are two to five times
cheaper to paint, because they are drawn from their center line instead of from
an outline. Use both for freehand drawing. The edges of these strokes are also
antialiased more precisely, above all where they cross themselves or turn.
