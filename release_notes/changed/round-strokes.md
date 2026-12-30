gpui: Strokes with `LineCap::Round` and `LineJoin::Round` are drawn from their
center line instead of from an outline. Lines with many points take two to five
times less CPU time to paint. Curves take more GPU time than before, up to about
three times as much if they are wide. The edges of these strokes are also
antialiased more precisely, above all where they cross themselves or turn.
