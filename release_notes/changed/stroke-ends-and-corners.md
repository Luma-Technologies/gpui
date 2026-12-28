gpui: All other strokes are drawn from their center line now, too, instead of
from an outline. Their edges are antialiased more precisely, above all where
they turn, end or cross themselves. They take more GPU time than before, most of
all if they are wide and curved. Strokes with `LineCap::Round` and
`LineJoin::Round` take less.
