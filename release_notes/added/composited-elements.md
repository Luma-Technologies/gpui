gpui: Fade or blend elements as one picture with the `composited` element, or
anything painted with `Window::paint_composited`. The opacity applies once to
the finished picture, so fading doesn't make overlapping parts show through each
other, unlike with `opacity`. `BlendMode::Multiply` draws like ink on paper,
such as to highlight text without covering it.
