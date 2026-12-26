gpui: Fade or blend elements as one picture with the `composited` element, or
anything painted with `Window::paint_composited`. Parts that overlap don't show
through each other, unlike with `opacity`. `BlendMode::Multiply` draws like ink
on paper, such as to highlight text without covering it.
