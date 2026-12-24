gpui: Draw elements at a scale with the `scaled` element, such as to zoom an
infinite canvas. They are laid out once at their normal size and still receive
clicks, text input and other events where they are drawn. While the scale is
changing, text is stretched from a few sizes instead of being rasterized for
every frame. Custom elements can use `Window::with_scale`.
