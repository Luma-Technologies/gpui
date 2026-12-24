gpui: Remove the oldest glyphs and SVGs that are no longer shown from a window's
atlas once 64 MiB have piled up, so zooming or animating the size of text and
icons no longer grows memory without limit.
