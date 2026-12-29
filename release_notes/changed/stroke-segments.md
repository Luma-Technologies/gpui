gpui: On macOS and iOS, the GPU draws strokes as segments of their center
line. This reduces CPU work when painting many strokes and improves
antialiasing on average. Where a stroke doubles back or overlaps itself,
its edges can still show a faint seam. Very short, flat ends next to a
turn can also be slightly darker or lighter than expected. Strokes with
pointed corners that turn directly back on themselves still use tiles,
as do strokes on other platforms.
