gpui: On macOS and iOS, strokes are drawn by the GPU as segments of their center
line instead of being binned into tiles of curves. Painting many strokes takes
several times less CPU time than before, and less GPU time for every cap and
join, however wide they are. On average, edges are antialiased about twice as
precisely as the outlines of the last release were. The exception is where one
stroke lies right beside or over itself, as in dense hatching drawn as a single
line: the parts there are blended with each other instead of being added up in
each pixel, which can show as a faint seam. A stroke with pointed corners whose
line turns right back on itself is still drawn as tiles, and so are strokes on
other platforms.
