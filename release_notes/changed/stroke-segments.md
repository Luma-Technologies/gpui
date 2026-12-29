gpui: On macOS, iOS and Linux with Vulkan, the GPU draws strokes as segments of their center
line. This reduces CPU work when painting many strokes and improves
antialiasing on average. Where a stroke doubles back or overlaps itself,
some edge pixels can still be too dark or too light. Strokes with a
sharp reversal at a pointed corner or a flat end very close to a turn
use tiles, as do strokes on other platforms.
