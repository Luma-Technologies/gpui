/* Functions useful for debugging:

// A heat map color for debugging (blue -> cyan -> green -> yellow -> red).
fn heat_map_color(value: f32, minValue: f32, maxValue: f32, position: vec2<f32>) -> vec4<f32> {
    // Normalize value to 0-1 range
    let t = clamp((value - minValue) / (maxValue - minValue), 0.0, 1.0);

    // Heat map color calculation
    let r = t * t;
    let g = 4.0 * t * (1.0 - t);
    let b = (1.0 - t) * (1.0 - t);
    let heat_color = vec3<f32>(r, g, b);

    // Create a checkerboard pattern (black and white)
    let sum = floor(position.x / 3) + floor(position.y / 3);
    let is_odd = fract(sum * 0.5); // 0.0 for even, 0.5 for odd
    let checker_value = is_odd * 2.0; // 0.0 for even, 1.0 for odd
    let checker_color = vec3<f32>(checker_value);

    // Determine if value is in range (1.0 if in range, 0.0 if out of range)
    let in_range = step(minValue, value) * step(value, maxValue);

    // Mix checkerboard and heat map based on whether value is in range
    let final_color = mix(checker_color, heat_color, in_range);

    return vec4<f32>(final_color, 1.0);
}

*/

// Contrast and gamma correction adapted from https://github.com/microsoft/terminal/blob/1283c0f5b99a2961673249fa77c6b986efb5086c/src/renderer/atlas/dwrite.hlsl
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.
fn color_brightness(color: vec3<f32>) -> f32 {
    // REC. 601 luminance coefficients for perceived brightness
    return dot(color, vec3<f32>(0.30, 0.59, 0.11));
}

fn light_on_dark_contrast(enhancedContrast: f32, color: vec3<f32>) -> f32 {
    let brightness = color_brightness(color);
    let multiplier = saturate(4.0 * (0.75 - brightness));
    return enhancedContrast * multiplier;
}

fn enhance_contrast(alpha: f32, k: f32) -> f32 {
    return alpha * (k + 1.0) / (alpha * k + 1.0);
}

fn enhance_contrast3(alpha: vec3<f32>, k: f32) -> vec3<f32> {
    return alpha * (k + 1.0) / (alpha * k + 1.0);
}

fn apply_alpha_correction(a: f32, b: f32, g: vec4<f32>) -> f32 {
    let brightness_adjustment = g.x * b + g.y;
    let correction = brightness_adjustment * a + (g.z * b + g.w);
    return a + a * (1.0 - a) * correction;
}

fn apply_alpha_correction3(a: vec3<f32>, b: vec3<f32>, g: vec4<f32>) -> vec3<f32> {
    let brightness_adjustment = g.x * b + g.y;
    let correction = brightness_adjustment * a + (g.z * b + g.w);
    return a + a * (1.0 - a) * correction;
}

fn apply_contrast_and_gamma_correction(sample: f32, color: vec3<f32>, enhanced_contrast_factor: f32, gamma_ratios: vec4<f32>) -> f32 {
    let enhanced_contrast = light_on_dark_contrast(enhanced_contrast_factor, color);
    let brightness = color_brightness(color);

    let contrasted = enhance_contrast(sample, enhanced_contrast);
    return apply_alpha_correction(contrasted, brightness, gamma_ratios);
}

fn apply_contrast_and_gamma_correction3(sample: vec3<f32>, color: vec3<f32>, enhanced_contrast_factor: f32, gamma_ratios: vec4<f32>) -> vec3<f32> {
    let enhanced_contrast = light_on_dark_contrast(enhanced_contrast_factor, color);

    let contrasted = enhance_contrast3(sample, enhanced_contrast);
    return apply_alpha_correction3(contrasted, color, gamma_ratios);
}

struct GlobalParams {
    viewport_size: vec2<f32>,
    path_paint_base: u32,
    path_curve_base: u32,
    depth_scale: f32,
    quad_count: u32,
    premultiplied_alpha: u32,
    // The index of the scene's first quad within the bound data.
    quad_base: u32,
}

struct GammaParams {
    gamma_ratios: vec4<f32>,
    grayscale_enhanced_contrast: f32,
    subpixel_enhanced_contrast: f32,
    is_bgr: u32,
    pad: u32,
}

@group(0) @binding(0) var<uniform> globals: GlobalParams;
@group(0) @binding(1) var<uniform> gamma_params: GammaParams;
@group(2) @binding(0) var t_sprite: texture_2d<f32>;
@group(2) @binding(1) var s_sprite: sampler;

const M_PI_F: f32 = 3.1415926;
const GRAYSCALE_FACTORS: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);

const SIMPLE_PRIMITIVE_FLAG: u32 = 0x80000000u;

struct Bounds {
    origin: vec2<f32>,
    size: vec2<f32>,
}

struct Corners {
    top_left: f32,
    top_right: f32,
    bottom_right: f32,
    bottom_left: f32,
}

fn corners_to_vec4(corners: Corners) -> vec4<f32> {
    return vec4<f32>(corners.top_left, corners.top_right, corners.bottom_right,
        corners.bottom_left);
}

fn vec4_to_corners(corners: vec4<f32>) -> Corners {
    return Corners(corners.x, corners.y, corners.z, corners.w);
}

struct Edges {
    top: f32,
    right: f32,
    bottom: f32,
    left: f32,
}

struct Hsla {
    h: f32,
    s: f32,
    l: f32,
    a: f32,
}

struct LinearColorStop {
    color: Hsla,
    percentage: f32,
}

struct Background {
    // 0u is Solid
    // 1u is LinearGradient
    // 2u is PatternSlash
    // 3u is Checkerboard
    tag: u32,
    // 0u is sRGB color
    // 1u is Oklab color
    color_space: u32,
    solid: Hsla,
    gradient_angle_or_pattern_height: f32,
    colors: array<LinearColorStop, 2>,
    pad: u32,
}

struct AtlasTextureId {
    index: u32,
    kind: u32,
}

struct AtlasBounds {
    origin: vec2<i32>,
    size: vec2<i32>,
}

struct AtlasTile {
    texture_id: AtlasTextureId,
    tile_id: u32,
    padding: u32,
    bounds: AtlasBounds,
}

struct TransformationMatrix {
    rotation_scale: mat2x2<f32>,
    translation: vec2<f32>,
}

fn to_device_position_impl(position: vec2<f32>) -> vec4<f32> {
    let device_position = position / globals.viewport_size * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0);
    return vec4<f32>(device_position, 0.0, 1.0);
}

fn to_device_position(unit_vertex: vec2<f32>, bounds: Bounds) -> vec4<f32> {
    let position = unit_vertex * vec2<f32>(bounds.size) + bounds.origin;
    return to_device_position_impl(position);
}

fn to_device_position_transformed(unit_vertex: vec2<f32>, bounds: Bounds, transform: TransformationMatrix) -> vec4<f32> {
    let position = unit_vertex * vec2<f32>(bounds.size) + bounds.origin;
    //Note: Rust side stores it as row-major, so transposing here
    let transformed = transpose(transform.rotation_scale) * position + transform.translation;
    return to_device_position_impl(transformed);
}

fn to_tile_position(unit_vertex: vec2<f32>, tile: AtlasTile) -> vec2<f32> {
  let atlas_size = vec2<f32>(textureDimensions(t_sprite, 0));
  return (vec2<f32>(tile.bounds.origin) + unit_vertex * vec2<f32>(tile.bounds.size)) / atlas_size;
}

fn distance_from_clip_rect_impl(position: vec2<f32>, clip_bounds: Bounds) -> vec4<f32> {
    let tl = position - clip_bounds.origin;
    let br = clip_bounds.origin + clip_bounds.size - position;
    return vec4<f32>(tl.x, br.x, tl.y, br.y);
}

fn distance_from_clip_rect_transformed(unit_vertex: vec2<f32>, bounds: Bounds, clip_bounds: Bounds, transform: TransformationMatrix) -> vec4<f32> {
    let position = unit_vertex * vec2<f32>(bounds.size) + bounds.origin;
    let transformed = transpose(transform.rotation_scale) * position + transform.translation;
    return distance_from_clip_rect_impl(transformed, clip_bounds);
}

struct ClippedVertex {
    position: vec2<f32>,
    // The corner as a fraction of the original bounds.
    unit_vertex: vec2<f32>,
}

fn clip_to_mask(unit_vertex: vec2<f32>, bounds: Bounds, mask: Bounds) -> ClippedVertex {
    let origin = max(bounds.origin, mask.origin);
    let corner = min(bounds.origin + bounds.size, mask.origin + mask.size);
    let size = max(corner - origin, vec2<f32>(0.0));

    var result: ClippedVertex;
    result.position = origin + unit_vertex * size;
    result.unit_vertex = (result.position - bounds.origin) / bounds.size;
    return result;
}

// https://gamedev.stackexchange.com/questions/92015/optimized-linear-to-srgb-glsl
fn srgb_to_linear(srgb: vec3<f32>) -> vec3<f32> {
    let cutoff = srgb < vec3<f32>(0.04045);
    let higher = pow((srgb + vec3<f32>(0.055)) / vec3<f32>(1.055), vec3<f32>(2.4));
    let lower = srgb / vec3<f32>(12.92);
    return select(higher, lower, cutoff);
}

fn srgb_to_linear_component(a: f32) -> f32 {
    let cutoff = a < 0.04045;
    let higher = pow((a + 0.055) / 1.055, 2.4);
    let lower = a / 12.92;
    return select(higher, lower, cutoff);
}

fn linear_to_srgb(linear: vec3<f32>) -> vec3<f32> {
    let cutoff = linear < vec3<f32>(0.0031308);
    let higher = vec3<f32>(1.055) * pow(linear, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    let lower = linear * vec3<f32>(12.92);
    return select(higher, lower, cutoff);
}

/// Convert a linear color to sRGBA space.
fn linear_to_srgba(color: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(linear_to_srgb(color.rgb), color.a);
}

/// Convert a sRGBA color to linear space.
fn srgba_to_linear(color: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(srgb_to_linear(color.rgb), color.a);
}

/// Hsla to sRGBA conversion.
fn hsla_to_rgba(hsla: Hsla) -> vec4<f32> {
    let h = hsla.h * 6.0; // Now, it's an angle but scaled in [0, 6) range
    let s = hsla.s;
    let l = hsla.l;
    let a = hsla.a;

    let c = (1.0 - abs(2.0 * l - 1.0)) * s;
    let x = c * (1.0 - abs(h % 2.0 - 1.0));
    let m = l - c / 2.0;
    var color = vec3<f32>(m);

    if (h >= 0.0 && h < 1.0) {
        color.r += c;
        color.g += x;
    } else if (h >= 1.0 && h < 2.0) {
        color.r += x;
        color.g += c;
    } else if (h >= 2.0 && h < 3.0) {
        color.g += c;
        color.b += x;
    } else if (h >= 3.0 && h < 4.0) {
        color.g += x;
        color.b += c;
    } else if (h >= 4.0 && h < 5.0) {
        color.r += x;
        color.b += c;
    } else {
        color.r += c;
        color.b += x;
    }

    return vec4<f32>(color, a);
}

/// Convert a linear sRGB to Oklab space.
/// Reference: https://bottosson.github.io/posts/oklab/#converting-from-linear-srgb-to-oklab
fn linear_srgb_to_oklab(color: vec4<f32>) -> vec4<f32> {
	let l = 0.4122214708 * color.r + 0.5363325363 * color.g + 0.0514459929 * color.b;
	let m = 0.2119034982 * color.r + 0.6806995451 * color.g + 0.1073969566 * color.b;
	let s = 0.0883024619 * color.r + 0.2817188376 * color.g + 0.6299787005 * color.b;

	let l_ = pow(l, 1.0 / 3.0);
	let m_ = pow(m, 1.0 / 3.0);
	let s_ = pow(s, 1.0 / 3.0);

	return vec4<f32>(
		0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
		1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
		0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
		color.a
	);
}

/// Convert an Oklab color to linear sRGB space.
fn oklab_to_linear_srgb(color: vec4<f32>) -> vec4<f32> {
	let l_ = color.r + 0.3963377774 * color.g + 0.2158037573 * color.b;
	let m_ = color.r - 0.1055613458 * color.g - 0.0638541728 * color.b;
	let s_ = color.r - 0.0894841775 * color.g - 1.2914855480 * color.b;

	let l = l_ * l_ * l_;
	let m = m_ * m_ * m_;
	let s = s_ * s_ * s_;

	return vec4<f32>(
		4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
		-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
		-0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
		color.a
	);
}

fn over(below: vec4<f32>, above: vec4<f32>) -> vec4<f32> {
    let alpha = above.a + below.a * (1.0 - above.a);
    let premultiplied = above.rgb * above.a + below.rgb * below.a * (1.0 - above.a);
    return vec4<f32>(premultiplied / select(alpha, 1.0, alpha == 0.0), alpha);
}

// Selects corner radius based on quadrant.
fn pick_corner_radius(center_to_point: vec2<f32>, radii: Corners) -> f32 {
    if (center_to_point.x < 0.0) {
        if (center_to_point.y < 0.0) {
            return radii.top_left;
        } else {
            return radii.bottom_left;
        }
    } else {
        if (center_to_point.y < 0.0) {
            return radii.top_right;
        } else {
            return radii.bottom_right;
        }
    }
}

// Signed distance of the point to the quad's border - positive outside the
// border, and negative inside.
//
// See comments on similar code using `quad_sdf_impl` in `fs_quad` for
// explanation.
fn quad_sdf(point: vec2<f32>, bounds: Bounds, corner_radii: Corners) -> f32 {
    let half_size = bounds.size / 2.0;
    let center = bounds.origin + half_size;
    let center_to_point = point - center;
    let corner_radius = pick_corner_radius(center_to_point, corner_radii);
    let corner_to_point = abs(center_to_point) - half_size;
    let corner_center_to_point = corner_to_point + corner_radius;
    return quad_sdf_impl(corner_center_to_point, corner_radius);
}

fn quad_sdf_impl(corner_center_to_point: vec2<f32>, corner_radius: f32) -> f32 {
    if (corner_radius == 0.0) {
        // Fast path for unrounded corners.
        return max(corner_center_to_point.x, corner_center_to_point.y);
    } else {
        // Signed distance of the point from a quad that is inset by corner_radius.
        // It is negative inside this quad, and positive outside.
        let signed_distance_to_inset_quad =
            // 0 inside the inset quad, and positive outside.
            length(max(vec2<f32>(0.0), corner_center_to_point)) +
            // 0 outside the inset quad, and negative inside.
            min(0.0, max(corner_center_to_point.x, corner_center_to_point.y));

        return signed_distance_to_inset_quad - corner_radius;
    }
}

// Abstract away the final color transformation based on the
// target alpha compositing mode.
fn blend_color(color: vec4<f32>, alpha_factor: f32) -> vec4<f32> {
    let alpha = color.a * alpha_factor;
    let multiplier = select(1.0, alpha, globals.premultiplied_alpha != 0u);
    return vec4<f32>(color.rgb * multiplier, alpha);
}


struct PreparedBackground {
    color0: vec4<f32>,
    color1: vec4<f32>,
    tag: u32,
}

fn prepare_background(background: Background) -> PreparedBackground {
    var result: PreparedBackground;
    result.tag = background.tag;
    result.color1 = vec4<f32>(0.0);

    if (background.tag == 1u) {
        // `hsla_to_rgba` returns sRGB, which `ColorSpace::Srgb` mixes as it is.
        // Converting the endpoints to Oklab once avoids converting at every
        // stop evaluation.
        result.color0 = hsla_to_rgba(background.colors[0].color);
        result.color1 = hsla_to_rgba(background.colors[1].color);
        if (background.color_space == 1u) {
            result.color0 = linear_srgb_to_oklab(srgba_to_linear(result.color0));
            result.color1 = linear_srgb_to_oklab(srgba_to_linear(result.color1));
        }
    } else {
        result.color0 = hsla_to_rgba(background.solid);
    }

    return result;
}

// Ordered (Bayer 4x4) dither threshold, remapped to [-1, +1].
fn dither_offset(position: vec2<f32>) -> f32 {
    let cell = vec2<u32>(position) & vec2<u32>(3u);
    let z = cell.x ^ cell.y;
    let threshold = ((z & 1u) << 3u)
        | ((cell.y & 1u) << 2u)
        | (z & 2u)
        | ((cell.y & 2u) >> 1u);
    return (f32(threshold) + 0.5) * (1.0 / 8.0) - 1.0;
}

fn background_color(prepared: PreparedBackground, background: Background, bounds: Bounds,
    position: vec2<f32>) -> vec4<f32> {
    var color = prepared.color0;
    if (prepared.tag == 0u) {
        return color;
    }

    switch (prepared.tag) {
        case 1u: {
            // -90 degrees to match the CSS gradient angle.
            let radians = (background.gradient_angle_or_pattern_height % 360.0 - 90.0)
                * (M_PI_F / 180.0);
            let direction = vec2<f32>(cos(radians), sin(radians));
            let extent = dot(abs(direction), bounds.size);
            var t = 0.0;
            if (extent > 0.0) {
                let center = bounds.origin + bounds.size * 0.5;
                let progress = 0.5 + dot(position - center, direction) / extent;
                let start = background.colors[0].percentage;
                let end = background.colors[1].percentage;
                if (end > start) {
                    t = saturate((progress - start) / (end - start));
                } else {
                    t = step(start, progress);
                }
            }
            color = mix(prepared.color0, prepared.color1, t);
            if (background.color_space == 1u) {
                color = linear_to_srgba(oklab_to_linear_srgb(color));
            }

            // Dither to reduce banding in gradients (especially dark/alpha).
            let dither = dither_offset(position);
            color = vec4<f32>(color.rgb + dither * 1.0 / 255.0, color.a + dither * 1.5 / 255.0);
        }
        case 2u: {
            // pattern slash
            let pattern_height_encoded = background.gradient_angle_or_pattern_height;
            let pattern_width = (pattern_height_encoded / 65535.0) / 255.0;
            let pattern_interval = (pattern_height_encoded % 65535.0) / 255.0;
            let pattern_height = pattern_width + pattern_interval;
            // Only the rotated x coordinate is used, and multiplying by the
            // rotation reduces it to dot(v, vec2(cos a, sin a)).
            let stripe_angle = M_PI_F / 4.0;
            let stripe_direction = vec2<f32>(cos(stripe_angle), sin(stripe_angle));
            let pattern_period = pattern_height * sin(stripe_angle);
            let threshold = pattern_period * (pattern_width / pattern_height) / 2.0;
            let pattern = dot(position - bounds.origin, stripe_direction) % pattern_period;
            let distance = min(pattern, pattern_period - pattern) - threshold;
            color.a *= saturate(0.5 - distance);
        }
        case 3u: {
            // checkerboard
            let cell_size = background.gradient_angle_or_pattern_height;
            let relative_position = position - bounds.origin;
            let x_index = floor(relative_position.x / cell_size);
            let y_index = floor(relative_position.y / cell_size);
            color.a *= saturate((x_index + y_index) % 2.0);
        }
        default: {}
    }

    return color;
}

// --- quads --- //

struct Quad {
    order: u32,
    border_style: u32,
    bounds: Bounds,
    content_mask: Bounds,
    background: Background,
    border_color: Hsla,
    corner_radii: Corners,
    border_widths: Edges,
}

fn has_rounded_corners(corner_radii: Corners) -> bool {
    return corner_radii.top_left != 0.0
        || corner_radii.top_right != 0.0
        || corner_radii.bottom_right != 0.0
        || corner_radii.bottom_left != 0.0;
}

fn has_border(border_widths: Edges) -> bool {
    return border_widths.top != 0.0
        || border_widths.right != 0.0
        || border_widths.bottom != 0.0
        || border_widths.left != 0.0;
}

fn is_shaped(quad: Quad) -> bool {
    return has_rounded_corners(quad.corner_radii) || has_border(quad.border_widths);
}

const CULLED_POSITION: vec4<f32> = vec4<f32>(0.0, 0.0, 0.0, 1.0);

fn quad_depth(quad_id: u32) -> f32 {
    return saturate(f32(quad_id + 1u) * globals.depth_scale);
}

// Opaque rectangles are drawn by the opaque pass instead of the quad pass.
fn is_opaque_rectangle(quad: Quad) -> bool {
    return quad.background.tag == 0u
        && quad.background.solid.a >= 1.0
        && !has_rounded_corners(quad.corner_radii)
        && !has_border(quad.border_widths);
}

struct QuadVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) border_color: vec4<f32>,
    @location(1) @interpolate(flat) quad_id: u32,
    // Inter-stage values can't be structs, so `PreparedBackground` is flattened.
    @location(2) @interpolate(flat) background_color0: vec4<f32>,
    @location(3) @interpolate(flat) background_color1: vec4<f32>,
    @location(4) @interpolate(flat) background_tag: u32,
    // What the fragment stage needs of the instance, so that it doesn't read the
    // instance again for every pixel: where instances travel in a texture, that is a
    // dozen texel fetches a pixel, the costliest thing a frame does on a mobile GPU.
    @location(5) @interpolate(flat) bounds: vec4<f32>,
    @location(6) @interpolate(flat) corner_radii: vec4<f32>,
    @location(7) @interpolate(flat) border_widths: vec4<f32>,
    // The gradient angle or pattern height, and the two color stops' percentages.
    @location(8) @interpolate(flat) background_params: vec3<f32>,
    // The background's color space and the border style.
    @location(9) @interpolate(flat) styles: vec2<u32>,
}

@vertex
fn vs_quad(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> QuadVarying {
    let quad = load_quad(instance_id);

    var out = QuadVarying();
    if (is_opaque_rectangle(quad)) {
        out.position = CULLED_POSITION;
        return out;
    }

    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let clipped = clip_to_mask(unit_vertex, quad.bounds, quad.content_mask);
    out.position = to_device_position_impl(clipped.position);
    out.position.z = quad_depth(instance_id - globals.quad_base);

    out.border_color = hsla_to_rgba(quad.border_color);
    let simple = !is_shaped(quad) && quad.background.tag == 0u;
    out.quad_id = instance_id | select(0u, SIMPLE_PRIMITIVE_FLAG, simple);
    let background = prepare_background(quad.background);
    out.background_color0 = background.color0;
    out.background_color1 = background.color1;
    out.background_tag = background.tag;
    out.bounds = vec4<f32>(quad.bounds.origin, quad.bounds.size);
    out.corner_radii = corners_to_vec4(quad.corner_radii);
    out.border_widths = vec4<f32>(quad.border_widths.top, quad.border_widths.right,
        quad.border_widths.bottom, quad.border_widths.left);
    out.background_params = vec3<f32>(quad.background.gradient_angle_or_pattern_height,
        quad.background.colors[0].percentage, quad.background.colors[1].percentage);
    out.styles = vec2<u32>(quad.background.color_space, quad.border_style);
    return out;
}

@fragment
fn fs_quad(input: QuadVarying) -> @location(0) vec4<f32> {
    if ((input.quad_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
        return blend_color(input.background_color0, 1.0);
    }

    var quad: Quad;
    quad.bounds = Bounds(input.bounds.xy, input.bounds.zw);
    quad.corner_radii = vec4_to_corners(input.corner_radii);
    quad.border_widths = Edges(input.border_widths.x, input.border_widths.y,
        input.border_widths.z, input.border_widths.w);
    quad.border_style = input.styles.y;
    quad.background.tag = input.background_tag;
    quad.background.color_space = input.styles.x;
    quad.background.gradient_angle_or_pattern_height = input.background_params.x;
    quad.background.colors[0].percentage = input.background_params.y;
    quad.background.colors[1].percentage = input.background_params.z;
    let prepared = PreparedBackground(input.background_color0, input.background_color1,
        input.background_tag);
    let background = background_color(prepared, quad.background, quad.bounds, input.position.xy);
    let unrounded = !has_rounded_corners(quad.corner_radii);

    let size = quad.bounds.size;
    let half_size = size / 2.0;
    let point = input.position.xy - quad.bounds.origin;
    let center_to_point = point - half_size;

    // Signed distance field threshold for inclusion of pixels. 0.5 is the
    // minimum distance between the center of the pixel and the edge.
    let antialias_threshold = 0.5;

    // Radius of the nearest corner
    let corner_radius = pick_corner_radius(center_to_point, quad.corner_radii);

    // Width of the nearest borders
    let border = vec2<f32>(
        select(
            quad.border_widths.right,
            quad.border_widths.left,
            center_to_point.x < 0.0),
        select(
            quad.border_widths.bottom,
            quad.border_widths.top,
            center_to_point.y < 0.0));

    // 0-width borders are reduced so that `inner_sdf >= antialias_threshold`.
    // The purpose of this is to not draw antialiasing pixels in this case.
    let reduced_border =
        vec2<f32>(select(border.x, -antialias_threshold, border.x == 0.0),
                  select(border.y, -antialias_threshold, border.y == 0.0));

    // Vector from the corner of the quad bounds to the point, after mirroring
    // the point into the bottom right quadrant. Both components are <= 0.
    let corner_to_point = abs(center_to_point) - half_size;

    // Vector from the point to the center of the rounded corner's circle, also
    // mirrored into bottom right quadrant.
    let corner_center_to_point = corner_to_point + corner_radius;

    // Whether the nearest point on the border is rounded
    let is_near_rounded_corner =
            corner_center_to_point.x >= 0 &&
            corner_center_to_point.y >= 0;

    // Vector from straight border inner corner to point.
    let straight_border_inner_corner_to_point = corner_to_point + reduced_border;

    // Whether the point is beyond the inner edge of the straight border.
    let is_beyond_inner_straight_border =
            straight_border_inner_corner_to_point.x > 0 ||
            straight_border_inner_corner_to_point.y > 0;

    // Whether the point is far enough inside the quad, such that the pixels are
    // not affected by the straight border.
    let is_within_inner_straight_border =
        straight_border_inner_corner_to_point.x < -antialias_threshold &&
        straight_border_inner_corner_to_point.y < -antialias_threshold;

    // Fast path for points that must be part of the background.
    //
    // This could be optimized further for large rounded corners by including
    // points in an inscribed rectangle, or some other quick linear check.
    // However, that might negatively impact performance in the case of
    // reasonable sizes for rounded corners.
    if (is_within_inner_straight_border && !is_near_rounded_corner) {
        return blend_color(background, 1.0);
    }

    // Signed distance of the point to the outside edge of the quad's border. It
    // is positive outside this edge, and negative inside.
    let outer_sdf = quad_sdf_impl(corner_center_to_point, corner_radius);

    // Approximate signed distance of the point to the inside edge of the quad's
    // border. It is negative outside this edge (within the border), and
    // positive inside.
    //
    // This is not always an accurate signed distance:
    // * The rounded portions with varying border width use an approximation of
    //   nearest-point-on-ellipse.
    // * When it is quickly known to be outside the edge, -1.0 is used.
    var inner_sdf = 0.0;
    if (corner_center_to_point.x <= 0 || corner_center_to_point.y <= 0) {
        // Fast paths for straight borders.
        inner_sdf = -max(straight_border_inner_corner_to_point.x,
                         straight_border_inner_corner_to_point.y);
    } else if (is_beyond_inner_straight_border) {
        // Fast path for points that must be outside the inner edge.
        inner_sdf = -1.0;
    } else if (reduced_border.x == reduced_border.y) {
        // Fast path for circular inner edge.
        inner_sdf = -(outer_sdf + reduced_border.x);
    } else {
        let ellipse_radii = max(vec2<f32>(0.0), corner_radius - reduced_border);
        inner_sdf = quarter_ellipse_sdf(corner_center_to_point, ellipse_radii);
    }

    // Negative when inside the border
    let border_sdf = max(inner_sdf, outer_sdf);

    var color = background;
    if (border_sdf < antialias_threshold) {
        var border_color = input.border_color;

        // Dashed border logic when border_style == 1
        if (quad.border_style == 1) {
            // Position along the perimeter in "dash space", where each dash
            // period has length 1
            var t = 0.0;

            // Total number of dash periods, so that the dash spacing can be
            // adjusted to evenly divide it
            var max_t = 0.0;

            // Border width is proportional to dash size. This is the behavior
            // used by browsers, but also avoids dashes from different segments
            // overlapping when dash size is smaller than the border width.
            //
            // Dash pattern: (2 * border width) dash, (1 * border width) gap
            let dash_length_per_width = 2.0;
            let dash_gap_per_width = 1.0;
            let dash_period_per_width = dash_length_per_width + dash_gap_per_width;

            // Since the dash size is determined by border width, the density of
            // dashes varies. Multiplying a pixel distance by this returns a
            // position in dash space - it has units (dash period / pixels). So
            // a dash velocity of (1 / 10) is 1 dash every 10 pixels.
            var dash_velocity = 0.0;

            // Dividing this by the border width gives the dash velocity
            let dv_numerator = 1.0 / dash_period_per_width;

            if (unrounded) {
                // When corners aren't rounded, the dashes are separately laid
                // out on each straight line, rather than around the whole
                // perimeter. This way each line starts and ends with a dash.
                let is_horizontal =
                        corner_center_to_point.x <
                        corner_center_to_point.y;

                // When applying dashed borders to just some, not all, the sides.
                // The way we chose border widths above sometimes comes with a 0 width value.
                // So we choose again to avoid division by zero.
                // TODO: A better solution exists taking a look at the whole file.
                // this does not fix single dashed borders at the corners
                let dashed_border = vec2<f32>(
                        max(
                            quad.border_widths.bottom,
                            quad.border_widths.top,
                        ),
                        max(
                            quad.border_widths.right,
                            quad.border_widths.left,
                        )
                   );

                let border_width = select(dashed_border.y, dashed_border.x, is_horizontal);
                dash_velocity = dv_numerator / border_width;
                t = select(point.y, point.x, is_horizontal) * dash_velocity;
                max_t = select(size.y, size.x, is_horizontal) * dash_velocity;
            } else {
                // When corners are rounded, the dashes are laid out clockwise
                // around the whole perimeter.

                let r_tr = quad.corner_radii.top_right;
                let r_br = quad.corner_radii.bottom_right;
                let r_bl = quad.corner_radii.bottom_left;
                let r_tl = quad.corner_radii.top_left;

                let w_t = quad.border_widths.top;
                let w_r = quad.border_widths.right;
                let w_b = quad.border_widths.bottom;
                let w_l = quad.border_widths.left;

                // Straight side dash velocities
                let dv_t = select(dv_numerator / w_t, 0.0, w_t <= 0.0);
                let dv_r = select(dv_numerator / w_r, 0.0, w_r <= 0.0);
                let dv_b = select(dv_numerator / w_b, 0.0, w_b <= 0.0);
                let dv_l = select(dv_numerator / w_l, 0.0, w_l <= 0.0);

                // Straight side lengths in dash space
                let s_t = (size.x - r_tl - r_tr) * dv_t;
                let s_r = (size.y - r_tr - r_br) * dv_r;
                let s_b = (size.x - r_br - r_bl) * dv_b;
                let s_l = (size.y - r_bl - r_tl) * dv_l;

                let corner_dash_velocity_tr = corner_dash_velocity(dv_t, dv_r);
                let corner_dash_velocity_br = corner_dash_velocity(dv_b, dv_r);
                let corner_dash_velocity_bl = corner_dash_velocity(dv_b, dv_l);
                let corner_dash_velocity_tl = corner_dash_velocity(dv_t, dv_l);

                // Corner lengths in dash space
                let c_tr = r_tr * (M_PI_F / 2.0) * corner_dash_velocity_tr;
                let c_br = r_br * (M_PI_F / 2.0) * corner_dash_velocity_br;
                let c_bl = r_bl * (M_PI_F / 2.0) * corner_dash_velocity_bl;
                let c_tl = r_tl * (M_PI_F / 2.0) * corner_dash_velocity_tl;

                // Cumulative dash space upto each segment
                let upto_tr = s_t;
                let upto_r = upto_tr + c_tr;
                let upto_br = upto_r + s_r;
                let upto_b = upto_br + c_br;
                let upto_bl = upto_b + s_b;
                let upto_l = upto_bl + c_bl;
                let upto_tl = upto_l + s_l;
                max_t = upto_tl + c_tl;

                if (is_near_rounded_corner) {
                    let radians = atan2(corner_center_to_point.y,
                                        corner_center_to_point.x);
                    let corner_t = radians * corner_radius;

                    if (center_to_point.x >= 0.0) {
                        if (center_to_point.y < 0.0) {
                            dash_velocity = corner_dash_velocity_tr;
                            // Subtracted because radians is pi/2 to 0 when
                            // going clockwise around the top right corner,
                            // since the y axis has been flipped
                            t = upto_r - corner_t * dash_velocity;
                        } else {
                            dash_velocity = corner_dash_velocity_br;
                            // Added because radians is 0 to pi/2 when going
                            // clockwise around the bottom-right corner
                            t = upto_br + corner_t * dash_velocity;
                        }
                    } else {
                        if (center_to_point.y >= 0.0) {
                            dash_velocity = corner_dash_velocity_bl;
                            // Subtracted because radians is pi/2 to 0 when
                            // going clockwise around the bottom-left corner,
                            // since the x axis has been flipped
                            t = upto_l - corner_t * dash_velocity;
                        } else {
                            dash_velocity = corner_dash_velocity_tl;
                            // Added because radians is 0 to pi/2 when going
                            // clockwise around the top-left corner, since both
                            // axis were flipped
                            t = upto_tl + corner_t * dash_velocity;
                        }
                    }
                } else {
                    // Straight borders
                    let is_horizontal =
                            corner_center_to_point.x <
                            corner_center_to_point.y;
                    if (is_horizontal) {
                        if (center_to_point.y < 0.0) {
                            dash_velocity = dv_t;
                            t = (point.x - r_tl) * dash_velocity;
                        } else {
                            dash_velocity = dv_b;
                            t = upto_bl - (point.x - r_bl) * dash_velocity;
                        }
                    } else {
                        if (center_to_point.x < 0.0) {
                            dash_velocity = dv_l;
                            t = upto_tl - (point.y - r_tl) * dash_velocity;
                        } else {
                            dash_velocity = dv_r;
                            t = upto_r + (point.y - r_tr) * dash_velocity;
                        }
                    }
                }
            }

            let dash_length = dash_length_per_width / dash_period_per_width;
            let desired_dash_gap = dash_gap_per_width / dash_period_per_width;

            // Straight borders should start and end with a dash, so max_t is
            // reduced to cause this.
            max_t -= select(0.0, dash_length, unrounded);
            if (max_t >= 1.0) {
                // Adjust dash gap to evenly divide max_t.
                let dash_count = floor(max_t);
                let dash_period = max_t / dash_count;
                border_color.a *= dash_alpha(
                    t,
                    dash_period,
                    dash_length,
                    dash_velocity,
                    antialias_threshold);
            } else if (unrounded) {
                // When there isn't enough space for the full gap between the
                // two start / end dashes of a straight border, reduce gap to
                // make them fit.
                let dash_gap = max_t - dash_length;
                if (dash_gap > 0.0) {
                    let dash_period = dash_length + dash_gap;
                    border_color.a *= dash_alpha(
                        t,
                        dash_period,
                        dash_length,
                        dash_velocity,
                        antialias_threshold);
                }
            }
        }

        border_color.a *= saturate(antialias_threshold - inner_sdf);
        color = over(background, border_color);
    }

    return blend_color(color, saturate(antialias_threshold - outer_sdf));
}

// Returns the dash velocity of a corner given the dash velocity of the two
// sides, by returning the slower velocity (larger dashes).
//
// Since 0 is used for dash velocity when the border width is 0 (instead of
// +inf), this returns the other dash velocity in that case.
//
// An alternative to this might be to appropriately interpolate the dash
// velocity around the corner, but that seems overcomplicated.
fn corner_dash_velocity(dv1: f32, dv2: f32) -> f32 {
    if (dv1 == 0.0) {
        return dv2;
    } else if (dv2 == 0.0) {
        return dv1;
    } else {
        return min(dv1, dv2);
    }
}

// Returns alpha used to render antialiased dashes.
// `t` is within the dash when `fmod(t, period) < length`.
fn dash_alpha(t: f32, period: f32, length: f32, dash_velocity: f32, antialias_threshold: f32) -> f32 {
    let half_period = period / 2;
    let half_length = length / 2;
    // Value in [-half_period, half_period].
    // The dash is in [-half_length, half_length].
    let centered = fmod(t + half_period - half_length, period) - half_period;
    // Signed distance for the dash, negative values are inside the dash.
    let signed_distance = abs(centered) - half_length;
    // Antialiased alpha based on the signed distance.
    return saturate(antialias_threshold - signed_distance / dash_velocity);
}

// This approximates distance to the nearest point to a quarter ellipse in a way
// that is sufficient for anti-aliasing when the ellipse is not very eccentric.
// The components of `point` are expected to be positive.
//
// Negative on the outside and positive on the inside.
fn quarter_ellipse_sdf(point: vec2<f32>, radii: vec2<f32>) -> f32 {
    // Scale the space to treat the ellipse like a unit circle.
    let circle_vec = point / radii;
    let unit_circle_sdf = length(circle_vec) - 1.0;
    // Approximate up-scaling of the length by using the average of the radii.
    //
    // TODO: A better solution would be to use the gradient of the implicit
    // function for an ellipse to approximate a scaling factor.
    return unit_circle_sdf * (radii.x + radii.y) * -0.5;
}

// Modulus that has the same sign as `a`.
fn fmod(a: f32, b: f32) -> f32 {
    return a - b * trunc(a / b);
}

// --- opaque quads --- //

struct OpaqueQuadVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
}

@vertex
fn vs_opaque_quad(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> OpaqueQuadVarying {
    let quad_id = globals.quad_count - 1u - (instance_id - globals.quad_base);
    let quad = load_quad(globals.quad_base + quad_id);

    var out = OpaqueQuadVarying();
    if (!is_opaque_rectangle(quad)) {
        out.position = CULLED_POSITION;
        return out;
    }

    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let clipped = clip_to_mask(unit_vertex, quad.bounds, quad.content_mask);
    out.position = to_device_position_impl(clipped.position);
    out.position.z = quad_depth(quad_id);
    out.color = blend_color(hsla_to_rgba(quad.background.solid), 1.0);
    return out;
}

@fragment
fn fs_opaque_quad(input: OpaqueQuadVarying) -> @location(0) vec4<f32> {
    return input.color;
}

// --- shadows --- //

struct Shadow {
    order: u32,
    blur_radius: f32,
    // The area the shadow paints: the blurred extent of a drop shadow, or the element
    // that an inset shadow is clipped to.
    bounds: Bounds,
    corner_radii: Corners,
    content_mask: Bounds,
    color: Hsla,
    // The shape that is blurred: the silhouette of a drop shadow, or the hole of an
    // inset shadow.
    shape_bounds: Bounds,
    shape_corner_radii: Corners,
    // 0 = drop shadow, 1 = inset shadow.
    inset: u32,
    pad: u32, // align to 8 bytes
}

struct ShadowVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
    @location(1) @interpolate(flat) shadow_id: u32,
    @location(2) @interpolate(flat) blur_shape: vec4<f32>,
    @location(3) @interpolate(flat) blur_r1: vec4<f32>,
    @location(4) @interpolate(flat) blur_exponent: vec4<f32>,
    @location(5) @interpolate(flat) blur_scale: vec4<f32>,
    // What the fragment stage needs of the instance, so that it doesn't read the
    // instance again for every pixel: where instances travel in a texture, that is a
    // dozen texel fetches a pixel, the costliest thing a frame does on a mobile GPU.
    @location(6) @interpolate(flat) bounds: vec4<f32>,
    @location(7) @interpolate(flat) corner_radii: vec4<f32>,
    @location(8) @interpolate(flat) shape_bounds: vec4<f32>,
    @location(9) @interpolate(flat) shape_corner_radii: vec4<f32>,
    // The blur radius, and whether the shadow is inset.
    @location(10) @interpolate(flat) blur_radius_and_inset: vec2<f32>,
}

struct PreparedBlurredRoundedRect {
    shape: vec4<f32>,
    r1: vec4<f32>,
    exponent: vec4<f32>,
    scale: vec4<f32>,
}

fn erf7(input: f32) -> f32 {
    let x = clamp(input, -10.0, 10.0) * (2.0 / sqrt(M_PI_F));
    let xx = x * x;
    let y = x + (0.24295 + (0.03395 + 0.0104 * xx) * xx) * (x * xx);
    return y / sqrt(1.0 + y * y);
}

// Raph Levien's blurred rounded rectangle approximation, whose blur s is sigma * sqrt(2):
// https://raphlinus.github.io/graphics/2020/04/21/blurred-rounded-rects.html
fn prepare_blurred_rounded_rect(size: vec2<f32>, corner_radii: Corners, sigma: f32) -> PreparedBlurredRoundedRect {
    let s = max(sigma * sqrt(2.0), 1e-6);
    let s_inv = 1.0 / s;
    let min_edge = min(size.x, size.y);
    let r_max = 0.5 * min_edge;
    let radii = vec4<f32>(corner_radii.top_left, corner_radii.top_right,
                          corner_radii.bottom_right, corner_radii.bottom_left);
    let r0 = min(sqrt(radii * radii + 1.15 * 1.15 * s * s), vec4<f32>(r_max));
    let r1 = min(sqrt(radii * radii + 4.0 * s * s), vec4<f32>(r_max));

    let half_extent = 0.5 * s_inv * size;
    let delta = 1.25 * s * (exp(-half_extent.x * half_extent.x) - exp(-half_extent.y * half_extent.y));
    let adjusted_size = vec2<f32>(size.x + min(delta, 0.0), size.y - max(delta, 0.0));
    let peak = s_inv * 0.5 * (max(adjusted_size.x, adjusted_size.y) - 0.5 * radii);

    var output: PreparedBlurredRoundedRect;
    output.shape = vec4<f32>(0.5 * adjusted_size, s_inv, min_edge);
    output.r1 = r1;
    output.exponent = 2.0 * r1 / r0;
    output.scale = 0.5 * vec4<f32>(erf7(peak.x), erf7(peak.y), erf7(peak.z), erf7(peak.w));
    return output;
}

fn pick_corner(center_to_point: vec2<f32>, values: vec4<f32>) -> f32 {
    return pick_corner_radius(center_to_point, Corners(values.x, values.y, values.z, values.w));
}

fn blurred_rounded_rect(center_to_point: vec2<f32>, prepared: PreparedBlurredRoundedRect) -> f32 {
    let r1 = pick_corner(center_to_point, prepared.r1);
    let exponent = pick_corner(center_to_point, prepared.exponent);
    let scale = pick_corner(center_to_point, prepared.scale);
    let s_inv = prepared.shape.z;
    let min_edge = prepared.shape.w;

    let p0 = abs(center_to_point) - (prepared.shape.xy - r1);
    let p1 = max(p0, vec2<f32>(0.0));
    var d_pos: f32;
    if (p1.x > 0.0 && p1.y > 0.0) {
        d_pos = pow(pow(p1.x, exponent) + pow(p1.y, exponent), 1.0 / exponent);
    } else {
        d_pos = p1.x + p1.y;
    }

    let d_neg = min(max(p0.x, p0.y), 0.0);
    let d = d_pos + d_neg - r1;
    return scale * (erf7(s_inv * (min_edge + d)) - erf7(s_inv * d));
}

@vertex
fn vs_shadow(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> ShadowVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    var shadow = load_shadow(instance_id);

    var out = ShadowVarying();
    let clipped = clip_to_mask(unit_vertex, shadow.bounds, shadow.content_mask);
    out.position = to_device_position_impl(clipped.position);
    out.color = hsla_to_rgba(shadow.color);
    out.shadow_id = instance_id;
    let blur = prepare_blurred_rounded_rect(shadow.shape_bounds.size, shadow.shape_corner_radii,
                                            shadow.blur_radius);
    out.blur_shape = blur.shape;
    out.blur_r1 = blur.r1;
    out.blur_exponent = blur.exponent;
    out.blur_scale = blur.scale;
    out.bounds = vec4<f32>(shadow.bounds.origin, shadow.bounds.size);
    out.corner_radii = corners_to_vec4(shadow.corner_radii);
    out.shape_bounds = vec4<f32>(shadow.shape_bounds.origin, shadow.shape_bounds.size);
    out.shape_corner_radii = corners_to_vec4(shadow.shape_corner_radii);
    out.blur_radius_and_inset = vec2<f32>(shadow.blur_radius, f32(shadow.inset));
    return out;
}

@fragment
fn fs_shadow(input: ShadowVarying) -> @location(0) vec4<f32> {
    var shadow: Shadow;
    shadow.blur_radius = input.blur_radius_and_inset.x;
    shadow.inset = u32(input.blur_radius_and_inset.y);
    shadow.bounds = Bounds(input.bounds.xy, input.bounds.zw);
    shadow.corner_radii = vec4_to_corners(input.corner_radii);
    shadow.shape_bounds = Bounds(input.shape_bounds.xy, input.shape_bounds.zw);
    shadow.shape_corner_radii = vec4_to_corners(input.shape_corner_radii);

    var alpha: f32;
    if (shadow.blur_radius == 0.0) {
        let distance = quad_sdf(input.position.xy, shadow.shape_bounds, shadow.shape_corner_radii);
        alpha = saturate(0.5 - distance);
    } else {
        let center = shadow.shape_bounds.origin + shadow.shape_bounds.size / 2.0;
        let blur = PreparedBlurredRoundedRect(input.blur_shape, input.blur_r1,
                                              input.blur_exponent, input.blur_scale);
        alpha = blurred_rounded_rect(input.position.xy - center, blur);
    }

    if (shadow.inset != 0u) {
        // The inset shadow is the complement of the (blurred) hole rect, clipped to the element.
        // `saturate(0.5 - d)` gives a 1-pixel antialiased edge: d <= -0.5 -> 1, d >= 0.5 -> 0.
        alpha = 1.0 - alpha;
        let element_distance = quad_sdf(input.position.xy, shadow.bounds, shadow.corner_radii);
        alpha *= saturate(0.5 - element_distance);
    }

    return blend_color(input.color, alpha);
}

// --- path tiles --- //

struct PathTile {
    paint: u32,
    curve_start: u32,
    curve_count: u32,
    backdrop: i32,
    top_left: vec2<f32>,
    bottom_right: vec2<f32>,
    reference: vec2<f32>,
    curves_top_left: vec2<f32>,
    curves_bottom_right: vec2<f32>,
}

struct PathCurve {
    p0: vec2<f32>,
    p1: vec2<f32>,
    a: vec2<f32>,
    b: vec2<f32>,
    sign: f32,
    pad: u32,
}

struct PathPaint {
    bounds: Bounds,
    content_mask: Bounds,
    color: Background,
    even_odd: u32,
    stroke_radius: f32,
}

struct PathTileVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) tile_id: u32,
    // Inter-stage values can't be structs, so `PreparedBackground` is flattened.
    @location(1) @interpolate(flat) background_color0: vec4<f32>,
    @location(2) @interpolate(flat) background_color1: vec4<f32>,
    @location(3) @interpolate(flat) background_tag: u32,
    @location(4) @interpolate(flat) curve_box: vec4<f32>,
}

@vertex
fn vs_path_tile(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> PathTileVarying {
    let tile = load_path_tile(instance_id);
    let paint = load_path_paint(tile.paint);

    let mask_top_left = paint.content_mask.origin;
    let mask_bottom_right = paint.content_mask.origin + paint.content_mask.size;
    let top_left = clamp(tile.top_left, mask_top_left, mask_bottom_right);
    let bottom_right = clamp(tile.bottom_right, top_left, mask_bottom_right);
    let position = vec2<f32>(
        select(top_left.x, bottom_right.x, (vertex_id & 1u) != 0u),
        select(top_left.y, bottom_right.y, (vertex_id & 2u) != 0u),
    );

    var out = PathTileVarying();
    out.position = to_device_position_impl(position);
    out.tile_id = instance_id;
    out.curve_box = vec4<f32>(tile.curves_top_left, tile.curves_bottom_right);
    let background = prepare_background(paint.color);
    out.background_color0 = background.color0;
    out.background_color1 = background.color1;
    out.background_tag = background.tag;
    return out;
}

// Solves a*t^2 + b*t + c = 0 for the root in [0, 1] on a monotone piece.
fn monotone_quadratic_root(a: f32, b: f32, c: f32, direction: f32) -> f32 {
    let discriminant = max(b * b - 4.0 * a * c, 0.0);
    let denominator = b + direction * sqrt(discriminant);
    if (denominator == 0.0) {
        return 0.0;
    }
    return saturate(-2.0 * c / denominator);
}

// Coverage estimate adapted from https://github.com/EricLengyel/Slug/blob/be3c13eb7d63f9e8aa5c583e42d92c374cb91d98/SlugPixelShader.hlsl
// Copyright (c) 2017 Eric Lengyel.
// Licensed under the MIT license.

// Accumulates the curve's winding along the pixel's leftward and upward rays. Like Slug, a crossing
// within half a pixel of the center counts fractionally.
fn add_curve_winding(curve: PathCurve, center: vec2<f32>, winding: ptr<function, vec2<f32>>,
    weight: ptr<function, vec2<f32>>) {
    let min_x = min(curve.p0.x, curve.p1.x);
    let max_x = max(curve.p0.x, curve.p1.x);

    if (curve.p0.y <= center.y && center.y < curve.p1.y) {
        if (max_x <= center.x - 0.5) {
            (*winding).x += curve.sign;
        } else {
            let t = monotone_quadratic_root(curve.a.y, curve.b.y, curve.p0.y - center.y, 1.0);
            let x = (curve.a.x * t + curve.b.x) * t + curve.p0.x;
            let distance = center.x - x;
            (*winding).x += curve.sign * saturate(distance + 0.5);
            (*weight).x = max((*weight).x, saturate(1.0 - 2.0 * abs(distance)));
        }
    }

    if (min_x <= center.x && center.x < max_x) {
        let direction = select(-1.0, 1.0, curve.p1.x > curve.p0.x);
        if (curve.p1.y <= center.y - 0.5) {
            (*winding).y -= curve.sign * direction;
        } else if (curve.p0.y < center.y + 0.5) {
            let t = monotone_quadratic_root(curve.a.x, curve.b.x, curve.p0.x - center.x, direction);
            let y = (curve.a.y * t + curve.b.y) * t + curve.p0.y;
            let distance = center.y - y;
            (*winding).y -= curve.sign * direction * saturate(distance + 0.5);
            (*weight).y = max((*weight).y, saturate(1.0 - 2.0 * abs(distance)));
        }
    }
}

// The backdrop gives the unlisted curves' winding along a leftward ray from the tile's reference
// corner. We need it at the current pixel, along both leftward and upward rays. Because paths are
// closed, chains of unlisted curves can only begin or end where a listed curve does. So, we can
// compute the winding at the current pixel by correcting the backdrop for each listed endpoint
// between its ray and the pixel.
fn correct_for_endpoint(endpoint: vec2<f32>, step: f32, reference: vec2<f32>, center: vec2<f32>,
    winding: ptr<function, vec2<f32>>) {
    if (endpoint.x <= reference.x) {
        (*winding).x -= step * (f32(endpoint.y <= center.y) - f32(endpoint.y <= reference.y));
    }
    if (endpoint.y <= reference.y && endpoint.x <= center.x) {
        (*winding).y += step;
    }
}

// Where `center` is relative to the nearest point of a segment.
fn offset_from_segment(segment: PathCurve, center: vec2<f32>) -> vec2<f32> {
    let offset = center - segment.p0;
    let length_squared = dot(segment.b, segment.b);
    var t = 0.0;
    if (length_squared > 0.0) {
        t = saturate(dot(offset, segment.b) / length_squared);
    }
    return offset - segment.b * t;
}

// To find out how much of a pixel a stroke covers, we divide the pixel into rows with 31 positions
// on each, which are bits. What is within a distance of a segment is convex, so it covers each row
// from one position to another. We calculate both, and mark the positions in between. Where parts
// of the line overlap, they mark the same ones, so nothing counts twice.
//
// Each row descends by the distance to the next one, and its positions are shifted from the ones
// on the others. That way, horizontal and vertical edges are as smooth as any others. There are 8
// or 16 rows, in groups of 4. `row_slope` is the distance between them.

const ROW_SLOPE = 1.0 / 16.0;
const SHAPED_ROW_SLOPE = 1.0 / 8.0;
const HAIRLINE_ROW_SLOPE = 1.0 / 8.0;

// The positions on four rows that are before `end`. Both are relative to the pixel's center.
fn positions_before(rows: vec4<f32>, end: vec4<f32>) -> vec4<u32> {
    let count = floor((end + 0.5) * 31.0 + rows + 0.5);
    let bit = vec4<u32>(clamp(count, vec4<f32>(0.0), vec4<f32>(31.0)));
    return (vec4<u32>(1u) << bit) - vec4<u32>(1u);
}

// Where the middles of four rows are, relative to the pixel's center.
fn row_middles(row_group: u32, row_slope: f32) -> vec4<f32> {
    return (vec4<f32>(0.5, 1.5, 2.5, 3.5) + 4.0 * f32(row_group)) * row_slope - 0.5;
}

// WebGL 2 doesn't have `countOneBits`.
fn count_bits(covered: vec4<u32>) -> vec4<u32> {
    var counts = covered - ((covered >> vec4<u32>(1u)) & vec4<u32>(0x55555555u));
    counts = (counts & vec4<u32>(0x33333333u))
        + ((counts >> vec4<u32>(2u)) & vec4<u32>(0x33333333u));
    counts = (counts + (counts >> vec4<u32>(4u))) & vec4<u32>(0x0f0f0f0fu);
    return (counts * vec4<u32>(0x01010101u)) >> vec4<u32>(24u);
}

// How many positions two groups of rows have marked.
fn count_positions(first: vec4<u32>, second: vec4<u32>) -> f32 {
    let counts = count_bits(first) + count_bits(second);
    return f32(counts.x + counts.y + counts.z + counts.w);
}

// An edge that is about straight within a pixel.
struct StraightEdge {
    across: vec2<f32>,
    across_slope: f32,
    // How far it is from the pixel's center.
    distance: f32,
}

fn straight_edge(
    normal: vec2<f32>,
    distance: f32,
    is_flat: bool,
    row_slope: f32,
) -> StraightEdge {
    let across = select(normal, normal.yx, is_flat);
    let across_slope = across.x + across.y * row_slope;
    return StraightEdge(
        across,
        select(across_slope, 1e-6, abs(across_slope) < 1e-6),
        distance,
    );
}

// The positions on four rows that are inside of an edge.
fn positions_beside(edge: StraightEdge, rows: vec4<f32>) -> vec4<u32> {
    let before =
        positions_before(rows, (edge.distance - rows * edge.across.y) / edge.across_slope);
    return select(~before & vec4<u32>(0x7fffffffu), before, edge.across_slope > 0.0);
}

// Segments nearby flat ends don't cover anything beyond a cut. If they have one, `a` is its direction,
// and the sign is how far it is from the first point.
fn has_cut(segment: PathCurve) -> bool {
    return segment.a.x != 0.0 || segment.a.y != 0.0;
}

// How far the cut of a segment is from a pixel's center.
fn cut_distance(segment: PathCurve, center: vec2<f32>) -> f32 {
    return segment.sign - dot(center - segment.p0, segment.a);
}

// Whether a piece of a stroke doesn't reach a pixel that no edge of a quadrilateral or cut does.
fn is_beyond_shape(segment: PathCurve, center: vec2<f32>) -> bool {
    return segment.sign == 0.0 || (has_cut(segment) && cut_distance(segment, center) < 0.0);
}

// How far the edge of a wide stroke is from the pixel's center.
fn wide_edge_distance(
    segment: PathCurve,
    to_segment: vec2<f32>,
    radius: f32,
    center: vec2<f32>,
) -> f32 {
    let distance = radius - length(to_segment);
    // Around the ends, it's curved. There, this is how much less it covers on average.
    let along = dot(center - segment.p0, segment.b);
    if (along <= 0.0 || along >= dot(segment.b, segment.b)) {
        return distance - 1.0 / (24.0 * radius);
    }
    return distance;
}

// `first` and `last` are the segments that can reach the pixel. If `is_flat`, rows are columns.
fn wide_stroke_coverage(
    tile: PathTile,
    is_shaped: bool,
    first: u32,
    last: u32,
    radius: f32,
    reach: f32,
    center: vec2<f32>,
    is_flat: bool,
) -> f32 {
    var covered: array<vec4<u32>, 4>;
    for (var i = first; i <= last; i++) {
        let segment = load_path_curve(tile.curve_start + i);
        let to_segment = offset_from_segment(segment, center);
        if (length(to_segment) >= reach || (is_shaped && is_beyond_shape(segment, center))) {
            continue;
        }
        // Only one edge reaches the pixel.
        let distance = wide_edge_distance(segment, to_segment, radius, center);
        let edge = straight_edge(normalize(to_segment), distance, is_flat, ROW_SLOPE);
        for (var row_group = 0u; row_group < 4u; row_group++) {
            covered[row_group] |= positions_beside(edge, row_middles(row_group, ROW_SLOPE));
        }
    }
    return (count_positions(covered[0], covered[1]) + count_positions(covered[2], covered[3]))
        / (31.0 * 16.0);
}

// A segment that is thin enough for both of its edges to be within a pixel, relative to the
// pixel's center.
struct ThinSegment {
    start: vec2<f32>,
    end: vec2<f32>,
    // Is never zero, also if the segment has no length.
    direction: vec2<f32>,
    // How far the center is to the side of it.
    side: f32,
}

fn thin_segment(segment: PathCurve, to_segment: vec2<f32>, center: vec2<f32>) -> ThinSegment {
    var direction = vec2<f32>(0.7071, 0.7071);
    let segment_length = length(segment.b);
    if (segment_length > 0.0) {
        direction = segment.b / segment_length;
    }
    let side = to_segment.y * direction.x - to_segment.x * direction.y;
    return ThinSegment(segment.p0 - center, segment.p1 - center, direction, side);
}

// Swaps rows and columns.
fn transposed(segment: ThinSegment) -> ThinSegment {
    return ThinSegment(
        segment.start.yx,
        segment.end.yx,
        segment.direction.yx,
        -segment.side,
    );
}

struct RowSpans {
    entry: vec4<f32>,
    exit: vec4<f32>,
}

// From where to where four rows are within `radius` of `position`, or nothing.
fn rows_in_circle(
    rows: vec4<f32>,
    row_slope: f32,
    position: vec2<f32>,
    radius: f32,
) -> RowSpans {
    let length_squared = 1.0 + row_slope * row_slope;
    let beside = rows - position.y + position.x * row_slope;
    let nearest = position.x - (rows - position.y) * row_slope;
    let squared = radius * radius * length_squared - beside * beside;
    let reach = sqrt(max(squared, vec4<f32>(0.0)));
    let misses = squared < vec4<f32>(0.0);
    return RowSpans(
        select((nearest - reach) / length_squared, vec4<f32>(1e20), misses),
        select((nearest + reach) / length_squared, vec4<f32>(-1e20), misses),
    );
}

// From where to where four rows are within `radius` of a segment.
fn rows_near(segment: ThinSegment, radius: f32, rows: vec4<f32>, row_slope: f32) -> RowSpans {
    // How far a row gets to the side of the segment and along it.
    let direction = segment.direction;
    var side_slope = direction.x * row_slope - direction.y;
    let along_slope = direction.x + direction.y * row_slope;
    side_slope = select(side_slope, 1e-6, abs(side_slope) < 1e-6);
    let half_width = radius / abs(side_slope);
    let middle = -(segment.side + rows * direction.x) / side_slope;
    var entry = middle - half_width;
    var exit = middle + half_width;
    // Beyond the ends of the segment, circles around them are covered instead. The corners of the
    // pixel are 0.7071 away from its center.
    let along_start = dot(segment.start, direction);
    let along_end = dot(segment.end, direction);
    let entry_along = rows * direction.y + entry * along_slope;
    let exit_along = rows * direction.y + exit * along_slope;
    if (along_start > -0.7072) {
        let circle = rows_in_circle(rows, row_slope, segment.start, radius);
        entry = select(entry, circle.entry, entry_along < vec4<f32>(along_start));
        exit = select(exit, circle.exit, exit_along < vec4<f32>(along_start));
    }
    if (along_end < 0.7072) {
        let circle = rows_in_circle(rows, row_slope, segment.end, radius);
        entry = select(entry, circle.entry, entry_along > vec4<f32>(along_end));
        exit = select(exit, circle.exit, exit_along > vec4<f32>(along_end));
    }
    return RowSpans(entry, exit);
}

// The positions on four rows that are within `radius` of a segment.
fn positions_near(
    segment: ThinSegment,
    radius: f32,
    rows: vec4<f32>,
    row_slope: f32,
) -> vec4<u32> {
    let spans = rows_near(segment, radius, rows, row_slope);
    return positions_before(rows, spans.exit) & ~positions_before(rows, spans.entry);
}

// What hairlines cover on 8 rows. They are only a few positions wide, and at some angles, all rows
// round that in the same direction. So, we also add up by how much their exact widths differ from
// it.
struct HairlineRows {
    covered: array<vec4<u32>, 2>,
    // How many positions the lines cover, counting shared ones for each of them.
    count: f32,
    missing: f32,
}

fn add_hairline(
    hairlines: ptr<function, HairlineRows>,
    segment: ThinSegment,
    radius: f32,
    row_shift: f32,
) {
    for (var row_group = 0u; row_group < 2u; row_group++) {
        let rows = row_middles(row_group, HAIRLINE_ROW_SLOPE) + row_shift;
        let spans = rows_near(segment, radius, rows, HAIRLINE_ROW_SLOPE);
        let all = vec4<f32>(31.0);
        let entry = clamp((spans.entry + 0.5) * 31.0 + rows + 0.5, vec4<f32>(0.0), all);
        let exit = max(clamp((spans.exit + 0.5) * 31.0 + rows + 0.5, vec4<f32>(0.0), all), entry);
        let first = floor(entry);
        let last = floor(exit);
        (*hairlines).covered[row_group] |=
            (vec4<u32>(1u) << vec4<u32>(last)) - (vec4<u32>(1u) << vec4<u32>(first));
        (*hairlines).count += dot(last - first, vec4<f32>(1.0));
        (*hairlines).missing += dot((exit - last) - (entry - first), vec4<f32>(1.0));
    }
}

// Only what no other line covers makes a difference. If at most two lines cover a position, this
// is the share of positions that only one does.
fn hairline_share(hairlines: HairlineRows) -> f32 {
    let count = count_positions(hairlines.covered[0], hairlines.covered[1]);
    let alone = max(2.0 * count / max(hairlines.count, 1.0) - 1.0, 0.0);
    return saturate((count + hairlines.missing * alone) / (31.0 * 8.0));
}

// Like `wide_stroke_coverage`, but both edges can be within the pixel, and so can round ends.
fn thin_stroke_coverage(
    tile: PathTile,
    is_shaped: bool,
    first: u32,
    last: u32,
    radius: f32,
    reach: f32,
    center: vec2<f32>,
    is_flat: bool,
) -> f32 {
    var covered: array<vec4<u32>, 4>;
    for (var i = first; i <= last; i++) {
        let segment = load_path_curve(tile.curve_start + i);
        let to_segment = offset_from_segment(segment, center);
        if (dot(to_segment, to_segment) >= reach * reach
            || (is_shaped && is_beyond_shape(segment, center))) {
            continue;
        }
        var thin = thin_segment(segment, to_segment, center);
        if (is_flat) {
            thin = transposed(thin);
        }
        for (var row_group = 0u; row_group < 4u; row_group++) {
            let rows = row_middles(row_group, ROW_SLOPE);
            covered[row_group] |= positions_near(thin, radius, rows, ROW_SLOPE);
        }
    }
    return (count_positions(covered[0], covered[1]) + count_positions(covered[2], covered[3]))
        / (31.0 * 16.0);
}

// The edges of a quadrilateral, relative to a pixel's center. What is at most `distance` in the
// direction of the normal is on the inside.
struct QuadEdges {
    normal_x: vec4<f32>,
    normal_y: vec4<f32>,
    distance: vec4<f32>,
}

// Segments with a sign of zero are convex quadrilaterals instead, which strokes have where their ends
// and corners aren't round.
fn quad_edges(quad: PathCurve, center: vec2<f32>) -> QuadEdges {
    let p0 = quad.p0 - center;
    let p1 = quad.p1 - center;
    let x = vec4<f32>(p0.x, p0.x + quad.a.x, p1.x, p0.x + quad.b.x);
    let y = vec4<f32>(p0.y, p0.y + quad.a.y, p1.y, p0.y + quad.b.y);
    let along_x = x.yzwx - x;
    let along_y = y.yzwx - y;
    let length_squared = along_x * along_x + along_y * along_y;
    let scale = 1.0 / sqrt(max(length_squared, vec4<f32>(1e-12)));
    let normal_x = along_y * scale;
    let normal_y = -along_x * scale;
    let distance = normal_x * x + normal_y * y;
    // Two corners can be the same, except for rounding. There is no edge between them.
    let is_missing = length_squared < vec4<f32>(1e-6);
    return QuadEdges(normal_x, normal_y, select(distance, vec4<f32>(1e10), is_missing));
}

// Whether the box around a quadrilateral reaches a pixel.
fn is_quad_near(quad: PathCurve, center: vec2<f32>) -> bool {
    let across = quad.p1 - quad.p0;
    let zero = vec2<f32>(0.0);
    let top_left = quad.p0 + min(min(quad.a, quad.b), min(across, zero));
    let bottom_right = quad.p0 + max(max(quad.a, quad.b), max(across, zero));
    return all(center + 0.5 > top_left) && all(center - 0.5 < bottom_right);
}

// Leaves only positions on 8 rows that are inside of a straight edge. `distance` is how far the
// edge is from the pixel's center, in the direction of `normal`.
fn cut_positions(
    positions: ptr<function, array<vec4<u32>, 2>>,
    normal: vec2<f32>,
    distance: f32,
    is_flat: bool,
) {
    // Beyond that, it doesn't reach the pixel.
    if (distance >= 0.7072) {
        return;
    }
    let edge = straight_edge(normal, distance, is_flat, SHAPED_ROW_SLOPE);
    for (var row_group = 0u; row_group < 2u; row_group++) {
        (*positions)[row_group] &=
            positions_beside(edge, row_middles(row_group, SHAPED_ROW_SLOPE));
    }
}

// For pixels with edges of quadrilaterals or cuts.
fn shaped_stroke_coverage(
    tile: PathTile,
    first: u32,
    last: u32,
    radius: f32,
    reach: f32,
    center: vec2<f32>,
    is_flat: bool,
) -> f32 {
    var covered: array<vec4<u32>, 2>;
    for (var i = first; i <= last; i++) {
        let segment = load_path_curve(tile.curve_start + i);
        // Most pieces have only one edge that reaches the pixel.
        var normal = vec2<f32>(0.0);
        var distance = 1e10;
        var edges = 0u;
        var to_segment = vec2<f32>(0.0);
        var quad: QuadEdges;
        if (segment.sign == 0.0) {
            if (!is_quad_near(segment, center)) {
                continue;
            }
            quad = quad_edges(segment, center);
            for (var index = 0u; index < 4u; index++) {
                if (quad.distance[index] < 0.7072) {
                    edges += 1u;
                    normal = vec2<f32>(quad.normal_x[index], quad.normal_y[index]);
                    distance = min(distance, quad.distance[index]);
                }
            }
            if (distance <= -0.7072) {
                continue;
            }
        } else {
            let to_cut = select(1e10, cut_distance(segment, center), has_cut(segment));
            to_segment = offset_from_segment(segment, center);
            if (dot(to_segment, to_segment) >= reach * reach || to_cut <= -0.7072) {
                continue;
            }
            if (radius > 2.0) {
                let edge_distance = wide_edge_distance(segment, to_segment, radius, center);
                if (edge_distance < 0.7072) {
                    edges = 1u;
                    normal = normalize(to_segment);
                    distance = edge_distance;
                }
            } else {
                edges = 2u;
            }
            if (to_cut < 0.7072) {
                edges += 1u;
                if (edges == 1u) {
                    normal = segment.a;
                    distance = to_cut;
                }
            }
        }
        if (edges <= 1u) {
            let edge = straight_edge(normal, distance, is_flat, SHAPED_ROW_SLOPE);
            for (var row_group = 0u; row_group < 2u; row_group++) {
                covered[row_group] |=
                    positions_beside(edge, row_middles(row_group, SHAPED_ROW_SLOPE));
            }
            continue;
        }
        var positions = array<vec4<u32>, 2>(
            vec4<u32>(0x7fffffffu),
            vec4<u32>(0x7fffffffu),
        );
        if (segment.sign == 0.0) {
            for (var index = 0u; index < 4u; index++) {
                let quad_normal = vec2<f32>(quad.normal_x[index], quad.normal_y[index]);
                cut_positions(&positions, quad_normal, quad.distance[index], is_flat);
            }
        } else {
            if (radius > 2.0) {
                cut_positions(&positions, normal, distance, is_flat);
            } else {
                var thin = thin_segment(segment, to_segment, center);
                if (is_flat) {
                    thin = transposed(thin);
                }
                for (var row_group = 0u; row_group < 2u; row_group++) {
                    let rows = row_middles(row_group, SHAPED_ROW_SLOPE);
                    positions[row_group] = positions_near(thin, radius, rows, SHAPED_ROW_SLOPE);
                }
            }
            if (has_cut(segment)) {
                cut_positions(&positions, segment.a, cut_distance(segment, center), is_flat);
            }
        }
        for (var row_group = 0u; row_group < 2u; row_group++) {
            covered[row_group] |= positions[row_group];
        }
    }
    return count_positions(covered[0], covered[1]) / (31.0 * 8.0);
}

// Like `thin_stroke_coverage`, but for lines so thin that ones about parallel to the rows can be
// between them, or on more of them than they cover.
//
// So, we count what those cover on columns instead. The rows only tell which share of it isn't
// covered by the other lines, too.
// `row_shift` moves the rows down.
fn hairline_coverage(
    tile: PathTile,
    is_shaped: bool,
    first: u32,
    last: u32,
    radius: f32,
    reach: f32,
    center: vec2<f32>,
    is_flat: bool,
    row_shift: f32,
) -> f32 {
    var on_rows: HairlineRows;
    var on_columns: HairlineRows;
    var parallel: array<vec4<u32>, 2>;
    var has_parallel = false;
    for (var i = first; i <= last; i++) {
        let segment = load_path_curve(tile.curve_start + i);
        let to_segment = offset_from_segment(segment, center);
        if (dot(to_segment, to_segment) >= reach * reach
            || (is_shaped && is_beyond_shape(segment, center))) {
            continue;
        }
        var thin = thin_segment(segment, to_segment, center);
        if (is_flat) {
            thin = transposed(thin);
        }
        if (abs(thin.direction.y) < 0.7 * abs(thin.direction.x)) {
            has_parallel = true;
            for (var row_group = 0u; row_group < 2u; row_group++) {
                let rows = row_middles(row_group, HAIRLINE_ROW_SLOPE) + row_shift;
                parallel[row_group] |= positions_near(thin, radius, rows, HAIRLINE_ROW_SLOPE);
            }
            add_hairline(&on_columns, transposed(thin), radius, row_shift);
        } else {
            add_hairline(&on_rows, thin, radius, row_shift);
        }
    }
    var coverage = hairline_share(on_rows);
    if (has_parallel) {
        let count = count_positions(parallel[0], parallel[1]);
        let shared_count = count_positions(
            parallel[0] & on_rows.covered[0],
            parallel[1] & on_rows.covered[1],
        );
        // The fewer there are on rows, the more we assume that they are like the rest of the
        // pixel.
        let uncovered = (count - shared_count + 4.0 * (1.0 - coverage)) / (count + 4.0);
        coverage += hairline_share(on_columns) * uncovered;
    }
    return saturate(coverage);
}

// How much of a pixel is within `radius` of the tile's segments, or in its quadrilaterals. If not
// `is_shaped`, there are only segments, without cuts.
fn stroke_coverage(tile: PathTile, is_shaped: bool, radius: f32, center: vec2<f32>) -> f32 {
    // The corners of the pixel are 0.7071 away from its center.
    let reach = radius + 0.7072;
    let inside = max(radius - 0.7072, 0.0);
    var nearest = reach * reach;
    var normal = vec2<f32>(0.0);
    var first = 1u;
    var last = 0u;
    var has_shape_edges = false;
    for (var i = 0u; i < tile.curve_count; i++) {
        let segment = load_path_curve(tile.curve_start + i);
        if (min(segment.p0.x, segment.p1.x) >= center.x + reach) {
            break;
        }
        if (is_shaped && segment.sign == 0.0) {
            if (!is_quad_near(segment, center)) {
                continue;
            }
            // How far out the pixel is, and beyond which edge.
            let quad = quad_edges(segment, center);
            let nearer = min(quad.distance.xy, quad.distance.zw);
            let outside = -min(nearer.x, nearer.y);
            if (outside <= -0.7072) {
                return 1.0;
            }
            if (outside >= 0.7072) {
                continue;
            }
            has_shape_edges = true;
            first = select(first, i, first > last);
            last = i;
            // As if the edge were the one of a segment.
            let quad_distance = max(radius + outside, 0.0);
            if (quad_distance * quad_distance < nearest) {
                nearest = quad_distance * quad_distance;
                if (quad.distance.x == -outside) {
                    normal = vec2<f32>(quad.normal_x.x, quad.normal_y.x);
                } else if (quad.distance.y == -outside) {
                    normal = vec2<f32>(quad.normal_x.y, quad.normal_y.y);
                } else if (quad.distance.z == -outside) {
                    normal = vec2<f32>(quad.normal_x.z, quad.normal_y.z);
                } else {
                    normal = vec2<f32>(quad.normal_x.w, quad.normal_y.w);
                }
            }
            continue;
        }
        let to_segment = offset_from_segment(segment, center);
        let distance_squared = dot(to_segment, to_segment);
        if (distance_squared >= reach * reach) {
            continue;
        }
        // On the line itself, only its direction tells where the edges are.
        let segment_normal = select(
            vec2<f32>(-segment.b.y, segment.b.x),
            to_segment,
            distance_squared > 1e-4,
        );
        if (is_shaped && has_cut(segment)) {
            let to_cut = cut_distance(segment, center);
            if (to_cut <= -0.7072) {
                continue;
            }
            if (to_cut < 0.7072) {
                has_shape_edges = true;
                first = select(first, i, first > last);
                last = i;
                // As if the edge were the one of a segment.
                let to_edge = max(radius - to_cut, 0.0);
                let edge_squared = max(to_edge * to_edge, distance_squared);
                if (edge_squared < nearest) {
                    nearest = edge_squared;
                    // Beyond the cut, there is no other edge that's nearer.
                    let is_cut_nearer = to_cut < 0.0 || to_edge * to_edge > distance_squared;
                    normal = select(segment_normal, segment.a, is_cut_nearer);
                }
                continue;
            }
        }
        if (distance_squared < inside * inside) {
            return 1.0;
        }
        first = select(first, i, first > last);
        last = i;
        if (distance_squared < nearest) {
            nearest = distance_squared;
            normal = segment_normal;
        }
    }
    if (first > last) {
        return 0.0;
    }
    // Rows are the most precise for edges across them.
    let is_flat = abs(normal.y) > abs(normal.x);
    if (is_shaped && has_shape_edges) {
        return shaped_stroke_coverage(tile, first, last, radius, reach, center, is_flat);
    }
    if (radius > 2.0) {
        return wide_stroke_coverage(
            tile, is_shaped, first, last, radius, reach, center, is_flat);
    }
    if (radius < 0.25) {
        // Where hairlines cross each other, they overlap in areas so small that 8 rows can miss them. In
        // dense hatching, that repeats from pixel to pixel, and shows as a pattern. So, we also count on
        // rows halfway between those. That's faster than having all of them at once, which takes more
        // registers than GPUs have.
        var coverage = 0.0;
        for (var i = 0u; i < 2u; i++) {
            let row_shift = (f32(i) - 0.5) / 16.0;
            coverage += hairline_coverage(
                tile, is_shaped, first, last, radius, reach, center, is_flat, row_shift);
        }
        return coverage / 2.0;
    }
    return thin_stroke_coverage(tile, is_shaped, first, last, radius, reach, center, is_flat);
}

fn path_tile_color(input: PathTileVarying, is_shaped: bool) -> vec4<f32> {
    let center = floor(input.position.xy) + 0.5;
    if (input.background_tag == 0u
        && (any(center < input.curve_box.xy) || any(center > input.curve_box.zw))) {
        return blend_color(input.background_color0, 1.0);
    }
    let tile = load_path_tile(input.tile_id);
    let paint = load_path_paint(tile.paint);
    let prepared = PreparedBackground(input.background_color0, input.background_color1,
        input.background_tag);
    if (paint.stroke_radius > 0.0 && tile.curve_count > 0u) {
        let color = background_color(prepared, paint.color, paint.bounds, input.position.xy);
        return blend_color(color, stroke_coverage(tile, is_shaped, paint.stroke_radius, center));
    }

    var winding = vec2<f32>(f32(tile.backdrop));
    var weight = vec2<f32>(0.0);
    for (var i = 0u; i < tile.curve_count; i++) {
        let curve = load_path_curve(tile.curve_start + i);
        if (min(curve.p0.x, curve.p1.x) >= center.x + 0.5) {
            break;
        }
        if (curve.p0.y < center.y + 0.5) {
            add_curve_winding(curve, center, &winding, &weight);
            correct_for_endpoint(curve.p0, curve.sign, tile.reference, center, &winding);
            correct_for_endpoint(curve.p1, -curve.sign, tile.reference, center, &winding);
        }
    }

    // Weight the winding computed by each ray by its nearest crossing's distance from the pixel center,
    // using Slug's technique.
    var coverage = max(
        abs(dot(winding, weight)) / max(weight.x + weight.y, 1.0 / 65536.0),
        min(abs(winding.x), abs(winding.y)));
    if (paint.even_odd != 0u) {
        coverage = 1.0 - abs(1.0 - fract(coverage * 0.5) * 2.0);
    } else {
        coverage = saturate(coverage);
    }

    if (coverage == 0.0) {
        return vec4<f32>(0.0);
    }

    let color = background_color(prepared, paint.color, paint.bounds, input.position.xy);
    return blend_color(color, coverage);
}

@fragment
fn fs_path_tile(input: PathTileVarying) -> @location(0) vec4<f32> {
    return path_tile_color(input, false);
}

// Can also draw strokes with quadrilaterals and cuts. That takes more registers, which makes it
// slower for everything else, too.
@fragment
fn fs_shaped_path_tile(input: PathTileVarying) -> @location(0) vec4<f32> {
    return path_tile_color(input, true);
}

// --- underlines --- //

struct Underline {
    order: u32,
    wave_thickness: f32,
    bounds: Bounds,
    content_mask: Bounds,
    color: Hsla,
    thickness: f32,
    wavy: u32,
}


struct UnderlineVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
    @location(1) @interpolate(flat) underline_id: u32,
    // What the fragment stage needs of the instance, so that it doesn't read the
    // instance again for every pixel: where instances travel in a texture, that is a
    // dozen texel fetches a pixel, the costliest thing a frame does on a mobile GPU.
    @location(2) @interpolate(flat) bounds: vec4<f32>,
    // The thickness, and the wave's thickness in device pixels.
    @location(3) @interpolate(flat) thicknesses: vec2<f32>,
}

@vertex
fn vs_underline(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> UnderlineVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let underline = load_underline(instance_id);

    var out = UnderlineVarying();
    let clipped = clip_to_mask(unit_vertex, underline.bounds, underline.content_mask);
    out.position = to_device_position_impl(clipped.position);
    out.color = hsla_to_rgba(underline.color);
    out.underline_id = instance_id | select(0u, SIMPLE_PRIMITIVE_FLAG, underline.wavy == 0u);
    out.bounds = vec4<f32>(underline.bounds.origin, underline.bounds.size);
    out.thicknesses = vec2<f32>(underline.thickness, underline.wave_thickness);
    return out;
}

@fragment
fn fs_underline(input: UnderlineVarying) -> @location(0) vec4<f32> {
    const WAVE_FREQUENCY: f32 = 2.0;
    const WAVE_HEIGHT_RATIO: f32 = 0.8;

    if ((input.underline_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
        return blend_color(input.color, input.color.a);
    }

    var underline: Underline;
    underline.bounds = Bounds(input.bounds.xy, input.bounds.zw);
    underline.thickness = input.thicknesses.x;
    underline.wave_thickness = input.thicknesses.y;
    let half_thickness = underline.thickness * 0.5;

    let st = (input.position.xy - underline.bounds.origin) / underline.bounds.size.y - vec2<f32>(0.0, 0.5);
    let frequency = M_PI_F * WAVE_FREQUENCY * underline.wave_thickness / underline.bounds.size.y;
    let amplitude = (underline.wave_thickness * WAVE_HEIGHT_RATIO) / underline.bounds.size.y;

    let sine = sin(st.x * frequency) * amplitude;
    let dSine = cos(st.x * frequency) * amplitude * frequency;
    let distance = (st.y - sine) / sqrt(1.0 + dSine * dSine);
    let distance_in_pixels = distance * underline.bounds.size.y;
    let distance_from_top_border = distance_in_pixels - half_thickness;
    let distance_from_bottom_border = distance_in_pixels + half_thickness;
    let alpha = saturate(0.5 - max(-distance_from_bottom_border, distance_from_top_border));
    return blend_color(input.color, alpha * input.color.a);
}

// --- monochrome sprites --- //

struct MonochromeSprite {
    order: u32,
    pad: u32,
    tile: AtlasTile,
    bounds: Bounds,
    content_mask: Bounds,
    color: Hsla,
    transformation: TransformationMatrix,
}


struct MonoSpriteVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) tile_position: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) tile_texel_centers: vec4<f32>,
    @location(3) clip_distances: vec4<f32>,
}

@vertex
fn vs_mono_sprite(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> MonoSpriteVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let sprite = load_mono_sprite(instance_id);

    var out = MonoSpriteVarying();
    out.position = to_device_position_transformed(unit_vertex, sprite.bounds, sprite.transformation);

    out.tile_position = to_tile_position(unit_vertex, sprite.tile);
    out.color = hsla_to_rgba(sprite.color);
    out.clip_distances = distance_from_clip_rect_transformed(unit_vertex, sprite.bounds, sprite.content_mask, sprite.transformation);
    out.tile_texel_centers = tile_texel_centers(sprite.tile);
    return out;
}

@fragment
fn fs_mono_sprite(input: MonoSpriteVarying) -> @location(0) vec4<f32> {
    // A sprite drawn bigger than its tile, or rotated, samples past its outermost texel centers.
    let tile_position = clamp(
        input.tile_position, input.tile_texel_centers.xy, input.tile_texel_centers.zw);
    let sample = textureSample(t_sprite, s_sprite, tile_position).r;
    let alpha_corrected = apply_contrast_and_gamma_correction(sample, input.color.rgb, gamma_params.grayscale_enhanced_contrast, gamma_params.gamma_ratios);

    // Alpha clip after using the derivatives.
    if (any(input.clip_distances < vec4<f32>(0.0))) {
        return vec4<f32>(0.0);
    }

    return blend_color(input.color, alpha_corrected);
}

// --- polychrome sprites --- //

struct PolychromeSprite {
    order: u32,
    pad: u32,
    tile: AtlasTile,
    grayscale: u32,
    opacity: f32,
    bounds: Bounds,
    content_mask: Bounds,
    corner_radii: Corners,
}


struct PolySpriteVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) tile_position: vec2<f32>,
    @location(1) @interpolate(flat) sprite_id: u32,
    @location(2) @interpolate(flat) opacity: f32,
    @location(3) @interpolate(flat) tile_texel_centers: vec4<f32>,
    // What the fragment stage needs of the instance, so that it doesn't read the
    // instance again for every pixel: where instances travel in a texture, that is a
    // dozen texel fetches a pixel, the costliest thing a frame does on a mobile GPU.
    @location(4) @interpolate(flat) bounds: vec4<f32>,
    @location(5) @interpolate(flat) corner_radii: vec4<f32>,
    @location(6) @interpolate(flat) grayscale: u32,
}

// The texture coordinates of the centers of a tile's first and last texels. Sampling between
// them never reaches past the tile, so filtering doesn't blend in what's next to it in the atlas.
fn tile_texel_centers(tile: AtlasTile) -> vec4<f32> {
    let atlas_size = vec2<f32>(textureDimensions(t_sprite, 0));
    let first = vec2<f32>(tile.bounds.origin) + 0.5;
    let last = vec2<f32>(tile.bounds.origin) + vec2<f32>(tile.bounds.size) - 0.5;
    return vec4<f32>(first, last) / atlas_size.xyxy;
}

@vertex
fn vs_poly_sprite(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> PolySpriteVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let sprite = load_poly_sprite(instance_id);

    var out = PolySpriteVarying();
    let clipped = clip_to_mask(unit_vertex, sprite.bounds, sprite.content_mask);
    out.position = to_device_position_impl(clipped.position);
    out.tile_position = to_tile_position(clipped.unit_vertex, sprite.tile);
    let simple = !has_rounded_corners(sprite.corner_radii) && sprite.grayscale == 0u;
    out.sprite_id = instance_id | select(0u, SIMPLE_PRIMITIVE_FLAG, simple);
    out.opacity = sprite.opacity;
    out.tile_texel_centers = tile_texel_centers(sprite.tile);
    out.bounds = vec4<f32>(sprite.bounds.origin, sprite.bounds.size);
    out.corner_radii = corners_to_vec4(sprite.corner_radii);
    out.grayscale = sprite.grayscale;
    return out;
}

@fragment
fn fs_poly_sprite(input: PolySpriteVarying) -> @location(0) vec4<f32> {
    // An image drawn bigger than it is samples past its outermost texel centers.
    let tile_position = clamp(
        input.tile_position, input.tile_texel_centers.xy, input.tile_texel_centers.zw);
    var color = textureSample(t_sprite, s_sprite, tile_position);
    if ((input.sprite_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
        return blend_color(color, input.opacity);
    }

    if (input.grayscale != 0u) {
        color = vec4<f32>(vec3<f32>(dot(color.rgb, GRAYSCALE_FACTORS)), color.a);
    }
    let distance = quad_sdf(input.position.xy, Bounds(input.bounds.xy, input.bounds.zw),
        vec4_to_corners(input.corner_radii));
    return blend_color(color, input.opacity * saturate(0.5 - distance));
}

// --- composites --- //

struct Composite {
    bounds: Bounds,
    opacity: f32,
    pad: u32,
}

struct CompositeVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) origin: vec2<f32>,
    @location(1) @interpolate(flat) opacity: f32,
}

@vertex
fn vs_composite(@builtin(vertex_index) vertex_id: u32, @builtin(instance_index) instance_id: u32) -> CompositeVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));
    let composite = load_composite(instance_id);

    var out = CompositeVarying();
    out.position = to_device_position(unit_vertex, composite.bounds);
    out.origin = composite.bounds.origin;
    out.opacity = composite.opacity;
    return out;
}

// Always outputs premultiplied colors. The composite is in whole device pixels, so each pixel has
// its own texel.
@fragment
fn fs_composite(input: CompositeVarying) -> @location(0) vec4<f32> {
    return textureLoad(t_sprite, vec2<i32>(input.position.xy - input.origin), 0) * input.opacity;
}

// --- surfaces --- //

struct SurfaceParams {
    bounds: Bounds,
    content_mask: Bounds,
}

@group(1) @binding(0) var<uniform> surface_locals: SurfaceParams;
@group(1) @binding(1) var t_y: texture_2d<f32>;
@group(1) @binding(2) var t_cb_cr: texture_2d<f32>;
@group(1) @binding(3) var s_surface: sampler;

const ycbcr_to_RGB = mat4x4<f32>(
    vec4<f32>( 1.0000f,  1.0000f,  1.0000f, 0.0),
    vec4<f32>( 0.0000f, -0.3441f,  1.7720f, 0.0),
    vec4<f32>( 1.4020f, -0.7141f,  0.0000f, 0.0),
    vec4<f32>(-0.7010f,  0.5291f, -0.8860f, 1.0),
);

struct SurfaceVarying {
    @builtin(position) position: vec4<f32>,
    @location(0) texture_position: vec2<f32>,
}

@vertex
fn vs_surface(@builtin(vertex_index) vertex_id: u32) -> SurfaceVarying {
    let unit_vertex = vec2<f32>(f32(vertex_id & 1u), 0.5 * f32(vertex_id & 2u));

    var out = SurfaceVarying();
    let clipped = clip_to_mask(unit_vertex, surface_locals.bounds, surface_locals.content_mask);
    out.position = to_device_position_impl(clipped.position);
    // The whole texture is copied, so sample at the vertex's position within the unclipped bounds.
    out.texture_position = clipped.unit_vertex;
    return out;
}

@fragment
fn fs_surface(input: SurfaceVarying) -> @location(0) vec4<f32> {
    let y_cb_cr = vec4<f32>(
        textureSampleLevel(t_y, s_surface, input.texture_position, 0.0).r,
        textureSampleLevel(t_cb_cr, s_surface, input.texture_position, 0.0).rg,
        1.0);

    return ycbcr_to_RGB * y_cb_cr;
}
