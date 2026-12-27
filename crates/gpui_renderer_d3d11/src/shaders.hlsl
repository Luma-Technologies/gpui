cbuffer GlobalParams: register(b0) {
    float4 gamma_ratios;
    float2 global_viewport_size;
    float grayscale_enhanced_contrast;
    float subpixel_enhanced_contrast;
    uint is_bgr;
    float depth_scale;
    uint2 global_pad;
};

cbuffer BatchParams: register(b1) {
    uint batch_start_index;
    uint3 batch_pad;
};

Texture2D<float4> t_sprite: register(t0);
SamplerState s_sprite: register(s0);

struct SubpixelSpriteFragmentOutput {
    float4 foreground : SV_Target0;
    float4 alpha : SV_Target1;
};

struct Bounds {
    float2 origin;
    float2 size;
};

struct Corners {
    float top_left;
    float top_right;
    float bottom_right;
    float bottom_left;
};

struct Edges {
    float top;
    float right;
    float bottom;
    float left;
};

struct Hsla {
    float h;
    float s;
    float l;
    float a;
};

struct LinearColorStop {
    Hsla color;
    float percentage;
};

struct Background {
    // 0u is Solid
    // 1u is LinearGradient
    // 2u is PatternSlash
    uint tag;
    // 0u is sRGB color
    // 1u is Oklab color
    uint color_space;
    Hsla solid;
    float gradient_angle_or_pattern_height;
    LinearColorStop colors[2];
    uint pad;
};

struct PreparedBackground {
    nointerpolation float4 color0: COLOR1;
    nointerpolation float4 color1: COLOR2;
    nointerpolation uint tag: TEXCOORD2;
};

struct AtlasTextureId {
    uint index;
    uint kind;
};

struct AtlasBounds {
    int2 origin;
    int2 size;
};

struct AtlasTile {
    AtlasTextureId texture_id;
    uint tile_id;
    uint padding;
    AtlasBounds bounds;
};

struct TransformationMatrix {
    float2x2 rotation_scale;
    float2 translation;
};

static const float M_PI_F = 3.141592653f;
static const float3 GRAYSCALE_FACTORS = float3(0.2126f, 0.7152f, 0.0722f);

static const uint SIMPLE_PRIMITIVE_FLAG = 1u << 31;

float4 to_device_position_impl(float2 position) {
    float2 device_position = position / global_viewport_size * float2(2.0, -2.0) + float2(-1.0, 1.0);
    return float4(device_position, 0., 1.);
}

float4 to_device_position(float2 unit_vertex, Bounds bounds) {
    float2 position = unit_vertex * bounds.size + bounds.origin;
    return to_device_position_impl(position);
}

float quad_depth(uint quad_id) {
    return saturate(float(quad_id + 1u) * depth_scale);
}

static const float4 CULLED_POSITION = float4(0.0, 0.0, 0.0, 1.0);

float4 distance_from_clip_rect_impl(float2 position, Bounds clip_bounds) {
    float2 tl = position - clip_bounds.origin;
    float2 br = clip_bounds.origin + clip_bounds.size - position;
    return float4(tl.x, br.x, tl.y, br.y);
}

float4 distance_from_clip_rect_transformed(float2 unit_vertex, Bounds bounds, Bounds clip_bounds, TransformationMatrix transformation) {
    float2 position = unit_vertex * bounds.size + bounds.origin;
    float2 transformed = mul(position, transformation.rotation_scale) + transformation.translation;
    return distance_from_clip_rect_impl(transformed, clip_bounds);
}

struct ClippedVertex {
    float2 position;
    // The corner as a fraction of the original bounds.
    float2 unit_vertex;
};

ClippedVertex clip_to_mask(float2 unit_vertex, Bounds bounds, Bounds mask) {
    float2 origin = max(bounds.origin, mask.origin);
    float2 corner = min(bounds.origin + bounds.size, mask.origin + mask.size);
    float2 size = max(corner - origin, float2(0.0, 0.0));

    ClippedVertex result;
    result.position = origin + unit_vertex * size;
    result.unit_vertex = (result.position - bounds.origin) / bounds.size;
    return result;
}

// Convert linear RGB to sRGB
float3 linear_to_srgb(float3 color) {
    return pow(color, float3(1.0 / 2.2, 1.0 / 2.2, 1.0 / 2.2));
}

// Convert sRGB to linear RGB
float3 srgb_to_linear(float3 color) {
    return pow(color, float3(2.2, 2.2, 2.2));
}

/// Hsla to sRGB conversion.
float4 hsla_to_rgba(Hsla hsla) {
    float h = hsla.h * 6.0; // Now, it's an angle but scaled in [0, 6) range
    float s = hsla.s;
    float l = hsla.l;
    float a = hsla.a;

    float c = (1.0 - abs(2.0 * l - 1.0)) * s;
    float x = c * (1.0 - abs(fmod(h, 2.0) - 1.0));
    float m = l - c / 2.0;

    float r = 0.0;
    float g = 0.0;
    float b = 0.0;

    if (h >= 0.0 && h < 1.0) {
        r = c;
        g = x;
        b = 0.0;
    } else if (h >= 1.0 && h < 2.0) {
        r = x;
        g = c;
        b = 0.0;
    } else if (h >= 2.0 && h < 3.0) {
        r = 0.0;
        g = c;
        b = x;
    } else if (h >= 3.0 && h < 4.0) {
        r = 0.0;
        g = x;
        b = c;
    } else if (h >= 4.0 && h < 5.0) {
        r = x;
        g = 0.0;
        b = c;
    } else {
        r = c;
        g = 0.0;
        b = x;
    }

    float4 rgba;
    rgba.x = (r + m);
    rgba.y = (g + m);
    rgba.z = (b + m);
    rgba.w = a;
    return rgba;
}

// Converts a sRGB color to the Oklab color space.
// Reference: https://bottosson.github.io/posts/oklab/#converting-from-linear-srgb-to-oklab
float4 srgb_to_oklab(float4 color) {
    // Convert non-linear sRGB to linear sRGB
    color = float4(srgb_to_linear(color.rgb), color.a);

    float l = 0.4122214708 * color.r + 0.5363325363 * color.g + 0.0514459929 * color.b;
    float m = 0.2119034982 * color.r + 0.6806995451 * color.g + 0.1073969566 * color.b;
    float s = 0.0883024619 * color.r + 0.2817188376 * color.g + 0.6299787005 * color.b;

    float l_ = pow(l, 1.0/3.0);
    float m_ = pow(m, 1.0/3.0);
    float s_ = pow(s, 1.0/3.0);

    return float4(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        color.a
    );
}

// Converts an Oklab color to the sRGB color space.
float4 oklab_to_srgb(float4 color) {
    float l_ = color.r + 0.3963377774 * color.g + 0.2158037573 * color.b;
    float m_ = color.r - 0.1055613458 * color.g - 0.0638541728 * color.b;
    float s_ = color.r - 0.0894841775 * color.g - 1.2914855480 * color.b;

    float l = l_ * l_ * l_;
    float m = m_ * m_ * m_;
    float s = s_ * s_ * s_;

    float3 linear_rgb = float3(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    );

    // Convert linear sRGB to non-linear sRGB
    return float4(linear_to_srgb(linear_rgb), color.a);
}

float4 over(float4 below, float4 above) {
    float alpha = above.a + below.a * (1.0 - above.a);
    float3 premultiplied = above.rgb * above.a + below.rgb * below.a * (1.0 - above.a);
    return float4(premultiplied / (alpha == 0.0 ? 1.0 : alpha), alpha);
}

float2 to_tile_position(float2 unit_vertex, AtlasTile tile) {
    float2 atlas_size;
    t_sprite.GetDimensions(atlas_size.x, atlas_size.y);
    return (float2(tile.bounds.origin) + unit_vertex * float2(tile.bounds.size)) / atlas_size;
}

// Selects corner radius based on quadrant.
float pick_corner_radius(float2 center_to_point, Corners corner_radii) {
    if (center_to_point.x < 0.) {
        if (center_to_point.y < 0.) {
            return corner_radii.top_left;
        } else {
            return corner_radii.bottom_left;
        }
    } else {
        if (center_to_point.y < 0.) {
            return corner_radii.top_right;
        } else {
            return corner_radii.bottom_right;
        }
    }
}

float4 to_device_position_transformed(float2 unit_vertex, Bounds bounds,
                                      TransformationMatrix transformation) {
    float2 position = unit_vertex * bounds.size + bounds.origin;
    float2 transformed = mul(position, transformation.rotation_scale) + transformation.translation;
    float2 device_position = transformed / global_viewport_size * float2(2.0, -2.0) + float2(-1.0, 1.0);
    return float4(device_position, 0.0, 1.0);
}

// Implementation of quad signed distance field
float quad_sdf_impl(float2 corner_center_to_point, float corner_radius) {
    if (corner_radius == 0.0) {
        // Fast path for unrounded corners
        return max(corner_center_to_point.x, corner_center_to_point.y);
    } else {
        // Signed distance of the point from a quad that is inset by corner_radius
        // It is negative inside this quad, and positive outside
        float signed_distance_to_inset_quad =
            // 0 inside the inset quad, and positive outside
            length(max(float2(0.0, 0.0), corner_center_to_point)) +
            // 0 outside the inset quad, and negative inside
            min(0.0, max(corner_center_to_point.x, corner_center_to_point.y));

        return signed_distance_to_inset_quad - corner_radius;
    }
}

float quad_sdf(float2 pt, Bounds bounds, Corners corner_radii) {
    float2 half_size = bounds.size / 2.;
    float2 center = bounds.origin + half_size;
    float2 center_to_point = pt - center;
    float corner_radius = pick_corner_radius(center_to_point, corner_radii);
    float2 corner_to_point = abs(center_to_point) - half_size;
    float2 corner_center_to_point = corner_to_point + corner_radius;
    return quad_sdf_impl(corner_center_to_point, corner_radius);
}

PreparedBackground prepare_background(Background background) {
    PreparedBackground output;
    output.tag = background.tag;
    output.color1 = float4(0.0, 0.0, 0.0, 0.0);

    if (background.tag == 1) {
        output.color0 = hsla_to_rgba(background.colors[0].color);
        output.color1 = hsla_to_rgba(background.colors[1].color);
        // Interpolating in Oklab means converting the endpoints once rather
        // than at every stop evaluation.
        if (background.color_space == 1) {
            output.color0 = srgb_to_oklab(output.color0);
            output.color1 = srgb_to_oklab(output.color1);
        }
    } else {
        output.color0 = hsla_to_rgba(background.solid);
    }

    return output;
}

// Ordered (Bayer 4x4) dither threshold, remapped to [-1, +1].
float dither_offset(float2 position) {
    uint2 cell = uint2(position) & 3u;
    uint z = cell.x ^ cell.y;
    uint threshold = ((z & 1u) << 3)
        | ((cell.y & 1u) << 2)
        | (z & 2u)
        | ((cell.y & 2u) >> 1);
    return (float(threshold) + 0.5) * (1.0 / 8.0) - 1.0;
}

float4 background_color(PreparedBackground prepared, Background background, Bounds bounds,
                        float2 position) {
    float4 color = prepared.color0;
    if (prepared.tag == 0u) {
        return color;
    }

    switch (prepared.tag) {
        case 1: {
            // -90 degrees to match the CSS gradient angle.
            float radians = (fmod(background.gradient_angle_or_pattern_height, 360.0) - 90.0)
                * (M_PI_F / 180.0);
            float2 direction = float2(cos(radians), sin(radians));
            float extent = dot(abs(direction), bounds.size);
            float t = 0.0;
            if (extent > 0.0) {
                float2 center = bounds.origin + bounds.size * 0.5;
                float progress = 0.5 + dot(position - center, direction) / extent;
                float start = background.colors[0].percentage;
                float end = background.colors[1].percentage;
                if (end > start) {
                    t = saturate((progress - start) / (end - start));
                } else {
                    t = step(start, progress);
                }
            }
            color = lerp(prepared.color0, prepared.color1, t);
            if (background.color_space == 1) {
                color = oklab_to_srgb(color);
            }

            // Dither to reduce banding in gradients (especially dark/alpha).
            float dither = dither_offset(position);
            color.rgb += dither * 1.0 / 255.0;
            color.a   += dither * 1.5 / 255.0;
            break;
        }
        case 2: {
            float pattern_height_encoded = background.gradient_angle_or_pattern_height;
            float pattern_width = (pattern_height_encoded / 65535.0) / 255.0;
            float pattern_interval = fmod(pattern_height_encoded, 65535.0) / 255.0;
            float pattern_height = pattern_width + pattern_interval;
            // Only the rotated x coordinate is used, and a row-vector multiply
            // by the rotation reduces it to dot(v, float2(cos a, sin a)).
            float stripe_angle = M_PI_F / 4.0;
            float2 stripe_direction = float2(cos(stripe_angle), sin(stripe_angle));
            float pattern_period = pattern_height * sin(stripe_angle);
            float threshold = pattern_period * (pattern_width / pattern_height) / 2.0;
            float pattern = fmod(dot(position - bounds.origin, stripe_direction), pattern_period);
            float distance = min(pattern, pattern_period - pattern) - threshold;
            color.a *= saturate(0.5 - distance);
            break;
        }
        case 3: {
            // checkerboard
            float cell_size = background.gradient_angle_or_pattern_height;
            float2 relative_position = position - bounds.origin;
            float x_index = floor(relative_position.x / cell_size);
            float y_index = floor(relative_position.y / cell_size);
            color.a *= saturate((x_index + y_index) % 2.0);
            break;
        }
    }

    return color;
}

// Returns the dash velocity of a corner given the dash velocity of the two
// sides, by returning the slower velocity (larger dashes).
//
// Since 0 is used for dash velocity when the border width is 0 (instead of
// +inf), this returns the other dash velocity in that case.
//
// An alternative to this might be to appropriately interpolate the dash
// velocity around the corner, but that seems overcomplicated.
float corner_dash_velocity(float dv1, float dv2) {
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
float dash_alpha(
    float t, float period, float length, float dash_velocity,
    float antialias_threshold
) {
    float half_period = period / 2.0;
    float half_length = length / 2.0;
    // Value in [-half_period, half_period]
    // The dash is in [-half_length, half_length]
    float centered = fmod(t + half_period - half_length, period) - half_period;
    // Signed distance for the dash, negative values are inside the dash
    float signed_distance = abs(centered) - half_length;
    // Antialiased alpha based on the signed distance
    return saturate(antialias_threshold - signed_distance / dash_velocity);
}

// This approximates distance to the nearest point to a quarter ellipse in a way
// that is sufficient for anti-aliasing when the ellipse is not very eccentric.
// The components of `point` are expected to be positive.
//
// Negative on the outside and positive on the inside.
float quarter_ellipse_sdf(float2 pt, float2 radii) {
    // Scale the space to treat the ellipse like a unit circle
    float2 circle_vec = pt / radii;
    float unit_circle_sdf = length(circle_vec) - 1.0;
    // Approximate up-scaling of the length by using the average of the radii.
    //
    // TODO: A better solution would be to use the gradient of the implicit
    // function for an ellipse to approximate a scaling factor.
    return unit_circle_sdf * (radii.x + radii.y) * -0.5;
}

/*
**
**              Quads
**
*/

struct Quad {
    uint order;
    uint border_style;
    Bounds bounds;
    Bounds content_mask;
    Background background;
    Hsla border_color;
    Corners corner_radii;
    Edges border_widths;
};

bool has_rounded_corners(Corners corner_radii) {
    return corner_radii.top_left != 0.0
        || corner_radii.top_right != 0.0
        || corner_radii.bottom_right != 0.0
        || corner_radii.bottom_left != 0.0;
}

bool has_border(Edges border_widths) {
    return border_widths.top != 0.0
        || border_widths.right != 0.0
        || border_widths.bottom != 0.0
        || border_widths.left != 0.0;
}

bool is_shaped(Quad quad) {
    return has_rounded_corners(quad.corner_radii) || has_border(quad.border_widths);
}

struct QuadFragmentInput {
    nointerpolation uint quad_id: TEXCOORD0;
    float4 position: SV_Position;
    nointerpolation float4 border_color: COLOR0;
    PreparedBackground background;
};

// Opaque rectangles are drawn by the opaque pass instead of the quad pass.
bool is_opaque_rectangle(Quad quad) {
    return quad.background.tag == 0u
        && quad.background.solid.a >= 1.0
        && !has_rounded_corners(quad.corner_radii)
        && !has_border(quad.border_widths);
}

StructuredBuffer<Quad> quads: register(t1);

QuadFragmentInput quad_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    uint quad_id = batch_start_index + instance_id;
    Quad quad = quads[quad_id];

    if (is_opaque_rectangle(quad)) {
        QuadFragmentInput culled = (QuadFragmentInput)0;
        culled.position = CULLED_POSITION;
        return culled;
    }

    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    ClippedVertex vertex = clip_to_mask(unit_vertex, quad.bounds, quad.content_mask);
    float4 device_position = to_device_position_impl(vertex.position);

    float4 border_color = hsla_to_rgba(quad.border_color);

    QuadFragmentInput output;
    output.position = device_position;
    output.position.z = quad_depth(quad_id);
    output.border_color = border_color;
    bool simple = !is_shaped(quad) && quad.background.tag == 0u;
    output.quad_id = quad_id | (simple ? SIMPLE_PRIMITIVE_FLAG : 0u);
    output.background = prepare_background(quad.background);
    return output;
}

float4 quad_fragment(QuadFragmentInput input): SV_Target {
    if ((input.quad_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
        return input.background.color0;
    }

    Quad quad = quads[input.quad_id];
    float4 background =
        background_color(input.background, quad.background, quad.bounds, input.position.xy);
    bool unrounded = !has_rounded_corners(quad.corner_radii);

    float2 size = quad.bounds.size;
    float2 half_size = size / 2.;
    float2 the_point = input.position.xy - quad.bounds.origin;
    float2 center_to_point = the_point - half_size;

    // Signed distance field threshold for inclusion of pixels. 0.5 is the
    // minimum distance between the center of the pixel and the edge.
    const float antialias_threshold = 0.5;

    // Radius of the nearest corner
    float corner_radius = pick_corner_radius(center_to_point, quad.corner_radii);

    float2 border = float2(
        center_to_point.x < 0.0 ? quad.border_widths.left : quad.border_widths.right,
        center_to_point.y < 0.0 ? quad.border_widths.top : quad.border_widths.bottom
    );

    // 0-width borders are reduced so that `inner_sdf >= antialias_threshold`.
    // The purpose of this is to not draw antialiasing pixels in this case.
    float2 reduced_border = float2(
        border.x == 0.0 ? -antialias_threshold : border.x,
        border.y == 0.0 ? -antialias_threshold : border.y
    );

    // Vector from the corner of the quad bounds to the point, after mirroring
    // the point into the bottom right quadrant. Both components are <= 0.
    float2 corner_to_point = abs(center_to_point) - half_size;

    // Vector from the point to the center of the rounded corner's circle, also
    // mirrored into bottom right quadrant.
    float2 corner_center_to_point = corner_to_point + corner_radius;

    // Whether the nearest point on the border is rounded
    bool is_near_rounded_corner =
        corner_center_to_point.x >= 0.0 &&
        corner_center_to_point.y >= 0.0;

    // Vector from straight border inner corner to point.
    //
    // 0-width borders are turned into width -1 so that inner_sdf is > 1.0 near
    // the border. Without this, antialiasing pixels would be drawn.
    float2 straight_border_inner_corner_to_point = corner_to_point + reduced_border;

    // Whether the point is beyond the inner edge of the straight border
    bool is_beyond_inner_straight_border =
        straight_border_inner_corner_to_point.x > 0.0 ||
        straight_border_inner_corner_to_point.y > 0.0;

    // Whether the point is far enough inside the quad, such that the pixels are
    // not affected by the straight border.
    bool is_within_inner_straight_border =
        straight_border_inner_corner_to_point.x < -antialias_threshold &&
        straight_border_inner_corner_to_point.y < -antialias_threshold;

    // Fast path for points that must be part of the background
    if (is_within_inner_straight_border && !is_near_rounded_corner) {
        return background;
    }

    // Signed distance of the point to the outside edge of the quad's border
    float outer_sdf = quad_sdf_impl(corner_center_to_point, corner_radius);

    // Approximate signed distance of the point to the inside edge of the quad's
    // border. It is negative outside this edge (within the border), and
    // positive inside.
    //
    // This is not always an accurate signed distance:
    // * The rounded portions with varying border width use an approximation of
    //   nearest-point-on-ellipse.
    // * When it is quickly known to be outside the edge, -1.0 is used.
    float inner_sdf = 0.0;
    if (corner_center_to_point.x <= 0.0 || corner_center_to_point.y <= 0.0) {
        // Fast paths for straight borders
        inner_sdf = -max(straight_border_inner_corner_to_point.x,
                        straight_border_inner_corner_to_point.y);
    } else if (is_beyond_inner_straight_border) {
        // Fast path for points that must be outside the inner edge
        inner_sdf = -1.0;
    } else if (reduced_border.x == reduced_border.y) {
        // Fast path for circular inner edge.
        inner_sdf = -(outer_sdf + reduced_border.x);
    } else {
        float2 ellipse_radii = max(float2(0.0, 0.0), float2(corner_radius, corner_radius) - reduced_border);
        inner_sdf = quarter_ellipse_sdf(corner_center_to_point, ellipse_radii);
    }

    // Negative when inside the border
    float border_sdf = max(inner_sdf, outer_sdf);

    float4 color = background;
    if (border_sdf < antialias_threshold) {
        float4 border_color = input.border_color;
        // Dashed border logic when border_style == 1
        if (quad.border_style == 1) {
            // Position along the perimeter in "dash space", where each dash
            // period has length 1
            float t = 0.0;

            // Total number of dash periods, so that the dash spacing can be
            // adjusted to evenly divide it
            float max_t = 0.0;

            // Border width is proportional to dash size. This is the behavior
            // used by browsers, but also avoids dashes from different segments
            // overlapping when dash size is smaller than the border width.
            //
            // Dash pattern: (2 * border width) dash, (1 * border width) gap
            const float dash_length_per_width = 2.0;
            const float dash_gap_per_width = 1.0;
            const float dash_period_per_width = dash_length_per_width + dash_gap_per_width;

            // Since the dash size is determined by border width, the density of
            // dashes varies. Multiplying a pixel distance by this returns a
            // position in dash space - it has units (dash period / pixels). So
            // a dash velocity of (1 / 10) is 1 dash every 10 pixels.
            float dash_velocity = 0.0;

            // Dividing this by the border width gives the dash velocity
            const float dv_numerator = 1.0 / dash_period_per_width;

            if (unrounded) {
                // When corners aren't rounded, the dashes are separately laid
                // out on each straight line, rather than around the whole
                // perimeter. This way each line starts and ends with a dash.
                bool is_horizontal = corner_center_to_point.x < corner_center_to_point.y;
                // Choosing the right border width for dashed borders.
                // TODO: A better solution exists taking a look at the whole file.
                // this does not fix single dashed borders at the corners
                float2 dashed_border = float2(
                    max(quad.border_widths.bottom, quad.border_widths.top),
                    max(quad.border_widths.right, quad.border_widths.left)
                );
                float border_width = is_horizontal ? dashed_border.x : dashed_border.y;
                dash_velocity = dv_numerator / border_width;
                t = is_horizontal ? the_point.x : the_point.y;
                t *= dash_velocity;
                max_t = is_horizontal ? size.x : size.y;
                max_t *= dash_velocity;
            } else {
                // When corners are rounded, the dashes are laid out clockwise
                // around the whole perimeter.

                float r_tr = quad.corner_radii.top_right;
                float r_br = quad.corner_radii.bottom_right;
                float r_bl = quad.corner_radii.bottom_left;
                float r_tl = quad.corner_radii.top_left;

                float w_t = quad.border_widths.top;
                float w_r = quad.border_widths.right;
                float w_b = quad.border_widths.bottom;
                float w_l = quad.border_widths.left;

                // Straight side dash velocities
                float dv_t = w_t <= 0.0 ? 0.0 : dv_numerator / w_t;
                float dv_r = w_r <= 0.0 ? 0.0 : dv_numerator / w_r;
                float dv_b = w_b <= 0.0 ? 0.0 : dv_numerator / w_b;
                float dv_l = w_l <= 0.0 ? 0.0 : dv_numerator / w_l;

                // Straight side lengths in dash space
                float s_t = (size.x - r_tl - r_tr) * dv_t;
                float s_r = (size.y - r_tr - r_br) * dv_r;
                float s_b = (size.x - r_br - r_bl) * dv_b;
                float s_l = (size.y - r_bl - r_tl) * dv_l;

                float corner_dash_velocity_tr = corner_dash_velocity(dv_t, dv_r);
                float corner_dash_velocity_br = corner_dash_velocity(dv_b, dv_r);
                float corner_dash_velocity_bl = corner_dash_velocity(dv_b, dv_l);
                float corner_dash_velocity_tl = corner_dash_velocity(dv_t, dv_l);

                // Corner lengths in dash space
                float c_tr = r_tr * (M_PI_F / 2.0) * corner_dash_velocity_tr;
                float c_br = r_br * (M_PI_F / 2.0) * corner_dash_velocity_br;
                float c_bl = r_bl * (M_PI_F / 2.0) * corner_dash_velocity_bl;
                float c_tl = r_tl * (M_PI_F / 2.0) * corner_dash_velocity_tl;

                // Cumulative dash space upto each segment
                float upto_tr = s_t;
                float upto_r = upto_tr + c_tr;
                float upto_br = upto_r + s_r;
                float upto_b = upto_br + c_br;
                float upto_bl = upto_b + s_b;
                float upto_l = upto_bl + c_bl;
                float upto_tl = upto_l + s_l;
                max_t = upto_tl + c_tl;

                if (is_near_rounded_corner) {
                    float radians = atan2(corner_center_to_point.y, corner_center_to_point.x);
                    float corner_t = radians * corner_radius;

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
                            // Subtracted because radians is pi/1 to 0 when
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
                    bool is_horizontal = corner_center_to_point.x < corner_center_to_point.y;
                    if (is_horizontal) {
                        if (center_to_point.y < 0.0) {
                            dash_velocity = dv_t;
                            t = (the_point.x - r_tl) * dash_velocity;
                        } else {
                            dash_velocity = dv_b;
                            t = upto_bl - (the_point.x - r_bl) * dash_velocity;
                        }
                    } else {
                        if (center_to_point.x < 0.0) {
                            dash_velocity = dv_l;
                            t = upto_tl - (the_point.y - r_tl) * dash_velocity;
                        } else {
                            dash_velocity = dv_r;
                            t = upto_r + (the_point.y - r_tr) * dash_velocity;
                        }
                    }
                }
            }
            float dash_length = dash_length_per_width / dash_period_per_width;
            float desired_dash_gap = dash_gap_per_width / dash_period_per_width;

            // Straight borders should start and end with a dash, so max_t is
            // reduced to cause this.
            max_t -= unrounded ? dash_length : 0.0;
            if (max_t >= 1.0) {
                // Adjust dash gap to evenly divide max_t
                float dash_count = floor(max_t);
                float dash_period = max_t / dash_count;
                border_color.a *= dash_alpha(t, dash_period, dash_length, dash_velocity, antialias_threshold);
            } else if (unrounded) {
                // When there isn't enough space for the full gap between the
                // two start / end dashes of a straight border, reduce gap to
                // make them fit.
                float dash_gap = max_t - dash_length;
                if (dash_gap > 0.0) {
                    float dash_period = dash_length + dash_gap;
                    border_color.a *= dash_alpha(t, dash_period, dash_length, dash_velocity, antialias_threshold);
                }
            }
        }

        border_color.a *= saturate(antialias_threshold - inner_sdf);
        color = over(background, border_color);
    }

    return color * float4(1.0, 1.0, 1.0, saturate(antialias_threshold - outer_sdf));
}

/*
**
**              Opaque quads
**
*/

struct OpaqueQuadFragmentInput {
    float4 position: SV_Position;
    nointerpolation float4 color: COLOR0;
};

OpaqueQuadFragmentInput opaque_quad_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    uint quad_id = batch_start_index - instance_id;
    Quad quad = quads[quad_id];

    OpaqueQuadFragmentInput output;
    if (!is_opaque_rectangle(quad)) {
        output.position = CULLED_POSITION;
        output.color = float4(0.0, 0.0, 0.0, 0.0);
        return output;
    }

    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    ClippedVertex vertex = clip_to_mask(unit_vertex, quad.bounds, quad.content_mask);

    output.position = to_device_position_impl(vertex.position);
    output.position.z = quad_depth(quad_id);
    output.color = hsla_to_rgba(quad.background.solid);
    return output;
}

float4 opaque_quad_fragment(OpaqueQuadFragmentInput input): SV_Target {
    return input.color;
}

/*
**
**              Shadows
**
*/

struct Shadow {
    uint order;
    float blur_radius;
    Bounds bounds;
    Corners corner_radii;
    Bounds content_mask;
    Hsla color;
    Bounds shape_bounds;
    Corners shape_corner_radii;
    uint inset;
    uint pad; // align to 8 bytes
};

struct PreparedBlurredRoundedRect {
    nointerpolation float4 shape: TEXCOORD1;
    nointerpolation float4 r1: TEXCOORD2;
    nointerpolation float4 exponent: TEXCOORD3;
    nointerpolation float4 scale: TEXCOORD4;
};

struct ShadowFragmentInput {
    nointerpolation uint shadow_id: TEXCOORD0;
    float4 position: SV_Position;
    nointerpolation float4 color: COLOR;
    PreparedBlurredRoundedRect blur;
};

StructuredBuffer<Shadow> shadows: register(t1);

float erf7(float x) {
    x = clamp(x, -10., 10.) * (2. / sqrt(M_PI_F));
    float xx = x * x;
    x = x + (0.24295 + (0.03395 + 0.0104 * xx) * xx) * (x * xx);
    return x / sqrt(1. + x * x);
}

// Raph Levien's blurred rounded rectangle approximation, whose blur s is sigma * sqrt(2):
// https://raphlinus.github.io/graphics/2020/04/21/blurred-rounded-rects.html
PreparedBlurredRoundedRect prepare_blurred_rounded_rect(float2 size, Corners corner_radii, float sigma) {
    float s = max(sigma * sqrt(2.), 1e-6);
    float s_inv = 1. / s;
    float min_edge = min(size.x, size.y);
    float r_max = 0.5 * min_edge;
    float4 radii = float4(corner_radii.top_left, corner_radii.top_right,
                          corner_radii.bottom_right, corner_radii.bottom_left);
    float4 r0 = min(sqrt(radii * radii + 1.15 * 1.15 * s * s), r_max);
    float4 r1 = min(sqrt(radii * radii + 4. * s * s), r_max);

    float2 half_extent = 0.5 * s_inv * size;
    float delta = 1.25 * s * (exp(-half_extent.x * half_extent.x) - exp(-half_extent.y * half_extent.y));
    float2 adjusted_size = float2(size.x + min(delta, 0.), size.y - max(delta, 0.));
    float4 peak = s_inv * 0.5 * (max(adjusted_size.x, adjusted_size.y) - 0.5 * radii);

    PreparedBlurredRoundedRect output;
    output.shape = float4(0.5 * adjusted_size, s_inv, min_edge);
    output.r1 = r1;
    output.exponent = 2. * r1 / r0;
    output.scale = 0.5 * float4(erf7(peak.x), erf7(peak.y), erf7(peak.z), erf7(peak.w));
    return output;
}

float pick_corner(float2 center_to_point, float4 values) {
    Corners corners = { values.x, values.y, values.z, values.w };
    return pick_corner_radius(center_to_point, corners);
}

float blurred_rounded_rect(float2 center_to_point, PreparedBlurredRoundedRect prepared) {
    float r1 = pick_corner(center_to_point, prepared.r1);
    float exponent = pick_corner(center_to_point, prepared.exponent);
    float scale = pick_corner(center_to_point, prepared.scale);
    float s_inv = prepared.shape.z;
    float min_edge = prepared.shape.w;

    float2 p0 = abs(center_to_point) - (prepared.shape.xy - r1);
    float2 p1 = max(p0, 0.);
    float d_pos;
    [branch] if (p1.x > 0. && p1.y > 0.) {
        d_pos = pow(pow(p1.x, exponent) + pow(p1.y, exponent), 1. / exponent);
    } else {
        d_pos = p1.x + p1.y;
    }

    float d_neg = min(max(p0.x, p0.y), 0.);
    float d = d_pos + d_neg - r1;
    return scale * (erf7(s_inv * (min_edge + d)) - erf7(s_inv * d));
}

ShadowFragmentInput shadow_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint shadow_id = batch_start_index + instance_id;
    Shadow shadow = shadows[shadow_id];

    ClippedVertex vertex = clip_to_mask(unit_vertex, shadow.bounds, shadow.content_mask);
    float4 device_position = to_device_position_impl(vertex.position);
    float4 color = hsla_to_rgba(shadow.color);

    ShadowFragmentInput output;
    output.position = device_position;
    output.color = color;
    output.shadow_id = shadow_id;
    output.blur = prepare_blurred_rounded_rect(shadow.shape_bounds.size, shadow.shape_corner_radii, shadow.blur_radius);

    return output;
}

float4 shadow_fragment(ShadowFragmentInput input): SV_TARGET {
    Shadow shadow = shadows[input.shadow_id];

    float alpha;
    if (shadow.blur_radius == 0.) {
        float distance = quad_sdf(input.position.xy, shadow.shape_bounds, shadow.shape_corner_radii);
        alpha = saturate(0.5 - distance);
    } else {
        float2 center = shadow.shape_bounds.origin + shadow.shape_bounds.size / 2.;
        alpha = blurred_rounded_rect(input.position.xy - center, input.blur);
    }

    if (shadow.inset != 0u) {
        // The inset shadow is the complement of the (blurred) hole rect, clipped to the element.
        // `saturate(0.5 - d)` gives a 1-pixel antialiased edge: d <= -0.5 -> 1, d >= 0.5 -> 0.
        alpha = 1.0 - alpha;
        float element_distance = quad_sdf(input.position.xy, shadow.bounds, shadow.corner_radii);
        alpha *= saturate(0.5 - element_distance);
    }

    return input.color * float4(1., 1., 1., alpha);
}

/*
**
**              Path Tiles
**
*/

struct PathCurve {
    float2 p0;
    float2 p1;
    float2 a;
    float2 b;
    float sign;
    uint pad;
};

struct PathTile {
    uint paint;
    uint curve_start;
    uint curve_count;
    int backdrop;
    float2 top_left;
    float2 bottom_right;
    float2 reference;
    float2 curves_top_left;
    float2 curves_bottom_right;
};

struct PathPaint {
    Bounds bounds;
    Bounds content_mask;
    Background color;
    uint even_odd;
    float stroke_radius;
};

StructuredBuffer<PathTile> path_tiles: register(t1);
StructuredBuffer<PathCurve> path_curves: register(t2);
StructuredBuffer<PathPaint> path_paints: register(t3);

struct PathTileFragmentInput {
    float4 position: SV_Position;
    nointerpolation uint tile_id: TEXCOORD0;
    nointerpolation float4 curve_box: TEXCOORD1;
    PreparedBackground background;
};

PathTileFragmentInput path_tile_vertex(uint vertex_id: SV_VertexID, uint tile_id: SV_InstanceID) {
    uint tile_index = batch_start_index + tile_id;
    PathTile tile = path_tiles[tile_index];
    PathPaint paint = path_paints[tile.paint];

    // Neighboring tiles store their shared edge as the same number, so clipping each corner on its
    // own gives them bit-identical edges, which the rasterizer neither overlaps nor leaves gaps
    // between. Interpolating from an origin and a size would not.
    float2 mask_top_left = paint.content_mask.origin;
    float2 mask_bottom_right = paint.content_mask.origin + paint.content_mask.size;
    float2 top_left = clamp(tile.top_left, mask_top_left, mask_bottom_right);
    float2 bottom_right = clamp(tile.bottom_right, top_left, mask_bottom_right);
    float2 position = float2(
        (vertex_id & 1u) != 0u ? bottom_right.x : top_left.x,
        (vertex_id & 2u) != 0u ? bottom_right.y : top_left.y);

    PathTileFragmentInput output;
    output.position = to_device_position_impl(position);
    output.tile_id = tile_index;
    output.curve_box = float4(tile.curves_top_left, tile.curves_bottom_right);
    output.background = prepare_background(paint.color);
    return output;
}

// Solves a*t^2 + b*t + c = 0 for the root in [0, 1] on a monotone piece.
float monotone_quadratic_root(float a, float b, float c, float direction) {
    float discriminant = max(b * b - 4.0 * a * c, 0.0);
    float denominator = b + direction * sqrt(discriminant);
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
void add_curve_winding(PathCurve curve, float2 center, inout float2 winding, inout float2 weight) {
    float min_x = min(curve.p0.x, curve.p1.x);
    float max_x = max(curve.p0.x, curve.p1.x);

    [branch]
    if (curve.p0.y <= center.y && center.y < curve.p1.y) {
        [branch]
        if (max_x <= center.x - 0.5) {
            winding.x += curve.sign;
        } else {
            float t = monotone_quadratic_root(curve.a.y, curve.b.y, curve.p0.y - center.y, 1.0);
            float x = (curve.a.x * t + curve.b.x) * t + curve.p0.x;
            float distance = center.x - x;
            winding.x += curve.sign * saturate(distance + 0.5);
            weight.x = max(weight.x, saturate(1.0 - 2.0 * abs(distance)));
        }
    }

    [branch]
    if (min_x <= center.x && center.x < max_x) {
        float direction = curve.p1.x > curve.p0.x ? 1.0 : -1.0;
        [branch]
        if (curve.p1.y <= center.y - 0.5) {
            winding.y -= curve.sign * direction;
        } else if (curve.p0.y < center.y + 0.5) {
            float t = monotone_quadratic_root(curve.a.x, curve.b.x, curve.p0.x - center.x, direction);
            float y = (curve.a.y * t + curve.b.y) * t + curve.p0.y;
            float distance = center.y - y;
            winding.y -= curve.sign * direction * saturate(distance + 0.5);
            weight.y = max(weight.y, saturate(1.0 - 2.0 * abs(distance)));
        }
    }
}

// The backdrop gives the unlisted curves' winding along a leftward ray from the tile's reference
// corner. We need it at the current pixel, along both leftward and upward rays. Because paths are
// closed, chains of unlisted curves can only begin or end where a listed curve does. So, we can
// compute the winding at the current pixel by correcting the backdrop for each listed endpoint
// between its ray and the pixel.
void correct_for_endpoint(float2 endpoint, float step, float2 reference, float2 center,
                          inout float2 winding) {
    if (endpoint.x <= reference.x) {
        winding.x -= step * (float(endpoint.y <= center.y) - float(endpoint.y <= reference.y));
    }
    if (endpoint.y <= reference.y && endpoint.x <= center.x) {
        winding.y += step;
    }
}

// Where `center` is relative to the nearest point of a segment.
float2 offset_from_segment(PathCurve segment, float2 center) {
    float2 offset = center - segment.p0;
    float length_squared = dot(segment.b, segment.b);
    float t = length_squared > 0.0 ? saturate(dot(offset, segment.b) / length_squared) : 0.0;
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

static const float ROW_SLOPE = 1.0 / 16.0;
static const float SHAPED_ROW_SLOPE = 1.0 / 8.0;
static const float HAIRLINE_ROW_SLOPE = 1.0 / 8.0;

// The positions on four rows that are before `end`. Both are relative to the pixel's center.
uint4 positions_before(float4 rows, float4 end) {
    float4 count = floor((end + 0.5) * 31.0 + rows + 0.5);
    return (uint4(1u, 1u, 1u, 1u) << uint4(clamp(count, 0.0, 31.0))) - 1u;
}

// Where the middles of four rows are, relative to the pixel's center.
float4 row_middles(uint row_group, float row_slope) {
    return (float4(0.5, 1.5, 2.5, 3.5) + 4.0 * float(row_group)) * row_slope - 0.5;
}

// `countbits` needs shader model 5, but we also support Direct3D 10.1.
uint4 count_bits(uint4 covered) {
    uint4 counts = covered - ((covered >> 1u) & 0x55555555u);
    counts = (counts & 0x33333333u) + ((counts >> 2u) & 0x33333333u);
    counts = (counts + (counts >> 4u)) & 0x0f0f0f0fu;
    return (counts * 0x01010101u) >> 24u;
}

// How many positions two groups of rows have marked.
float count_positions(uint4 first, uint4 second) {
    uint4 counts = count_bits(first) + count_bits(second);
    return float(counts.x + counts.y + counts.z + counts.w);
}

// An edge that is about straight within a pixel.
struct StraightEdge {
    float2 across;
    float across_slope;
    // How far it is from the pixel's center.
    float distance;
};

StraightEdge straight_edge(float2 normal, float distance, bool is_flat, float row_slope) {
    StraightEdge edge;
    edge.across = is_flat ? normal.yx : normal;
    edge.across_slope = edge.across.x + edge.across.y * row_slope;
    edge.across_slope = abs(edge.across_slope) < 1e-6 ? 1e-6 : edge.across_slope;
    edge.distance = distance;
    return edge;
}

// The positions on four rows that are inside of an edge.
uint4 positions_beside(StraightEdge edge, float4 rows) {
    uint4 before =
        positions_before(rows, (edge.distance - rows * edge.across.y) / edge.across_slope);
    return edge.across_slope > 0.0 ? before : ~before & 0x7fffffffu;
}

// Segments nearby flat ends don't cover anything beyond a cut. If they have one, `a` is its direction,
// and the sign is how far it is from the first point.
bool has_cut(PathCurve segment) {
    return segment.a.x != 0.0 || segment.a.y != 0.0;
}

// How far the cut of a segment is from a pixel's center.
float cut_distance(PathCurve segment, float2 center) {
    return segment.sign - dot(center - segment.p0, segment.a);
}

// Whether a piece of a stroke doesn't reach a pixel that no edge of a quadrilateral or cut does.
bool is_beyond_shape(PathCurve segment, float2 center) {
    return segment.sign == 0.0 || (has_cut(segment) && cut_distance(segment, center) < 0.0);
}

// How far the edge of a wide stroke is from the pixel's center.
float wide_edge_distance(PathCurve segment, float2 to_segment, float radius, float2 center) {
    float edge_distance = radius - length(to_segment);
    // Around the ends, it's curved. There, this is how much less it covers on average.
    float along = dot(center - segment.p0, segment.b);
    if (along <= 0.0 || along >= dot(segment.b, segment.b)) {
        edge_distance -= 1.0 / (24.0 * radius);
    }
    return edge_distance;
}

// `first` and `last` are the segments that can reach the pixel. If `is_flat`, rows are columns.
float wide_stroke_coverage(
    PathTile tile,
    bool is_shaped,
    uint first,
    uint last,
    float radius,
    float reach,
    float2 center,
    bool is_flat
) {
    uint4 covered[4] = {
        uint4(0u, 0u, 0u, 0u),
        uint4(0u, 0u, 0u, 0u),
        uint4(0u, 0u, 0u, 0u),
        uint4(0u, 0u, 0u, 0u),
    };
    [loop]
    for (uint i = first; i <= last; i++) {
        PathCurve segment = path_curves[tile.curve_start + i];
        float2 to_segment = offset_from_segment(segment, center);
        if (length(to_segment) >= reach
            || (is_shaped && is_beyond_shape(segment, center))) {
            continue;
        }
        // Only one edge reaches the pixel.
        float edge_distance = wide_edge_distance(segment, to_segment, radius, center);
        StraightEdge edge =
            straight_edge(normalize(to_segment), edge_distance, is_flat, ROW_SLOPE);
        [unroll]
        for (uint row_group = 0u; row_group < 4u; row_group++) {
            covered[row_group] |= positions_beside(edge, row_middles(row_group, ROW_SLOPE));
        }
    }
    return (count_positions(covered[0], covered[1]) + count_positions(covered[2], covered[3]))
        / (31.0 * 16.0);
}

// A segment that is thin enough for both of its edges to be within a pixel, relative to the
// pixel's center.
struct ThinSegment {
    float2 start;
    float2 end;
    // Is never zero, also if the segment has no length.
    float2 direction;
    // How far the center is to the side of it.
    float side;
};

ThinSegment thin_segment(PathCurve segment, float2 to_segment, float2 center) {
    ThinSegment thin;
    thin.start = segment.p0 - center;
    thin.end = segment.p1 - center;
    float segment_length = length(segment.b);
    thin.direction = segment_length > 0.0 ? segment.b / segment_length : float2(0.7071, 0.7071);
    thin.side = to_segment.y * thin.direction.x - to_segment.x * thin.direction.y;
    return thin;
}

// Swaps rows and columns.
ThinSegment transposed(ThinSegment segment) {
    segment.start = segment.start.yx;
    segment.end = segment.end.yx;
    segment.direction = segment.direction.yx;
    segment.side = -segment.side;
    return segment;
}

// From where to where four rows are within `radius` of `position`, or nothing.
void rows_in_circle(float4 rows, float row_slope, float2 position, float radius,
                    out float4 entry, out float4 exit) {
    float length_squared = 1.0 + row_slope * row_slope;
    float4 beside = rows - position.y + position.x * row_slope;
    float4 nearest = position.x - (rows - position.y) * row_slope;
    float4 squared = radius * radius * length_squared - beside * beside;
    float4 reach = sqrt(max(squared, 0.0));
    bool4 misses = squared < 0.0;
    entry = misses ? float4(1e20, 1e20, 1e20, 1e20) : (nearest - reach) / length_squared;
    exit = misses ? float4(-1e20, -1e20, -1e20, -1e20) : (nearest + reach) / length_squared;
}

// From where to where four rows are within `radius` of a segment.
void rows_near(ThinSegment segment, float radius, float4 rows, float row_slope,
               out float4 entry, out float4 exit) {
    // How far a row gets to the side of the segment and along it.
    float2 direction = segment.direction;
    float side_slope = direction.x * row_slope - direction.y;
    float along_slope = direction.x + direction.y * row_slope;
    side_slope = abs(side_slope) < 1e-6 ? 1e-6 : side_slope;
    float half_width = radius / abs(side_slope);
    float4 middle = -(segment.side + rows * direction.x) / side_slope;
    entry = middle - half_width;
    exit = middle + half_width;
    // Beyond the ends of the segment, circles around them are covered instead. The corners of the
    // pixel are 0.7071 away from its center.
    float along_start = dot(segment.start, direction);
    float along_end = dot(segment.end, direction);
    float4 entry_along = rows * direction.y + entry * along_slope;
    float4 exit_along = rows * direction.y + exit * along_slope;
    float4 circle_entry;
    float4 circle_exit;
    [branch]
    if (along_start > -0.7072) {
        rows_in_circle(rows, row_slope, segment.start, radius, circle_entry, circle_exit);
        entry = entry_along < along_start ? circle_entry : entry;
        exit = exit_along < along_start ? circle_exit : exit;
    }
    [branch]
    if (along_end < 0.7072) {
        rows_in_circle(rows, row_slope, segment.end, radius, circle_entry, circle_exit);
        entry = entry_along > along_end ? circle_entry : entry;
        exit = exit_along > along_end ? circle_exit : exit;
    }
}

// The positions on four rows that are within `radius` of a segment.
uint4 positions_near(ThinSegment segment, float radius, float4 rows, float row_slope) {
    float4 entry;
    float4 exit;
    rows_near(segment, radius, rows, row_slope, entry, exit);
    return positions_before(rows, exit) & ~positions_before(rows, entry);
}

// What hairlines cover on 8 rows. They are only a few positions wide, and at some angles, all rows
// round that in the same direction. So, we also add up by how much their exact widths differ from
// it.
struct HairlineRows {
    uint4 covered[2];
    // How many positions the lines cover, counting shared ones for each of them.
    float count;
    float missing;
};

void add_hairline(inout HairlineRows hairlines, ThinSegment segment, float radius,
                  float row_shift) {
    [unroll]
    for (uint row_group = 0u; row_group < 2u; row_group++) {
        float4 rows = row_middles(row_group, HAIRLINE_ROW_SLOPE) + row_shift;
        float4 entry;
        float4 exit;
        rows_near(segment, radius, rows, HAIRLINE_ROW_SLOPE, entry, exit);
        entry = clamp((entry + 0.5) * 31.0 + rows + 0.5, 0.0, 31.0);
        exit = max(clamp((exit + 0.5) * 31.0 + rows + 0.5, 0.0, 31.0), entry);
        float4 first = floor(entry);
        float4 last = floor(exit);
        uint4 one = uint4(1u, 1u, 1u, 1u);
        hairlines.covered[row_group] |= (one << uint4(last)) - (one << uint4(first));
        hairlines.count += dot(last - first, float4(1.0, 1.0, 1.0, 1.0));
        hairlines.missing += dot((exit - last) - (entry - first), float4(1.0, 1.0, 1.0, 1.0));
    }
}

// Only what no other line covers makes a difference. If at most two lines cover a position, this
// is the share of positions that only one does.
float hairline_share(HairlineRows hairlines) {
    float count = count_positions(hairlines.covered[0], hairlines.covered[1]);
    float alone = max(2.0 * count / max(hairlines.count, 1.0) - 1.0, 0.0);
    return saturate((count + hairlines.missing * alone) / (31.0 * 8.0));
}

// Like `wide_stroke_coverage`, but both edges can be within the pixel, and so can round ends.
float thin_stroke_coverage(
    PathTile tile,
    bool is_shaped,
    uint first,
    uint last,
    float radius,
    float reach,
    float2 center,
    bool is_flat
) {
    uint4 covered[4] = {
        uint4(0u, 0u, 0u, 0u),
        uint4(0u, 0u, 0u, 0u),
        uint4(0u, 0u, 0u, 0u),
        uint4(0u, 0u, 0u, 0u),
    };
    [loop]
    for (uint i = first; i <= last; i++) {
        PathCurve segment = path_curves[tile.curve_start + i];
        float2 to_segment = offset_from_segment(segment, center);
        if (dot(to_segment, to_segment) >= reach * reach
            || (is_shaped && is_beyond_shape(segment, center))) {
            continue;
        }
        ThinSegment thin = thin_segment(segment, to_segment, center);
        if (is_flat) {
            thin = transposed(thin);
        }
        [unroll]
        for (uint row_group = 0u; row_group < 4u; row_group++) {
            float4 rows = row_middles(row_group, ROW_SLOPE);
            covered[row_group] |= positions_near(thin, radius, rows, ROW_SLOPE);
        }
    }
    return (count_positions(covered[0], covered[1]) + count_positions(covered[2], covered[3]))
        / (31.0 * 16.0);
}

// The edges of a quadrilateral, relative to a pixel's center. What is at most `distance` in the
// direction of the normal is on the inside.
struct QuadEdges {
    float4 normal_x;
    float4 normal_y;
    float4 distance;
};

// Segments with a sign of zero are convex quadrilaterals instead, which strokes have where their ends
// and corners aren't round.
QuadEdges quad_edges(PathCurve quad, float2 center) {
    float2 p0 = quad.p0 - center;
    float2 p1 = quad.p1 - center;
    float4 x = float4(p0.x, p0.x + quad.a.x, p1.x, p0.x + quad.b.x);
    float4 y = float4(p0.y, p0.y + quad.a.y, p1.y, p0.y + quad.b.y);
    float4 along_x = x.yzwx - x;
    float4 along_y = y.yzwx - y;
    float4 length_squared = along_x * along_x + along_y * along_y;
    float4 scale = 1.0 / sqrt(max(length_squared, 1e-12));
    QuadEdges edges;
    edges.normal_x = along_y * scale;
    edges.normal_y = -along_x * scale;
    edges.distance = edges.normal_x * x + edges.normal_y * y;
    // Two corners can be the same, except for rounding. There is no edge between them.
    bool4 is_missing = length_squared < 1e-6;
    edges.distance = is_missing ? float4(1e10, 1e10, 1e10, 1e10) : edges.distance;
    return edges;
}

// Whether the box around a quadrilateral reaches a pixel.
bool is_quad_near(PathCurve quad, float2 center) {
    float2 across = quad.p1 - quad.p0;
    float2 top_left = quad.p0 + min(min(quad.a, quad.b), min(across, 0.0));
    float2 bottom_right = quad.p0 + max(max(quad.a, quad.b), max(across, 0.0));
    return all(center + 0.5 > top_left) && all(center - 0.5 < bottom_right);
}

// Leaves only positions on 8 rows that are inside of a straight edge. `distance` is how far the
// edge is from the pixel's center, in the direction of `normal`.
void cut_positions(inout uint4 positions[2], float2 normal, float distance, bool is_flat) {
    // Beyond that, it doesn't reach the pixel.
    if (distance < 0.7072) {
        StraightEdge edge = straight_edge(normal, distance, is_flat, SHAPED_ROW_SLOPE);
        [unroll]
        for (uint row_group = 0u; row_group < 2u; row_group++) {
            positions[row_group] &=
                positions_beside(edge, row_middles(row_group, SHAPED_ROW_SLOPE));
        }
    }
}

// For pixels with edges of quadrilaterals or cuts.
float shaped_stroke_coverage(
    PathTile tile,
    uint first,
    uint last,
    float radius,
    float reach,
    float2 center,
    bool is_flat
) {
    uint4 covered[2] = { uint4(0u, 0u, 0u, 0u), uint4(0u, 0u, 0u, 0u) };
    [loop]
    for (uint i = first; i <= last; i++) {
        PathCurve segment = path_curves[tile.curve_start + i];
        // Most pieces have only one edge that reaches the pixel.
        float2 normal = float2(0.0, 0.0);
        float nearest_edge = 1e10;
        uint edges = 0u;
        float2 to_segment = float2(0.0, 0.0);
        QuadEdges quad = (QuadEdges)0;
        [branch]
        if (segment.sign == 0.0) {
            if (!is_quad_near(segment, center)) {
                continue;
            }
            quad = quad_edges(segment, center);
            [unroll]
            for (uint index = 0u; index < 4u; index++) {
                if (quad.distance[index] < 0.7072) {
                    edges += 1u;
                    normal = float2(quad.normal_x[index], quad.normal_y[index]);
                    nearest_edge = min(nearest_edge, quad.distance[index]);
                }
            }
            if (nearest_edge <= -0.7072) {
                continue;
            }
        } else {
            float to_cut = has_cut(segment) ? cut_distance(segment, center) : 1e10;
            to_segment = offset_from_segment(segment, center);
            if (dot(to_segment, to_segment) >= reach * reach || to_cut <= -0.7072) {
                continue;
            }
            if (radius > 2.0) {
                float edge_distance = wide_edge_distance(segment, to_segment, radius, center);
                if (edge_distance < 0.7072) {
                    edges = 1u;
                    normal = normalize(to_segment);
                    nearest_edge = edge_distance;
                }
            } else {
                edges = 2u;
            }
            if (to_cut < 0.7072) {
                edges += 1u;
                if (edges == 1u) {
                    normal = segment.a;
                    nearest_edge = to_cut;
                }
            }
        }
        if (edges <= 1u) {
            StraightEdge edge = straight_edge(normal, nearest_edge, is_flat, SHAPED_ROW_SLOPE);
            [unroll]
            for (uint row_group = 0u; row_group < 2u; row_group++) {
                covered[row_group] |=
                    positions_beside(edge, row_middles(row_group, SHAPED_ROW_SLOPE));
            }
            continue;
        }
        uint4 positions[2] = {
            uint4(0x7fffffffu, 0x7fffffffu, 0x7fffffffu, 0x7fffffffu),
            uint4(0x7fffffffu, 0x7fffffffu, 0x7fffffffu, 0x7fffffffu),
        };
        [branch]
        if (segment.sign == 0.0) {
            [unroll]
            for (uint edge_index = 0u; edge_index < 4u; edge_index++) {
                float2 quad_normal =
                    float2(quad.normal_x[edge_index], quad.normal_y[edge_index]);
                cut_positions(positions, quad_normal, quad.distance[edge_index], is_flat);
            }
        } else {
            [branch]
            if (radius > 2.0) {
                cut_positions(positions, normal, nearest_edge, is_flat);
            } else {
                ThinSegment thin = thin_segment(segment, to_segment, center);
                if (is_flat) {
                    thin = transposed(thin);
                }
                [unroll]
                for (uint thin_group = 0u; thin_group < 2u; thin_group++) {
                    float4 rows = row_middles(thin_group, SHAPED_ROW_SLOPE);
                    positions[thin_group] = positions_near(thin, radius, rows, SHAPED_ROW_SLOPE);
                }
            }
            if (has_cut(segment)) {
                cut_positions(positions, segment.a, cut_distance(segment, center), is_flat);
            }
        }
        covered[0] |= positions[0];
        covered[1] |= positions[1];
    }
    return count_positions(covered[0], covered[1]) / (31.0 * 8.0);
}

// Like `thin_stroke_coverage`, but for lines so thin that ones about parallel to the rows can be
// between them, or on more of them than they cover.
//
// So, we count what those cover on columns instead. The rows only tell which share of it isn't
// covered by the other lines, too.
// `row_shift` moves the rows down.
float hairline_coverage(
    PathTile tile,
    bool is_shaped,
    uint first,
    uint last,
    float radius,
    float reach,
    float2 center,
    bool is_flat,
    float row_shift
) {
    HairlineRows on_rows = { { uint4(0u, 0u, 0u, 0u), uint4(0u, 0u, 0u, 0u) }, 0.0, 0.0 };
    HairlineRows on_columns = { { uint4(0u, 0u, 0u, 0u), uint4(0u, 0u, 0u, 0u) }, 0.0, 0.0 };
    uint4 parallel[2] = { uint4(0u, 0u, 0u, 0u), uint4(0u, 0u, 0u, 0u) };
    bool has_parallel = false;
    [loop]
    for (uint i = first; i <= last; i++) {
        PathCurve segment = path_curves[tile.curve_start + i];
        float2 to_segment = offset_from_segment(segment, center);
        if (dot(to_segment, to_segment) >= reach * reach
            || (is_shaped && is_beyond_shape(segment, center))) {
            continue;
        }
        ThinSegment thin = thin_segment(segment, to_segment, center);
        if (is_flat) {
            thin = transposed(thin);
        }
        [branch]
        if (abs(thin.direction.y) < 0.7 * abs(thin.direction.x)) {
            has_parallel = true;
            [unroll]
            for (uint row_group = 0u; row_group < 2u; row_group++) {
                float4 rows = row_middles(row_group, HAIRLINE_ROW_SLOPE) + row_shift;
                parallel[row_group] |= positions_near(thin, radius, rows, HAIRLINE_ROW_SLOPE);
            }
            add_hairline(on_columns, transposed(thin), radius, row_shift);
        } else {
            add_hairline(on_rows, thin, radius, row_shift);
        }
    }
    float coverage = hairline_share(on_rows);
    [branch]
    if (has_parallel) {
        float count = count_positions(parallel[0], parallel[1]);
        float shared_count = count_positions(
            parallel[0] & on_rows.covered[0],
            parallel[1] & on_rows.covered[1]
        );
        // The fewer there are on rows, the more we assume that they are like the rest of the
        // pixel.
        float uncovered = (count - shared_count + 4.0 * (1.0 - coverage)) / (count + 4.0);
        coverage += hairline_share(on_columns) * uncovered;
    }
    return saturate(coverage);
}

// How much of a pixel is within `radius` of the tile's segments, or in its quadrilaterals. If not
// `is_shaped`, there are only segments, without cuts.
float stroke_coverage(PathTile tile, bool is_shaped, float radius, float2 center) {
    // The corners of the pixel are 0.7071 away from its center.
    float reach = radius + 0.7072;
    float inside = max(radius - 0.7072, 0.0);
    float nearest = reach * reach;
    float2 normal = float2(0.0, 0.0);
    uint first = 1u;
    uint last = 0u;
    bool has_shape_edges = false;
    [loop]
    for (uint i = 0u; i < tile.curve_count; i++) {
        PathCurve segment = path_curves[tile.curve_start + i];
        if (min(segment.p0.x, segment.p1.x) >= center.x + reach) {
            break;
        }
        [branch]
        if (is_shaped && segment.sign == 0.0) {
            if (!is_quad_near(segment, center)) {
                continue;
            }
            // How far out the pixel is, and beyond which edge.
            QuadEdges quad = quad_edges(segment, center);
            float2 nearer = min(quad.distance.xy, quad.distance.zw);
            float outside = -min(nearer.x, nearer.y);
            if (outside <= -0.7072) {
                return 1.0;
            }
            if (outside >= 0.7072) {
                continue;
            }
            has_shape_edges = true;
            first = first > last ? i : first;
            last = i;
            // As if the edge were the one of a segment.
            float quad_distance = max(radius + outside, 0.0);
            if (quad_distance * quad_distance < nearest) {
                nearest = quad_distance * quad_distance;
                bool4 is_nearest = quad.distance == -outside;
                normal = is_nearest.x ? float2(quad.normal_x.x, quad.normal_y.x)
                    : is_nearest.y ? float2(quad.normal_x.y, quad.normal_y.y)
                    : is_nearest.z ? float2(quad.normal_x.z, quad.normal_y.z)
                    : float2(quad.normal_x.w, quad.normal_y.w);
            }
            continue;
        }
        float2 to_segment = offset_from_segment(segment, center);
        float distance_squared = dot(to_segment, to_segment);
        if (distance_squared >= reach * reach) {
            continue;
        }
        // On the line itself, only its direction tells where the edges are.
        float2 segment_normal =
            distance_squared > 1e-4 ? to_segment : float2(-segment.b.y, segment.b.x);
        [branch]
        if (is_shaped && has_cut(segment)) {
            float to_cut = cut_distance(segment, center);
            if (to_cut <= -0.7072) {
                continue;
            }
            if (to_cut < 0.7072) {
                has_shape_edges = true;
                first = first > last ? i : first;
                last = i;
                // As if the edge were the one of a segment.
                float to_edge = max(radius - to_cut, 0.0);
                float edge_squared = max(to_edge * to_edge, distance_squared);
                if (edge_squared < nearest) {
                    nearest = edge_squared;
                    // Beyond the cut, there is no other edge that's nearer.
                    bool is_cut_nearer = to_cut < 0.0 || to_edge * to_edge > distance_squared;
                    normal = is_cut_nearer ? segment.a : segment_normal;
                }
                continue;
            }
        }
        if (distance_squared < inside * inside) {
            return 1.0;
        }
        first = first > last ? i : first;
        last = i;
        if (distance_squared < nearest) {
            nearest = distance_squared;
            normal = segment_normal;
        }
    }
    [branch]
    if (first > last) {
        return 0.0;
    }
    // Rows are the most precise for edges across them.
    bool is_flat = abs(normal.y) > abs(normal.x);
    [branch]
    if (is_shaped && has_shape_edges) {
        return shaped_stroke_coverage(tile, first, last, radius, reach, center, is_flat);
    }
    [branch]
    if (radius > 2.0) {
        return wide_stroke_coverage(
            tile, is_shaped, first, last, radius, reach, center, is_flat);
    }
    [branch]
    if (radius < 0.25) {
        // Where hairlines cross each other, they overlap in areas so small that 8 rows can miss them. In
        // dense hatching, that repeats from pixel to pixel, and shows as a pattern. So, we also count on
        // rows halfway between those. That's faster than having all of them at once, which takes more
        // registers than GPUs have.
        float coverage = 0.0;
        [loop]
        for (uint i = 0u; i < 2u; i++) {
            float row_shift = (float(i) - 0.5) / 16.0;
            coverage += hairline_coverage(
                tile, is_shaped, first, last, radius, reach, center, is_flat, row_shift);
        }
        return coverage / 2.0;
    }
    return thin_stroke_coverage(tile, is_shaped, first, last, radius, reach, center, is_flat);
}

float4 path_tile_color(PathTileFragmentInput input, bool is_shaped) {
    float2 center = floor(input.position.xy) + 0.5;
    if (input.background.tag == 0u
        && (any(center < input.curve_box.xy) || any(center > input.curve_box.zw))) {
        return input.background.color0;
    }
    PathTile tile = path_tiles[input.tile_id];
    PathPaint paint = path_paints[tile.paint];
    [branch]
    if (paint.stroke_radius > 0.0 && tile.curve_count > 0u) {
        float4 stroke_color =
            background_color(input.background, paint.color, paint.bounds, input.position.xy);
        stroke_color.a *= stroke_coverage(tile, is_shaped, paint.stroke_radius, center);
        return stroke_color;
    }

    float2 winding = float(tile.backdrop);
    float2 weight = float2(0.0, 0.0);
    [loop]
    for (uint i = 0u; i < tile.curve_count; i++) {
        PathCurve curve = path_curves[tile.curve_start + i];
        if (min(curve.p0.x, curve.p1.x) >= center.x + 0.5) {
            break;
        }
        if (curve.p0.y < center.y + 0.5) {
            add_curve_winding(curve, center, winding, weight);
            correct_for_endpoint(curve.p0, curve.sign, tile.reference, center, winding);
            correct_for_endpoint(curve.p1, -curve.sign, tile.reference, center, winding);
        }
    }

    // Weight the winding computed by each ray by its nearest crossing's distance from the pixel center,
    // using Slug's technique.
    float coverage = max(
        abs(dot(winding, weight)) / max(weight.x + weight.y, 1.0 / 65536.0),
        min(abs(winding.x), abs(winding.y)));
    coverage = paint.even_odd != 0u
        ? 1.0 - abs(1.0 - frac(coverage * 0.5) * 2.0)
        : saturate(coverage);

    if (coverage == 0.0) {
        return float4(0.0, 0.0, 0.0, 0.0);
    }

    float4 color =
        background_color(input.background, paint.color, paint.bounds, input.position.xy);
    return float4(color.rgb, color.a * coverage);
}

float4 path_tile_fragment(PathTileFragmentInput input): SV_Target {
    return path_tile_color(input, false);
}

// Can also draw strokes with quadrilaterals and cuts. That takes more registers, which makes it
// slower for everything else, too.
float4 shaped_path_tile_fragment(PathTileFragmentInput input): SV_Target {
    return path_tile_color(input, true);
}

/*
**
**              Underlines
**
*/

struct Underline {
    uint order;
    float wave_thickness;
    Bounds bounds;
    Bounds content_mask;
    Hsla color;
    float thickness;
    uint wavy;
};

struct UnderlineFragmentInput {
  nointerpolation uint underline_id: TEXCOORD0;
  float4 position: SV_Position;
  nointerpolation float4 color: COLOR;
};

StructuredBuffer<Underline> underlines: register(t1);

UnderlineFragmentInput underline_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint underline_id = batch_start_index + instance_id;
    Underline underline = underlines[underline_id];
    ClippedVertex vertex = clip_to_mask(unit_vertex, underline.bounds, underline.content_mask);
    float4 device_position = to_device_position_impl(vertex.position);
    float4 color = hsla_to_rgba(underline.color);

    UnderlineFragmentInput output;
    output.position = device_position;
    output.color = color;
    output.underline_id = underline_id | (underline.wavy == 0u ? SIMPLE_PRIMITIVE_FLAG : 0u);
    return output;
}

float4 underline_fragment(UnderlineFragmentInput input): SV_Target {
    const float WAVE_FREQUENCY = 2.0;
    const float WAVE_HEIGHT_RATIO = 0.8;

    if ((input.underline_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
        return input.color;
    }

    Underline underline = underlines[input.underline_id];
    float half_thickness = underline.thickness * 0.5;
    float2 origin = underline.bounds.origin;

    float2 st = ((input.position.xy - origin) / underline.bounds.size.y) - float2(0., 0.5);
    float frequency = (M_PI_F * WAVE_FREQUENCY * underline.wave_thickness) / underline.bounds.size.y;
    float amplitude = (underline.wave_thickness * WAVE_HEIGHT_RATIO) / underline.bounds.size.y;

    float sine = sin(st.x * frequency) * amplitude;
    float dSine = cos(st.x * frequency) * amplitude * frequency;
    float distance = (st.y - sine) / sqrt(1. + dSine * dSine);
    float distance_in_pixels = distance * underline.bounds.size.y;
    float distance_from_top_border = distance_in_pixels - half_thickness;
    float distance_from_bottom_border = distance_in_pixels + half_thickness;
    float alpha = saturate(
        0.5 - max(-distance_from_bottom_border, distance_from_top_border));
    return input.color * float4(1., 1., 1., alpha);
}

/*
**
**              Monochrome sprites
**
*/

struct MonochromeSprite {
    uint order;
    uint pad;
    AtlasTile tile;
    Bounds bounds;
    Bounds content_mask;
    Hsla color;
    TransformationMatrix transformation;
};

struct MonochromeSpriteFragmentInput {
    float4 position: SV_Position;
    float2 tile_position: POSITION;
    nointerpolation float4 color: COLOR;
    float4 clip_distance: SV_ClipDistance;
    nointerpolation float4 tile_texel_centers: TEXCOORD2;
};

StructuredBuffer<MonochromeSprite> mono_sprites: register(t1);

// The texture coordinates of the centers of a tile's first and last texels. Sampling between
// them never reaches past the tile, so filtering doesn't blend in what's next to it in the atlas.
float4 tile_texel_centers(AtlasTile tile) {
    float2 atlas_size;
    t_sprite.GetDimensions(atlas_size.x, atlas_size.y);
    float2 first = float2(tile.bounds.origin) + 0.5;
    float2 last = float2(tile.bounds.origin) + float2(tile.bounds.size) - 0.5;
    return float4(first, last) / atlas_size.xyxy;
}

MonochromeSpriteFragmentInput monochrome_sprite_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint sprite_id = batch_start_index + instance_id;
    MonochromeSprite sprite = mono_sprites[sprite_id];
    float4 device_position =
        to_device_position_transformed(unit_vertex, sprite.bounds, sprite.transformation);
    float4 clip_distance = distance_from_clip_rect_transformed(unit_vertex, sprite.bounds, sprite.content_mask, sprite.transformation);
    float2 tile_position = to_tile_position(unit_vertex, sprite.tile);
    float4 color = hsla_to_rgba(sprite.color);

    MonochromeSpriteFragmentInput output;
    output.position = device_position;
    output.tile_position = tile_position;
    output.color = color;
    output.clip_distance = clip_distance;
    output.tile_texel_centers = tile_texel_centers(sprite.tile);
    return output;
}

// Adapted from https://github.com/microsoft/terminal/blob/1283c0f5b99a2961673249fa77c6b986efb5086c/src/renderer/atlas/dwrite.hlsl
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

float color_brightness(float3 color) {
    // REC. 601 luminance coefficients for perceived brightness
    return dot(color, float3(0.30f, 0.59f, 0.11f));
}

float light_on_dark_contrast(float enhancedContrast, float3 color) {
    float brightness = color_brightness(color);
    float multiplier = saturate(4.0f * (0.75f - brightness));
    return enhancedContrast * multiplier;
}

float enhance_contrast(float alpha, float k) {
    return alpha * (k + 1.0f) / (alpha * k + 1.0f);
}

float3 enhance_contrast3(float3 alpha, float k) {
    return alpha * (k + 1.0f) / (alpha * k + 1.0f);
}

float apply_alpha_correction(float a, float b, float4 g) {
    float brightness_adjustment = g.x * b + g.y;
    float correction = brightness_adjustment * a + (g.z * b + g.w);
    return a + a * (1.0f - a) * correction;
}

float3 apply_alpha_correction3(float3 a, float3 b, float4 g) {
    float3 brightness_adjustment = g.x * b + g.y;
    float3 correction = brightness_adjustment * a + (g.z * b + g.w);
    return a + a * (1.0f - a) * correction;
}

float apply_contrast_and_gamma_correction(float sample, float3 color, float enhanced_contrast_factor, float4 gamma_ratios) {
    float enhanced_contrast = light_on_dark_contrast(enhanced_contrast_factor, color);
    float brightness = color_brightness(color);

    float contrasted = enhance_contrast(sample, enhanced_contrast);
    return apply_alpha_correction(contrasted, brightness, gamma_ratios);
}

float3 apply_contrast_and_gamma_correction3(float3 sample, float3 color, float enhanced_contrast_factor, float4 gamma_ratios) {
    float enhanced_contrast = light_on_dark_contrast(enhanced_contrast_factor, color);

    float3 contrasted = enhance_contrast3(sample, enhanced_contrast);
    return apply_alpha_correction3(contrasted, color, gamma_ratios);
}

float4 monochrome_sprite_fragment(MonochromeSpriteFragmentInput input): SV_Target {
    // A sprite drawn bigger than its tile, or rotated, samples past its outermost texel centers.
    float2 tile_position = clamp(
        input.tile_position, input.tile_texel_centers.xy, input.tile_texel_centers.zw);
    float sample = t_sprite.Sample(s_sprite, tile_position).r;
    float alpha_corrected = apply_contrast_and_gamma_correction(sample, input.color.rgb, grayscale_enhanced_contrast, gamma_ratios);
    return float4(input.color.rgb, input.color.a * alpha_corrected);
}

MonochromeSpriteFragmentInput subpixel_sprite_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    return monochrome_sprite_vertex(vertex_id, instance_id);
}

SubpixelSpriteFragmentOutput subpixel_sprite_fragment(MonochromeSpriteFragmentInput input) {
    // A sprite drawn bigger than its tile, or rotated, samples past its outermost texel centers.
    float2 tile_position = clamp(
        input.tile_position, input.tile_texel_centers.xy, input.tile_texel_centers.zw);
    float3 sample = t_sprite.Sample(s_sprite, tile_position).rgb;
    if (is_bgr) {
        sample = sample.bgr;
    }
    float3 alpha_corrected = apply_contrast_and_gamma_correction3(sample, input.color.rgb, subpixel_enhanced_contrast, gamma_ratios);

    SubpixelSpriteFragmentOutput output;
    output.foreground = float4(input.color.rgb, 1.0f);
    output.alpha = float4(input.color.a * alpha_corrected, 1.0f);
    return output;
}

/*
**
**              Polychrome sprites
**
*/

struct PolychromeSprite {
    uint order;
    uint pad;
    AtlasTile tile;
    uint grayscale;
    float opacity;
    Bounds bounds;
    Bounds content_mask;
    Corners corner_radii;
};

struct PolychromeSpriteFragmentInput {
    nointerpolation uint sprite_id: TEXCOORD0;
    float4 position: SV_Position;
    float2 tile_position: POSITION;
    nointerpolation float opacity: TEXCOORD1;
    nointerpolation float4 tile_texel_centers: TEXCOORD2;
};

StructuredBuffer<PolychromeSprite> poly_sprites: register(t1);

PolychromeSpriteFragmentInput polychrome_sprite_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    uint sprite_id = batch_start_index + instance_id;
    PolychromeSprite sprite = poly_sprites[sprite_id];
    ClippedVertex vertex = clip_to_mask(unit_vertex, sprite.bounds, sprite.content_mask);
    float4 device_position = to_device_position_impl(vertex.position);
    float2 tile_position = to_tile_position(vertex.unit_vertex, sprite.tile);

    PolychromeSpriteFragmentInput output;
    output.position = device_position;
    output.tile_position = tile_position;
    bool simple = !has_rounded_corners(sprite.corner_radii) && sprite.grayscale == 0u;
    output.sprite_id = sprite_id | (simple ? SIMPLE_PRIMITIVE_FLAG : 0u);
    output.opacity = sprite.opacity;
    output.tile_texel_centers = tile_texel_centers(sprite.tile);
    return output;
}

float4 polychrome_sprite_fragment(PolychromeSpriteFragmentInput input): SV_Target {
    // An image drawn bigger than it is samples past its outermost texel centers.
    float2 tile_position = clamp(
        input.tile_position, input.tile_texel_centers.xy, input.tile_texel_centers.zw);
    float4 color = t_sprite.Sample(s_sprite, tile_position);
    if ((input.sprite_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
        return float4(color.rgb, color.a * input.opacity);
    }

    PolychromeSprite sprite = poly_sprites[input.sprite_id];
    if (sprite.grayscale != 0u) {
        color.rgb = dot(color.rgb, GRAYSCALE_FACTORS);
    }
    float distance = quad_sdf(input.position.xy, sprite.bounds, sprite.corner_radii);
    color.a *= input.opacity * saturate(0.5 - distance);
    return color;
}

/*
**
**              Composites
**
*/

struct Composite {
    Bounds bounds;
    float opacity;
    uint pad;
};

struct CompositeFragmentInput {
    float4 position: SV_Position;
    nointerpolation float2 origin: TEXCOORD0;
    nointerpolation float opacity: TEXCOORD1;
};

StructuredBuffer<Composite> composites: register(t1);

CompositeFragmentInput composite_vertex(uint vertex_id: SV_VertexID, uint instance_id: SV_InstanceID) {
    float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
    Composite composite = composites[batch_start_index + instance_id];

    CompositeFragmentInput output;
    output.position = to_device_position(unit_vertex, composite.bounds);
    output.origin = composite.bounds.origin;
    output.opacity = composite.opacity;
    return output;
}

// Outputs premultiplied colors, unlike the other shaders. The composite is in whole device pixels,
// so each pixel has its own texel.
float4 composite_fragment(CompositeFragmentInput input): SV_Target {
    int2 texel = int2(input.position.xy - input.origin);
    return t_sprite.Load(int3(texel, 0)) * input.opacity;
}
