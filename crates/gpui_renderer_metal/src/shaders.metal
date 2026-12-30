#include <metal_stdlib>
#include <simd/simd.h>

using namespace metal;

constant uint SIMPLE_PRIMITIVE_FLAG = 1u << 31;

float4 hsla_to_rgba(Hsla hsla);
float3 srgb_to_linear(float3 color);
float3 linear_to_srgb(float3 color);
float4 srgb_to_oklab(float4 color);
float4 oklab_to_srgb(float4 color);
float4 to_device_position_impl(float2 position,
                               constant Size_DevicePixels *viewport_size);
float4 to_device_position(float2 unit_vertex, Bounds_ScaledPixels bounds,
                          constant Size_DevicePixels *viewport_size);
float4 to_device_position_transformed(float2 unit_vertex, Bounds_ScaledPixels bounds,
                          TransformationMatrix transformation,
                          constant Size_DevicePixels *input_viewport_size);

float2 to_tile_position(float2 unit_vertex, AtlasTile tile,
                        constant Size_DevicePixels *atlas_size);
float4 tile_texel_centers(AtlasTile tile, constant Size_DevicePixels *atlas_size);
float4 distance_from_clip_rect_transformed(float2 unit_vertex, Bounds_ScaledPixels bounds,
                               Bounds_ScaledPixels clip_bounds, TransformationMatrix transformation);

struct ClippedVertex {
  float2 position;
  // The corner as a fraction of the original bounds.
  float2 unit_vertex;
};

ClippedVertex clip_to_mask(float2 unit_vertex, Bounds_ScaledPixels bounds,
                           Bounds_ScaledPixels mask);
float corner_dash_velocity(float dv1, float dv2);
float dash_alpha(float t, float period, float length, float dash_velocity,
                 float antialias_threshold);
float quarter_ellipse_sdf(float2 point, float2 radii);
float pick_corner_radius(float2 center_to_point, Corners_ScaledPixels corner_radii);
float quad_sdf(float2 point, Bounds_ScaledPixels bounds,
               Corners_ScaledPixels corner_radii);
float quad_sdf_impl(float2 center_to_point, float corner_radius);
float4 over(float4 below, float4 above);
float radians(float degrees);

struct PreparedBackground {
  float4 color0 [[flat]];
  float4 color1 [[flat]];
  uint tag [[flat]];
};

PreparedBackground prepare_background(Background background);
float dither_offset(float2 position);
float4 background_color(PreparedBackground prepared, Background background,
                        Bounds_ScaledPixels bounds, float2 position);
bool has_rounded_corners(Corners_ScaledPixels corner_radii);
bool has_border(Edges_ScaledPixels border_widths);
bool is_shaped(Quad quad);

struct QuadFragmentInput {
  uint quad_id [[flat]];
  float4 position [[position]];
  float4 border_color [[flat]];
  PreparedBackground background;
};

constant float4 CULLED_POSITION = float4(0., 0., 0., 1.);

float quad_depth(uint quad_id, float depth_scale) {
  return saturate(float(quad_id + 1u) * depth_scale);
}

// Opaque rectangles are drawn by the opaque pass instead of the quad pass.
bool is_opaque_rectangle(Quad quad) {
  return quad.background.tag == 0u && quad.background.solid.a >= 1.0 &&
         !has_rounded_corners(quad.corner_radii) &&
         !has_border(quad.border_widths);
}

vertex QuadFragmentInput quad_vertex(
    uint vertex_id [[vertex_id]], uint quad_id [[instance_id]],
    constant Quad *quads [[buffer(QuadInputIndex_Quads)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]],
    constant float *depth_scale [[buffer(GlobalInputIndex_DepthScale)]]) {
  Quad quad = quads[quad_id];
  if (is_opaque_rectangle(quad)) {
    QuadFragmentInput culled = {};
    culled.position = CULLED_POSITION;
    return culled;
  }

  float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
  ClippedVertex clipped =
      clip_to_mask(unit_vertex, quad.bounds, quad.content_mask.bounds);
  float4 device_position =
      to_device_position_impl(clipped.position, viewport_size);
  device_position.z = quad_depth(quad_id, *depth_scale);
  float4 border_color = hsla_to_rgba(quad.border_color);
  bool simple = !is_shaped(quad) && quad.background.tag == 0u;
  PreparedBackground background = prepare_background(quad.background);

  return QuadFragmentInput{
      quad_id | (simple ? SIMPLE_PRIMITIVE_FLAG : 0u),
      device_position,
      border_color,
      background};
}

fragment float4 quad_fragment(QuadFragmentInput input [[stage_in]],
                              constant Quad *quads
                              [[buffer(QuadInputIndex_Quads)]]) {
  if ((input.quad_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
    return input.background.color0;
  }

  Quad quad = quads[input.quad_id];
  float4 background = background_color(input.background, quad.background,
                                       quad.bounds, input.position.xy);
  bool unrounded = !has_rounded_corners(quad.corner_radii);

  float2 size = float2(quad.bounds.size.width, quad.bounds.size.height);
  float2 half_size = size / 2.0;
  float2 point = input.position.xy - float2(quad.bounds.origin.x, quad.bounds.origin.y);
  float2 center_to_point = point - half_size;

  // Signed distance field threshold for inclusion of pixels. 0.5 is the
  // minimum distance between the center of the pixel and the edge.
  const float antialias_threshold = 0.5;

  // Radius of the nearest corner
  float corner_radius = pick_corner_radius(center_to_point, quad.corner_radii);

  // Width of the nearest borders
  float2 border = float2(
    center_to_point.x < 0.0 ? quad.border_widths.left : quad.border_widths.right,
    center_to_point.y < 0.0 ? quad.border_widths.top : quad.border_widths.bottom
  );

  // 0-width borders are reduced so that `inner_sdf >= antialias_threshold`.
  // The purpose of this is to not draw antialiasing pixels in this case.
  float2 reduced_border = float2(
    border.x == 0.0 ? -antialias_threshold : border.x,
    border.y == 0.0 ? -antialias_threshold : border.y);

  // Vector from the corner of the quad bounds to the point, after mirroring
  // the point into the bottom right quadrant. Both components are <= 0.
  float2 corner_to_point = fabs(center_to_point) - half_size;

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
    float2 ellipse_radii = max(float2(0.0), float2(corner_radius) - reduced_border);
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
        fmax(quad.border_widths.bottom, quad.border_widths.top),
        fmax(quad.border_widths.right, quad.border_widths.left));

        float border_width = is_horizontal ? dashed_border.x : dashed_border.y;
        dash_velocity = dv_numerator / border_width;
        t = is_horizontal ? point.x : point.y;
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

      float dash_length = dash_length_per_width / dash_period_per_width;
      float desired_dash_gap = dash_gap_per_width / dash_period_per_width;

      // Straight borders should start and end with a dash, so max_t is
      // reduced to cause this.
      max_t -= unrounded ? dash_length : 0.0;
      if (max_t >= 1.0) {
        // Adjust dash gap to evenly divide max_t
        float dash_count = floor(max_t);
        float dash_period = max_t / dash_count;
        border_color.a *= dash_alpha(t, dash_period, dash_length, dash_velocity,
                                     antialias_threshold);
      } else if (unrounded) {
        // When there isn't enough space for the full gap between the
        // two start / end dashes of a straight border, reduce gap to
        // make them fit.
        float dash_gap = max_t - dash_length;
        if (dash_gap > 0.0) {
          float dash_period = dash_length + dash_gap;
          border_color.a *= dash_alpha(t, dash_period, dash_length, dash_velocity,
                                       antialias_threshold);
        }
      }
    }

    border_color.a *= saturate(antialias_threshold - inner_sdf);
    color = over(background, border_color);
  }

  return color * float4(1.0, 1.0, 1.0, saturate(antialias_threshold - outer_sdf));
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
    float antialias_threshold) {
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
float quarter_ellipse_sdf(float2 point, float2 radii) {
  // Scale the space to treat the ellipse like a unit circle
  float2 circle_vec = point / radii;
  float unit_circle_sdf = length(circle_vec) - 1.0;
  // Approximate up-scaling of the length by using the average of the radii.
  //
  // TODO: A better solution would be to use the gradient of the implicit
  // function for an ellipse to approximate a scaling factor.
  return unit_circle_sdf * (radii.x + radii.y) * -0.5;
}

struct OpaqueQuadFragmentInput {
  float4 position [[position]];
  float4 color [[flat]];
};

vertex OpaqueQuadFragmentInput opaque_quad_vertex(
    uint vertex_id [[vertex_id]], uint instance_id [[instance_id]],
    constant Quad *quads [[buffer(QuadInputIndex_Quads)]],
    constant uint *quad_count [[buffer(QuadInputIndex_QuadCount)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]],
    constant float *depth_scale [[buffer(GlobalInputIndex_DepthScale)]]) {
  uint quad_id = *quad_count - 1u - instance_id;
  Quad quad = quads[quad_id];
  if (!is_opaque_rectangle(quad)) {
    return OpaqueQuadFragmentInput{CULLED_POSITION, float4(0.)};
  }

  float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
  ClippedVertex clipped =
      clip_to_mask(unit_vertex, quad.bounds, quad.content_mask.bounds);
  float4 device_position =
      to_device_position_impl(clipped.position, viewport_size);
  device_position.z = quad_depth(quad_id, *depth_scale);
  return OpaqueQuadFragmentInput{device_position,
                                 hsla_to_rgba(quad.background.solid)};
}

fragment float4 opaque_quad_fragment(OpaqueQuadFragmentInput input
                                     [[stage_in]]) {
  return input.color;
}

struct PreparedBlurredRoundedRect {
  float4 shape;
  float4 r1;
  float4 exponent;
  float4 scale;
};

struct ShadowFragmentInput {
  float4 position [[position]];
  float4 color [[flat]];
  uint shadow_id [[flat]];
  float4 blur_shape [[flat]];
  float4 blur_r1 [[flat]];
  float4 blur_exponent [[flat]];
  float4 blur_scale [[flat]];
};

float erf7(float x) {
  x = clamp(x, -10., 10.) * (2. / sqrt(M_PI_F));
  float xx = x * x;
  x = x + (0.24295 + (0.03395 + 0.0104 * xx) * xx) * (x * xx);
  return x / sqrt(1. + x * x);
}

// Raph Levien's blurred rounded rectangle approximation, whose blur s is sigma * sqrt(2):
// https://raphlinus.github.io/graphics/2020/04/21/blurred-rounded-rects.html
PreparedBlurredRoundedRect prepare_blurred_rounded_rect(float2 size, Corners_ScaledPixels corner_radii, float sigma) {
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
  Corners_ScaledPixels corners = {values.x, values.y, values.z, values.w};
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
  if (p1.x > 0. && p1.y > 0.) {
    d_pos = pow(pow(p1.x, exponent) + pow(p1.y, exponent), 1. / exponent);
  } else {
    d_pos = p1.x + p1.y;
  }

  float d_neg = min(max(p0.x, p0.y), 0.);
  float d = d_pos + d_neg - r1;
  return scale * (erf7(s_inv * (min_edge + d)) - erf7(s_inv * d));
}

vertex ShadowFragmentInput shadow_vertex(
    uint vertex_id [[vertex_id]], uint shadow_id [[instance_id]],
    constant Shadow *shadows [[buffer(ShadowInputIndex_Shadows)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]]) {
  float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
  Shadow shadow = shadows[shadow_id];

  ClippedVertex clipped =
      clip_to_mask(unit_vertex, shadow.bounds, shadow.content_mask.bounds);
  float4 device_position =
      to_device_position_impl(clipped.position, viewport_size);
  float4 color = hsla_to_rgba(shadow.color);
  PreparedBlurredRoundedRect blur = prepare_blurred_rounded_rect(
      float2(shadow.shape_bounds.size.width, shadow.shape_bounds.size.height),
      shadow.shape_corner_radii, shadow.blur_radius);

  return ShadowFragmentInput{
      device_position,
      color,
      shadow_id,
      blur.shape,
      blur.r1,
      blur.exponent,
      blur.scale};
}

fragment float4 shadow_fragment(ShadowFragmentInput input [[stage_in]],
                                constant Shadow *shadows
                                [[buffer(ShadowInputIndex_Shadows)]]) {
  Shadow shadow = shadows[input.shadow_id];

  float alpha;
  if (shadow.blur_radius == 0.) {
    float distance = quad_sdf(input.position.xy, shadow.shape_bounds,
                              shadow.shape_corner_radii);
    alpha = saturate(0.5 - distance);
  } else {
    float2 origin = float2(shadow.shape_bounds.origin.x, shadow.shape_bounds.origin.y);
    float2 size = float2(shadow.shape_bounds.size.width, shadow.shape_bounds.size.height);
    float2 center = origin + size / 2.;
    PreparedBlurredRoundedRect blur = {input.blur_shape, input.blur_r1,
                                       input.blur_exponent, input.blur_scale};
    alpha = blurred_rounded_rect(input.position.xy - center, blur);
  }

  if (shadow.inset != 0u) {
    // The inset shadow is the complement of the (blurred) hole rect, clipped to the element.
    // `saturate(0.5 - d)` gives a 1-pixel antialiased edge: d <= -0.5 -> 1, d >= 0.5 -> 0.
    alpha = 1. - alpha;
    float element_distance =
        quad_sdf(input.position.xy, shadow.bounds, shadow.corner_radii);
    alpha *= saturate(0.5 - element_distance);
  }

  return input.color * float4(1., 1., 1., alpha);
}

struct UnderlineFragmentInput {
  float4 position [[position]];
  float4 color [[flat]];
  uint underline_id [[flat]];
};

vertex UnderlineFragmentInput underline_vertex(
    uint vertex_id [[vertex_id]], uint underline_id [[instance_id]],
    constant Underline *underlines [[buffer(UnderlineInputIndex_Underlines)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]]) {
  float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
  Underline underline = underlines[underline_id];
  ClippedVertex clipped = clip_to_mask(unit_vertex, underline.bounds,
                                       underline.content_mask.bounds);
  float4 device_position =
      to_device_position_impl(clipped.position, viewport_size);
  float4 color = hsla_to_rgba(underline.color);
  return UnderlineFragmentInput{
      device_position,
      color,
      underline_id | (underline.wavy == 0u ? SIMPLE_PRIMITIVE_FLAG : 0u)};
}

fragment float4 underline_fragment(UnderlineFragmentInput input [[stage_in]],
                                   constant Underline *underlines
                                   [[buffer(UnderlineInputIndex_Underlines)]]) {
  const float WAVE_FREQUENCY = 2.0;
  const float WAVE_HEIGHT_RATIO = 0.8;

  if ((input.underline_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
    return input.color;
  }

  Underline underline = underlines[input.underline_id];
  float half_thickness = underline.thickness * 0.5;
  float2 origin =
      float2(underline.bounds.origin.x, underline.bounds.origin.y);

  float2 st = ((input.position.xy - origin) / underline.bounds.size.height) -
              float2(0., 0.5);
  float frequency = (M_PI_F * WAVE_FREQUENCY * underline.wave_thickness) / underline.bounds.size.height;
  float amplitude = (underline.wave_thickness * WAVE_HEIGHT_RATIO) / underline.bounds.size.height;

  float sine = sin(st.x * frequency) * amplitude;
  float dSine = cos(st.x * frequency) * amplitude * frequency;
  float distance = (st.y - sine) / sqrt(1. + dSine * dSine);
  float distance_in_pixels = distance * underline.bounds.size.height;
  float distance_from_top_border = distance_in_pixels - half_thickness;
  float distance_from_bottom_border = distance_in_pixels + half_thickness;
  float alpha = saturate(
      0.5 - max(-distance_from_bottom_border, distance_from_top_border));
  return input.color * float4(1., 1., 1., alpha);
}

struct MonochromeSpriteFragmentInput {
  float4 position [[position]];
  float2 tile_position;
  float4 color [[flat]];
  float4 clip_distance;
  float4 tile_texel_centers [[flat]];
};

vertex MonochromeSpriteFragmentInput monochrome_sprite_vertex(
    uint vertex_id [[vertex_id]], uint sprite_id [[instance_id]],
    constant MonochromeSprite *sprites [[buffer(SpriteInputIndex_Sprites)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]],
    constant Size_DevicePixels *atlas_size
    [[buffer(SpriteInputIndex_AtlasTextureSize)]]) {
  float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
  MonochromeSprite sprite = sprites[sprite_id];
  float4 device_position =
      to_device_position_transformed(unit_vertex, sprite.bounds, sprite.transformation, viewport_size);
  float4 clip_distance = distance_from_clip_rect_transformed(unit_vertex, sprite.bounds,
                                                 sprite.content_mask.bounds, sprite.transformation);
  float2 tile_position = to_tile_position(unit_vertex, sprite.tile, atlas_size);
  float4 color = hsla_to_rgba(sprite.color);
  return MonochromeSpriteFragmentInput{
      device_position,
      tile_position,
      color,
      {clip_distance.x, clip_distance.y, clip_distance.z, clip_distance.w},
      tile_texel_centers(sprite.tile, atlas_size)};
}

fragment float4 monochrome_sprite_fragment(
    MonochromeSpriteFragmentInput input [[stage_in]],
    constant MonochromeSprite *sprites [[buffer(SpriteInputIndex_Sprites)]],
    texture2d<float> atlas_texture [[texture(SpriteInputIndex_AtlasTexture)]]) {
  if (any(input.clip_distance < float4(0.0))) {
    return float4(0.0);
  }

  constexpr sampler atlas_texture_sampler(mag_filter::linear,
                                          min_filter::linear);
  // A sprite drawn bigger than its tile, or rotated, samples past its outermost texel centers.
  float2 tile_position = clamp(input.tile_position, input.tile_texel_centers.xy,
                               input.tile_texel_centers.zw);
  float4 sample = atlas_texture.sample(atlas_texture_sampler, tile_position);
  float4 color = input.color;
  color.a *= sample.a;
  return color;
}

struct PolychromeSpriteFragmentInput {
  float4 position [[position]];
  float2 tile_position;
  uint sprite_id [[flat]];
  float opacity [[flat]];
  float4 tile_texel_centers [[flat]];
};

vertex PolychromeSpriteFragmentInput polychrome_sprite_vertex(
    uint vertex_id [[vertex_id]], uint sprite_id [[instance_id]],
    constant PolychromeSprite *sprites [[buffer(SpriteInputIndex_Sprites)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]],
    constant Size_DevicePixels *atlas_size
    [[buffer(SpriteInputIndex_AtlasTextureSize)]]) {
  float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
  PolychromeSprite sprite = sprites[sprite_id];
  ClippedVertex clipped =
      clip_to_mask(unit_vertex, sprite.bounds, sprite.content_mask.bounds);
  float4 device_position =
      to_device_position_impl(clipped.position, viewport_size);
  float2 tile_position =
      to_tile_position(clipped.unit_vertex, sprite.tile, atlas_size);
  bool simple =
      !has_rounded_corners(sprite.corner_radii) && sprite.grayscale == 0u;
  return PolychromeSpriteFragmentInput{
      device_position,
      tile_position,
      sprite_id | (simple ? SIMPLE_PRIMITIVE_FLAG : 0u),
      sprite.opacity,
      tile_texel_centers(sprite.tile, atlas_size)};
}

fragment float4 polychrome_sprite_fragment(
    PolychromeSpriteFragmentInput input [[stage_in]],
    constant PolychromeSprite *sprites [[buffer(SpriteInputIndex_Sprites)]],
    texture2d<float> atlas_texture [[texture(SpriteInputIndex_AtlasTexture)]]) {
  constexpr sampler atlas_texture_sampler(mag_filter::linear,
                                          min_filter::linear);
  // An image drawn bigger than it is samples past its outermost texel centers.
  float2 tile_position = clamp(input.tile_position, input.tile_texel_centers.xy,
                               input.tile_texel_centers.zw);
  float4 color = atlas_texture.sample(atlas_texture_sampler, tile_position);
  if ((input.sprite_id & SIMPLE_PRIMITIVE_FLAG) != 0u) {
    return float4(color.rgb, color.a * input.opacity);
  }

  PolychromeSprite sprite = sprites[input.sprite_id];
  if (sprite.grayscale) {
    float grayscale = 0.2126 * color.r + 0.7152 * color.g + 0.0722 * color.b;
    color.r = grayscale;
    color.g = grayscale;
    color.b = grayscale;
  }
  float distance =
      quad_sdf(input.position.xy, sprite.bounds, sprite.corner_radii);
  color.a *= input.opacity * saturate(0.5 - distance);
  return color;
}

struct PathTileFragmentInput {
  float4 position [[position]];
  uint tile_id [[flat]];
  float4 curve_box [[flat]];
  PreparedBackground background;
};

vertex PathTileFragmentInput path_tile_vertex(
    uint vertex_id [[vertex_id]], uint tile_id [[instance_id]],
    constant PathTile *tiles [[buffer(PathTileInputIndex_Tiles)]],
    constant PathPaint *paints [[buffer(PathTileInputIndex_Paints)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]]) {
  PathTile tile = tiles[tile_id];
  PathPaint paint = paints[tile.paint];

  float2 mask_top_left = float2(paint.content_mask.bounds.origin.x,
                                paint.content_mask.bounds.origin.y);
  float2 mask_bottom_right =
      mask_top_left + float2(paint.content_mask.bounds.size.width,
                             paint.content_mask.bounds.size.height);
  float2 top_left = clamp(float2(tile.top_left.x, tile.top_left.y),
                          mask_top_left, mask_bottom_right);
  float2 bottom_right = clamp(float2(tile.bottom_right.x, tile.bottom_right.y),
                              top_left, mask_bottom_right);
  float2 position =
      float2((vertex_id & 1u) != 0u ? bottom_right.x : top_left.x,
             (vertex_id & 2u) != 0u ? bottom_right.y : top_left.y);

  return PathTileFragmentInput{
      to_device_position_impl(position, viewport_size),
      tile_id,
      float4(tile.curves_top_left.x, tile.curves_top_left.y,
             tile.curves_bottom_right.x, tile.curves_bottom_right.y),
      prepare_background(paint.color)};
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

// Accumulates the curve's winding along the pixel's leftward and upward rays.
// Like Slug, a crossing within half a pixel of the center counts fractionally.
void add_curve_winding(PathCurve curve, float2 center, thread float2 &winding,
                       thread float2 &weight) {
  float2 p0 = float2(curve.p0.x, curve.p0.y);
  float2 p1 = float2(curve.p1.x, curve.p1.y);
  float2 a = float2(curve.a.x, curve.a.y);
  float2 b = float2(curve.b.x, curve.b.y);
  float min_x = min(p0.x, p1.x);
  float max_x = max(p0.x, p1.x);

  if (p0.y <= center.y && center.y < p1.y) {
    if (max_x <= center.x - 0.5) {
      winding.x += curve.sign;
    } else {
      float t = monotone_quadratic_root(a.y, b.y, p0.y - center.y, 1.0);
      float x = (a.x * t + b.x) * t + p0.x;
      float distance = center.x - x;
      winding.x += curve.sign * saturate(distance + 0.5);
      weight.x = max(weight.x, saturate(1.0 - 2.0 * abs(distance)));
    }
  }

  if (min_x <= center.x && center.x < max_x) {
    float direction = p1.x > p0.x ? 1.0 : -1.0;
    if (p1.y <= center.y - 0.5) {
      winding.y -= curve.sign * direction;
    } else if (p0.y < center.y + 0.5) {
      float t = monotone_quadratic_root(a.x, b.x, p0.x - center.x, direction);
      float y = (a.y * t + b.y) * t + p0.y;
      float distance = center.y - y;
      winding.y -= curve.sign * direction * saturate(distance + 0.5);
      weight.y = max(weight.y, saturate(1.0 - 2.0 * abs(distance)));
    }
  }
}

// The backdrop gives the unlisted curves' winding along a leftward ray from
// the tile's reference corner. We need it at the current pixel, along both
// leftward and upward rays. Because paths are closed, chains of unlisted
// curves can only begin or end where a listed curve does. So, we can compute
// the winding at the current pixel by correcting the backdrop for each listed
// endpoint between its ray and the pixel.
void correct_for_endpoint(float2 endpoint, float step, float2 reference,
                          float2 center, thread float2 &winding) {
  if (endpoint.x <= reference.x) {
    winding.x -= step * (float(endpoint.y <= center.y) -
                         float(endpoint.y <= reference.y));
  }
  if (endpoint.y <= reference.y && endpoint.x <= center.x) {
    winding.y += step;
  }
}

// Where `center` is relative to the nearest point of a segment.
float2 offset_from_segment(PathCurve segment, float2 center) {
  float2 direction = float2(segment.b.x, segment.b.y);
  float2 offset = center - float2(segment.p0.x, segment.p0.y);
  float length_squared = dot(direction, direction);
  float t = length_squared > 0.0
                ? saturate(dot(offset, direction) / length_squared)
                : 0.0;
  return offset - direction * t;
}

// To find out how much of a pixel a stroke covers, we divide the pixel into rows with 31 positions
// on each, which are bits. What is within a distance of a segment is convex, so it covers each row
// from one position to another. We calculate both, and mark the positions in between. Where parts
// of the line overlap, they mark the same ones, so nothing counts twice.
//
// Each row descends by the distance to the next one, and its positions are shifted from the ones
// on the others. That way, horizontal and vertical edges are as smooth as any others. There are 8
// or 16 rows, in groups of 4. `row_slope` is the distance between them.

// The positions on four rows that are before `end`. Both are relative to the pixel's center.
uint4 positions_before(float4 rows, float4 end) {
  float4 count = floor((end + 0.5) * 31.0 + rows + 0.5);
  return (uint4(1u) << uint4(clamp(count, 0.0, 31.0))) - 1u;
}

// Where the middles of four rows are, relative to the pixel's center.
float4 row_middles(uint row_group, float row_slope) {
  return (float4(0.5, 1.5, 2.5, 3.5) + 4.0 * float(row_group)) * row_slope - 0.5;
}

// How many positions two groups of rows have marked.
float count_positions(uint4 first, uint4 second) {
  uint4 counts = popcount(first) + popcount(second);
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
  float2 offset = center - float2(segment.p0.x, segment.p0.y);
  return segment.sign - dot(offset, float2(segment.a.x, segment.a.y));
}

// Whether a piece of a stroke doesn't reach a pixel that no edge of a quadrilateral or cut does.
bool is_beyond_shape(PathCurve segment, float2 center) {
  return segment.sign == 0.0 || (has_cut(segment) && cut_distance(segment, center) < 0.0);
}

// How far the edge of a wide stroke is from the pixel's center.
float wide_edge_distance(PathCurve segment, float2 to_segment, float radius, float2 center) {
  float distance = radius - length(to_segment);
  // Around the ends, it's curved. There, this is how much less it covers on average.
  float2 direction = float2(segment.b.x, segment.b.y);
  float along = dot(center - float2(segment.p0.x, segment.p0.y), direction);
  if (along <= 0.0 || along >= dot(direction, direction)) {
    distance -= 1.0 / (24.0 * radius);
  }
  return distance;
}

// `first` and `last` are the segments that can reach the pixel. If `is_flat`, rows are columns.
float wide_stroke_coverage(PathTile tile, constant PathCurve *segments,
                           bool is_shaped, uint first, uint last, float radius, float reach,
                           float2 center, bool is_flat) {
  const float row_slope = 1.0 / 16.0;
  uint4 covered[4] = {uint4(0u), uint4(0u), uint4(0u), uint4(0u)};
  for (uint i = first; i <= last; i++) {
    PathCurve segment = segments[tile.curve_start + i];
    float2 to_segment = offset_from_segment(segment, center);
    if (length(to_segment) >= reach ||
        (is_shaped && is_beyond_shape(segment, center))) {
      continue;
    }
    // Only one edge reaches the pixel.
    StraightEdge edge =
        straight_edge(normalize(to_segment),
                      wide_edge_distance(segment, to_segment, radius, center), is_flat,
                      row_slope);
    for (uint row_group = 0u; row_group < 4u; row_group++) {
      covered[row_group] |= positions_beside(edge, row_middles(row_group, row_slope));
    }
  }
  return (count_positions(covered[0], covered[1]) +
          count_positions(covered[2], covered[3])) /
         (31.0 * 16.0);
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
  thin.start = float2(segment.p0.x, segment.p0.y) - center;
  thin.end = float2(segment.p1.x, segment.p1.y) - center;
  thin.direction = float2(segment.b.x, segment.b.y);
  float segment_length = length(thin.direction);
  thin.direction = segment_length > 0.0 ? thin.direction / segment_length
                                        : float2(0.7071, 0.7071);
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
                    thread float4 &entry, thread float4 &exit) {
  float length_squared = 1.0 + row_slope * row_slope;
  float4 beside = rows - position.y + position.x * row_slope;
  float4 nearest = position.x - (rows - position.y) * row_slope;
  float4 squared = radius * radius * length_squared - beside * beside;
  float4 reach = sqrt(max(squared, 0.0));
  entry = select((nearest - reach) / length_squared, float4(1e20), squared < 0.0);
  exit = select((nearest + reach) / length_squared, float4(-1e20), squared < 0.0);
}

// From where to where four rows are within `radius` of a segment.
void rows_near(ThinSegment segment, float radius, float4 rows, float row_slope,
               thread float4 &entry, thread float4 &exit) {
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
  if (along_start > -0.7072) {
    rows_in_circle(rows, row_slope, segment.start, radius, circle_entry, circle_exit);
    entry = select(entry, circle_entry, entry_along < along_start);
    exit = select(exit, circle_exit, exit_along < along_start);
  }
  if (along_end < 0.7072) {
    rows_in_circle(rows, row_slope, segment.end, radius, circle_entry, circle_exit);
    entry = select(entry, circle_entry, entry_along > along_end);
    exit = select(exit, circle_exit, exit_along > along_end);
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

constant float HAIRLINE_ROW_SLOPE = 1.0 / 8.0;

void add_hairline(thread HairlineRows &hairlines, ThinSegment segment, float radius,
                  float row_shift) {
  for (uint row_group = 0u; row_group < 2u; row_group++) {
    float4 rows = row_middles(row_group, HAIRLINE_ROW_SLOPE) + row_shift;
    float4 entry;
    float4 exit;
    rows_near(segment, radius, rows, HAIRLINE_ROW_SLOPE, entry, exit);
    entry = clamp((entry + 0.5) * 31.0 + rows + 0.5, 0.0, 31.0);
    exit = max(clamp((exit + 0.5) * 31.0 + rows + 0.5, 0.0, 31.0), entry);
    float4 first = floor(entry);
    float4 last = floor(exit);
    hairlines.covered[row_group] |= (uint4(1u) << uint4(last)) - (uint4(1u) << uint4(first));
    hairlines.count += dot(last - first, float4(1.0));
    hairlines.missing += dot((exit - last) - (entry - first), float4(1.0));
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
float thin_stroke_coverage(PathTile tile, constant PathCurve *segments, bool is_shaped,
                           uint first, uint last, float radius, float reach,
                           float2 center, bool is_flat) {
  uint4 covered[4] = {uint4(0u), uint4(0u), uint4(0u), uint4(0u)};
  const float row_slope = 1.0 / 16.0;
  for (uint i = first; i <= last; i++) {
    PathCurve segment = segments[tile.curve_start + i];
    float2 to_segment = offset_from_segment(segment, center);
    if (dot(to_segment, to_segment) >= reach * reach ||
        (is_shaped && is_beyond_shape(segment, center))) {
      continue;
    }
    ThinSegment thin = thin_segment(segment, to_segment, center);
    if (is_flat) {
      thin = transposed(thin);
    }
    for (uint row_group = 0u; row_group < 4u; row_group++) {
      float4 rows = row_middles(row_group, row_slope);
      covered[row_group] |= positions_near(thin, radius, rows, row_slope);
    }
  }
  return (count_positions(covered[0], covered[1]) +
          count_positions(covered[2], covered[3])) /
         (31.0 * 16.0);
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
  float2 p0 = float2(quad.p0.x, quad.p0.y) - center;
  float4 x = float4(p0.x, p0.x + quad.a.x, quad.p1.x - center.x, p0.x + quad.b.x);
  float4 y = float4(p0.y, p0.y + quad.a.y, quad.p1.y - center.y, p0.y + quad.b.y);
  float4 along_x = x.yzwx - x;
  float4 along_y = y.yzwx - y;
  float4 length_squared = along_x * along_x + along_y * along_y;
  float4 scale = 1.0 / sqrt(max(length_squared, 1e-12));
  QuadEdges edges;
  edges.normal_x = along_y * scale;
  edges.normal_y = -along_x * scale;
  edges.distance = edges.normal_x * x + edges.normal_y * y;
  // Two corners can be the same, except for rounding. There is no edge between them.
  edges.distance = select(edges.distance, float4(1e10), length_squared < 1e-6);
  return edges;
}

// Whether the box around a quadrilateral reaches a pixel.
bool is_quad_near(PathCurve quad, float2 center) {
  float2 a = float2(quad.a.x, quad.a.y);
  float2 b = float2(quad.b.x, quad.b.y);
  float2 p0 = float2(quad.p0.x, quad.p0.y);
  float2 across = float2(quad.p1.x, quad.p1.y) - p0;
  float2 top_left = p0 + min(min(a, b), min(across, 0.0));
  float2 bottom_right = p0 + max(max(a, b), max(across, 0.0));
  return all(center + 0.5 > top_left) && all(center - 0.5 < bottom_right);
}

// Leaves only positions on 8 rows that are inside of a straight edge. `distance` is how far the
// edge is from the pixel's center, in the direction of `normal`.
void cut_positions(thread uint4 *positions, float2 normal, float distance, bool is_flat,
                   float row_slope) {
  // Beyond that, it doesn't reach the pixel.
  if (distance >= 0.7072) {
    return;
  }
  StraightEdge edge = straight_edge(normal, distance, is_flat, row_slope);
  for (uint row_group = 0u; row_group < 2u; row_group++) {
    positions[row_group] &= positions_beside(edge, row_middles(row_group, row_slope));
  }
}

// For pixels with edges of quadrilaterals or cuts.
float shaped_stroke_coverage(PathTile tile, constant PathCurve *segments,
                            uint first, uint last, float radius, float reach,
                            float2 center, bool is_flat) {
  const float row_slope = 1.0 / 8.0;
  uint4 covered[2] = {uint4(0u), uint4(0u)};
  for (uint i = first; i <= last; i++) {
    PathCurve segment = segments[tile.curve_start + i];
    // Most pieces have only one edge that reaches the pixel.
    float2 normal = float2(0.0);
    float distance = 1e10;
    uint edges = 0u;
    float2 to_segment = float2(0.0);
    QuadEdges quad;
    if (segment.sign == 0.0) {
      if (!is_quad_near(segment, center)) {
        continue;
      }
      quad = quad_edges(segment, center);
      for (uint index = 0u; index < 4u; index++) {
        if (quad.distance[index] < 0.7072) {
          edges += 1u;
          normal = float2(quad.normal_x[index], quad.normal_y[index]);
          distance = min(distance, quad.distance[index]);
        }
      }
      if (distance <= -0.7072) {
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
          distance = edge_distance;
        }
      } else {
        edges = 2u;
      }
      if (to_cut < 0.7072) {
        edges += 1u;
        normal = edges == 1u ? float2(segment.a.x, segment.a.y) : normal;
        distance = edges == 1u ? to_cut : distance;
      }
    }
    if (edges <= 1u) {
      StraightEdge edge = straight_edge(normal, distance, is_flat, row_slope);
      for (uint row_group = 0u; row_group < 2u; row_group++) {
        covered[row_group] |= positions_beside(edge, row_middles(row_group, row_slope));
      }
      continue;
    }
    uint4 positions[2] = {uint4(0x7fffffffu), uint4(0x7fffffffu)};
    if (segment.sign == 0.0) {
      for (uint index = 0u; index < 4u; index++) {
        cut_positions(positions, float2(quad.normal_x[index], quad.normal_y[index]),
                      quad.distance[index], is_flat, row_slope);
      }
    } else {
      if (radius > 2.0) {
        cut_positions(positions, normal, distance, is_flat, row_slope);
      } else {
        ThinSegment thin = thin_segment(segment, to_segment, center);
        if (is_flat) {
          thin = transposed(thin);
        }
        for (uint row_group = 0u; row_group < 2u; row_group++) {
          positions[row_group] =
              positions_near(thin, radius, row_middles(row_group, row_slope), row_slope);
        }
      }
      if (has_cut(segment)) {
        cut_positions(positions, float2(segment.a.x, segment.a.y),
                      cut_distance(segment, center), is_flat, row_slope);
      }
    }
    for (uint row_group = 0u; row_group < 2u; row_group++) {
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
float hairline_coverage(PathTile tile, constant PathCurve *segments, bool is_shaped,
                        uint first, uint last, float radius, float reach, float2 center,
                        bool is_flat, float row_shift) {
  HairlineRows on_rows = {{uint4(0u), uint4(0u)}, 0.0, 0.0};
  HairlineRows on_columns = {{uint4(0u), uint4(0u)}, 0.0, 0.0};
  uint4 parallel[2] = {uint4(0u), uint4(0u)};
  bool has_parallel = false;
  for (uint i = first; i <= last; i++) {
    PathCurve segment = segments[tile.curve_start + i];
    float2 to_segment = offset_from_segment(segment, center);
    if (dot(to_segment, to_segment) >= reach * reach ||
        (is_shaped && is_beyond_shape(segment, center))) {
      continue;
    }
    ThinSegment thin = thin_segment(segment, to_segment, center);
    if (is_flat) {
      thin = transposed(thin);
    }
    if (abs(thin.direction.y) < 0.7 * abs(thin.direction.x)) {
      has_parallel = true;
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
  if (has_parallel) {
    float count = count_positions(parallel[0], parallel[1]);
    float shared = count_positions(parallel[0] & on_rows.covered[0],
                                   parallel[1] & on_rows.covered[1]);
    // The fewer there are on rows, the more we assume that they are like the rest of the pixel.
    float uncovered = (count - shared + 4.0 * (1.0 - coverage)) / (count + 4.0);
    coverage += hairline_share(on_columns) * uncovered;
  }
  return saturate(coverage);
}

// How much of a pixel is within `radius` of the tile's segments, or in its quadrilaterals. If not
// `is_shaped`, there are only segments, without cuts.
float stroke_coverage(PathTile tile, constant PathCurve *segments, bool is_shaped,
                      float radius, float2 center) {
  // The corners of the pixel are 0.7071 away from its center.
  float reach = radius + 0.7072;
  float inside = max(radius - 0.7072, 0.0);
  float nearest = reach * reach;
  float2 normal = float2(0.0);
  uint first = 1u;
  uint last = 0u;
  bool has_shape_edges = false;
  for (uint i = 0u; i < tile.curve_count; i++) {
    PathCurve segment = segments[tile.curve_start + i];
    if (min(segment.p0.x, segment.p1.x) >= center.x + reach) {
      break;
    }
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
        normal = is_nearest.x   ? float2(quad.normal_x.x, quad.normal_y.x)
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
          normal = is_cut_nearer ? float2(segment.a.x, segment.a.y) : segment_normal;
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
  if (first > last) {
    return 0.0;
  }
  // Rows are the most precise for edges across them.
  bool is_flat = abs(normal.y) > abs(normal.x);
  if (is_shaped && has_shape_edges) {
    return shaped_stroke_coverage(tile, segments, first, last, radius, reach, center,
                                 is_flat);
  }
  if (radius > 2.0) {
    return wide_stroke_coverage(tile, segments, is_shaped, first, last, radius, reach, center,
                                is_flat);
  }
  if (radius < 0.25) {
    // Where hairlines cross each other, they overlap in areas so small that 8 rows can miss them. In
    // dense hatching, that repeats from pixel to pixel, and shows as a pattern. So, we also count on
    // rows halfway between those. That's faster than having all of them at once, which takes more
    // registers than GPUs have.
    float coverage = 0.0;
    for (uint i = 0u; i < 2u; i++) {
      float row_shift = (float(i) - 0.5) / 16.0;
      coverage += hairline_coverage(tile, segments, is_shaped, first, last, radius, reach,
                                    center, is_flat, row_shift);
    }
    return coverage / 2.0;
  }
  return thin_stroke_coverage(tile, segments, is_shaped, first, last, radius, reach, center,
                              is_flat);
}

// This is always inlined, so `is_shaped` is known when the shader is compiled.
float4 path_tile_color(PathTileFragmentInput input, constant PathTile *tiles,
                       constant PathCurve *curves, constant PathPaint *paints,
                       bool is_shaped) {
  float2 center = floor(input.position.xy) + 0.5;
  if (input.background.tag == 0u &&
      (any(center < input.curve_box.xy) || any(center > input.curve_box.zw))) {
    return input.background.color0;
  }
  PathTile tile = tiles[input.tile_id];
  PathPaint paint = paints[tile.paint];
  if (paint.stroke_radius > 0.0 && tile.curve_count > 0u) {
    float coverage =
        stroke_coverage(tile, curves, is_shaped, paint.stroke_radius, center);
    float4 color = background_color(input.background, paint.color,
                                    paint.bounds, input.position.xy);
    return float4(color.rgb, color.a * coverage);
  }
  float2 reference = float2(tile.reference.x, tile.reference.y);

  float2 winding = float2(float(tile.backdrop));
  float2 weight = float2(0.0);
  for (uint i = 0u; i < tile.curve_count; i++) {
    PathCurve curve = curves[tile.curve_start + i];
    float2 p0 = float2(curve.p0.x, curve.p0.y);
    float2 p1 = float2(curve.p1.x, curve.p1.y);
    if (min(p0.x, p1.x) >= center.x + 0.5) {
      break;
    }
    if (p0.y < center.y + 0.5) {
      add_curve_winding(curve, center, winding, weight);
      correct_for_endpoint(p0, curve.sign, reference, center, winding);
      correct_for_endpoint(p1, -curve.sign, reference, center, winding);
    }
  }

  // Weight the winding computed by each ray by its nearest crossing's distance
  // from the pixel center, using Slug's technique.
  float coverage =
      max(abs(dot(winding, weight)) / max(weight.x + weight.y, 1.0 / 65536.0),
          min(abs(winding.x), abs(winding.y)));
  coverage = paint.even_odd != 0u
                 ? 1.0 - abs(1.0 - fract(coverage * 0.5) * 2.0)
                 : saturate(coverage);

  if (coverage == 0.0) {
    return float4(0.0);
  }

  float4 color = background_color(input.background, paint.color,
                                  paint.bounds, input.position.xy);
  return float4(color.rgb, color.a * coverage);
}

fragment float4 path_tile_fragment(
    PathTileFragmentInput input [[stage_in]],
    constant PathTile *tiles [[buffer(PathTileInputIndex_Tiles)]],
    constant PathCurve *curves [[buffer(PathTileInputIndex_Curves)]],
    constant PathPaint *paints [[buffer(PathTileInputIndex_Paints)]]) {
  return path_tile_color(input, tiles, curves, paints, false);
}

// Can also draw strokes with quadrilaterals and cuts. That takes more registers, which makes it
// slower for everything else, too.
fragment float4 shaped_path_tile_fragment(
    PathTileFragmentInput input [[stage_in]],
    constant PathTile *tiles [[buffer(PathTileInputIndex_Tiles)]],
    constant PathCurve *curves [[buffer(PathTileInputIndex_Curves)]],
    constant PathPaint *paints [[buffer(PathTileInputIndex_Paints)]]) {
  return path_tile_color(input, tiles, curves, paints, true);
}

// Strokes whose segments are each drawn as a few triangles. See `gpui::path::mesh`.

// What is at an end of a segment, as in `StrokePoint::kind`. The first three are caps, and those
// from `STROKE_END_JOIN_ROUND` on are joins.
constant uint STROKE_END_BUTT = 0u;
constant uint STROKE_END_SQUARE = 1u;
constant uint STROKE_END_ROUND = 2u;
constant uint STROKE_END_JOIN_ROUND = 3u;
constant uint STROKE_END_JOIN_BEVEL = 4u;
constant uint STROKE_END_JOIN_MITER = 5u;
constant uint STROKE_END_JOIN_MITER_CLIP = 6u;
constant uint STROKE_END_KIND_MASK = 7u;
// `StrokePoint::SKIPPED`, `StrokePoint::SHARED` and `StrokePoint::TIGHT`.
constant uint STROKE_POINT_SKIPPED = 8u;
constant uint STROKE_POINT_SHARED = 16u;
constant uint STROKE_POINT_TIGHT = 32u;
constant uint STROKE_POINT_SMOOTH = 64u;
constant uint STROKE_POINT_ROUNDED = 128u;
constant uint STROKE_POINT_FANNED = 256u;
constant uint STROKE_POINT_REVERSED = 512u;
constant uint STROKE_POINT_COVERED = 1024u;

// What is at a point, for a stroke whose edges are all at one depth or not: see
// `StrokePoint::REVERSED`.
uint stroke_point_kind(uint kind, bool is_flat) {
  if (!is_flat || (kind & STROKE_POINT_REVERSED) == 0u) {
    return kind;
  }
  // The stroke goes around the point of a round join there, by half of a circle.
  uint rounded =
      (kind & STROKE_END_KIND_MASK) == STROKE_END_JOIN_ROUND ? STROKE_POINT_ROUNDED : 0u;
  return kind | STROKE_POINT_SHARED | STROKE_POINT_TIGHT | rounded;
}
// `StrokePaint::FLAT`.
constant uint STROKE_FLAT = 16u;
// How far the triangles of a segment reach into what is drawn next to it, so that no pixel
// between them is left out.
constant float STROKE_SEAM = 1.0 / 256.0;
// `StrokePaint::NARROW`.
constant float STROKE_NARROW = 0.75;
// How far triangles reach beyond what a stroke can cover, so that pixels on its edges aren't
// left out.
constant float STROKE_PADDING = 1.0 / 16.0;
// How far a pixel reaches from its center at most. Edges are this wide on both sides of where the
// stroke ends, whichever way they go, so that the depths of all of them fall off alike.
constant float STROKE_PIXEL_REACH = 0.7072;
// `StrokePaint::LEVELS`, and the smallest difference between depths.
constant uint STROKE_LEVELS = 129u;
constant float STROKE_DEPTH_STEP = 1.0 / 16777216.0;
// A distance to a line that cuts nothing off.
constant float STROKE_UNCUT = 1e9;
// Segment flags for the start and end, computed by the edge shader.
constant uint STROKE_ROUND_START = 1u;
constant uint STROKE_ROUND_END = 2u;
constant uint STROKE_TIGHT_START = 4u;
constant uint STROKE_TIGHT_END = 8u;
// Whether the corner of the turn there is pointed or cut off, and not round.
constant uint STROKE_CORNER_START = 16u;
constant uint STROKE_CORNER_END = 32u;
constant uint STROKE_SMOOTH_START = 64u;
constant uint STROKE_SMOOTH_END = 128u;

// Keep the per-vertex payload small. The edge shader can recover the entire segment
// from one point index. Middles only need the paint index.
struct StrokeVertex {
  float4 position [[position, invariant]];
  uint index [[flat]];
};

struct StrokeInput {
  float4 position;
  uint flags;
  // How long the segment is.
  float length;
  // Its direction.
  float2 along;
  // The tangents of half of the angles that the line turns to the left at its start and at its
  // end, or nothing where it doesn't go on: see `stroke_turns`.
  float2 bends;
  // How long the segments before and after it are.
  float2 others;
  // What cuts off the corners at its start and at its end, and the far ends of the segments
  // before and after it. See `stroke_limits` and `stroke_caps`.
  uint ends;
  // The point at its start. See `stroke_local`.
  float2 from;
};

// Without a pixel shader, only the place counts.
struct StrokeDepthInput {
  float4 position [[position, invariant]];
};

StrokeDepthInput stroke_depth_only(StrokeVertex input) {
  StrokeDepthInput output;
  output.position = input.position;
  return output;
}

// Where a place is along the line of a segment and across it, from the given point of it.
float2 stroke_local(StrokeInput input, float2 point) {
  float2 offset = input.position.xy - point;
  return float2(dot(offset, input.along), dot(offset, float2(-input.along.y, input.along.x)));
}

StrokeVertex stroke_nothing() {
  return StrokeVertex{CULLED_POSITION, 0u};
}

// The depth of a vertex of a stroke. Middles are at one depth. Edges are below it, and fall off
// from where the stroke covers pixels entirely, which is level one, to their outsides. The depth
// buffer then leaves the piece in each pixel that covers the most of it.
float stroke_depth(uint stroke_id, constant StrokePaint *paints, bool is_middle, float level) {
  if (is_middle) {
    return paints[stroke_id].depth;
  }
  float fall = (paints[stroke_id].shape & STROKE_FLAT) != 0u
                   ? 0.0
                   : float(2u * (STROKE_LEVELS - 1u)) * STROKE_DEPTH_STEP;
  return paints[stroke_id].edge_depth - (1.0 - level) * fall;
}

// How far past the point of a flat cap its fan starts: where pixels are covered entirely before
// the line that cuts the stroke off. At a tight turn the segment reaches the point of the
// turn. Otherwise leave at least half the segment for the triangles at the other end.
float stroke_flat_cap_start(uint end, float radius, float segment_length, bool tight_turn) {
  float cut_at = end == STROKE_END_SQUARE ? radius : 0.0;
  return max(cut_at - STROKE_PIXEL_REACH, -(tight_turn ? 1.0 : 0.5) * segment_length);
}

// How the segment that ends or starts at a point of the given kind is cut off straight there:
// not at all, at the point, or half of the stroke's width past it.
constant uint STROKE_CUT_NONE = 0u;
constant uint STROKE_CUT_BUTT = 1u;
constant uint STROKE_CUT_SQUARE = 2u;
// The stroke ends there, and goes around the point.
constant uint STROKE_CUT_ROUND = 3u;
// How a corner is cut off: not at all, as a flat one, or as a pointed one that is too long.
constant uint STROKE_LIMIT_NONE = 0u;
constant uint STROKE_LIMIT_BEVEL = 1u;
constant uint STROKE_LIMIT_CLIP = 2u;
// Where those are in `StrokeInput::ends`, for the start. Those for the end are two bits higher.
constant uint STROKE_ENDS_CAP_SHIFT = 0u;
constant uint STROKE_ENDS_LIMIT_SHIFT = 4u;
// The segment itself has a square cap at its start or at its end.
constant uint STROKE_ENDS_SQUARE_START = 256u;
constant uint STROKE_ENDS_SQUARE_END = 512u;
// The stroke turns right back at the start or at the end of the segment, and what comes back past
// the point after the next turn covers how it ends there: see `StrokePoint::COVERED`.
constant uint STROKE_ENDS_COVERED_START = 1024u;
constant uint STROKE_ENDS_COVERED_END = 2048u;
// Where `stroke_far_reach` of the segments before and after this one are in `StrokeInput::ends`:
// eight bits each. Their square times `STROKE_ENDS_FAR_SCALE` is the share of half of the
// stroke's width, which is in finer steps for a short reach, and up to sixteen times.
constant uint STROKE_ENDS_FAR_SHIFT = 16u;
constant float STROKE_ENDS_FAR_SCALE = 16.0 / (255.0 * 255.0);
// Half of the stroke's width.
constant uint STROKE_ENDS_FAR_HALF = 64u;
// Less than this is a corner that is cut off near its point, where the stroke all but turns
// back: within about a quarter of half of the stroke's width. `STROKE_WIDEST_CUT_NEAR` is the
// cosine of the turn that it takes.
constant uint STROKE_ENDS_FAR_CUT = 34u;
constant float STROKE_WIDEST_CUT_NEAR = -0.859;

uint stroke_cap_kind(uint kind) {
  uint end = kind & STROKE_END_KIND_MASK;
  if ((kind & STROKE_POINT_SHARED) != 0u) {
    return STROKE_CUT_NONE;
  }
  return end == STROKE_END_SQUARE
             ? STROKE_CUT_SQUARE
             : end == STROKE_END_BUTT ? STROKE_CUT_BUTT
                                      : end == STROKE_END_ROUND ? STROKE_CUT_ROUND : STROKE_CUT_NONE;
}

uint stroke_limit_kind(uint kind) {
  uint end = kind & STROKE_END_KIND_MASK;
  if ((kind & STROKE_POINT_SHARED) == 0u) {
    return STROKE_LIMIT_NONE;
  }
  return end == STROKE_END_JOIN_BEVEL
             ? STROKE_LIMIT_BEVEL
             : end == STROKE_END_JOIN_MITER_CLIP ? STROKE_LIMIT_CLIP : STROKE_LIMIT_NONE;
}

// How far past their far points the segments before and after a segment are cut off straight.
// Less than nothing where they aren't: `STROKE_CAP_ROUND` where the stroke ends at the point all
// the same, and `STROKE_CAP_NONE` where it goes on.
constant float STROKE_CAP_NONE = -1.0;
constant float STROKE_CAP_ROUND = -2.0;

float2 stroke_caps(uint ends, float radius) {
  uint2 kinds = (uint2(ends, ends >> 2u) >> STROKE_ENDS_CAP_SHIFT) & 3u;
  return select(select(select(float2(radius), float2(0.0), kinds == uint2(STROKE_CUT_BUTT)),
                       float2(STROKE_CAP_ROUND), kinds == uint2(STROKE_CUT_ROUND)),
                float2(STROKE_CAP_NONE), kinds == uint2(STROKE_CUT_NONE));
}

// How far from the points at the start and at the end of a segment corners are cut off, for the
// cosines of the turns there.
float2 stroke_limits(uint ends, float radius, float miter_limit, float2 cosines) {
  float2 limits = float2(STROKE_UNCUT);
  if (((ends >> STROKE_ENDS_LIMIT_SHIFT) & 15u) != 0u) {
    uint2 kinds = (uint2(ends, ends >> 2u) >> STROKE_ENDS_LIMIT_SHIFT) & 3u;
    float2 bevels = radius * sqrt(max(0.5 + 0.5 * cosines, 0.0));
    limits = select(select(float2(radius * max(miter_limit, 1.0)), bevels,
                           kinds == uint2(STROKE_LIMIT_BEVEL)),
                    limits, kinds == uint2(STROKE_LIMIT_NONE));
  }
  return limits;
}

// What the pixel shaders need to know about the segment that starts at a point, wherever they
// draw for it. The place's own position and depth are left to set.
// How far past its far point a segment still covers what is beside it, along its own line, for
// `STROKE_ENDS_FAR_SHIFT`. `point_id` is of that point, and the segment before it is the one
// that ends there.
//
// That is nothing at a butt cap, and half of the stroke's width at a square or round one, and
// where the stroke goes around the point of a turn. Where it turns back at a corner, it is
// where the segment's line leaves the corner: at the cut across one that is cut off, or else at
// the other segment's edge, whichever is nearer: the edge is far where the stroke all but turns
// right back. What is farther along than that is
// drawn for the segments there, as all past a turn that doesn't turn back is: those are many
// along a line that bends, each as short as a part of a pixel.
uint stroke_far_reach(uint point_id, constant StrokePoint *points, float miter_limit,
                      bool simple) {
  uint kind = points[point_id].kind;
  uint end = kind & STROKE_END_KIND_MASK;
  if (simple || end <= STROKE_END_JOIN_ROUND) {
    return end == STROKE_END_BUTT && (kind & STROKE_POINT_SHARED) == 0u ? 0u
                                                                         : STROKE_ENDS_FAR_HALF;
  }
  // Only corners take the directions, which are in other points.
  uint before_id = max(point_id, 1u) - 1u;
  float cosine = dot(float2(points[before_id].direction.x, points[before_id].direction.y),
                     float2(points[point_id].direction.x, points[point_id].direction.y));
  if (cosine >= 0.0) {
    return STROKE_ENDS_FAR_HALF;
  }
  float share = sqrt(max(1.0 + cosine, 0.0) / (1.0 - cosine));
  if (end != STROKE_END_JOIN_BEVEL) {
    share = rsqrt(max(1.0 - cosine * cosine, 1e-6));
    if (end == STROKE_END_JOIN_MITER_CLIP) {
      share = min(share, max(miter_limit, 1.0) * rsqrt(0.5 - 0.5 * cosine));
    }
  }
  return min(uint(sqrt(share / STROKE_ENDS_FAR_SCALE) + 0.5), 255u);
}

// The tangent of half of the angle that a line turns by, for its sine and cosine: endless
// where it turns right back, which `f32` can still tell the sine and cosine of.
constant float STROKE_BEND_BACK = 1e9;
// How far apart two segments are at most where the shorter one ends, in device pixels, for the
// turn between them to count as one right back. The cosine of a turn that is nearly one tells
// nothing of its angle, but the sine does, and long segments are apart by more than this.
constant float STROKE_BACK_GAP = 1.0 / 64.0;

StrokeInput stroke_piece(uint point_id, constant StrokePoint *points, float miter_limit,
                         bool is_flat, bool simple) {
  uint start_kind = stroke_point_kind(points[point_id].kind, is_flat);
  uint end_kind = stroke_point_kind(points[point_id + 1u].kind, is_flat);
  uint2 ends = uint2(start_kind, end_kind) & STROKE_END_KIND_MASK;
  bool2 is_shared = bool2((start_kind & STROKE_POINT_SHARED) != 0u,
                          (end_kind & STROKE_POINT_SHARED) != 0u);
  bool2 is_tight = bool2((start_kind & STROKE_POINT_TIGHT) != 0u,
                         (end_kind & STROKE_POINT_TIGHT) != 0u);
  bool2 is_round = bool2(!is_shared.x && (ends.x == STROKE_END_ROUND || ends.x == STROKE_END_JOIN_ROUND),
                         !is_shared.y && (ends.y == STROKE_END_ROUND || ends.y == STROKE_END_JOIN_ROUND));
  float2 from = float2(points[point_id].position.x, points[point_id].position.y);
  float2 along = float2(points[point_id].direction.x, points[point_id].direction.y);
  float2 previous = float2(points[max(point_id, 1u) - 1u].direction.x,
                           points[max(point_id, 1u) - 1u].direction.y);
  float2 next = float2(points[point_id + 1u].direction.x, points[point_id + 1u].direction.y);
  float segment_length = points[point_id].length;

  StrokeInput output;
  output.position = float4(0.0, 0.0, 0.0, 1.0);
  output.length = segment_length;
  output.from = from;
  output.others = float2(points[max(point_id, 1u) - 1u].length, points[point_id + 1u].length);
  output.ends = stroke_cap_kind(stroke_point_kind(points[max(point_id, 1u) - 1u].kind, is_flat))
                    << STROKE_ENDS_CAP_SHIFT |
                stroke_cap_kind(stroke_point_kind(points[point_id + 2u].kind, is_flat))
                    << (STROKE_ENDS_CAP_SHIFT + 2u) |
                stroke_far_reach(max(point_id, 1u) - 1u, points, miter_limit, simple)
                    << STROKE_ENDS_FAR_SHIFT |
                stroke_far_reach(point_id + 2u, points, miter_limit, simple)
                    << (STROKE_ENDS_FAR_SHIFT + 8u);
  // Simple strokes never reverse and have no square caps or cut corners.
  if (!simple) {
    output.ends |= stroke_limit_kind(start_kind) << STROKE_ENDS_LIMIT_SHIFT |
                   stroke_limit_kind(end_kind) << (STROKE_ENDS_LIMIT_SHIFT + 2u) |
                   (!is_shared.x && ends.x == STROKE_END_SQUARE ? STROKE_ENDS_SQUARE_START : 0u) |
                   (!is_shared.y && ends.y == STROKE_END_SQUARE ? STROKE_ENDS_SQUARE_END : 0u) |
                   (is_flat && (start_kind & STROKE_POINT_COVERED) != 0u ? STROKE_ENDS_COVERED_START
                                                                         : 0u) |
                   (is_flat && (end_kind & STROKE_POINT_COVERED) != 0u ? STROKE_ENDS_COVERED_END
                                                                       : 0u);
  }
  output.along = along;
  float2 sines = float2(previous.x * along.y - previous.y * along.x,
                        along.x * next.y - along.y * next.x);
  float2 cosines = float2(dot(previous, along), dot(along, next));
  bool2 is_back = abs(sines) * min(output.others, float2(segment_length)) <= STROKE_BACK_GAP;
  float2 bends = select(sines / max(1.0 + cosines, 1e-6),
                        select((1.0 - cosines) / select(sines, float2(1.0), is_back),
                               select(float2(-STROKE_BEND_BACK), float2(STROKE_BEND_BACK),
                                      sines >= 0.0),
                               is_back),
                        !simple && 1.0 + cosines <= 1e-6);
  output.bends = select(float2(0.0), bends, is_shared);
  bool2 is_rounded = bool2(is_shared.x && (start_kind & STROKE_POINT_ROUNDED) != 0u,
                           is_shared.y && (end_kind & STROKE_POINT_ROUNDED) != 0u);
  uint flags = (is_round.x || is_rounded.x ? STROKE_ROUND_START : 0u) |
               (is_round.y || is_rounded.y ? STROKE_ROUND_END : 0u) |
               (is_tight.x ? STROKE_TIGHT_START : 0u) | (is_tight.y ? STROKE_TIGHT_END : 0u) |
               (is_shared.x && ends.x > STROKE_END_JOIN_ROUND ? STROKE_CORNER_START : 0u) |
               (is_shared.y && ends.y > STROKE_END_JOIN_ROUND ? STROKE_CORNER_END : 0u) |
               ((start_kind & STROKE_POINT_SMOOTH) != 0u ? STROKE_SMOOTH_START : 0u) |
               ((end_kind & STROKE_POINT_SMOOTH) != 0u ? STROKE_SMOOTH_END : 0u);
  output.flags = flags;
  return output;
}

// A segment of a stroke: a strip along its line that is as wide as the stroke, and ends at a
// line across each end, or goes around the point there. Eight vertices: four around what the
// stroke covers entirely, and four around all pixels that the piece reaches into. Triangles
// between those are for the pixels that are covered in part.
//
// Where two segments meet at a `StrokePoint::SHARED` turn, both end at the line through the
// middle of the turn, so what they cover fits together. Their triangles go on past it, because
// each of them covers a part of the pixels there. Where the segments are too short for their
// edges on the inside of the turn to meet before that line (`StrokePoint::TIGHT`), they go on to
// the point on that side instead, and overlap. Each pixel there is drawn for the segment that
// is nearest to it, so nothing counts twice: see `stroke_owned`.
// The direction away from a turn on its outside, along the line through its middle.
float2 stroke_outward(float2 before, float2 after) {
  float cosine = dot(before, after);
  if (cosine < 0.0) {
    return (before - after) * rsqrt(max(2.0 - 2.0 * cosine, 1e-6));
  }
  float outside = before.x * after.y - before.y * after.x > 0.0 ? -1.0 : 1.0;
  float2 middle = float2(-before.y, before.x) + float2(-after.y, after.x);
  return middle * (outside * rsqrt(max(2.0 + 2.0 * cosine, 1e-6)));
}

// How far from the point a corner is cut off, on the outside of the turn: at the limit for a
// miter, and through the ends of the edges of both segments for a bevel.
float stroke_cut_limit(uint end, float radius, float miter_limit, float cosine) {
  return end == STROKE_END_JOIN_BEVEL ? radius * sqrt(max(0.5 + 0.5 * cosine, 0.0))
                                      : radius * max(miter_limit, 1.0);
}

// How far from the point of a corner that is cut off the vertex is that both of its segments
// share on the inside of the turn, on the line through its middle. Pixels are only covered
// entirely if all of them is before the cut, and that is farther into a narrow stroke than they
// are from its sides. `inset` is how far from the line through a segment pixels are covered
// entirely beside it.
float stroke_cut_inside(float limit, float inset, float cosine) {
  float half_cosine = sqrt(max(0.5 + 0.5 * cosine, 0.0));
  return clamp(STROKE_PIXEL_REACH - limit, inset, inset / max(half_cosine, 0.25));
}

// Where a vertex goes that is `offset` from the point of a corner that is cut off, and that the
// stroke covers pixels entirely at: back along its segment, which ends in the direction `away`
// there, until all of a pixel there is before the cut. Both the segment and the fan at the
// point work it out from the same numbers, so that they get exactly the same.
float2 stroke_before_cut(float2 offset, float2 away, float2 before, float2 after, float limit,
                         float segment_length) {
  float half_sine = sqrt(max(0.5 - 0.5 * dot(before, after), 0.0));
  float over = dot(offset, stroke_outward(before, after)) - (limit - STROKE_PIXEL_REACH);
  return offset - away * clamp(over / max(half_sine, 1e-3), 0.0, 0.5 * segment_length);
}

// Matches the fourth part of a butt cap in StrokeMesh::fans. The segment and
// the fan at the turn must agree on where the exposed edge starts.
bool stroke_exposed(bool tight, uint far_kind, float other_length, float radius) {
  return tight && (far_kind & STROKE_POINT_FANNED) != 0u &&
         stroke_cap_kind(far_kind) == STROKE_CUT_BUTT && other_length < radius;
}

// The cosine of the widest turn at a corner whose tip is cut off that the segments are drawn up
// to the tip of. `mesh.rs` has them overlap at wider ones: see `WIDEST_ROUND_SHARED_TURN`.
constant float STROKE_WIDEST_POINTED_CLIP = -0.98;

StrokeVertex stroke_segment(uint vertex_id, constant StrokePoint *points,
                            constant StrokePaint *paints,
                            constant Size_DevicePixels *viewport_size, bool is_middle) {
  uint point_id = vertex_id >> 3u;
  bool is_end = (vertex_id & 4u) != 0u;
  uint column = vertex_id & 3u;
  uint start_kind = points[point_id].kind;
  if ((start_kind & STROKE_POINT_SKIPPED) != 0u) {
    return stroke_nothing();
  }
  uint stroke_id = points[point_id].stroke;
  bool is_flat = (paints[stroke_id].shape & STROKE_FLAT) != 0u;
  start_kind = stroke_point_kind(start_kind, is_flat);
  uint end_kind = stroke_point_kind(points[point_id + 1u].kind, is_flat);
  uint2 ends = uint2(start_kind, end_kind) & STROKE_END_KIND_MASK;
  bool2 is_shared = bool2((start_kind & STROKE_POINT_SHARED) != 0u,
                          (end_kind & STROKE_POINT_SHARED) != 0u);
  bool2 is_tight = bool2((start_kind & STROKE_POINT_TIGHT) != 0u,
                         (end_kind & STROKE_POINT_TIGHT) != 0u);
  bool2 is_round = bool2(!is_shared.x && (ends.x == STROKE_END_ROUND || ends.x == STROKE_END_JOIN_ROUND),
                         !is_shared.y && (ends.y == STROKE_END_ROUND || ends.y == STROKE_END_JOIN_ROUND));
  float2 from = float2(points[point_id].position.x, points[point_id].position.y);
  float2 to = float2(points[point_id + 1u].position.x, points[point_id + 1u].position.y);
  float2 along = float2(points[point_id].direction.x, points[point_id].direction.y);
  float2 previous = float2(points[max(point_id, 1u) - 1u].direction.x,
                           points[max(point_id, 1u) - 1u].direction.y);
  float2 next = float2(points[point_id + 1u].direction.x, points[point_id + 1u].direction.y);
  float segment_length = points[point_id].length;
  float2 normal = float2(-along.y, along.x);
  float radius = paints[stroke_id].radius;

  float side = column < 2u ? -1.0 : 1.0;
  bool is_outer = column == 0u || column == 3u;
  // A stroke that is too narrow to cover any pixel entirely has no middle.
  bool has_middle = radius >= STROKE_NARROW;
  float margin = STROKE_PIXEL_REACH + STROKE_PADDING;
  float across = is_outer ? radius + margin : has_middle ? radius - STROKE_PIXEL_REACH : 0.0;

  // The end that the vertex is at: the point there, and the segments before and after it. One of
  // them is this one. `away` is the direction in which this one ends there.
  float2 joint = is_end ? to : from;
  float2 before = is_end ? along : previous;
  float2 after = is_end ? next : along;
  float2 away = is_end ? along : -along;
  uint end = is_end ? ends.y : ends.x;
  float turn = before.x * after.y - before.y * after.x;
  float cosine = dot(before, after);
  bool is_inside = side * turn > 0.0;
  float2 offset = normal * (side * across);
  bool is_tight_end = is_end ? is_tight.y : is_tight.x;
  // At a tight turn, the segments overlap on its inside, so each has its own vertices there. What
  // is within the inner vertices' distance of the point is covered entirely where the stroke
  // goes around the point. Elsewhere, that depends on where the stroke goes on.
  bool is_shared_end = is_end ? is_shared.y : is_shared.x;
  bool is_round_join = end == STROKE_END_JOIN_ROUND;
  bool is_cut_join = end == STROKE_END_JOIN_BEVEL || end == STROKE_END_JOIN_MITER_CLIP;
  // How far from the point a corner is cut off, on the outside of the turn.
  float limit = stroke_cut_limit(end, radius, paints[stroke_id].miter_limit, cosine);
  // A tight turn that is wide, and has no tip far from the point: the segment is drawn as far
  // around the point as the stroke reaches. Otherwise, as far as the line through the middle of
  // the turn on its outside, and as the point on its inside.
  // Where a fan is drawn at the point, the segment ends at the line across it: all of it at a
  // cap, and its outside at a turn. See `stroke_fan`.
  bool is_fanned = !is_flat && ((is_end ? end_kind : start_kind) & STROKE_POINT_FANNED) != 0u;
  // What is cut off of a corner isn't covered entirely, and neither are the pixels that the cut
  // goes through. A stroke that shows what is below it has something around what it covers
  // entirely there if it has a fan. Without one, the turn is too slight to tell.
  bool is_cut_back = is_cut_join && !is_outer && (is_flat || is_fanned);
  // A corner whose tip is cut off has its two edges meet far from the point where the line all
  // but turns right back, and is drawn as far as the cut instead.
  bool is_clipped = end == STROKE_END_JOIN_MITER_CLIP && cosine < STROKE_WIDEST_POINTED_CLIP;
  bool is_capped = !is_fanned && is_shared_end && is_tight_end &&
                   ((cosine < -0.5 && (is_round_join || end == STROKE_END_JOIN_BEVEL)) ||
                    is_clipped);
  // What is covered entirely between the two segments is so because the other one goes on
  // past it. Where that one ends at a flat cap before it is as far from the point as this
  // vertex, it doesn't, and the segment's edge shader tells what is covered there. A stroke
  // that shows what is below it needs what it covers entirely to tell its pieces apart.
  uint other_id = is_end ? point_id + 1u : max(point_id, 1u) - 1u;
  uint far_kind = stroke_point_kind(points[is_end ? point_id + 2u : other_id].kind, is_flat);
  uint far_cap = stroke_cap_kind(far_kind);
  bool is_cut_short = is_flat
      ? end >= STROKE_END_JOIN_ROUND &&
            (far_cap == STROKE_CUT_BUTT || far_cap == STROKE_CUT_SQUARE) &&
            points[other_id].length + (far_cap == STROKE_CUT_SQUARE ? radius : 0.0) < across
      : stroke_exposed(is_tight_end, far_kind, points[other_id].length, radius);
  // A slight bevel without a fan has no triangles across the end. Its inner
  // vertices on the outside of the turn must meet on the same line as the outer ones.
  bool is_on_line = !is_tight_end ||
                    (!is_inside && !is_capped && (is_outer || (!is_cut_back && !is_cut_short)));
  bool opposite_tight = is_end ? is_tight.x : is_tight.y;
  if (is_fanned && (!is_shared_end || !is_inside)) {
    // The line across the segment at the point. Before a flat cap, it is where pixels are
    // covered entirely.
    if (end == STROKE_END_BUTT || end == STROKE_END_SQUARE) {
      offset += away * stroke_flat_cap_start(end, radius, segment_length, opposite_tight);
    }
  } else if (is_shared_end && is_on_line) {
    // On the line through the middle of the turn. The outer vertices are where the edges of both
    // segments meet, and the inner ones are as far from the point as from the segments, so that
    // all between them is covered entirely. Both segments work this out from the same numbers,
    // and get exactly the same, so each pixel there is in one of them.
    float2 middle = float2(-before.y, before.x) + float2(-after.y, after.x);
    // What is cut off of a corner isn't covered entirely: only what is a pixel before the cut.
    float covered = across;
    if (is_cut_join && !is_outer) {
      float inward = stroke_cut_inside(limit, across, cosine);
      covered = is_inside ? inward : clamp(limit - STROKE_PIXEL_REACH, -inward, across);
    }
    is_cut_back = false;
    // The inset edges of an uncut miter meet on the same bisector. Give
    // its solid tip priority over the fringe of an overlapping join.
    bool inset_miter = !is_flat && !is_inside && end == STROKE_END_JOIN_MITER &&
                       cosine < 0.0 && radius >= 2.0 * STROKE_PIXEL_REACH;
    offset = middle * (side * ((is_outer || inset_miter) ? across / (1.0 + cosine)
                                                         : covered / sqrt(2.0 + 2.0 * cosine)));
  } else if (((is_end ? is_round.y : is_round.x) || (is_capped && (is_outer || is_round_join))) &&
             (is_outer || !is_cut_short)) {
    // Around the point. What is within the inner vertices' distance of it is covered entirely,
    // so they are on that circle, an eighth of the way around from the line.
    offset = is_outer ? offset + away * ((is_clipped ? limit : 0.0) + radius + margin)
                      : (normal * side + away) * (0.7071 * across);
  } else {
    // A line across the segment: at the point, or beyond it by half of the width for a square
    // cap. Pixels are only covered entirely if all of them is before it.
    float cut_at = end == STROKE_END_SQUARE ? radius : 0.0;
    // At a turn, the stroke goes on past the line, unless the other segment ends before it
    // gets there.
    float back = is_shared_end && !is_cut_short
                     ? 0.0
                     : stroke_flat_cap_start(end, radius, segment_length,
                                             end == STROKE_END_BUTT && opposite_tight);
    offset += away * (is_outer ? cut_at + margin : back);
  }
  if (is_cut_back) {
    offset = stroke_before_cut(offset, away, before, after, limit, segment_length);
  }
  float2 position = joint + offset;

  StrokeVertex output;
  output.index = is_middle ? stroke_id : point_id;
  output.position = to_device_position_impl(position, viewport_size);
  // A stroke that is narrower than a pixel covers none entirely.
  float level = is_outer ? -1.0 / 16.0 : min(radius / STROKE_PIXEL_REACH, 1.0);
  output.position.z = stroke_depth(stroke_id, paints, is_middle, level);
  return output;
}

// Where the triangles in the middle of the fan at a turn start, from the point. `outside` is one
// if the turn is to the left, or else minus one, and `inset` is how far from the line the stroke
// covers pixels entirely.
float2 stroke_fan_center(uint kind, float2 before, float2 after, float outside, float inset) {
  if ((kind & STROKE_POINT_SHARED) != 0u && (kind & STROKE_POINT_TIGHT) == 0u) {
    // Both segments end at the line through the middle of the turn on its inside, and what they
    // cover entirely ends short of the point. Their vertex there is worked out in the same way
    // in `stroke_segment`, so that nothing is left out between them and the fan.
    float2 middle = float2(-before.y, before.x) + float2(-after.y, after.x);
    return middle * (-outside * (inset / sqrt(2.0 + 2.0 * dot(before, after))));
  }
  // The segments end at the lines across them, which go through the point, and it is on the
  // side of a triangle of each. So the fan reaches a little into them instead.
  float2 first = float2(-before.y, before.x) * outside;
  float2 last = float2(-after.y, after.x) * outside;
  return (after - before - first - last) * STROKE_SEAM;
}

// What is around a `StrokePoint::FANNED` point of a stroke that shows what is below it, where its
// segments end at the lines across them: a cap, or the outside of a wide turn. It is a fan of
// parts around the point, and this is one of them: a triangle in the middle, which the stroke
// covers entirely, and a quadrilateral beyond it for the edge. Five vertices: the point, two on
// the middle's side of the edge, and two outside. Its pixels are drawn for one of the segments
// that meet at the point, as that segment's own are.
//
// A flat cap has no middle. Its parts are side by side across the end of the segment, from where
// pixels are covered entirely to where none is covered.
//
// `fan` is the index of the point, the index of the part from bit 24 on, and one less than how
// many parts the fan has from bit 28 on. Round ones have as many as it takes for their straight
// sides to be near the circle, so that the depths of their edges fall off as the stroke does
// around the point.
StrokeVertex stroke_fan(uint vertex_id, uint fan, constant StrokePoint *points,
                        constant StrokePaint *paints,
                        constant Size_DevicePixels *viewport_size, bool is_middle) {
  uint point_id = fan & 0xffffffu;
  uint part = (fan >> 24u) & 15u;
  uint part_count = ((fan >> 28u) & 15u) + 1u;
  bool is_center = vertex_id == 0u;
  bool is_outer = vertex_id >= 3u;
  // Which of the lines from the point between the parts the vertex is on.
  uint ring = part + uint(vertex_id == 2u || vertex_id == 4u);
  uint kind = points[point_id].kind;
  uint end = kind & STROKE_END_KIND_MASK;
  uint stroke_id = points[point_id].stroke;
  uint before_id = max(point_id, 1u) - 1u;
  float2 joint = float2(points[point_id].position.x, points[point_id].position.y);
  float2 before = float2(points[before_id].direction.x, points[before_id].direction.y);
  float2 after = float2(points[point_id].direction.x, points[point_id].direction.y);
  float radius = paints[stroke_id].radius;
  bool has_middle = radius >= STROKE_NARROW;
  float reach = radius + STROKE_PIXEL_REACH + STROKE_PADDING;
  float inset = has_middle ? radius - STROKE_PIXEL_REACH : 0.0;

  float2 offset = float2(0.0);
  // Whether the stroke covers pixels entirely at the vertex.
  bool is_inner = !is_outer;
  // The segment that the part is drawn for: the nearer one.
  uint segment_id = 2u * part + 1u < part_count ? before_id : point_id;
  // Where the triangle in the middle starts: a little way from the point into what the
  // segments beside it cover, or where those both end on the inside of the turn.
  float2 into_stroke = float2(0.0);
  if (end == STROKE_END_ROUND || end == STROKE_END_JOIN_ROUND) {
    // A part of a disc: where the fan starts, which way it goes on from there, how far around,
    // and where it ends.
    float2 first;
    float2 onward;
    float turned;
    float2 last;
    if (end == STROKE_END_ROUND) {
      // A cap. The line ends here if no segment starts here.
      bool is_last = (kind & STROKE_POINT_SKIPPED) != 0u;
      onward = is_last ? before : -after;
      first = float2(-onward.y, onward.x);
      turned = M_PI_F;
      last = -first;
      into_stroke = -onward * (2.0 * STROKE_SEAM);
      segment_id = is_last ? before_id : point_id;
    } else {
      // A join: what is between the lines across the ends of both segments, on the outside of
      // the turn.
      float turn = before.x * after.y - before.y * after.x;
      float outside = turn > 0.0 ? -1.0 : 1.0;
      first = float2(-before.y, before.x) * outside;
      last = float2(-after.y, after.x) * outside;
      onward = before;
      // A dot product of negative zero can give the wrong quadrant with fast atan2.
      float cosine = dot(before, after);
      turned = cosine == 0.0 ? 0.5 * M_PI_F : atan2(abs(turn), cosine);
      into_stroke = stroke_fan_center(kind, before, after, outside, inset);
    }
    // The outer vertices are far enough away for the side between them to be outside of the
    // circle.
    float angle = turned / float(part_count);
    float2 direction = first * cos(float(ring) * angle) + onward * sin(float(ring) * angle);
    float outer = reach / cos(0.5 * angle);
    // Its first and last vertices are the ones that the segments beside it end at, worked out
    // in the same way, so that each pixel on the edges is in one of them.
    bool is_first = ring == 0u;
    bool is_last_ring = ring == part_count;
    if (is_first || is_last_ring) {
      direction = is_first ? first : last;
      outer = reach;
    }
    offset = is_center ? float2(0.0) : direction * (is_outer ? outer : inset);
  } else if (end == STROKE_END_JOIN_BEVEL || end == STROKE_END_JOIN_MITER_CLIP) {
    // Between the edges of both segments, cut off by a line across the middle of the turn: at
    // the limit for a miter, and through the ends of the edges for a bevel. Three parts: one
    // beside each segment, and one along the cut.
    float turn = before.x * after.y - before.y * after.x;
    float cosine = dot(before, after);
    float outside = turn > 0.0 ? -1.0 : 1.0;
    float2 first = float2(-before.y, before.x) * outside;
    float2 last = float2(-after.y, after.x) * outside;
    float half_cosine = sqrt(max(0.5 + 0.5 * cosine, 0.0));
    float half_sine = sqrt(max(0.5 - 0.5 * cosine, 0.0));
    float limit = stroke_cut_limit(end, radius, paints[stroke_id].miter_limit, cosine);
    // Pixels are covered entirely if all of them is before the cut.
    float covered = limit - STROKE_PIXEL_REACH;
    // Whether each segment has its own vertices on the inside of the turn, on the line across
    // it at the point.
    bool is_apart = (kind & STROKE_POINT_SHARED) == 0u || (kind & STROKE_POINT_TIGHT) != 0u;
    into_stroke =
        stroke_fan_center(kind, before, after, outside, stroke_cut_inside(limit, inset, cosine));
    if (is_apart) {
      float2 outward = stroke_outward(before, after);
      into_stroke = outward * min(dot(into_stroke, outward), covered);
    }
    // The vertices of the first part are the other way around, so that the two triangles of
    // its edge are split from the second line: see below.
    uint line = part == 0u ? 1u - ring : ring;
    bool is_first = line < 2u;
    float2 beside = (is_first ? first : last) * (is_outer ? reach : inset);
    float2 away = is_first ? before : -after;
    float segment_length = points[is_first ? before_id : point_id].length;
    // How far along the edge of each segment the corners of the cut are from the line across it
    // at the point.
    float cut_at = is_outer ? limit + STROKE_PIXEL_REACH + STROKE_PADDING : covered;
    float along_edge =
        half_sine > 1e-4 ? (cut_at - (is_outer ? reach : inset) * half_cosine) / half_sine : 0.0;
    bool is_corner = line == 1u || line == 2u;
    if (is_outer || along_edge >= 0.0) {
      // The cut is beyond the lines across the segments, which end at the first and last lines.
      offset = beside + (is_corner ? away * max(along_edge, 0.0) : float2(0.0));
    } else if (is_corner) {
      // The cut goes through what the segments cover entirely, so they end at it: these are
      // their vertices on the outside of the turn, worked out in the same way.
      offset = stroke_before_cut(beside, away, before, after, limit, segment_length);
    } else if (is_apart) {
      // And these are the ones on the inside. The triangles from there to the outside are what
      // is left of the segments between the cut and the lines across them.
      uint far_kind = points[is_first ? point_id + 1u : before_id].kind;
      bool exposed = stroke_exposed((kind & STROKE_POINT_TIGHT) != 0u, far_kind,
                                    points[is_first ? point_id : before_id].length, radius);
      float back = exposed ? min(STROKE_PIXEL_REACH, 0.5 * segment_length) : 0.0;
      offset = stroke_before_cut(-beside - away * back, away, before, after, limit, segment_length);
    } else {
      offset = into_stroke;
    }
    if (is_center) {
      offset = float2(0.0);
    }
  } else if (end == STROKE_END_BUTT || end == STROKE_END_SQUARE) {
    if (is_middle) {
      return stroke_nothing();
    }
    // The line ends here if no segment starts here.
    bool is_last = (kind & STROKE_POINT_SKIPPED) != 0u;
    if (part == 3u) {
      // The extra strip across the adjacent segment's exposed end, using its own
      // vertices so the edges meet exactly. Fan indices are 1,2,4 and 1,4,3.
      uint other = is_last ? before_id - 1u : point_id + 1u;
      uint column = uint4(1u, 2u, 0u, 3u)[vertex_id - 1u];
      return stroke_segment(8u * other + (is_last ? 4u : 0u) + column, points, paints,
                            viewport_size, false);
    }
    segment_id = is_last ? before_id : point_id;
    float2 away = is_last ? before : -after;
    float2 normal = is_last ? float2(-before.y, before.x) : float2(-after.y, after.x);
    float cut_at = end == STROKE_END_SQUARE ? radius : 0.0;
    // It starts at the vertices that the segment ends at, worked out in the same way, so that
    // each pixel is in one of them.
    float across = ring == 0u || ring == 3u ? reach : inset;
    float side = ring < 2u ? -1.0 : 1.0;
    is_inner = !is_outer && (ring == 1u || ring == 2u);
    offset = normal * (side * across);
    bool opposite_tight = (points[is_last ? before_id : point_id + 1u].kind & STROKE_POINT_TIGHT) != 0u;
    offset += away * (is_outer ? cut_at + STROKE_PIXEL_REACH + STROKE_PADDING
                               : stroke_flat_cap_start(end, radius, points[segment_id].length,
                                                       opposite_tight));
  } else {
    return stroke_nothing();
  }
  StrokeVertex output;
  output.index = is_middle ? stroke_id : segment_id;
  // What is covered entirely has no vertex of a segment at the point. No pixel is drawn twice
  // for it.
  float2 position = joint + (is_middle && is_center ? into_stroke : offset);
  output.position = to_device_position_impl(position, viewport_size);
  // A stroke that is narrower than a pixel covers none entirely.
  float level = is_inner ? min(radius / STROKE_PIXEL_REACH, 1.0) : -1.0 / 16.0;
  output.position.z = stroke_depth(stroke_id, paints, is_middle, level);
  return output;
}

float4 stroke_color(uint stroke_id, float2 position, constant StrokePaint *paints) {
  if (paints[stroke_id].color.tag == 0u) {
    return hsla_to_rgba(paints[stroke_id].color.solid);
  }
  StrokePaint paint = paints[stroke_id];
  return background_color(prepare_background(paint.color), paint.color, paint.bounds, position);
}

vertex StrokeVertex stroke_segment_vertex(
    uint vertex_id [[vertex_id]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]]) {
  return stroke_segment(vertex_id, points, paints, viewport_size, false);
}

vertex StrokeVertex stroke_segment_middle_vertex(
    uint vertex_id [[vertex_id]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]]) {
  return stroke_segment(vertex_id, points, paints, viewport_size, true);
}

// The edges, for where only their depths are drawn: see `StrokeGroupKind::Translucent`.
vertex StrokeDepthInput stroke_segment_depth_vertex(
    uint vertex_id [[vertex_id]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]]) {
  return stroke_depth_only(stroke_segment(vertex_id, points, paints, viewport_size, false));
}

struct StrokeResetInput {
  float4 position [[position]];
};

// A rectangle at depth zero over what a stroke reaches, and a pixel more for what is rounded:
// see `StrokeGroup::resets`.
vertex StrokeResetInput stroke_reset_vertex(
    uint vertex_id [[vertex_id]],
    uint reset_id [[instance_id]],
    constant Bounds_ScaledPixels *resets [[buffer(StrokeInputIndex_Resets)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]]) {
  float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
  Bounds_ScaledPixels bounds = resets[reset_id];
  float2 position = float2(bounds.origin.x, bounds.origin.y) - 1. +
                    unit_vertex * (float2(bounds.size.width, bounds.size.height) + 2.);
  return StrokeResetInput{to_device_position_impl(position, viewport_size)};
}

// The parts of fans are listed, with eight vertex indices for each.
vertex StrokeVertex stroke_fan_vertex(
    uint vertex_id [[vertex_id]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]],
    constant uint *joints [[buffer(StrokeInputIndex_Joints)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]]) {
  return stroke_fan(vertex_id & 7u, joints[vertex_id >> 3u], points, paints, viewport_size, false);
}

vertex StrokeVertex stroke_fan_middle_vertex(
    uint vertex_id [[vertex_id]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]],
    constant uint *joints [[buffer(StrokeInputIndex_Joints)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]]) {
  return stroke_fan(vertex_id & 7u, joints[vertex_id >> 3u], points, paints, viewport_size, true);
}

vertex StrokeDepthInput stroke_fan_depth_vertex(
    uint vertex_id [[vertex_id]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]],
    constant uint *joints [[buffer(StrokeInputIndex_Joints)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]]) {
  return stroke_depth_only(
      stroke_fan(vertex_id & 7u, joints[vertex_id >> 3u], points, paints, viewport_size, false));
}

// How much of a pixel is on the inside of a straight edge with this normal, if its center is
// `inside` away from the edge on that side. A negative distance is on the outside.
float stroke_edge(float inside, float2 normal) {
  float2 slopes = abs(normal);
  float wide = max(slopes.x, slopes.y);
  float narrow = min(slopes.x, slopes.y);
  // The edge crosses the whole pixel up to the first distance, and cuts off a corner up to the
  // second one.
  float crossing = 0.5 * (wide - narrow);
  float corner = 0.5 * (wide + narrow);
  float distance = abs(inside);
  float cut = max(corner - distance, 0.0);
  float share = distance <= crossing ? 0.5 + distance / wide
                                     : 1.0 - cut * cut / max(2.0 * wide * narrow, 1e-9);
  return inside >= 0.0 ? share : 1.0 - share;
}

// How much of a pixel a strip covers that is twice the radius wide, for a pixel center that is
// `across` from its middle.
float stroke_strip(float across, float radius, float2 normal) {
  return saturate(stroke_edge(radius - across, normal) + stroke_edge(radius + across, normal) -
                  1.0);
}

// What a stroke covers entirely.
fragment float4 stroke_middle_fragment(
    StrokeVertex input [[stage_in]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]]) {
  return stroke_color(input.index, input.position.xy, paints);
}

// A segment of a stroke as a pixel sees it, relative to the pixel's center: where the center is
// along the segment's line and across it, the directions in which both go up by one for each
// pixel, and half of the stroke's width.
struct StrokePiece {
  float2 local;
  float2 along;
  float2 across;
  float radius;
};

// The widest turn that is taken for slight, as its cosine: the segments that meet there are
// taken for one whose edges bend a little. Wider ones take `stroke_joined`.
constant float STROKE_SLIGHT_TURN = 0.9394;

// How much of a pixel is inside of all of three lines, exactly. Each has a direction to its
// inside, and how far inside of it the pixel's center is. The first two must not be parallel. The
// third one can be `STROKE_UNCUT` away.
//
// What they leave of the pixel has straight sides: parts of the pixel's own, and parts of the
// lines. Each side spans a triangle with the point where the first two lines cross, and those
// add up to the area. The parts of those two lines span nothing with it.
float stroke_within(float2 first, float first_inside, float2 second, float second_inside,
                    float2 third, float third_inside) {
  float cross = first.x * second.y - first.y * second.x;
  float2 apex = float2(second_inside * first.y - first_inside * second.y,
                       first_inside * second.x - second_inside * first.x) / cross;
  // The pixel's sides: the lower and the upper one, then the left and the right one. Each line
  // leaves a part of each, from `low` to `high` along it.
  float4 at = float4(-0.5, 0.5, -0.5, 0.5);
  float4 low = float4(-0.5);
  float4 high = float4(0.5);
  float2 safe = select(first, float2(1e-6), abs(first) < 1e-6);
  float4 edge = -(first_inside + first.yyxx * at) / safe.xxyy;
  bool4 is_up = safe.xxyy > 0.0;
  low = select(low, max(low, edge), is_up);
  high = select(min(high, edge), high, is_up);
  safe = select(second, float2(1e-6), abs(second) < 1e-6);
  edge = -(second_inside + second.yyxx * at) / safe.xxyy;
  is_up = safe.xxyy > 0.0;
  low = select(low, max(low, edge), is_up);
  high = select(min(high, edge), high, is_up);
  safe = select(third, float2(1e-6), abs(third) < 1e-6);
  edge = -(third_inside + third.yyxx * at) / safe.xxyy;
  is_up = safe.xxyy > 0.0;
  low = select(low, max(low, edge), is_up);
  high = select(min(high, edge), high, is_up);
  float4 heights = float4(0.5 + apex.y, 0.5 - apex.y, 0.5 + apex.x, 0.5 - apex.x);
  float doubled = dot(heights, max(high - low, 0.0));
  if (third_inside < STROKE_PIXEL_REACH) {
    // The part of the third line that is in the pixel and inside of the other two.
    float2 origin = -third_inside * third;
    float2 direction = float2(third.y, -third.x);
    float2 inverse = float2(1.0, -1.0) / safe.yx;
    float2 one = (-0.5 - origin) * inverse;
    float2 other = (0.5 - origin) * inverse;
    float2 from = float2(max(min(one.x, other.x), min(one.y, other.y)),
                         min(max(one.x, other.x), max(one.y, other.y)));
    float2 slopes = float2(dot(first, direction), dot(second, direction));
    float2 rests = float2(dot(first, origin) + first_inside, dot(second, origin) + second_inside);
    slopes = select(slopes, float2(1e-6), abs(slopes) < 1e-6);
    float2 edges = -rests / slopes;
    from.x = max(from.x, max(slopes.x > 0.0 ? edges.x : from.x, slopes.y > 0.0 ? edges.y : from.x));
    from.y = min(from.y, min(slopes.x > 0.0 ? from.y : edges.x, slopes.y > 0.0 ? from.y : edges.y));
    doubled += (dot(third, apex) + third_inside) * max(from.y - from.x, 0.0);
  }
  return 0.5 * doubled;
}

// The same, for lines of which most leave all of a pixel inside, as around the middle of a wide
// stroke: only those that go through the pixel are looked at.
float stroke_inside(float2 first, float first_inside, float2 second, float second_inside,
                    float2 third, float third_inside, bool simple = false) {
  float least = min(min(first_inside, second_inside), third_inside);
  if (least >= STROKE_PIXEL_REACH) {
    return 1.0;
  }
  if (least <= -STROKE_PIXEL_REACH) {
    return 0.0;
  }
  bool3 is_through = float3(first_inside, second_inside, third_inside) < STROKE_PIXEL_REACH;
  if (uint(is_through.x) + uint(is_through.y) + uint(is_through.z) == 1u) {
    float2 normal = is_through.x ? first : is_through.y ? second : third;
    return stroke_edge(least, normal);
  }
  // With simple edges the two lines are perpendicular at a cap, or
  // meet at an angle between the slight-turn threshold and 60 degrees.
  if (!simple && abs(first.x * second.y - first.y * second.x) < 1.0 / 64.0) {
    if (is_through.z && abs(first.x * third.y - first.y * third.x) >= 1.0 / 64.0) {
      // Use the crossing pair for the apex and share one copy of stroke_within.
      float2 prior = second;
      float prior_inside = second_inside;
      second = third;
      second_inside = third_inside;
      third = prior;
      third_inside = prior_inside;
    } else {
      // Otherwise, what the one that leaves the least does, or what is between the two where
      // their insides face each other, as the edges of a stroke that turns right back do.
      float2 edges = float2(stroke_edge(first_inside, first), stroke_edge(second_inside, second));
      float both = dot(first, second) < 0.0 ? max(edges.x + edges.y - 1.0, 0.0)
                                            : min(edges.x, edges.y);
      return min(both, stroke_edge(third_inside, third));
    }
  }
  return stroke_within(first, first_inside, second, second_inside, third, third_inside);
}

// How much of a pixel is inside of a circle and past the line through its middle: half of a
// disc. `center` is where the middle is from the pixel's center, `ahead` is the direction past
// the line, and `across` the one along it.
//
// Added up along lines in the direction `ahead`, at four places across them.
float stroke_half_disc(float2 center, float radius, float2 ahead, float2 across) {
  float reach = 0.5 * (abs(across.x) + abs(across.y));
  float middle = -dot(center, across);
  float low = max(-radius, middle - reach);
  float high = min(radius, middle + reach);
  if (high <= low) {
    return 0.0;
  }
  float2 inverse = 1.0 / select(ahead, float2(1e-6), abs(ahead) < 1e-6);
  float sum = 0.0;
  for (uint place = 0u; place < 4u; place++) {
    float node = (place & 2u) != 0u ? 0.8611363 : 0.3399810;
    float weight = (place & 2u) != 0u ? 0.3478548 : 0.6521452;
    float at = 0.5 * (low + high) + 0.5 * (high - low) * ((place & 1u) != 0u ? node : -node);
    float2 from = center + across * at;
    float2 one = (-0.5 - from) * inverse;
    float2 other = (0.5 - from) * inverse;
    float2 enter = min(one, other);
    float2 leave = max(one, other);
    float first = max(max(enter.x, enter.y), 0.0);
    float last = min(min(leave.x, leave.y), sqrt(max(radius * radius - at * at, 0.0)));
    sum += weight * max(last - first, 0.0);
  }
  return 0.5 * (high - low) * sum;
}

// The widest round cap that is worked out as half of a disc. For wider ones, the edge is taken
// for straight within a pixel, which is closer then, and takes less.
constant float STROKE_WIDEST_EXACT_CAP = 2.5;

// The sines of the angles that a line turns to the left at the start and at the end of a
// segment, and then their cosines, from the tangents of half of the angles.
float4 stroke_turns(float2 bends) {
  float2 scales = 1.0 / (1.0 + bends * bends);
  return float4(2.0 * bends * scales, (1.0 - bends * bends) * scales);
}

// How far a pixel's center is inside of the two lines that cut a segment off, at its start and
// at its end: the line through the middle of a turn, or the one across a flat cap. `local` is
// where the center is from the start. Worked out from the center's exact place, the segments
// to both sides of a turn get the same but for the sign.
float2 stroke_cuts(StrokeInput input, float4 turns, float2 local, float radius) {
  uint flags = input.flags;
  bool2 is_round = bool2((flags & STROKE_ROUND_START) != 0u, (flags & STROKE_ROUND_END) != 0u);
  bool2 is_joint = bool2((flags & (STROKE_SMOOTH_START | STROKE_TIGHT_START)) != 0u,
                         (flags & (STROKE_SMOOTH_END | STROKE_TIGHT_END)) != 0u);
  bool2 is_square = bool2((input.ends & STROKE_ENDS_SQUARE_START) != 0u,
                          (input.ends & STROKE_ENDS_SQUARE_END) != 0u);
  float2 to_ends = float2(local.x, input.length - local.x);
  // At a turn, along what is halfway between the directions of the two segments.
  // From the tangents of half of the turns, which also tell where the line turns right back.
  float2 turned = (to_ends - local.y * input.bends) * rsqrt(1.0 + input.bends * input.bends);
  float2 flat = to_ends + select(float2(0.0), float2(radius), is_square);
  return select(select(flat, float2(STROKE_UNCUT), is_round), turned, is_joint);
}

// At a `StrokePoint::TIGHT` turn, the pixels of two segments overlap, and the one that is nearer
// draws each. Where both are as near, that is the one on the pixel's side of the line through
// the middle of the turn: within `STROKE_OWN` of the line, its side counts for up to
// `STROKE_NEARER`.
//
// Both segments work that out for themselves, from where the center is from the point of the
// turn. That is the same for both, and exact, so what they get differs by far less than
// `STROKE_UNSURE`. The segment that starts at the point draws the pixel unless the other one is
// nearer by that much, and the other one draws it only if it is nearer by as much itself. So
// one of them draws a pixel whose center is right on the line, as at a corner on a pixel's edge
// that is as steep to both sides.
constant float STROKE_OWN = 1.0 / 128.0;
constant float STROKE_NEARER = 1.0 / 64.0;
constant float STROKE_UNSURE = 1.0 / 256.0;

// How much nearer to a pixel's center a segment is than the one that it meets at a turn: less
// than nothing if the other one is. `offset` is where the center is from the point of the turn,
// along the segment and across it, `sine` and `cosine` are of the angle from the segment to the
// other one, `range` is where the other one is along its own line, `cap` is how far past its far
// end it is cut off straight, or less than nothing, `distance` is how far the segment is, and
// `inside` how far the center is on its side of the line through the middle of the turn.
//
// A segment is as far as its line, or as its point where the center is past the end of the
// line. Where it is cut off straight, the line goes on as far as that, and it draws nothing
// that is too far past it, so it isn't nearer there.
//
// Where the stroke ends at the far point of one of the two, in a pixel that is beside the other
// one, between its ends, the one that ends draws the pixel whichever is nearer
// (`STROKE_ENDS`), and tells what both cover of it: see `stroke_edge_color`. The other one
// leaves it out (`STROKE_YIELDS`). `is_within` is whether the pixel is that far from this
// segment's ends, `is_ending` whether its own far end is in it, and `reach` how far from its
// line a segment draws.
constant float STROKE_YIELDS = -2.0;
constant float STROKE_ENDS = 2.0;

//
// Where the two are as near, the pixel is on one side of the line through the middle of the
// turn, and that tells whose it is. Two things come before that:
//
// - Where the stroke all but turns back at the far point of one of them, at a corner that is
//   cut off, nothing is past the cut, however near the point is. So past that point, and
//   beside the other one, the other one draws the pixel whatever else does, and the one whose
//   point it is only if it is nearer for sure. Farther past the point than the corner reaches,
//   being nearer to it tells nothing at all. `own_far` and `own_near` are how far past this
//   segment's own far point and past the point of the turn the center is, `cut_far` is how far
//   past the other one's far point the cut is along its line, or less than nothing if it
//   doesn't end at such a corner, and `is_own_cut_far` whether this one does.
// - Where the line turns right back, both are on the same line, and all of what is beside both
//   is as near to both. The one that comes first draws it then, so that of any number of
//   segments that go back and forth over each other, only one does. `order` is one for the
//   first of the two there, minus one for the second, and nothing at other turns.
float stroke_nearer(float2 offset, float sine, float cosine, float2 range, float cap,
                    float distance, float inside, float reach, bool is_within, bool is_ending,
                    float own_far, float own_near, float order, float cut_far,
                    bool is_own_cut_far) {
  float2 other = float2(offset.x * cosine + offset.y * sine, offset.y * cosine - offset.x * sine);
  float past = other.x - clamp(other.x, range.x, range.y);
  // Both segments work out where the other one is, each from where the center is from itself,
  // so what they get differs a little. The one that ends draws wherever the other one may
  // leave the pixel out, and a pixel right where that starts may be drawn for both.
  float along = range.x < 0.0 ? -other.x : other.x;
  if (is_ending && along > STROKE_PIXEL_REACH &&
      along < abs(range.x + range.y) - STROKE_PIXEL_REACH) {
    return STROKE_ENDS;
  }
  // How far the center is past the other one's far point.
  float far = range.x < 0.0 ? range.x - other.x : other.x - range.y;
  float near = STROKE_PIXEL_REACH - STROKE_UNSURE;
  // The other one's triangles start at the line across it at the point of the turn, so it has
  // nothing to draw for what is before that, however short it is.
  bool is_beside = is_within && along > STROKE_UNSURE;
  if (cap >= 0.0) {
    if (far >= cap + STROKE_PIXEL_REACH) {
      return 1.0;
    }
    if (is_beside && far > -near && far - cap < near && abs(other.y) < reach - STROKE_UNSURE) {
      return STROKE_YIELDS;
    }
    if (far > 0.0) {
      // Past the cut, the other one has next to nothing, and this one draws what is on its own
      // side of the turn.
      bool is_on_side = range.x < 0.0 ? offset.x >= 0.0 : offset.x <= 0.0;
      if (is_on_side && far >= cap) {
        return 1.0;
      }
      past = max(far - cap, 0.0);
    }
  } else if (cap == STROKE_CAP_ROUND && is_beside && far > -near &&
             length(float2(max(far, 0.0), other.y)) < reach - STROKE_UNSURE) {
    return STROKE_YIELDS;
  }
  float side = clamp(inside / STROKE_OWN, -1.0, 1.0);
  // Both segments tell how far past a far point the center is, each from itself. The one that
  // is beside takes the pixel a little before the other one lets go of it.
  bool is_past_far = cap == STROKE_CAP_NONE && far > 0.5 * STROKE_UNSURE;
  // Past the point of this turn, what this segment tells of the pixel is what the turn covers,
  // which takes the other one to go on straight.
  if (is_past_far && cut_far >= 0.0 && own_near <= 0.5 * STROKE_UNSURE &&
      (own_far <= 0.5 * STROKE_UNSURE || far > 2.0 * cut_far + 0.5 * STROKE_UNSURE)) {
    return 1.0;
  }
  bool is_beside_other = other.x >= min(range.x, range.y) && other.x <= max(range.x, range.y);
  if (order != 0.0) {
    // Past the far point of one of them, the other one is the one that is beside.
    side = is_past_far && own_far <= 0.5 * STROKE_UNSURE
               ? 1.0
               : own_far > STROKE_UNSURE && far <= 0.0 ? -1.0 : order;
  } else if (is_own_cut_far && own_far > STROKE_UNSURE && is_beside_other) {
    side = -1.0;
  }
  return length(float2(past, other.y)) - distance + STROKE_NEARER * side;
}

// At tight turns away from the caps, both neighbors continue through
// their far endpoints. Compare distances to the two finite segments with
// the same tie break as stroke_nearer. The start and end use opposite signs.
bool stroke_owns_simple(float2 local, float length_along, float4 turns, float2 cuts,
                        float2 others, bool2 tight) {
  float2 past = float2(-local.x, local.x - length_along);
  bool2 unsure = tight && (cuts < STROKE_OWN || any(past > 0.0));
  if (!any(unsure)) {
    return true;
  }
  float distance = length(float2(max(max(past.x, past.y), 0.0), local.y));
  float2 along = past * turns.zw + local.y * turns.xy;
  float2 across = local.y * turns.zw - past * turns.xy;
  float2 beyond = along - clamp(along, 0.0, others);
  float2 side = clamp(cuts / STROKE_OWN, -1.0, 1.0);
  float2 nearer = sqrt(beyond * beyond + across * across) - distance + STROKE_NEARER * side;
  return !any(unsure && nearer < float2(-STROKE_UNSURE, STROKE_UNSURE));
}

// Whether a segment draws a pixel, and what both of the stroke's edge shaders need to tell.
struct StrokeOwned {
  bool is_drawn;
  // Whether the pixel's center is past the line through the middle of the turn at the start
  // and at the end of the segment.
  bool2 is_past;
  bool2 keep_tip;
};

bool stroke_in_range(StrokeInput input, float2 local, float2 cuts, float radius,
                     bool2 is_round, bool2 is_joint) {
  // Too far from the stroke: past a flat end, or from the segment and what goes around its
  // points. Past a pointed turn, the segment goes on straight as far as this can tell.
  float2 ends = select(float2(STROKE_UNCUT), cuts, !is_round && !is_joint);
  float around = clamp(local.x, is_round.x ? 0.0 : -STROKE_UNCUT,
                       is_round.y ? input.length : STROKE_UNCUT);
  float distance = length(float2(local.x - around, local.y));
  return min(min(ends.x, ends.y), radius - distance) > -STROKE_PIXEL_REACH;
}

// Each pixel is drawn for one segment: the one that its center is nearest to. Where two segments
// meet at a turn, that is the one on the pixel's side of the line through the middle of the
// turn. At a `StrokePoint::SMOOTH` turn, the triangles of both end at that line. At a
// `StrokePoint::TIGHT` one, they overlap, and each segment leaves out the pixels that the other
// one is nearer to.
StrokeOwned stroke_owned(StrokeInput input, float4 turns, float2 local, float2 cuts,
                         float radius, bool is_alone, bool simple) {
  uint flags = input.flags;
  bool2 is_round = bool2((flags & STROKE_ROUND_START) != 0u, (flags & STROKE_ROUND_END) != 0u);
  bool2 is_smooth = bool2((flags & STROKE_SMOOTH_START) != 0u, (flags & STROKE_SMOOTH_END) != 0u);
  bool2 is_tight = bool2((flags & STROKE_TIGHT_START) != 0u, (flags & STROKE_TIGHT_END) != 0u);
  bool2 is_joint = is_smooth || is_tight;
  float2 local_end = float2(local.x - input.length, local.y);
  StrokeOwned owned;
  owned.is_drawn = false;
  owned.keep_tip = bool2(false);
  // Where the line turns right back, the line through the middle of the turn is the segment's
  // own, and has it on both sides.
  bool2 is_reversed = !simple && is_tight && abs(input.bends) > 0.5 * STROKE_BEND_BACK;
  owned.is_past = is_tight && !is_reversed && cuts < -STROKE_OWN;
  if (simple) {
    float pixel_reach = 0.5 * (abs(input.along.x) + abs(input.along.y));
    if (!is_alone && min(min(local.x, -local_end.x), radius - abs(local.y)) >= pixel_reach) {
      owned.is_drawn = true;
      return owned;
    }
    owned.is_drawn = (is_alone || stroke_owns_simple(local, input.length, turns, cuts,
                                                     input.others, is_tight)) &&
                     stroke_in_range(input, local, cuts, radius, is_round, is_joint);
    return owned;
  }
  // Past a turn that is covered, the segment that comes back past it draws.
  bool2 is_covered = bool2((input.ends & STROKE_ENDS_COVERED_START) != 0u,
                           (input.ends & STROKE_ENDS_COVERED_END) != 0u);
  if ((is_covered.x && local.x < -STROKE_UNSURE) ||
      (is_covered.y && local_end.x > STROKE_UNSURE)) {
    return owned;
  }
  // Where the stroke ends at a flat cap less than half of its width from a tight turn, the
  // segment that it turns to has its own end showing on the inside of the turn: the short one
  // doesn't reach as far as that one's edge. The pixels that the line across that end is in
  // are drawn for that segment, which tells what the short one covers of them: see
  // `stroke_edge_color`. `claims` is where this segment turns to such a one.
  float2 caps = stroke_caps(input.ends, radius);
  float reach = radius + STROKE_PIXEL_REACH;
  bool2 is_square = bool2((input.ends & STROKE_ENDS_SQUARE_START) != 0u,
                          (input.ends & STROKE_ENDS_SQUARE_END) != 0u);
  bool2 is_other_stub = !is_alone && is_tight && caps == float2(0.0) && input.others < radius;
  // If both segments are short, neither can yield to the other unconditionally.
  bool2 is_stub = !is_alone && is_tight && !is_round.yx && !is_joint.yx && !is_square.yx &&
                  input.length < radius;
  bool2 both_short = is_stub && is_other_stub;
  is_stub = is_stub && !both_short;
  is_other_stub = is_other_stub && !both_short;
  // Only beside the short one: past the point of the turn, there is the corner.
  float2 beside_others = float2(local.y * turns.x - local.x * turns.z,
                                local_end.x * turns.w + local_end.y * turns.y);
  bool2 claims = is_other_stub && float2(local.y, local_end.y) * turns.xy > 0.0 &&
                 float2(local.x, -local_end.x) > -STROKE_PIXEL_REACH - STROKE_UNSURE &&
                 beside_others > -STROKE_UNSURE;
  for (uint at = is_stub.x ? 0u : 1u; at < (is_stub.y ? 2u : 1u); at++) {
    bool is_end = at == 1u;
    float2 offset = is_end ? local_end : local;
    float sine = is_end ? turns.y : -turns.x;
    float cosine = is_end ? turns.w : turns.z;
    float2 other =
        float2(offset.x * cosine + offset.y * sine, offset.y * cosine - offset.x * sine);
    float along = is_end ? other.x : -other.x;
    if (other.y * (is_end ? turns.y : turns.x) > 0.0 &&
        along > -STROKE_PIXEL_REACH + STROKE_UNSURE && abs(other.y) < reach - STROKE_UNSURE &&
        (is_end ? -offset.x : offset.x) > STROKE_UNSURE) {
      return owned;
    }
  }
  // A pixel that is all between the segment's edges and its ends is all in the stroke, whatever
  // else is near: another segment may be nearer and cover less of it, where the stroke ends at
  // a flat cap a little farther along.
  float pixel_reach = 0.5 * (abs(input.along.x) + abs(input.along.y));
  if (!is_alone && min(min(local.x, -local_end.x), radius - abs(local.y)) >= pixel_reach) {
    owned.is_drawn = true;
    return owned;
  }
  // This segment is the nearest one for sure where the center is beside it, and on its side of
  // the lines through the middles of its turns.
  bool is_beside = local.x >= 0.0 && local_end.x <= 0.0;
  bool2 is_flat = !is_round && !is_joint;
  // How far it is: see `stroke_nearer`.
  float2 flat_cuts = select(float2(STROKE_UNCUT), cuts, is_flat);
  float past = max(-min(flat_cuts.x, flat_cuts.y), 0.0);
  float beyond = max(is_flat.x ? 0.0 : -local.x, is_flat.y ? 0.0 : local_end.x);
  float outside = max(max(beyond, 0.0), past);
  // Past its own flat end, a segment draws what its cap covers whatever else is near: the
  // segment that it turns to at its other end may be nearer, but with a flat corner at its far
  // point, that one may not reach as far.
  bool is_in_cap = (is_flat.x && local.x < 0.0) || (is_flat.y && local_end.x > 0.0);
  // The stroke ends at an end of this segment, in this pixel or before it: it is past where
  // the cap starts. Where the stroke ends at the far point of the segment that this one turns
  // to, that one may draw the pixel instead. See `stroke_nearer`.
  bool2 is_ending = !is_joint && float2(local.x, -local_end.x) < STROKE_PIXEL_REACH;
  bool2 is_unsure = !is_alone && is_tight && !claims &&
                    (is_ending.yx || is_reversed ||
                     (!is_in_cap && (cuts < STROKE_OWN || !is_beside ||
                                                     caps != float2(STROKE_CAP_NONE))));
  // The segments before and after this one end at corners where the stroke all but turns
  // back, and that are cut off near the point: see `stroke_far_reach`. And so does this one,
  // at its start and at its end.
  float2 reaches = float2((uint2(input.ends, input.ends >> 8u) >> STROKE_ENDS_FAR_SHIFT) & 255u);
  float2 cuts_far = select(float2(-1.0), (radius * STROKE_ENDS_FAR_SCALE) * reaches * reaches,
                           reaches < float(STROKE_ENDS_FAR_CUT));
  uint2 limits = (uint2(input.ends, input.ends >> 2u) >> STROKE_ENDS_LIMIT_SHIFT) & 3u;
  bool2 is_own_cut = limits == uint2(STROKE_LIMIT_BEVEL) && turns.zw < STROKE_WIDEST_CUT_NEAR;
  // Beyond either the end or the side of the returning arm of a hairpin,
  // keep the outer miter for its own join to shade.
  bool2 corner = bool2((flags & STROKE_CORNER_START) != 0u, (flags & STROKE_CORNER_END) != 0u);
  bool2 on_tip = corner && limits == uint2(STROKE_LIMIT_NONE) &&
                 local.y * turns.xy < 0.0 && float2(-local.x, local_end.x) > STROKE_UNSURE;
  float2 across_others = abs(local.y * turns.zw + float2(local.x, -local_end.x) * turns.xy);
  // Flat strokes must keep the tip through the other arm's fringe.
  // With depth, the winning edge still needs the turn until it clears it.
  float side_limit = is_alone ? reach + STROKE_UNSURE : radius - STROKE_PIXEL_REACH - STROKE_UNSURE;
  owned.keep_tip = is_own_cut && on_tip.yx &&
                   (beside_others > input.others + STROKE_UNSURE ||
                    across_others > side_limit);
  float within = STROKE_PIXEL_REACH + STROKE_UNSURE;
  bool is_within = local.x > within && local_end.x < -within;
  if (is_unsure.x && !owned.keep_tip.x) {
    float nearer = stroke_nearer(local, -turns.x, turns.z,
                                 float2(-input.others.x, 0.0), caps.x,
                                 length(float2(outside, local.y)), cuts.x, reach, is_within,
                                 is_ending.y, local_end.x, -local.x,
                                 is_reversed.x ? -1.0 : 0.0, cuts_far.x, is_own_cut.y);
    if (nearer != STROKE_ENDS && !is_in_cap && nearer < -STROKE_UNSURE) {
      return owned;
    }
  }
  if (is_unsure.y && !owned.keep_tip.y) {
    float nearer = stroke_nearer(local_end, turns.y, turns.w,
                                 float2(0.0, input.others.y), caps.y,
                                 length(float2(outside, local_end.y)), cuts.y, reach, is_within,
                                 is_ending.x, -local.x, local_end.x,
                                 is_reversed.y ? 1.0 : 0.0, cuts_far.y, is_own_cut.x);
    if (nearer != STROKE_ENDS && !is_in_cap && nearer < STROKE_UNSURE) {
      return owned;
    }
  }
  owned.is_drawn = stroke_in_range(input, local, cuts, radius, is_round, is_joint);
  return owned;
}

// What is at one end of a segment, for `stroke_ended`.
struct StrokeEnd {
  // Where it is along the segment, and one if the segment ends there, or minus one if it starts
  // there.
  float joint;
  float away;
  // The sine and cosine of the angle that the line turns to the left there, and the tangent of
  // half of it.
  float sine;
  float cosine;
  float bend;
  // A turn that is too wide to take for slight, or else a cap: a round one, or else a flat one.
  bool is_wide;
  bool is_cap;
  // Whether the stroke goes around the point.
  bool is_round;
  // How far from the point a corner is cut off, and how far the pixel's center is inside of a
  // flat cap.
  float limit;
  float before;
  // How far from the point the other segment of a turn goes, along its line: see
  // `stroke_far_reach`. Only strokes that show what is below them tell.
  float far;
};

// How much more of a pixel a stroke covers around an end of a segment than the segment tells by
// itself: `straight` if its edges went on straight, or on the outside of a turn that the stroke
// goes around, as far from the point as the stroke is wide.
//
// At a turn, the other segment tells the rest. On the inside, what is past this segment's edge
// is still in the stroke where it is before the other one's, as far as the other one goes: the
// edges of a wide stroke are in pixels that are far from the point, and a short segment doesn't
// reach those. On the outside, a corner ends where
// the other one's edge crosses, or where it is cut off. At a cap, the stroke ends at a line, and
// a round one has half of a disc past it.
//
// Each of those is what a few lines leave of the pixel, less what one of them leaves.
float stroke_ended(StrokePiece piece, StrokeEnd end, float straight, bool is_alone, bool simple) {
  float2 offset = float2(piece.local.x - end.joint, piece.local.y);
  float turned = end.away * end.sine;
  float inner = end.sine > 0.0 ? 1.0 : -1.0;
  // The outer edges of this segment and of the other one, and what cuts the corner between them
  // off: a line across the middle of the turn.
  float2 first = inner * piece.across;
  float2 second = inner * (piece.across * end.cosine - piece.along * turned);
  float2 third = float2(1.0, 0.0);
  float3 insides = float3(piece.radius + inner * offset.y,
                          piece.radius + inner * (offset.y * end.cosine - offset.x * turned),
                          STROKE_UNCUT);
  if (!simple && end.limit < STROKE_UNCUT) {
    // Halfway between the two, from the tangent of half of the turn: that also tells where
    // the line turns right back.
    third = (piece.across - piece.along * (end.away * end.bend)) *
            (inner * rsqrt(1.0 + end.bend * end.bend));
    insides.z = end.limit + dot(piece.along * offset.x + piece.across * offset.y, third);
  }
  // The outside of a turn is all past the line across the segment's end. Beside the segment,
  // the other one's outer edge is only near where the line all but turns back, and is on the
  // inside of the turn there.
  bool is_outside = end.is_wide && !end.is_round &&
                    end.away * offset.x > -STROKE_PIXEL_REACH &&
                    insides.x > -STROKE_PIXEL_REACH &&
                    min(insides.y, insides.z) < STROKE_PIXEL_REACH;
  // How far past the inner edges.
  float2 past = insides.xy - 2.0 * piece.radius;
  bool is_inside =
      end.is_wide && past.x > -STROKE_PIXEL_REACH && past.y < STROKE_PIXEL_REACH;
  if (!end.is_wide) {
    // Between the edges, and before the line across the end.
    first = -piece.across;
    second = -end.away * piece.along;
    third = piece.across;
    insides = float3(piece.radius - piece.local.y,
                     end.is_cap ? end.away * (end.joint - piece.local.x) : end.before,
                     piece.radius + piece.local.y);
    is_outside = true;
  }
  // On the inside, the other segment only covers what is before the line across its far end:
  // as much of the pixel as that line leaves, of what its edges do.
  float reached = 1.0;
  float2 other = float2(end.away * end.cosine, end.sine);
  float before_far = end.far - dot(offset, other);
  if ((!simple || is_alone) && is_inside && before_far < STROKE_PIXEL_REACH) {
    reached = stroke_edge(before_far, piece.along * other.x + piece.across * other.y);
  }
  float change = 0.0;
  // The outside of a turn or a cap, and then the inside of a turn.
  for (uint side = is_outside ? 0u : 1u; side < (is_inside ? 2u : 1u); side++) {
    bool is_inner = side == 1u;
    float3 within = is_inner ? float3(past, STROKE_UNCUT) : insides;
    float left = stroke_inside(first, within.x, second, within.y, third, within.z, simple);
    float alone = stroke_edge(within.x, first);
    if (is_inner && !is_outside && insides.y < STROKE_PIXEL_REACH) {
      // Where the line all but turns back, the other segment's outer edge is past this one's
      // inner edge beside it, and what is between the two is as much as both leave. Past the
      // end, the outside of the turn takes that edge into account.
      alone = max(alone + stroke_edge(insides.y, second) - 1.0, left);
    }
    change += is_inner ? (alone - left) * reached : end.is_wide ? left - alone : left - straight;
  }
  if (end.is_cap) {
    float2 center = piece.along * (end.joint - piece.local.x) - piece.across * piece.local.y;
    change += stroke_half_disc(center, piece.radius, end.away * piece.along, piece.across);
  }
  return change;
}

// The edges of a stroke.
//
// Each pixel is drawn for one segment: see `stroke_owned`. That segment works out how much of
// the pixel the stroke covers around it: between its own edges, and where it ends or turns in
// the pixel, with what is there. So no pixel has to keep what was drawn of a stroke before.
//
// Only parts of a stroke that are not next to each other can be drawn for the same pixel: where
// it crosses itself, and where it turns so tightly that it meets itself again. Each of them
// then covers its share of what the others left.
float4 stroke_edge_color(StrokeVertex edge, constant StrokePoint *points,
                         constant StrokePaint *paints, bool is_alone, bool wide_uncut,
                         bool simple = false) {
  uint stroke_id = points[edge.index].stroke;
  StrokeInput input = stroke_piece(edge.index, points, paints[stroke_id].miter_limit,
                                   !is_alone && !simple, simple);
  input.position = edge.position;
  uint flags = input.flags;
  bool2 is_round = bool2((flags & STROKE_ROUND_START) != 0u, (flags & STROKE_ROUND_END) != 0u);
  bool2 is_smooth = bool2((flags & STROKE_SMOOTH_START) != 0u, (flags & STROKE_SMOOTH_END) != 0u);
  bool2 is_tight = bool2((flags & STROKE_TIGHT_START) != 0u, (flags & STROKE_TIGHT_END) != 0u);
  bool2 is_joint = is_smooth || is_tight;
  float2 local = stroke_local(input, input.from);
  StrokePiece piece;
  piece.local = local;
  piece.along = input.along;
  piece.across = float2(-input.along.y, input.along.x);
  piece.radius = paints[stroke_id].radius;
  float4 turns = stroke_turns(input.bends);
  float2 cuts = stroke_cuts(input, turns, local, piece.radius);
  StrokeOwned owned = stroke_owned(input, turns, local, cuts, piece.radius, is_alone, simple);
  if (!owned.is_drawn) {
    return float4(0.0);
  }

  // What is in the pixel besides the segment's own edges: turns and ends.
  float2 to_ends = float2(local.x, input.length - local.x);
  // Where the depth buffer tells which segment draws a pixel, that can be one whose triangles
  // reach past the line through the middle of a wide turn, on its inside. Near the point of a
  // corner, the edges of both segments are in the pixel all the same.
  bool2 is_corner = bool2((flags & STROKE_CORNER_START) != 0u, (flags & STROKE_CORNER_END) != 0u);
  // Nothing shows of a turn that is covered: the segment's edges go on straight there.
  bool2 is_covered = bool2((input.ends & STROKE_ENDS_COVERED_START) != 0u,
                           (input.ends & STROKE_ENDS_COVERED_END) != 0u);
  bool2 is_turn = is_joint && !is_covered && !owned.keep_tip &&
                  (!owned.is_past || (is_alone && is_corner && turns.zw < STROKE_SLIGHT_TURN));
  float2 limits = (simple || wide_uncut) ? float2(STROKE_UNCUT)
                             : stroke_limits(input.ends, piece.radius, paints[stroke_id].miter_limit,
                                             turns.zw);
  bool2 has_limit = limits < STROKE_UNCUT;
  bool2 is_near = is_turn && cuts < STROKE_PIXEL_REACH;
  bool2 is_cut_off = is_turn && has_limit && to_ends < STROKE_PIXEL_REACH;
  // A corner that is cut off counts as a wide turn if that takes a tip off of it.
  float2 sines = turns.xy;
  float2 cosines = turns.zw;
  float2 tips = piece.radius * (1.0 + 0.25 * (1.0 - cosines)) - limits;
  // Where the line turns right back, a stroke that goes around the point ends as with a round
  // cap there.
  bool2 is_reversed = !simple && is_tight && !is_covered && abs(input.bends) > 0.5 * STROKE_BEND_BACK;
  bool2 is_cap = (!is_joint || is_reversed) && is_round && to_ends < STROKE_PIXEL_REACH &&
                 !wide_uncut && piece.radius < STROKE_WIDEST_EXACT_CAP;
  bool2 is_wide = (is_near || is_cut_off) && !is_cap &&
                  (cosines < STROKE_SLIGHT_TURN || (has_limit && tips > 0.05));
  bool2 is_slight = is_near && !is_wide && !is_cap;
  bool2 is_cut = !is_joint && !is_round && cuts < STROKE_PIXEL_REACH;
  bool2 is_exact = is_wide || is_cap || is_cut;
  // The stroke goes around the points of round caps and joins.
  bool2 is_around = is_round && !is_cap;
  float nearest = clamp(local.x, is_around.x ? 0.0 : -STROKE_UNCUT,
                        is_around.y ? input.length : STROKE_UNCUT);
  float2 offset = float2(local.x - nearest, local.y);
  float share = 1.0;
  if (offset.x == 0.0) {
    // Beside the segment, between its edges. Past a slight turn, the other segment's edges go
    // on at an angle from where this one's would cross the line through the middle of the turn:
    // before the point on the inside of the turn, and after it on its outside. That moves the
    // edges in the pixel by as much as they are apart there on average, with the pixel taken
    // for a square along the segment.
    float2 tangents = select(float2(0.0), sines / max(cosines, 0.5), is_slight);
    float2 shifts = piece.radius * sines / (1.0 + max(cosines, 0.5));
    float reach = 0.5 * (abs(piece.along.x) + abs(piece.along.y));
    float2 left = max(shifts - to_ends + reach, 0.0);
    float2 left_rest = max(shifts - to_ends - reach, 0.0);
    float2 right = max(-shifts - to_ends + reach, 0.0);
    float2 right_rest = max(-shifts - to_ends - reach, 0.0);
    // On the inside of a turn, the edges only meet if both segments are long enough. On its
    // outside, a stroke that goes around the point is already that far from it.
    bool2 has_corner = abs(shifts) <= min(float2(input.length), input.others);
    bool2 is_inner_left = sines > 0.0;
    float2 scale = tangents / (4.0 * reach);
    float2 moved_left = select(float2(0.0), scale * (left * left - left_rest * left_rest),
                               select(!is_round, has_corner, is_inner_left));
    float2 moved_right = select(float2(0.0), scale * (right * right - right_rest * right_rest),
                                select(has_corner, !is_round, is_inner_left));
    float2 insides = piece.radius + float2(-local.y + moved_left.x + moved_left.y,
                                           local.y - moved_right.x - moved_right.y);
    share = stroke_edge(insides.x, piece.across);
    if (insides.y < STROKE_PIXEL_REACH) {
      share += stroke_edge(insides.y, piece.across) - 1.0;
    }
  } else {
    // Around a point.
    float distance = length(offset);
    float2 outward = (piece.along * offset.x + piece.across * offset.y) / distance;
    share = stroke_edge(piece.radius - distance, outward);
    if (piece.radius + distance < STROKE_PIXEL_REACH) {
      share += stroke_edge(piece.radius + distance, outward) - 1.0;
    }
  }
  if (any(is_exact)) {
    float straight = offset.x == 0.0 ? share : stroke_strip(local.y, piece.radius, piece.across);
    float2 reaches =
        float2((uint2(input.ends, input.ends >> 8u) >> STROKE_ENDS_FAR_SHIFT) & 255u);
    float2 fars = input.others + (piece.radius * STROKE_ENDS_FAR_SCALE) * reaches * reaches;
    if (!is_alone) {
      // The pixel is drawn for the segment that is nearest to it. Where the stroke goes on past
      // the other one's far point, the segments there are farther away, and still cover what
      // is on the inside of this turn.
      fars = select(fars, float2(STROKE_UNCUT),
                    stroke_caps(input.ends, piece.radius) == float2(STROKE_CAP_NONE));
    }
    // The start, and then the end.
    for (uint at = is_exact.x ? 0u : 1u; at < (is_exact.y ? 2u : 1u); at++) {
      bool is_end = at == 1u;
      StrokeEnd end;
      end.joint = is_end ? input.length : 0.0;
      end.away = is_end ? 1.0 : -1.0;
      end.sine = is_end ? sines.y : sines.x;
      end.cosine = is_end ? cosines.y : cosines.x;
      end.bend = is_end ? input.bends.y : input.bends.x;
      end.is_wide = is_end ? is_wide.y : is_wide.x;
      end.is_cap = is_end ? is_cap.y : is_cap.x;
      end.is_round = is_end ? is_round.y : is_round.x;
      end.limit = is_end ? limits.y : limits.x;
      end.before = is_end ? cuts.y : cuts.x;
      end.far = is_end ? fars.y : fars.x;
      share += stroke_ended(piece, end, straight, is_alone, simple);
    }
  }
  // For simple opaque strokes the mesh bounds the projection of the
  // adjacent strip, so no pixel here can reach the far cap.
  // Past a turn, what a segment tells of the pixel takes the other one to go on for as long as
  // it takes. Where that one ends at a flat cap instead, nothing is past the cut across it: of
  // what is past this segment's end in the pixel, only as much as the cut leaves.
  float2 flat_caps = stroke_caps(input.ends, piece.radius);
  bool2 is_cut_short =
      (!simple || is_alone) && is_joint && !is_covered && flat_caps >= 0.0 &&
      to_ends < STROKE_PIXEL_REACH;
  for (uint at = is_cut_short.x ? 0u : 1u; at < (is_cut_short.y ? 2u : 1u); at++) {
    bool is_end = at == 1u;
    float2 from_turn = float2(is_end ? -to_ends.y : local.x, local.y);
    float2 other = is_end ? float2(cosines.y, sines.y) : float2(-cosines.x, sines.x);
    float before_far = (is_end ? input.others.y + flat_caps.y : input.others.x + flat_caps.x) -
                       dot(from_turn, other);
    if (before_far < STROKE_PIXEL_REACH) {
      float reached = stroke_edge(before_far, piece.along * other.x + piece.across * other.y);
      float past = stroke_edge(is_end ? -to_ends.y : -to_ends.x, piece.along);
      share *= 1.0 - past * (1.0 - reached);
    }
  }
  // Where the line turns back tightly at one end of the segment, its other end can be beside
  // the segment that it turns to. The pixels that this one ends in are drawn for it all the
  // same: see `stroke_owned`. The other one covers them as far as its edges go, and this one
  // what is past the nearer of those: before its own edge there, and before its flat end.
  bool2 is_ended = !is_joint && to_ends < STROKE_PIXEL_REACH;
  bool2 is_beside = is_tight && is_ended.yx;
  if (!simple && any(is_beside)) {
    bool is_after = is_beside.y;
    float sine = is_after ? sines.y : -sines.x;
    float cosine = is_after ? cosines.y : cosines.x;
    float2 from_turn = float2(is_after ? -to_ends.y : local.x, local.y);
    float2 other = float2(from_turn.x * cosine + from_turn.y * sine,
                          from_turn.y * cosine - from_turn.x * sine);
    float along = is_after ? other.x : -other.x;
    float other_length = is_after ? input.others.y : input.others.x;
    // A pixel cut by both the butt cap and the start of the next segment
    // also contains the part beyond the cap that lies in that segment.
    float cap = is_after ? cuts.x : cuts.y;
    bool butt = !((is_after ? is_round.x : is_round.y) ||
                  (input.ends & (is_after ? STROKE_ENDS_SQUARE_START : STROKE_ENDS_SQUARE_END)) != 0u);
    if (is_alone && butt && input.length < piece.radius && cap < STROKE_PIXEL_REACH &&
        abs(along) <= STROKE_PIXEL_REACH && along < other_length - STROKE_PIXEL_REACH &&
        abs(local.y) < piece.radius - STROKE_PIXEL_REACH &&
        abs(other.y) < piece.radius - STROKE_PIXEL_REACH) {
      float2 into_other = (piece.along * cosine + piece.across * sine) * (is_after ? 1.0 : -1.0);
      float2 past_cap = piece.along * (is_after ? -1.0 : 1.0);
      share += stroke_inside(into_other, along, past_cap, -cap, piece.across, STROKE_UNCUT);
    } else if (along > STROKE_PIXEL_REACH && along < other_length - STROKE_PIXEL_REACH) {
      float2 normal = (piece.across * cosine - piece.along * sine) * (other.y < 0.0 ? -1.0 : 1.0);
      float covered = stroke_strip(other.y, piece.radius, normal);
      // This segment's own edge in the pixel: around the point that it ends at, or else beside
      // it.
      bool is_round_end = is_after ? is_round.x : is_round.y;
      float beyond = is_after ? min(local.x, 0.0) : max(-to_ends.y, 0.0);
      float2 from_end = float2(is_round_end ? beyond : 0.0, local.y);
      float distance = length(from_end);
      float2 inward = distance > 1e-6
                          ? -(piece.along * from_end.x + piece.across * from_end.y) / distance
                          : piece.across;
      float before = is_round_end ? STROKE_UNCUT : (is_after ? cuts.x : cuts.y);
      float past = stroke_inside(normal, abs(other.y) - piece.radius, inward,
                                 piece.radius - distance, piece.along * (is_after ? 1.0 : -1.0),
                                 before);
      share = max(share, min(covered + past, covered + share));
    }
  }
  share = saturate(share);
  if (share <= 0.0) {
    return float4(0.0);
  }
  float4 color = simple ? hsla_to_rgba(paints[stroke_id].color.solid)
                        : stroke_color(stroke_id, input.position.xy, paints);
  return float4(color.rgb, color.a * share);
}

fragment float4 stroke_edge_fragment(
    StrokeVertex edge [[stage_in]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]]) {
  return stroke_edge_color(edge, points, paints, false, false);
}

// The same, for strokes that show what is below them: see `StrokeGroupKind::Translucent`. The
// depth buffer has left one piece of the stroke in each pixel, which is the one that reaches
// the furthest into the stroke there, so it draws the pixel whether or not it is the nearest.
fragment float4 stroke_alone_edge_fragment(
    StrokeVertex edge [[stage_in]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]]) {
  return stroke_edge_color(edge, points, paints, true, false);
}

// Wide strokes with no clipped corners and no caps small enough to
// integrate as half discs. The other coverage calculations are identical.
fragment float4 stroke_wide_edge_fragment(
    StrokeVertex edge [[stage_in]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]]) {
  return stroke_edge_color(edge, points, paints, true, true);
}

fragment float4 stroke_wide_opaque_edge_fragment(
    StrokeVertex edge [[stage_in]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]]) {
  return stroke_edge_color(edge, points, paints, false, true);
}

fragment float4 stroke_simple_opaque_edge_fragment(
    StrokeVertex edge [[stage_in]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]]) {
  return stroke_edge_color(edge, points, paints, false, false, true);
}

fragment float4 stroke_simple_edge_fragment(
    StrokeVertex edge [[stage_in]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]]) {
  return stroke_edge_color(edge, points, paints, true, false, true);
}

fragment float4 stroke_simple_wide_edge_fragment(
    StrokeVertex edge [[stage_in]],
    constant StrokePoint *points [[buffer(StrokeInputIndex_Points)]],
    constant StrokePaint *paints [[buffer(StrokeInputIndex_Paints)]]) {
  return stroke_edge_color(edge, points, paints, true, true, true);
}

struct SurfaceVertexOutput {
  float4 position [[position]];
  float2 texture_position;
};

struct SurfaceFragmentInput {
  float4 position [[position]];
  float2 texture_position;
};

vertex SurfaceVertexOutput surface_vertex(
    uint vertex_id [[vertex_id]], uint surface_id [[instance_id]],
    constant SurfaceBounds *surfaces [[buffer(SurfaceInputIndex_Surfaces)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]],
    constant Size_DevicePixels *texture_size
    [[buffer(SurfaceInputIndex_TextureSize)]]) {
  float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
  SurfaceBounds surface = surfaces[surface_id];
  ClippedVertex clipped =
      clip_to_mask(unit_vertex, surface.bounds, surface.content_mask.bounds);
  float4 device_position =
      to_device_position_impl(clipped.position, viewport_size);
  // We are going to copy the whole texture, so the texture position corresponds
  // to the vertex's position within the unclipped surface bounds.
  float2 texture_position = clipped.unit_vertex;
  return SurfaceVertexOutput{
      device_position,
      texture_position};
}

fragment float4 surface_fragment(SurfaceFragmentInput input [[stage_in]],
                                 texture2d<float> y_texture
                                 [[texture(SurfaceInputIndex_YTexture)]],
                                 texture2d<float> cb_cr_texture
                                 [[texture(SurfaceInputIndex_CbCrTexture)]]) {
  constexpr sampler texture_sampler(mag_filter::linear, min_filter::linear);
  const float4x4 ycbcrToRGBTransform =
      float4x4(float4(+1.0000f, +1.0000f, +1.0000f, +0.0000f),
               float4(+0.0000f, -0.3441f, +1.7720f, +0.0000f),
               float4(+1.4020f, -0.7141f, +0.0000f, +0.0000f),
               float4(-0.7010f, +0.5291f, -0.8860f, +1.0000f));
  float4 ycbcr = float4(
      y_texture.sample(texture_sampler, input.texture_position).r,
      cb_cr_texture.sample(texture_sampler, input.texture_position).rg, 1.0);

  return ycbcrToRGBTransform * ycbcr;
}

struct NativeViewVertexOutput {
  float4 position [[position]];
};

vertex NativeViewVertexOutput native_view_vertex(
    uint vertex_id [[vertex_id]], uint native_view_id [[instance_id]],
    constant SurfaceBounds *native_views [[buffer(SurfaceInputIndex_Surfaces)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]]) {
  float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
  SurfaceBounds native_view = native_views[native_view_id];
  ClippedVertex clipped = clip_to_mask(unit_vertex, native_view.bounds,
                                       native_view.content_mask.bounds);
  return NativeViewVertexOutput{
      to_device_position_impl(clipped.position, viewport_size)};
}

// The pipeline does not blend, so this erases what was drawn beneath the view.
fragment float4 native_view_fragment(NativeViewVertexOutput input [[stage_in]]) {
  return float4(0.);
}

struct CompositeFragmentInput {
  float4 position [[position]];
  uint composite_id [[flat]];
};

vertex CompositeFragmentInput composite_vertex(
    uint vertex_id [[vertex_id]], uint composite_id [[instance_id]],
    constant CompositeInstance *composites [[buffer(CompositeInputIndex_Composites)]],
    constant Size_DevicePixels *viewport_size
    [[buffer(GlobalInputIndex_ViewportSize)]]) {
  float2 unit_vertex = float2(float(vertex_id & 1u), 0.5 * float(vertex_id & 2u));
  return CompositeFragmentInput{
      to_device_position(unit_vertex, composites[composite_id].bounds, viewport_size),
      composite_id};
}

// Outputs premultiplied colors, unlike the other shaders. The composite is in whole device pixels,
// so each pixel has its own texel.
fragment float4 composite_fragment(
    CompositeFragmentInput input [[stage_in]],
    constant CompositeInstance *composites [[buffer(CompositeInputIndex_Composites)]],
    texture2d<float> texture [[texture(CompositeInputIndex_Texture)]]) {
  CompositeInstance composite = composites[input.composite_id];
  float2 origin = float2(composite.bounds.origin.x, composite.bounds.origin.y);
  return texture.read(uint2(input.position.xy - origin)) * composite.opacity;
}

float4 hsla_to_rgba(Hsla hsla) {
  float h = hsla.h * 6.0; // Now, it's an angle but scaled in [0, 6) range
  float s = hsla.s;
  float l = hsla.l;
  float a = hsla.a;

  float c = (1.0 - fabs(2.0 * l - 1.0)) * s;
  float x = c * (1.0 - fabs(fmod(h, 2.0) - 1.0));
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

float3 srgb_to_linear(float3 color) {
  return pow(color, float3(2.2));
}

float3 linear_to_srgb(float3 color) {
  return pow(color, float3(1.0 / 2.2));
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

float4 to_device_position_impl(float2 position,
                               constant Size_DevicePixels *input_viewport_size) {
  float2 viewport_size = float2((float)input_viewport_size->width,
                                (float)input_viewport_size->height);
  float2 device_position =
      position / viewport_size * float2(2., -2.) + float2(-1., 1.);
  return float4(device_position, 0., 1.);
}

float4 to_device_position(float2 unit_vertex, Bounds_ScaledPixels bounds,
                          constant Size_DevicePixels *input_viewport_size) {
  float2 position =
      unit_vertex * float2(bounds.size.width, bounds.size.height) +
      float2(bounds.origin.x, bounds.origin.y);
  return to_device_position_impl(position, input_viewport_size);
}

float4 to_device_position_transformed(float2 unit_vertex, Bounds_ScaledPixels bounds,
                          TransformationMatrix transformation,
                          constant Size_DevicePixels *input_viewport_size) {
  float2 position =
      unit_vertex * float2(bounds.size.width, bounds.size.height) +
      float2(bounds.origin.x, bounds.origin.y);

  // Apply the transformation matrix to the position via matrix multiplication.
  float2 transformed_position = float2(0, 0);
  transformed_position[0] = position[0] * transformation.rotation_scale[0][0] + position[1] * transformation.rotation_scale[0][1];
  transformed_position[1] = position[0] * transformation.rotation_scale[1][0] + position[1] * transformation.rotation_scale[1][1];

  // Add in the translation component of the transformation matrix.
  transformed_position[0] += transformation.translation[0];
  transformed_position[1] += transformation.translation[1];

  float2 viewport_size = float2((float)input_viewport_size->width,
                                (float)input_viewport_size->height);
  float2 device_position =
      transformed_position / viewport_size * float2(2., -2.) + float2(-1., 1.);
  return float4(device_position, 0., 1.);
}


float2 to_tile_position(float2 unit_vertex, AtlasTile tile,
                        constant Size_DevicePixels *atlas_size) {
  float2 tile_origin = float2(tile.bounds.origin.x, tile.bounds.origin.y);
  float2 tile_size = float2(tile.bounds.size.width, tile.bounds.size.height);
  return (tile_origin + unit_vertex * tile_size) /
         float2((float)atlas_size->width, (float)atlas_size->height);
}

// The texture coordinates of the centers of a tile's first and last texels. Sampling between
// them never reaches past the tile, so filtering doesn't blend in what's next to it in the atlas.
float4 tile_texel_centers(AtlasTile tile, constant Size_DevicePixels *atlas_size) {
  float2 tile_origin = float2(tile.bounds.origin.x, tile.bounds.origin.y);
  float2 tile_size = float2(tile.bounds.size.width, tile.bounds.size.height);
  float2 first = tile_origin + 0.5;
  float2 last = tile_origin + tile_size - 0.5;
  float2 size = float2((float)atlas_size->width, (float)atlas_size->height);
  return float4(first / size, last / size);
}

// Selects corner radius based on quadrant.
float pick_corner_radius(float2 center_to_point, Corners_ScaledPixels corner_radii) {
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

// Signed distance of the point to the quad's border - positive outside the
// border, and negative inside.
float quad_sdf(float2 point, Bounds_ScaledPixels bounds,
               Corners_ScaledPixels corner_radii) {
    float2 half_size = float2(bounds.size.width, bounds.size.height) / 2.0;
    float2 center = float2(bounds.origin.x, bounds.origin.y) + half_size;
    float2 center_to_point = point - center;
    float corner_radius = pick_corner_radius(center_to_point, corner_radii);
    float2 corner_to_point = fabs(center_to_point) - half_size;
    float2 corner_center_to_point = corner_to_point + corner_radius;
    return quad_sdf_impl(corner_center_to_point, corner_radius);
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
            length(max(float2(0.0), corner_center_to_point)) +
            // 0 outside the inset quad, and negative inside
            min(0.0, max(corner_center_to_point.x, corner_center_to_point.y));

        return signed_distance_to_inset_quad - corner_radius;
    }
}

ClippedVertex clip_to_mask(float2 unit_vertex, Bounds_ScaledPixels bounds,
                           Bounds_ScaledPixels mask) {
  float2 bounds_origin = float2(bounds.origin.x, bounds.origin.y);
  float2 bounds_size = float2(bounds.size.width, bounds.size.height);
  float2 mask_origin = float2(mask.origin.x, mask.origin.y);
  float2 mask_size = float2(mask.size.width, mask.size.height);
  float2 origin = max(bounds_origin, mask_origin);
  float2 corner = min(bounds_origin + bounds_size, mask_origin + mask_size);
  float2 size = max(corner - origin, float2(0.));

  ClippedVertex result;
  result.position = origin + unit_vertex * size;
  result.unit_vertex = (result.position - bounds_origin) / bounds_size;
  return result;
}

float4 distance_from_clip_rect_transformed(float2 unit_vertex, Bounds_ScaledPixels bounds,
                               Bounds_ScaledPixels clip_bounds, TransformationMatrix transformation) {
  float2 position =
      unit_vertex * float2(bounds.size.width, bounds.size.height) +
      float2(bounds.origin.x, bounds.origin.y);
  float2 transformed_position = float2(0, 0);
  transformed_position[0] = position[0] * transformation.rotation_scale[0][0] + position[1] * transformation.rotation_scale[0][1];
  transformed_position[1] = position[0] * transformation.rotation_scale[1][0] + position[1] * transformation.rotation_scale[1][1];
  transformed_position[0] += transformation.translation[0];
  transformed_position[1] += transformation.translation[1];

  return float4(transformed_position.x - clip_bounds.origin.x,
                clip_bounds.origin.x + clip_bounds.size.width - transformed_position.x,
                transformed_position.y - clip_bounds.origin.y,
                clip_bounds.origin.y + clip_bounds.size.height - transformed_position.y);
}

float4 over(float4 below, float4 above) {
  float alpha = above.a + below.a * (1.0 - above.a);
  float3 premultiplied =
      above.rgb * above.a + below.rgb * below.a * (1.0 - above.a);
  return float4(premultiplied / (alpha == 0.0 ? 1.0 : alpha), alpha);
}

PreparedBackground prepare_background(Background background) {
  PreparedBackground prepared;
  prepared.tag = background.tag;
  prepared.color1 = float4(0.0);

  if (background.tag == 1u) {
    prepared.color0 = hsla_to_rgba(background.colors[0].color);
    prepared.color1 = hsla_to_rgba(background.colors[1].color);
    // Interpolating in Oklab means converting the endpoints once rather
    // than at every stop evaluation.
    if (background.color_space == 1u) {
      prepared.color0 = srgb_to_oklab(prepared.color0);
      prepared.color1 = srgb_to_oklab(prepared.color1);
    }
  } else {
    prepared.color0 = hsla_to_rgba(background.solid);
  }

  return prepared;
}

// Ordered (Bayer 4x4) dither threshold, remapped to [-1, +1].
float dither_offset(float2 position) {
  uint2 cell = uint2(position) & uint2(3u);
  uint z = cell.x ^ cell.y;
  uint threshold = ((z & 1u) << 3) | ((cell.y & 1u) << 2) | (z & 2u) |
                   ((cell.y & 2u) >> 1);
  return (float(threshold) + 0.5) * (1.0 / 8.0) - 1.0;
}

float4 background_color(PreparedBackground prepared, Background background,
                        Bounds_ScaledPixels bounds, float2 position) {
  float4 color = prepared.color0;
  if (prepared.tag == 0u) {
    return color;
  }

  float2 origin = float2(bounds.origin.x, bounds.origin.y);
  float2 size = float2(bounds.size.width, bounds.size.height);

  switch (prepared.tag) {
    case 1: {
      // -90 degrees to match the CSS gradient angle.
      float radians = (fmod(background.gradient_angle_or_pattern_height, 360.0) - 90.0) *
                      (M_PI_F / 180.0);
      float2 direction = float2(cos(radians), sin(radians));
      float extent = dot(abs(direction), size);
      float t = 0.0;
      if (extent > 0.0) {
        float2 center = origin + size * 0.5;
        float progress = 0.5 + dot(position - center, direction) / extent;
        float start = background.colors[0].percentage;
        float end = background.colors[1].percentage;
        if (end > start) {
          t = saturate((progress - start) / (end - start));
        } else {
          t = step(start, progress);
        }
      }
      color = mix(prepared.color0, prepared.color1, t);
      if (background.color_space == 1u) {
        color = oklab_to_srgb(color);
      }

      // Dither to reduce banding in gradients (especially dark/alpha).
      float dither = dither_offset(position);
      color.rgb += dither * 1.0 / 255.0;
      color.a += dither * 1.5 / 255.0;
      break;
    }
    case 2: {
      float pattern_height_encoded = background.gradient_angle_or_pattern_height;
      float pattern_width = (pattern_height_encoded / 65535.0) / 255.0;
      float pattern_interval = fmod(pattern_height_encoded, 65535.0) / 255.0;
      float pattern_height = pattern_width + pattern_interval;
      // Only the rotated x coordinate is used, and multiplying by the
      // rotation reduces it to dot(v, float2(cos a, sin a)).
      float stripe_angle = M_PI_F / 4.0;
      float2 stripe_direction = float2(cos(stripe_angle), sin(stripe_angle));
      float pattern_period = pattern_height * sin(stripe_angle);
      float threshold = pattern_period * (pattern_width / pattern_height) / 2.0;
      float pattern = fmod(dot(position - origin, stripe_direction), pattern_period);
      float distance = min(pattern, pattern_period - pattern) - threshold;
      color.a *= saturate(0.5 - distance);
      break;
    }
    case 3: {
      // checkerboard
      float cell_size = background.gradient_angle_or_pattern_height;
      float2 relative_position = position - origin;
      float x_index = floor(relative_position.x / cell_size);
      float y_index = floor(relative_position.y / cell_size);
      color.a *= saturate(fmod(x_index + y_index, 2.0));
      break;
    }
  }

  return color;
}

bool has_rounded_corners(Corners_ScaledPixels corner_radii) {
  return corner_radii.top_left != 0.0 || corner_radii.top_right != 0.0 ||
         corner_radii.bottom_right != 0.0 || corner_radii.bottom_left != 0.0;
}

bool has_border(Edges_ScaledPixels border_widths) {
  return border_widths.top != 0.0 || border_widths.right != 0.0 ||
         border_widths.bottom != 0.0 || border_widths.left != 0.0;
}

bool is_shaped(Quad quad) {
  return has_rounded_corners(quad.corner_radii) || has_border(quad.border_widths);
}
