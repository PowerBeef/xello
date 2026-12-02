// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe) Presentation Shaders:
//   - Legacy passthrough full-screen blit (`present_blit_vertex` / `present_blit_fragment`)
//   - Native EDR/HDR pass-through (Xenos 7e3 / linear -> Extended Linear Display P3
//     RGBA16Float / BGR10_XR) and SDR ACES Filmic / Extended Reinhard tone-mapping
//     (`present_edr_vertex` / `present_edr_fragment`)
//   - Optional Apple10+ (M5/M6) optical-flow research helper stub (strictly off default path)
//
// Self-contained (only #include <metal_stdlib>) so it compiles identically both
// offline into XelloShaders.metallib and online via MTL4Compiler.
// Host-side parameter structs are mirrored in shaders/presentation/present_types.h.

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Shared Parameter Layouts & Constants (mirrored in present_types.h)
// =============================================================================

constant uint kPresentOutputSdrAces = 1u;
constant uint kPresentOutputSdrReinhard = 2u;
constant uint kPresentOutputEdrLinear = 3u;
constant uint kPresentOutputLinearHdrPassthrough = 4u;

constant uint kPresentFlagSrc7e3Decode = 1u << 0u;
constant uint kPresentFlagSrcSrgbToLinear = 1u << 1u;
constant uint kPresentFlagSrcRec709ToP3 = 1u << 2u;
constant uint kPresentFlagDstSrgbEncode = 1u << 3u;
constant uint kPresentFlagEdrSoftClip = 1u << 4u;
constant uint kPresentFlagBgr10XrRange = 1u << 5u;
constant uint kPresentFlagForceOpaqueAlpha = 1u << 6u;
constant uint kPresentFlagSrcPwlToLinear = 1u << 7u;
constant uint kPresentFlagClampSubLsbBlack = 1u << 8u;

constant uint kOpticalFlowFlagInvertY = 1u << 0u;
constant uint kOpticalFlowFlagClampMotion = 1u << 1u;

struct alignas(16) PresentBlitParams {
  uint output_mode;
  uint flags;
  float exposure;
  float edr_headroom;

  float sdr_white_nits;
  float max_luminance_nits;
  float paper_white_scale;
  float reinhard_white_point;

  float uv_offset_x;
  float uv_offset_y;
  float uv_scale_x;
  float uv_scale_y;

  uint src_width;
  uint src_height;
  uint dst_width;
  uint dst_height;
};

struct alignas(16) OpticalFlowResearchParams {
  uint width;
  uint height;
  uint block_size;
  uint flags;

  float motion_scale_x;
  float motion_scale_y;
  float max_motion_pixels;
  float epsilon;
};

struct PresentBlitVertexOut {
  float4 position [[position]];
  float2 texcoord;
};

// =============================================================================
// Color Space, Xenos 7e3 & Tone-Mapping Helpers
// =============================================================================

// Exact Xenos 7e3 (10-bit unsigned float: 3-bit exp bias 3, 7-bit mantissa) -> FP32.
// Range [0.0, 31.875] bit-exact across all 1,024 codes 0x000..0x3FF.
inline float xenos_7e3_to_float32(uint v) {
  const uint clamped = v & 0x3FFu;
  const uint e = clamped >> 7u;
  const uint m = clamped & 0x7Fu;
  if (e == 0u) {
    return float(m) * (1.0f / 512.0f);
  }
  return as_type<float>(((e + 124u) << 23u) | (m << 16u));
}

inline float3 decode_xenos_7e3_rgb(float3 normalized_10bit) {
  const uint r = min(uint(rint(clamp(normalized_10bit.r, 0.0f, 1.0f) * 1023.0f)), 0x3FFu);
  const uint g = min(uint(rint(clamp(normalized_10bit.g, 0.0f, 1.0f) * 1023.0f)), 0x3FFu);
  const uint b = min(uint(rint(clamp(normalized_10bit.b, 0.0f, 1.0f) * 1023.0f)), 0x3FFu);
  return float3(xenos_7e3_to_float32(r), xenos_7e3_to_float32(g), xenos_7e3_to_float32(b));
}

inline float srgb_channel_to_linear(float c) {
  const float x = max(c, 0.0f);
  return (x <= 0.04045f) ? (x / 12.92f) : pow((x + 0.055f) / 1.055f, 2.4f);
}

inline float3 srgb_to_linear(float3 rgb) {
  return float3(srgb_channel_to_linear(rgb.r), srgb_channel_to_linear(rgb.g),
                srgb_channel_to_linear(rgb.b));
}

// Exact Xbox 360 Xenos Piecewise-Linear (PWL) gamma -> linear light:
//   [0.000, 0.250): c * 0.25          (64 stops, slope 1/4)
//   [0.250, 0.375): c * 0.50 - 0.0625 (32 stops, slope 1/2)
//   [0.375, 0.750): c - 0.25          (96 stops, slope 1)
//   [0.750, 1.000]: c * 2.00 - 1.0    (64 stops, slope 2)
inline float pwl_channel_to_linear(float y) {
  const float c = clamp(y, 0.0f, 1.0f);
  if (c < 0.25f) {
    return c * 0.25f;
  }
  if (c < 0.375f) {
    return c * 0.5f - 0.0625f;
  }
  if (c < 0.75f) {
    return c - 0.25f;
  }
  return c * 2.0f - 1.0f;
}

inline float3 decode_xenos_pwl_rgb(float3 rgb) {
  return float3(pwl_channel_to_linear(rgb.r), pwl_channel_to_linear(rgb.g),
                pwl_channel_to_linear(rgb.b));
}

inline float3 clamp_sub_lsb_black_rgb(float3 rgb) {
  // S7-GPU-05: Clamp 1-LSB 8-bit Xenos PWL black dither pedestal (1 / 1020 ~= 0.0009804, which
  // otherwise sRGB-encodes to visible RGB(3,3,3)) cleanly to exact 0.0 while preserving genuine
  // dark PWL code >= 2 (2 / 1020 ~= 0.001961 -> sRGB ~6) and leaving non-PWL sRGB 1..12 ramps
  // untouched.
  constexpr float kSubLsbFloor = 1.05f / (4.0f * 255.0f);
  return select(rgb, float3(0.0f), rgb < float3(kSubLsbFloor));
}

inline float linear_channel_to_srgb(float c) {
  const float x = clamp(c, 0.0f, 1.0f);
  return (x <= 0.0031308f) ? (x * 12.92f) : (1.055f * pow(x, 1.0f / 2.4f) - 0.055f);
}

inline float3 linear_to_srgb(float3 rgb) {
  return float3(linear_channel_to_srgb(rgb.r), linear_channel_to_srgb(rgb.g),
                linear_channel_to_srgb(rgb.b));
}

// ITU-R BT.709 / sRGB linear primaries (D65) -> Display P3 linear primaries (D65).
// Row sums are 1.0, preserving D65 white and HDR values > 1.0 without clamping.
inline float3 rec709_linear_to_display_p3_linear(float3 rgb) {
  return float3(0.822461969f * rgb.r + 0.177538031f * rgb.g,
                0.033194199f * rgb.r + 0.966805801f * rgb.g,
                0.017082631f * rgb.r + 0.072397441f * rgb.g + 0.910519928f * rgb.b);
}

// Narkowicz ACES Filmic tone mapping curve (linear HDR -> [0, 1] linear SDR).
inline float3 tonemap_aces_filmic(float3 x) {
  const float3 v = max(x, float3(0.0f));
  const float3 num = v * (2.51f * v + 0.03f);
  const float3 den = v * (2.43f * v + 0.59f) + 0.14f;
  return clamp(num / max(den, float3(1e-6f)), float3(0.0f), float3(1.0f));
}

// Luminance-preserving Extended Reinhard tone mapping (linear HDR -> [0, 1] linear SDR).
inline float3 tonemap_reinhard_extended(float3 rgb, float white_point) {
  const float3 v = max(rgb, float3(0.0f));
  const float luma = dot(v, float3(0.2126f, 0.7152f, 0.0722f));
  if (luma <= 1e-6f) {
    return float3(0.0f);
  }
  const float w = max(white_point, 1.0f);
  const float mapped_luma = (luma * (1.0f + (luma / (w * w)))) / (1.0f + luma);
  return clamp(v * (mapped_luma / luma), float3(0.0f), float3(1.0f));
}

// Smooth shoulder compression above 85% of display EDR headroom, preserving linear
// values strictly below knee and mapping highlights smoothly into [0, headroom].
inline float3 soft_clip_edr(float3 rgb, float headroom) {
  const float max_hr = max(headroom, 1.0f);
  const float knee = max_hr * 0.85f;
  const float peak = max(rgb.r, max(rgb.g, rgb.b));
  if (peak <= knee || peak <= 1e-6f) {
    return rgb;
  }
  const float excess = peak - knee;
  const float span = max(max_hr - knee, 1e-4f);
  const float compressed_peak = knee + (span * excess) / (excess + span);
  return rgb * (compressed_peak / peak);
}

// =============================================================================
// 1. Existing Passthrough Presentation Blit (Preserved Unchanged)
// =============================================================================

vertex PresentBlitVertexOut present_blit_vertex(uint vertex_id [[vertex_id]]) {
  const float2 uv = float2(float((vertex_id << 1u) & 2u), float(vertex_id & 2u));

  PresentBlitVertexOut out;
  out.position = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 0.0f, 1.0f);
  out.texcoord = uv;
  return out;
}

fragment float4 present_blit_fragment(PresentBlitVertexOut in [[stage_in]],
                                      texture2d<float, access::sample> source_texture
                                      [[texture(0)]],
                                      sampler source_sampler [[sampler(0)]]) {
  return source_texture.sample(source_sampler, in.texcoord);
}

// =============================================================================
// 2. Native EDR/HDR & SDR Tone-Mapped Presentation Blit
// =============================================================================

vertex PresentBlitVertexOut present_edr_vertex(uint vertex_id [[vertex_id]],
                                               constant PresentBlitParams& params [[buffer(0)]]) {
  const float2 uv = float2(float((vertex_id << 1u) & 2u), float(vertex_id & 2u));

  PresentBlitVertexOut out;
  out.position = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 0.0f, 1.0f);
  out.texcoord = float2(params.uv_offset_x + uv.x * params.uv_scale_x,
                        params.uv_offset_y + uv.y * params.uv_scale_y);
  return out;
}

fragment float4 present_edr_fragment(PresentBlitVertexOut in [[stage_in]],
                                     constant PresentBlitParams& params [[buffer(0)]],
                                     texture2d<float, access::sample> source_texture [[texture(0)]],
                                     sampler source_sampler [[sampler(0)]]) {
  float4 sample_rgba = source_texture.sample(source_sampler, in.texcoord);
  float3 rgb = sample_rgba.rgb;

  // Step 1: Optional source decoding (Xenos 7e3 10-bit float, Xenos PWL gamma, or sRGB -> linear).
  if ((params.flags & kPresentFlagSrc7e3Decode) != 0u) {
    rgb = decode_xenos_7e3_rgb(rgb);
  } else if ((params.flags & kPresentFlagSrcPwlToLinear) != 0u) {
    rgb = decode_xenos_pwl_rgb(rgb);
    rgb = clamp_sub_lsb_black_rgb(rgb);
  } else if ((params.flags & kPresentFlagSrcSrgbToLinear) != 0u) {
    rgb = srgb_to_linear(rgb);
  }
  if ((params.flags & kPresentFlagClampSubLsbBlack) != 0u) {
    rgb = clamp_sub_lsb_black_rgb(rgb);
  }

  // Step 2: Exposure adjustment in linear light.
  const float exposure = (params.exposure > 0.0f) ? params.exposure : 1.0f;
  rgb *= exposure;

  // Step 3: Optional Rec.709 (Xbox 360 native) -> Display P3 linear gamut conversion.
  if ((params.flags & kPresentFlagSrcRec709ToP3) != 0u) {
    rgb = rec709_linear_to_display_p3_linear(rgb);
  }

  const float out_alpha =
      ((params.flags & kPresentFlagForceOpaqueAlpha) != 0u) ? 1.0f : sample_rgba.a;

  // Step 4: Output transfer (unclamped linear HDR passthrough, EDR linear, or SDR tone-map).
  if (params.output_mode == kPresentOutputLinearHdrPassthrough) {
    return float4(max(rgb, float3(0.0f)), out_alpha);
  }

  if (params.output_mode == kPresentOutputEdrLinear) {
    const float paper_scale = (params.paper_white_scale > 0.0f) ? params.paper_white_scale : 1.0f;
    rgb *= paper_scale;
    if ((params.flags & kPresentFlagEdrSoftClip) != 0u && params.edr_headroom > 1.0f) {
      rgb = soft_clip_edr(rgb, params.edr_headroom);
    }
    if ((params.flags & kPresentFlagBgr10XrRange) != 0u) {
      // Apple MTLPixelFormatBGR10_XR representable extended range [-0.752941, 1.25098].
      rgb = clamp(rgb, float3(-0.75f), float3(1.25f));
    }
    return float4(rgb, out_alpha);
  }

  if (params.output_mode == kPresentOutputSdrAces) {
    rgb = tonemap_aces_filmic(rgb);
  } else if (params.output_mode == kPresentOutputSdrReinhard) {
    rgb = tonemap_reinhard_extended(rgb, params.reinhard_white_point);
  } else {
    rgb = clamp(rgb, float3(0.0f), float3(1.0f));
  }

  if ((params.flags & kPresentFlagDstSrgbEncode) != 0u) {
    rgb = linear_to_srgb(rgb);
  }

  return float4(rgb, out_alpha);
}

// =============================================================================
// 3. Optional M5/M6 Apple10+ Optical-Flow Research Helper Stub (OFF Default Path)
// =============================================================================
// Lightweight gradient motion-vector research kernel used only when explicitly
// enabled via optical-flow research probes. Never scheduled on the default
// presentation critical path.

kernel void present_research_optical_flow_stub(
    constant OpticalFlowResearchParams& params [[buffer(0)]],
    texture2d<half, access::read> prev_luma [[texture(0)]],
    texture2d<half, access::read> curr_luma [[texture(1)]],
    texture2d<half, access::write> out_motion [[texture(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }

  const uint x_prev = (gid.x > 0u) ? (gid.x - 1u) : 0u;
  const uint x_next = min(gid.x + 1u, params.width - 1u);
  const uint y_prev = (gid.y > 0u) ? (gid.y - 1u) : 0u;
  const uint y_next = min(gid.y + 1u, params.height - 1u);

  const float c_curr = float(curr_luma.read(gid).r);
  const float c_prev = float(prev_luma.read(gid).r);
  const float ix = 0.5f * (float(curr_luma.read(uint2(x_next, gid.y)).r) -
                           float(curr_luma.read(uint2(x_prev, gid.y)).r));
  const float iy = 0.5f * (float(curr_luma.read(uint2(gid.x, y_next)).r) -
                           float(curr_luma.read(uint2(gid.x, y_prev)).r));
  const float it = c_curr - c_prev;

  const float eps = max(params.epsilon, 1e-6f);
  const float denom = ix * ix + iy * iy + eps;
  float vx = -(ix * it / denom) * params.motion_scale_x;
  float vy = -(iy * it / denom) * params.motion_scale_y;

  if ((params.flags & kOpticalFlowFlagInvertY) != 0u) {
    vy = -vy;
  }
  if ((params.flags & kOpticalFlowFlagClampMotion) != 0u) {
    const float limit = max(params.max_motion_pixels, 0.0f);
    vx = clamp(vx, -limit, limit);
    vy = clamp(vy, -limit, limit);
  }

  out_motion.write(half4(half(vx), half(vy), half(0.0h), half(1.0h)), gid);
}
