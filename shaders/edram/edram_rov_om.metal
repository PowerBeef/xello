// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe) Tier-B Bit-Exact ROV eDRAM
// Software Output-Merger, On-Chip Imageblock Tile Shaders, and Unified Compute
// Clear / Color Resolve / Depth Resolve / Upload Kernels.
//
// Self-contained (only #include <metal_stdlib>) so it compiles identically both
// offline into XelloShaders.metallib and online via MTL4Compiler.
// Host-side parameter structs are mirrored in shaders/edram/edram_rov_types.h.

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Shared Constants & Parameter Layouts (Mirrored in edram_rov_types.h)
// =============================================================================

constant uint kGuestRamByteMask = 0x1FFFFFFFu;
constant uint kGuestRamDwordMask = 0x07FFFFFFu;

constant uint kEdramTileCount = 2048u;
constant uint kEdramTileWords = 1280u;  // 80 * 16 * 4 B = 5,120 B = 1,280 uint32 words
constant uint kEdramTileWidthSamples = 80u;
constant uint kEdramDepthColumnSwap = 40u;

// Packed blend_control flags (matching Xenos RB_BLENDCONTROL + dual-source extensions).
constant uint kBlendDualSourceBit = 1u << 14u;
constant uint kBlendEnableBit = 1u << 15u;

// Xenos BlendFactor codes (0..16) + ROV Dual-Source BlendFactor codes (17..20).
constant uint kBlendZero = 0u;
constant uint kBlendOne = 1u;
constant uint kBlendSrcColor = 4u;
constant uint kBlendOneMinusSrcColor = 5u;
constant uint kBlendSrcAlpha = 6u;
constant uint kBlendOneMinusSrcAlpha = 7u;
constant uint kBlendDstColor = 8u;
constant uint kBlendOneMinusDstColor = 9u;
constant uint kBlendDstAlpha = 10u;
constant uint kBlendOneMinusDstAlpha = 11u;
constant uint kBlendConstantColor = 12u;
constant uint kBlendOneMinusConstantColor = 13u;
constant uint kBlendConstantAlpha = 14u;
constant uint kBlendOneMinusConstantAlpha = 15u;
constant uint kBlendSrcAlphaSaturate = 16u;
constant uint kBlendSrc1Color = 17u;
constant uint kBlendOneMinusSrc1Color = 18u;
constant uint kBlendSrc1Alpha = 19u;
constant uint kBlendOneMinusSrc1Alpha = 20u;

// Xenos BlendOp codes (0..4).
constant uint kBlendOpAdd = 0u;
constant uint kBlendOpSubtract = 1u;
constant uint kBlendOpMin = 2u;
constant uint kBlendOpMax = 3u;
constant uint kBlendOpReverseSubtract = 4u;

// Xenos ColorRenderTargetFormat 4-bit codes.
constant uint kRtFmt8_8_8_8 = 0u;
constant uint kRtFmt8_8_8_8_Gamma = 1u;
constant uint kRtFmt2_10_10_10 = 2u;
constant uint kRtFmt2_10_10_10_Float = 3u;  // 7e3 FP10 HDR
constant uint kRtFmt16_16 = 4u;             // Signed [-32, 32] EXPAND
constant uint kRtFmt16_16_16_16 = 5u;       // Signed [-32, 32] EXPAND (64bpp)
constant uint kRtFmt16_16_Float = 6u;
constant uint kRtFmt16_16_16_16_Float = 7u;                 // 64bpp
constant uint kRtFmt2_10_10_10_As_16_16_16_16 = 10u;        // 32bpp in eDRAM
constant uint kRtFmt2_10_10_10_Float_As_16_16_16_16 = 12u;  // 32bpp in eDRAM (7e3)
constant uint kRtFmt32_Float = 14u;
constant uint kRtFmt32_32_Float = 15u;  // 64bpp

// Xenos ColorFormat 6-bit codes (matching xello::gpu::ColorFormat).
constant uint kFmt8 = 0x02u;
constant uint kFmt1_5_5_5 = 0x03u;
constant uint kFmt5_6_5 = 0x04u;
constant uint kFmt6_5_5 = 0x05u;
constant uint kFmt8_8_8_8 = 0x06u;
constant uint kFmt2_10_10_10 = 0x07u;
constant uint kFmt8_A = 0x08u;
constant uint kFmt8_B = 0x09u;
constant uint kFmt8_8 = 0x0Au;
constant uint kFmt8_8_8_8_A = 0x0Eu;
constant uint kFmt4_4_4_4 = 0x0Fu;
constant uint kFmt10_11_11 = 0x10u;
constant uint kFmt11_11_10 = 0x11u;
constant uint kFmt16 = 0x18u;
constant uint kFmt16_16 = 0x19u;
constant uint kFmt16_16_16_16 = 0x1Au;
constant uint kFmt16_Expand = 0x1Bu;
constant uint kFmt16_16_Expand = 0x1Cu;
constant uint kFmt16_16_16_16_Expand = 0x1Du;
constant uint kFmt16_Float = 0x1Eu;
constant uint kFmt16_16_Float = 0x1Fu;
constant uint kFmt16_16_16_16_Float = 0x20u;
constant uint kFmt32_Float = 0x24u;
constant uint kFmt32_32_Float = 0x25u;
constant uint kFmt32_32_32_32_Float = 0x26u;
constant uint kFmt8_8_8_8_As16 = 0x32u;
constant uint kFmt2_10_10_10_As16 = 0x36u;
constant uint kFmt8_8_8_8_Gamma = 0x3Eu;
constant uint kFmt2_10_10_10_Float = 0x3Fu;

// Flags mirrored from edram_rov_types.h.
constant uint kDepthFlagBoundsEnable = 1u << 0u;
constant uint kDepthFlagRoundNearestEven = 1u << 1u;
constant uint kDepthFlagPsExportZ = 1u << 2u;
constant uint kDepthFlagPolyOffsetFrontEnable = 1u << 3u;
constant uint kDepthFlagPolyOffsetBackEnable = 1u << 4u;
constant uint kDepthFlagPolyOffsetSeparateBack = 1u << 5u;

constant uint kDrawFlagDepthActive = 1u << 0u;
constant uint kDrawFlagScissorEnable = 1u << 1u;
constant uint kDrawFlagFullscreenTri = 1u << 2u;
constant uint kDrawFlagUseDitherA2C = 1u << 3u;
constant uint kDrawFlagSkipTileLoad = 1u << 4u;

constant uint kClearFlagColor = 1u << 0u;
constant uint kClearFlagDepth = 1u << 1u;
constant uint kClearFlagStencil = 1u << 2u;
constant uint kClearFlagRawColorWords = 1u << 3u;

// Specialization constants (MTLDataTypeUInt, indices 0..7) for Imageblock ROV fragment kernels.
constant uint kSpecAttachmentInactive = 0xFFu;
constant uint kSpecFeatDepthBounds = 1u << 0u;
constant uint kSpecFeatRound20e4Ne = 1u << 1u;
constant uint kSpecFeatScissor = 1u << 2u;
constant uint kSpecFeatWindowOffset = 1u << 3u;
constant uint kSpecFeatRt0ExpBias = 1u << 4u;
constant uint kSpecFeatUseDitherA2C = 1u << 5u;

constant uint kSpecRt0Format [[function_constant(0)]];
constant uint kSpecRt1Format [[function_constant(1)]];
constant uint kSpecRt0BlendControl [[function_constant(2)]];
constant uint kSpecRt0WriteMask [[function_constant(3)]];
constant uint kSpecDepthFormat [[function_constant(4)]];
constant uint kSpecDepthControl [[function_constant(5)]];
constant uint kSpecColorControl [[function_constant(6)]];
constant uint kSpecFeatureFlags [[function_constant(7)]];

constant uint kResolveFlagDestTiled = 1u << 0u;
constant uint kResolveFlagDestSwapRB = 1u << 1u;
constant uint kResolveFlagSrcPwlGamma = 1u << 2u;
constant uint kResolveFlagDstPwlGamma = 1u << 3u;
constant uint kResolveFlagClearEdram = 1u << 4u;
constant uint kResolveFlagSignedDest = 1u << 5u;
constant uint kResolveFlagEdramExpand32 = 1u << 6u;
constant uint kResolveFlagRawCopy = 1u << 7u;
constant uint kResolveFlagIntegerDest = 1u << 8u;

constant uint kDepthXferFlagGuestTiled = 1u << 0u;
constant uint kDepthXferFlagIncludeStencil = 1u << 1u;
constant uint kDepthXferFlagClearAfterResolve = 1u << 2u;
constant uint kDepthXferFlagAllMsaaSamples = 1u << 3u;

constant uint kUploadFlagGuestTiled = 1u << 0u;
constant uint kUploadFlagSwapRB = 1u << 1u;
constant uint kUploadFlagRawCopy = 1u << 2u;
constant uint kUploadFlagSignedSrc = 1u << 3u;
constant uint kUploadFlagAllMsaaSamples = 1u << 4u;

struct alignas(16) EdramRovRenderTargetParams {
  uint edram_base;
  uint pitch_tiles;
  uint color_format;
  uint write_mask;

  uint blend_control;
  int exp_bias;
  uint subtile_offset_x;
  uint subtile_offset_y;
};

struct alignas(16) EdramRovDepthParams {
  uint edram_base;
  uint pitch_tiles;
  uint depth_format;   // 0 = D24S8, 1 = D24FS8 (20e4)
  uint depth_control;  // Raw RB_DEPTHCONTROL

  uint stencil_ref_mask;     // Raw RB_STENCILREFMASK
  uint stencil_ref_mask_bf;  // Raw RB_STENCILREFMASK_BF
  uint subtile_offset_x;
  uint subtile_offset_y;

  float depth_bounds_min;
  float depth_bounds_max;
  uint flags;
  uint poly_offset_back_packed;  // Optional half2(back_scale, back_offset) when SeparateBack set
};

struct alignas(16) EdramRovDrawParams {
  uint rt_active_mask;
  uint msaa_samples;
  uint surface_width;
  uint surface_height;

  uint color_control;  // Raw RB_COLORCONTROL
  float alpha_ref;
  uint alpha_to_mask_offsets;
  uint draw_flags;

  float4 blend_constant;

  int window_offset_x;
  int window_offset_y;
  uint scissor_left;
  uint scissor_top;

  uint scissor_right;
  uint scissor_bottom;
  float poly_offset_scale;   // PA_SU_POLY_OFFSET_{FRONT,BACK}_SCALE
  float poly_offset_offset;  // PA_SU_POLY_OFFSET_{FRONT,BACK}_OFFSET

  EdramRovRenderTargetParams rt[4];
  EdramRovDepthParams depth;
};

struct alignas(16) EdramRovVertex {
  float4 position;
  float4 color0;
  float4 color1;
  float4 color2;
  float4 color3;
};

struct alignas(16) EdramRovClearParams {
  uint rect_x;
  uint rect_y;
  uint rect_width;
  uint rect_height;

  uint msaa_samples;
  uint flags;
  uint color_edram_base;
  uint color_pitch_tiles;

  uint color_format;
  uint color_write_mask;
  uint color_raw_lo;
  uint color_raw_hi;

  uint depth_edram_base;
  uint depth_pitch_tiles;
  uint depth_format;
  uint depth_raw_word;

  uint color_subtile_x;
  uint color_subtile_y;
  uint depth_subtile_x;
  uint depth_subtile_y;

  float4 clear_color;
};

struct alignas(16) EdramRovColorResolveParams {
  uint edram_base;
  uint edram_pitch_tiles;
  uint src_rt_format;
  uint msaa_samples;

  uint dest_base_bytes;
  uint dest_pitch_pixels;
  uint rect_x;
  uint rect_y;

  uint rect_width;
  uint rect_height;
  uint dest_offset_x;
  uint dest_offset_y;

  uint dest_format;
  uint endian;
  uint sample_select;
  int exp_bias;

  uint flags;
  uint clear_write_mask;
  uint subtile_offset_x;
  uint subtile_offset_y;

  float4 clear_color;
};

struct alignas(16) EdramRovDepthTransferParams {
  uint edram_base;
  uint edram_pitch_tiles;
  uint msaa_samples;
  uint depth_format;

  uint guest_base_bytes;
  uint guest_pitch_pixels;
  uint rect_x;
  uint rect_y;

  uint rect_width;
  uint rect_height;
  uint guest_offset_x;
  uint guest_offset_y;

  uint endian;
  uint sample_select;
  uint flags;
  uint clear_depth_word;

  uint subtile_offset_x;
  uint subtile_offset_y;
  uint reserved_0;
  uint reserved_1;
};

struct alignas(16) EdramRovColorUploadParams {
  uint edram_base;
  uint edram_pitch_tiles;
  uint dst_rt_format;
  uint msaa_samples;

  uint guest_base_bytes;
  uint guest_pitch_pixels;
  uint rect_x;
  uint rect_y;

  uint rect_width;
  uint rect_height;
  uint guest_offset_x;
  uint guest_offset_y;

  uint src_format;
  uint endian;
  uint flags;
  uint sample_index;

  uint subtile_offset_x;
  uint subtile_offset_y;
  uint reserved_0;
  uint reserved_1;
};

static_assert(sizeof(EdramRovRenderTargetParams) == 32u, "EdramRovRenderTargetParams size");
static_assert(sizeof(EdramRovDepthParams) == 48u, "EdramRovDepthParams size");
static_assert(sizeof(EdramRovDrawParams) == 256u, "EdramRovDrawParams size");
static_assert(sizeof(EdramRovVertex) == 80u, "EdramRovVertex size");
static_assert(sizeof(EdramRovClearParams) == 96u, "EdramRovClearParams size");
static_assert(sizeof(EdramRovColorResolveParams) == 96u, "EdramRovColorResolveParams size");
static_assert(sizeof(EdramRovDepthTransferParams) == 80u, "EdramRovDepthTransferParams size");
static_assert(sizeof(EdramRovColorUploadParams) == 80u, "EdramRovColorUploadParams size");

// =============================================================================
// Exact Xenos 80x16 eDRAM Tile Addressing & Depth Column Swap (0-39 <-> 40-79)
// =============================================================================

inline bool xenos_rov_is_64bpp_rt(uint rt_format) {
  return rt_format == kRtFmt16_16_16_16 || rt_format == kRtFmt16_16_16_16_Float ||
         rt_format == kRtFmt32_32_Float;
}

inline uint xenos_rov_msaa_sample_count(uint msaa) {
  if (msaa == 2u) {
    return 4u;
  }
  if (msaa == 1u) {
    return 2u;
  }
  return 1u;
}

// Exact 32-bit word index into the 10 MiB raw eDRAM buffer (byte_offset = word_index * 4).
// Matches xello::gpu::EdramSampleOffsetBytes bit-for-bit across 1x/2x/4x MSAA, 32/64bpp,
// and exact Xenos depth column swap (sample columns 0..39 <-> 40..79).
// Uses compile-time-constant `/ 20u` (single UMULHI) + bitshifts (zero dynamic integer divides).
inline uint xenos_rov_sample_word_index(uint edram_base, uint pitch_tiles, uint px, uint py,
                                        uint sample_idx, uint msaa, bool is_64bpp, bool is_depth) {
  const uint w_shift = 2u - ((msaa == 2u) ? 1u : 0u) - (is_64bpp ? 1u : 0u);
  const uint tile_w = 20u << w_shift;
  const uint tile_x = (px / 20u) >> w_shift;
  const uint local_px = px - tile_x * tile_w;

  const uint h_shift = (msaa == 0u) ? 4u : 3u;
  const uint tile_y = py >> h_shift;
  const uint local_py = py & ((1u << h_shift) - 1u);

  const uint tile_idx = (edram_base + tile_y * pitch_tiles + tile_x) & (kEdramTileCount - 1u);

  const uint msaa_x_scale = (msaa == 2u) ? 2u : 1u;
  const uint msaa_y_scale = (msaa == 0u) ? 1u : 2u;
  const uint sub_x = (msaa == 2u) ? ((sample_idx >> 1u) & 1u) : 0u;
  const uint sub_y = (msaa == 0u) ? 0u : (sample_idx & 1u);

  const uint sx = (local_px * msaa_x_scale + sub_x) * (is_64bpp ? 2u : 1u);
  const uint sy = local_py * msaa_y_scale + sub_y;
  const uint final_sx = is_depth ? ((sx < kEdramDepthColumnSwap) ? (sx + kEdramDepthColumnSwap)
                                                                 : (sx - kEdramDepthColumnSwap))
                                 : sx;
  return tile_idx * kEdramTileWords + sy * kEdramTileWidthSamples + final_sx;
}

// =============================================================================
// Bit-Exact Xenos Format Conversions (7e3, 20e4, D24S8, PWL Gamma, Expand16)
// =============================================================================

// Vectorized, branchless bit-exact IEEE FP32 -> Xenos 7e3 (round-to-nearest-even).
inline uint3 xenos_rov_float32_to_7e3_rgb(float3 v) {
  const float3 c = clamp(select(float3(0.0f), v, v > 0.0f), 0.0f, 31.875f);
  const uint3 bits = as_type<uint3>(c);
  const uint3 sub_res = uint3(rint(c * 512.0f));
  const uint3 shifted = bits - 0x3E000000u;
  const uint3 round_bias = 0x7FFFu + ((shifted >> 16u) & 1u);
  const uint3 norm_res = min((shifted + round_bias) >> 16u, uint3(0x3FFu));
  return select(norm_res, sub_res, bits < 0x3E800000u);
}

// Vectorized, branchless bit-exact Xenos 7e3 -> IEEE FP32.
inline float3 xenos_rov_7e3_to_float32_rgb(uint3 bits10) {
  const uint3 clamped = bits10 & 0x3FFu;
  const uint3 e = clamped >> 7u;
  const uint3 m = clamped & 0x7Fu;
  const float3 sub_val = float3(m) * (1.0f / 512.0f);
  const float3 norm_val = as_type<float3>(((e + 124u) << 23u) | (m << 16u));
  return select(norm_val, sub_val, e == 0u);
}

inline uint xenos_rov_float32_to_7e3(float x, bool round_nearest_even) {
  const float c = clamp(select(0.0f, x, x > 0.0f), 0.0f, 31.875f);
  const uint bits = as_type<uint>(c);
  const float scaled = c * 512.0f;
  const uint sub_res = round_nearest_even ? uint(rint(scaled)) : uint(trunc(scaled));
  const uint shifted = bits - 0x3E000000u;
  const uint norm_res = round_nearest_even
                            ? min((shifted + 0x7FFFu + ((shifted >> 16u) & 1u)) >> 16u, 0x3FFu)
                            : min(shifted >> 16u, 0x3FFu);
  return select(norm_res, sub_res, bits < 0x3E800000u);
}

inline float xenos_rov_7e3_to_float32(uint bits10) {
  const uint clamped = bits10 & 0x3FFu;
  const uint e = clamped >> 7u;
  const uint m = clamped & 0x7Fu;
  const float sub_val = float(m) * (1.0f / 512.0f);
  const float norm_val = as_type<float>(((e + 124u) << 23u) | (m << 16u));
  return select(norm_val, sub_val, e == 0u);
}

inline uint xenos_rov_float32_to_20e4(float x, bool round_nearest_even) {
  // Clamp to [0.0, 2.0 - 2^-20] (0x3FFFFFF8u) so scaled subnormal conversion never hits +Inf.
  const float c = clamp(select(0.0f, x, x > 0.0f), 0.0f, as_type<float>(0x3FFFFFF8u));
  const uint bits = as_type<uint>(c);
  // 2^34 = as_type<float>(0x50800000u) -> exact exponent addition with zero mantissa loss.
  const float scaled = c * as_type<float>(0x50800000u);
  const uint sub_res = round_nearest_even ? uint(rint(scaled)) : uint(trunc(scaled));
  const uint shifted = bits - 0x38000000u;
  const uint norm_res =
      round_nearest_even ? ((shifted + 3u + ((shifted >> 3u) & 1u)) >> 3u) : (shifted >> 3u);
  return select(norm_res, sub_res, bits < 0x38800000u);
}

inline float xenos_rov_20e4_to_float32(uint bits24) {
  const uint d24 = bits24 & 0xFFFFFFu;
  const float sub_val = float(d24) * as_type<float>(0x2E800000u);
  const float norm_val = as_type<float>((d24 + 0x07000000u) << 3u);
  return select(norm_val, sub_val, d24 < 0x100000u);
}

inline uint xenos_rov_pack_unorm(float v, uint max_val) {
  const float c = clamp(select(0.0f, v, v > 0.0f), 0.0f, 1.0f);
  return uint(rint(c * float(max_val)));
}

inline uint xenos_rov_pack_unorm24(float v) {
  const float c = clamp(select(0.0f, v, v > 0.0f), 0.0f, 1.0f);
  return min(uint(rint(c * 16777215.0f)), 0xFFFFFFu);
}

inline uint xenos_rov_pack_snorm(float v, int max_val, uint mask) {
  if (isnan(v)) {
    return 0u;
  }
  const int s = int(rint(clamp(v, -1.0f, 1.0f) * float(max_val)));
  return uint(s) & mask;
}

inline float xenos_rov_unpack_snorm(uint raw, uint bits, float max_val) {
  const uint shift = 32u - bits;
  const int signed_v = as_type<int>(raw << shift) >> int(shift);
  return max(-1.0f, float(signed_v) / max_val);
}

inline float xenos_rov_linear_to_pwl_scalar(float x) {
  if (!(x > 0.0f)) {
    return 0.0f;
  }
  if (x >= 1.0f) {
    return 1.0f;
  }
  if (x < 0.0625f) {
    return x * 4.0f;
  }
  if (x < 0.125f) {
    return 0.25f + (x - 0.0625f) * 2.0f;
  }
  if (x < 0.5f) {
    return 0.375f + (x - 0.125f);
  }
  return 0.75f + (x - 0.5f) * 0.5f;
}

inline float xenos_rov_pwl_to_linear_scalar(float y) {
  if (!(y > 0.0f)) {
    return 0.0f;
  }
  if (y >= 1.0f) {
    return 1.0f;
  }
  if (y < 0.25f) {
    return y * 0.25f;
  }
  if (y < 0.375f) {
    return 0.0625f + (y - 0.25f) * 0.5f;
  }
  if (y < 0.75f) {
    return 0.125f + (y - 0.375f);
  }
  return 0.5f + (y - 0.75f) * 2.0f;
}

inline float4 xenos_rov_linear_to_pwl(float4 c) {
  return float4(xenos_rov_linear_to_pwl_scalar(c.r), xenos_rov_linear_to_pwl_scalar(c.g),
                xenos_rov_linear_to_pwl_scalar(c.b), saturate(c.a));
}

inline float4 xenos_rov_pwl_to_linear(float4 c) {
  return float4(xenos_rov_pwl_to_linear_scalar(c.r), xenos_rov_pwl_to_linear_scalar(c.g),
                xenos_rov_pwl_to_linear_scalar(c.b), saturate(c.a));
}

inline float xenos_rov_expand16_to_float(ushort raw) {
  const short s = as_type<short>(raw);
  if (s <= -32767) {
    return -32.0f;
  }
  return float(s) * (32.0f / 32767.0f);
}

inline ushort xenos_rov_float_to_expand16(float v) {
  if (isnan(v)) {
    return 0u;
  }
  const int rounded = int(rint(clamp(v, -32.0f, 32.0f) * (32767.0f / 32.0f)));
  return as_type<ushort>(short(clamp(rounded, -32767, 32767)));
}

inline float4 xenos_rov_unpack_rt_color(uint rt_format, uint lo, uint hi) {
  switch (rt_format) {
    case kRtFmt8_8_8_8: {
      return float4(float((lo >> 0u) & 0xFFu), float((lo >> 8u) & 0xFFu),
                    float((lo >> 16u) & 0xFFu), float((lo >> 24u) & 0xFFu)) *
             (1.0f / 255.0f);
    }
    case kRtFmt8_8_8_8_Gamma: {
      const float4 g = float4(float((lo >> 0u) & 0xFFu), float((lo >> 8u) & 0xFFu),
                              float((lo >> 16u) & 0xFFu), float((lo >> 24u) & 0xFFu)) *
                       (1.0f / 255.0f);
      return xenos_rov_pwl_to_linear(g);
    }
    case kRtFmt2_10_10_10:
    case kRtFmt2_10_10_10_As_16_16_16_16: {
      return float4(float((lo >> 0u) & 0x3FFu) * (1.0f / 1023.0f),
                    float((lo >> 10u) & 0x3FFu) * (1.0f / 1023.0f),
                    float((lo >> 20u) & 0x3FFu) * (1.0f / 1023.0f),
                    float((lo >> 30u) & 0x3u) * (1.0f / 3.0f));
    }
    case kRtFmt2_10_10_10_Float:
    case kRtFmt2_10_10_10_Float_As_16_16_16_16: {
      const float3 rgb = xenos_rov_7e3_to_float32_rgb(
          uint3(lo & 0x3FFu, (lo >> 10u) & 0x3FFu, (lo >> 20u) & 0x3FFu));
      return float4(rgb, float((lo >> 30u) & 0x3u) * (1.0f / 3.0f));
    }
    case kRtFmt16_16: {
      return float4(xenos_rov_expand16_to_float(ushort(lo & 0xFFFFu)),
                    xenos_rov_expand16_to_float(ushort(lo >> 16u)), 0.0f, 1.0f);
    }
    case kRtFmt16_16_16_16: {
      return float4(xenos_rov_expand16_to_float(ushort(lo & 0xFFFFu)),
                    xenos_rov_expand16_to_float(ushort(lo >> 16u)),
                    xenos_rov_expand16_to_float(ushort(hi & 0xFFFFu)),
                    xenos_rov_expand16_to_float(ushort(hi >> 16u)));
    }
    case kRtFmt16_16_Float: {
      return float4(float(as_type<half>(ushort(lo & 0xFFFFu))),
                    float(as_type<half>(ushort(lo >> 16u))), 0.0f, 1.0f);
    }
    case kRtFmt16_16_16_16_Float: {
      return float4(
          float(as_type<half>(ushort(lo & 0xFFFFu))), float(as_type<half>(ushort(lo >> 16u))),
          float(as_type<half>(ushort(hi & 0xFFFFu))), float(as_type<half>(ushort(hi >> 16u))));
    }
    case kRtFmt32_Float: {
      return float4(as_type<float>(lo), 0.0f, 0.0f, 1.0f);
    }
    case kRtFmt32_32_Float: {
      return float4(as_type<float>(lo), as_type<float>(hi), 0.0f, 1.0f);
    }
    default: {
      return float4(float((lo >> 0u) & 0xFFu), float((lo >> 8u) & 0xFFu),
                    float((lo >> 16u) & 0xFFu), float((lo >> 24u) & 0xFFu)) *
             (1.0f / 255.0f);
    }
  }
}

inline uint2 xenos_rov_pack_rt_color(uint rt_format, float4 c) {
  switch (rt_format) {
    case kRtFmt8_8_8_8: {
      const uint r = xenos_rov_pack_unorm(c.r, 255u);
      const uint g = xenos_rov_pack_unorm(c.g, 255u);
      const uint b = xenos_rov_pack_unorm(c.b, 255u);
      const uint a = xenos_rov_pack_unorm(c.a, 255u);
      return uint2(r | (g << 8u) | (b << 16u) | (a << 24u), 0u);
    }
    case kRtFmt8_8_8_8_Gamma: {
      const float4 pwl = xenos_rov_linear_to_pwl(c);
      const uint r = xenos_rov_pack_unorm(pwl.r, 255u);
      const uint g = xenos_rov_pack_unorm(pwl.g, 255u);
      const uint b = xenos_rov_pack_unorm(pwl.b, 255u);
      const uint a = xenos_rov_pack_unorm(pwl.a, 255u);
      return uint2(r | (g << 8u) | (b << 16u) | (a << 24u), 0u);
    }
    case kRtFmt2_10_10_10:
    case kRtFmt2_10_10_10_As_16_16_16_16: {
      const uint r = xenos_rov_pack_unorm(c.r, 1023u);
      const uint g = xenos_rov_pack_unorm(c.g, 1023u);
      const uint b = xenos_rov_pack_unorm(c.b, 1023u);
      const uint a = xenos_rov_pack_unorm(c.a, 3u);
      return uint2(r | (g << 10u) | (b << 20u) | (a << 30u), 0u);
    }
    case kRtFmt2_10_10_10_Float:
    case kRtFmt2_10_10_10_Float_As_16_16_16_16: {
      const uint3 rgb = xenos_rov_float32_to_7e3_rgb(c.rgb);
      const uint a = xenos_rov_pack_unorm(c.a, 3u);
      return uint2(rgb.x | (rgb.y << 10u) | (rgb.z << 20u) | (a << 30u), 0u);
    }
    case kRtFmt16_16: {
      const uint r = uint(xenos_rov_float_to_expand16(c.r));
      const uint g = uint(xenos_rov_float_to_expand16(c.g));
      return uint2(r | (g << 16u), 0u);
    }
    case kRtFmt16_16_16_16: {
      const uint r = uint(xenos_rov_float_to_expand16(c.r));
      const uint g = uint(xenos_rov_float_to_expand16(c.g));
      const uint b = uint(xenos_rov_float_to_expand16(c.b));
      const uint a = uint(xenos_rov_float_to_expand16(c.a));
      return uint2(r | (g << 16u), b | (a << 16u));
    }
    case kRtFmt16_16_Float: {
      const uint r = uint(as_type<ushort>(half(c.r)));
      const uint g = uint(as_type<ushort>(half(c.g)));
      return uint2(r | (g << 16u), 0u);
    }
    case kRtFmt16_16_16_16_Float: {
      const uint r = uint(as_type<ushort>(half(c.r)));
      const uint g = uint(as_type<ushort>(half(c.g)));
      const uint b = uint(as_type<ushort>(half(c.b)));
      const uint a = uint(as_type<ushort>(half(c.a)));
      return uint2(r | (g << 16u), b | (a << 16u));
    }
    case kRtFmt32_Float: {
      return uint2(as_type<uint>(c.r), 0u);
    }
    case kRtFmt32_32_Float: {
      return uint2(as_type<uint>(c.r), as_type<uint>(c.g));
    }
    default: {
      const uint r = xenos_rov_pack_unorm(c.r, 255u);
      const uint g = xenos_rov_pack_unorm(c.g, 255u);
      const uint b = xenos_rov_pack_unorm(c.b, 255u);
      const uint a = xenos_rov_pack_unorm(c.a, 255u);
      return uint2(r | (g << 8u) | (b << 16u) | (a << 24u), 0u);
    }
  }
}

// =============================================================================
// Software Output-Merger Helpers: Compare, Stencil, Depth, Alpha, Blend
// =============================================================================

inline bool xenos_rov_compare_u32(uint lhs, uint rhs, uint func) {
  switch (func & 7u) {
    case 0u:
      return false;  // kNever
    case 1u:
      return lhs < rhs;  // kLess
    case 2u:
      return lhs == rhs;  // kEqual
    case 3u:
      return lhs <= rhs;  // kLessEqual
    case 4u:
      return lhs > rhs;  // kGreater
    case 5u:
      return lhs != rhs;  // kNotEqual
    case 6u:
      return lhs >= rhs;  // kGreaterEqual
    case 7u:
    default:
      return true;  // kAlways
  }
}

inline bool xenos_rov_compare_f32(float lhs, float rhs, uint func) {
  switch (func & 7u) {
    case 0u:
      return false;
    case 1u:
      return lhs < rhs;
    case 2u:
      return lhs == rhs;
    case 3u:
      return lhs <= rhs;
    case 4u:
      return lhs > rhs;
    case 5u:
      return lhs != rhs;
    case 6u:
      return lhs >= rhs;
    case 7u:
    default:
      return true;
  }
}

inline uint xenos_rov_apply_stencil_op(uint cur, uint ref_val, uint op) {
  switch (op & 7u) {
    case 0u:
      return cur;  // kKeep
    case 1u:
      return 0u;  // kZero
    case 2u:
      return ref_val & 0xFFu;  // kReplace
    case 3u:
      return min(cur + 1u, 255u);  // kIncrClamp
    case 4u:
      return (cur > 0u) ? (cur - 1u) : 0u;  // kDecrClamp
    case 5u:
      return (~cur) & 0xFFu;  // kInvert
    case 6u:
      return (cur + 1u) & 0xFFu;  // kIncrWrap
    case 7u:
      return (cur - 1u) & 0xFFu;  // kDecrWrap
    default:
      return cur;
  }
}

inline uint xenos_rov_alpha_to_coverage_mask(float alpha, uint px, uint py, uint msaa, uint offsets,
                                             bool use_dither) {
  const uint num_samples = xenos_rov_msaa_sample_count(msaa);
  const float a = isnan(alpha) ? 0.0f : saturate(alpha);
  const uint grid_idx = ((py & 1u) << 1u) | (px & 1u);
  const uint dither_step = use_dither ? ((offsets >> (grid_idx * 2u)) & 3u) : 0u;

  if (num_samples == 1u) {
    const float threshold = 0.5f - (float(dither_step) * 0.125f);
    return (a >= threshold) ? 0x1u : 0x0u;
  }
  if (num_samples == 2u) {
    const float dither_bias = use_dither ? ((float(dither_step) - 1.5f) * 0.125f) : 0.0f;
    const uint covered = uint(clamp(floor(a * 2.0f + 0.5f + dither_bias), 0.0f, 2.0f));
    if (covered == 0u) {
      return 0x0u;
    }
    if (covered >= 2u) {
      return 0x3u;
    }
    return use_dither ? (1u << (dither_step & 1u)) : 0x1u;
  }
  // 4x MSAA: deterministic coverage count in [0..4] (optional 2x2 rotation when dithered).
  const float dither_bias = use_dither ? ((float(dither_step) - 1.5f) * 0.0625f) : 0.0f;
  const uint covered = uint(clamp(floor(a * 4.0f + 0.5f + dither_bias), 0.0f, 4.0f));
  if (covered == 0u) {
    return 0x0u;
  }
  if (covered >= 4u) {
    return 0xFu;
  }
  const uint base_mask = (1u << covered) - 1u;
  if (!use_dither || dither_step == 0u) {
    return base_mask;
  }
  return ((base_mask << dither_step) | (base_mask >> (4u - dither_step))) & 0xFu;
}

struct RovDepthStencilResult {
  uint new_ds_word;
  bool passed;
  bool write_ds;
};

inline RovDepthStencilResult xenos_rov_depth_stencil_test(uint stored_ds, float frag_z,
                                                          bool front_facing,
                                                          constant EdramRovDepthParams& dp) {
  RovDepthStencilResult res;
  res.new_ds_word = stored_ds;
  res.passed = true;
  res.write_ds = false;

  const uint stored_d24 = (stored_ds >> 8u) & 0xFFFFFFu;
  const uint stored_s8 = stored_ds & 0xFFu;
  const bool is_d24fs8 = (dp.depth_format != 0u);

  // 1. Optional Depth Bounds Test (against stored depth before stencil/depth mutation).
  if ((dp.flags & kDepthFlagBoundsEnable) != 0u) {
    const float stored_z =
        is_d24fs8 ? xenos_rov_20e4_to_float32(stored_d24) : (float(stored_d24) / 16777215.0f);
    if (stored_z < dp.depth_bounds_min || stored_z > dp.depth_bounds_max) {
      res.passed = false;
      return res;
    }
  }

  const uint dc = dp.depth_control;
  const bool stencil_enable = (dc & 1u) != 0u;
  const bool z_enable = ((dc >> 1u) & 1u) != 0u;
  const bool z_write_enable = ((dc >> 2u) & 1u) != 0u;
  const uint z_func = (dc >> 4u) & 7u;
  const bool backface_enable = ((dc >> 7u) & 1u) != 0u;

  uint out_d24 = stored_d24;
  uint out_s8 = stored_s8;

  // Front vs Back face stencil state selection.
  const bool use_bf = (!front_facing) && backface_enable;
  const uint st_func = use_bf ? ((dc >> 20u) & 7u) : ((dc >> 8u) & 7u);
  const uint st_fail_op = use_bf ? ((dc >> 23u) & 7u) : ((dc >> 11u) & 7u);
  const uint st_zpass_op = use_bf ? ((dc >> 26u) & 7u) : ((dc >> 14u) & 7u);
  const uint st_zfail_op = use_bf ? ((dc >> 29u) & 7u) : ((dc >> 17u) & 7u);

  const uint srm = use_bf ? dp.stencil_ref_mask_bf : dp.stencil_ref_mask;
  const uint st_ref = srm & 0xFFu;
  const uint st_read_mask = (srm >> 8u) & 0xFFu;
  const uint st_write_mask = (srm >> 16u) & 0xFFu;

  // 2. Stencil Test.
  if (stencil_enable) {
    const bool st_pass =
        xenos_rov_compare_u32(st_ref & st_read_mask, stored_s8 & st_read_mask, st_func);
    if (!st_pass) {
      const uint updated = xenos_rov_apply_stencil_op(stored_s8, st_ref, st_fail_op);
      out_s8 = (stored_s8 & ~st_write_mask) | (updated & st_write_mask);
      res.new_ds_word = (out_d24 << 8u) | out_s8;
      res.passed = false;
      res.write_ds = (res.new_ds_word != stored_ds);
      return res;
    }
  }

  // 3. Exact 24-bit Depth Test (20e4 float bit order is strictly monotonic with uint24!).
  bool z_pass = true;
  uint src_d24 = stored_d24;
  if (z_enable) {
    const bool round_ne = (dp.flags & kDepthFlagRoundNearestEven) != 0u;
    src_d24 =
        is_d24fs8 ? xenos_rov_float32_to_20e4(frag_z, round_ne) : xenos_rov_pack_unorm24(frag_z);
    z_pass = xenos_rov_compare_u32(src_d24, stored_d24, z_func);
  }

  if (!z_pass) {
    if (stencil_enable) {
      const uint updated = xenos_rov_apply_stencil_op(stored_s8, st_ref, st_zfail_op);
      out_s8 = (stored_s8 & ~st_write_mask) | (updated & st_write_mask);
    }
    res.new_ds_word = (out_d24 << 8u) | out_s8;
    res.passed = false;
    res.write_ds = (res.new_ds_word != stored_ds);
    return res;
  }

  if (z_enable && z_write_enable) {
    out_d24 = src_d24;
  }
  if (stencil_enable) {
    const uint updated = xenos_rov_apply_stencil_op(stored_s8, st_ref, st_zpass_op);
    out_s8 = (stored_s8 & ~st_write_mask) | (updated & st_write_mask);
  }

  res.new_ds_word = (out_d24 << 8u) | out_s8;
  res.passed = true;
  res.write_ds = (res.new_ds_word != stored_ds);
  return res;
}

inline float3 xenos_rov_blend_factor_rgb(uint factor, float4 src0, float4 src1, float4 dst,
                                         float4 cnst) {
  switch (factor & 0x1Fu) {
    case kBlendZero:
      return float3(0.0f);
    case kBlendOne:
      return float3(1.0f);
    case kBlendSrcColor:
      return src0.rgb;
    case kBlendOneMinusSrcColor:
      return 1.0f - src0.rgb;
    case kBlendSrcAlpha:
      return float3(src0.a);
    case kBlendOneMinusSrcAlpha:
      return float3(1.0f - src0.a);
    case kBlendDstColor:
      return dst.rgb;
    case kBlendOneMinusDstColor:
      return 1.0f - dst.rgb;
    case kBlendDstAlpha:
      return float3(dst.a);
    case kBlendOneMinusDstAlpha:
      return float3(1.0f - dst.a);
    case kBlendConstantColor:
      return cnst.rgb;
    case kBlendOneMinusConstantColor:
      return 1.0f - cnst.rgb;
    case kBlendConstantAlpha:
      return float3(cnst.a);
    case kBlendOneMinusConstantAlpha:
      return float3(1.0f - cnst.a);
    case kBlendSrcAlphaSaturate:
      return float3(min(src0.a, 1.0f - dst.a));
    case kBlendSrc1Color:
      return src1.rgb;
    case kBlendOneMinusSrc1Color:
      return 1.0f - src1.rgb;
    case kBlendSrc1Alpha:
      return float3(src1.a);
    case kBlendOneMinusSrc1Alpha:
      return float3(1.0f - src1.a);
    default:
      return float3(1.0f);
  }
}

inline float xenos_rov_blend_factor_alpha(uint factor, float4 src0, float4 src1, float4 dst,
                                          float4 cnst) {
  switch (factor & 0x1Fu) {
    case kBlendZero:
      return 0.0f;
    case kBlendOne:
      return 1.0f;
    case kBlendSrcColor:
    case kBlendSrcAlpha:
      return src0.a;
    case kBlendOneMinusSrcColor:
    case kBlendOneMinusSrcAlpha:
      return 1.0f - src0.a;
    case kBlendDstColor:
    case kBlendDstAlpha:
      return dst.a;
    case kBlendOneMinusDstColor:
    case kBlendOneMinusDstAlpha:
      return 1.0f - dst.a;
    case kBlendConstantColor:
    case kBlendConstantAlpha:
      return cnst.a;
    case kBlendOneMinusConstantColor:
    case kBlendOneMinusConstantAlpha:
      return 1.0f - cnst.a;
    case kBlendSrcAlphaSaturate:
      return 1.0f;
    case kBlendSrc1Color:
    case kBlendSrc1Alpha:
      return src1.a;
    case kBlendOneMinusSrc1Color:
    case kBlendOneMinusSrc1Alpha:
      return 1.0f - src1.a;
    default:
      return 1.0f;
  }
}

inline float3 xenos_rov_blend_combine_rgb(float3 src, float3 dst, float3 f_src, float3 f_dst,
                                          uint op) {
  switch (op & 7u) {
    case kBlendOpAdd:
      return src * f_src + dst * f_dst;
    case kBlendOpSubtract:
      return src * f_src - dst * f_dst;
    case kBlendOpMin:
      return min(src, dst);
    case kBlendOpMax:
      return max(src, dst);
    case kBlendOpReverseSubtract:
      return dst * f_dst - src * f_src;
    default:
      return src * f_src + dst * f_dst;
  }
}

inline float xenos_rov_blend_combine_alpha(float src, float dst, float f_src, float f_dst,
                                           uint op) {
  switch (op & 7u) {
    case kBlendOpAdd:
      return src * f_src + dst * f_dst;
    case kBlendOpSubtract:
      return src * f_src - dst * f_dst;
    case kBlendOpMin:
      return min(src, dst);
    case kBlendOpMax:
      return max(src, dst);
    case kBlendOpReverseSubtract:
      return dst * f_dst - src * f_src;
    default:
      return src * f_src + dst * f_dst;
  }
}

inline float4 xenos_rov_apply_rt_blend_and_mask(float4 src0, float4 src1, float4 dst,
                                                constant EdramRovRenderTargetParams& rt,
                                                float4 blend_constant) {
  float4 s = src0;
  if (rt.exp_bias != 0) {
    s = ldexp(s, int4(rt.exp_bias));
  }

  float4 out = s;
  const uint bc = rt.blend_control;
  if ((bc & kBlendEnableBit) != 0u) {
    const uint src_rgb = bc & 0x1Fu;
    const uint op_rgb = (bc >> 5u) & 7u;
    const uint dst_rgb = (bc >> 8u) & 0x1Fu;
    const uint src_a = (bc >> 16u) & 0x1Fu;
    const uint op_a = (bc >> 21u) & 7u;
    const uint dst_a = (bc >> 24u) & 0x1Fu;

    const float3 fr_s = xenos_rov_blend_factor_rgb(src_rgb, s, src1, dst, blend_constant);
    const float3 fr_d = xenos_rov_blend_factor_rgb(dst_rgb, s, src1, dst, blend_constant);
    const float fa_s = xenos_rov_blend_factor_alpha(src_a, s, src1, dst, blend_constant);
    const float fa_d = xenos_rov_blend_factor_alpha(dst_a, s, src1, dst, blend_constant);

    out.rgb = xenos_rov_blend_combine_rgb(s.rgb, dst.rgb, fr_s, fr_d, op_rgb);
    out.a = xenos_rov_blend_combine_alpha(s.a, dst.a, fa_s, fa_d, op_a);
  }

  const uint mask = rt.write_mask & 0xFu;
  if (mask != 0xFu) {
    out.r = ((mask & 1u) != 0u) ? out.r : dst.r;
    out.g = ((mask & 2u) != 0u) ? out.g : dst.g;
    out.b = ((mask & 4u) != 0u) ? out.b : dst.b;
    out.a = ((mask & 8u) != 0u) ? out.a : dst.a;
  }
  return out;
}

inline float2 xenos_rov_msaa_sample_offset(uint msaa, uint sample_idx) {
  if (msaa == 1u) {
    // Xenos 2x MSAA: sample 0 = (0.75, 0.25), sample 1 = (0.25, 0.75).
    return (sample_idx == 0u) ? float2(0.25f, -0.25f) : float2(-0.25f, 0.25f);
  }
  if (msaa == 2u) {
    // Xenos 4x MSAA: left col 0,1; right col 2,3.
    const float ox = ((sample_idx & 2u) != 0u) ? 0.25f : -0.25f;
    const float oy = ((sample_idx & 1u) != 0u) ? 0.25f : -0.25f;
    return float2(ox, oy);
  }
  return float2(0.0f, 0.0f);
}

// Exact Xenos PA_SU_POLY_OFFSET_* decal polygon-offset calculation (front/back-face aware).
inline float xenos_rov_compute_poly_offset(float dz_dx, float dz_dy, bool front_facing,
                                           constant EdramRovDrawParams& params) {
  const uint dflags = params.depth.flags;
  const bool enabled = front_facing ? ((dflags & kDepthFlagPolyOffsetFrontEnable) != 0u)
                                    : ((dflags & kDepthFlagPolyOffsetBackEnable) != 0u);
  if (!enabled) {
    return 0.0f;
  }
  float scale = params.poly_offset_scale;
  float offset = params.poly_offset_offset;
  if (!front_facing && ((dflags & kDepthFlagPolyOffsetSeparateBack) != 0u)) {
    const half2 back_so = as_type<half2>(params.depth.poly_offset_back_packed);
    scale = float(back_so.x);
    offset = float(back_so.y);
  }
  const float max_slope = max(fabs(dz_dx), fabs(dz_dy));
  return max_slope * scale + offset;
}

// =============================================================================
// Vertex Shader & Direct 10 MiB ROV Software Output-Merger ([[raster_order_group(0)]])
// =============================================================================

struct EdramRovStageIn {
  float4 position [[position]];
  float4 color0;
  float4 color1;
  float4 color2;
  float4 color3;
};

vertex EdramRovStageIn edram_rov_passthrough_vs(uint vertex_id [[vertex_id]],
                                                constant EdramRovDrawParams& params [[buffer(0)]],
                                                device const EdramRovVertex* vertices
                                                [[buffer(2)]]) {
  EdramRovStageIn out;
  if ((params.draw_flags & kDrawFlagFullscreenTri) != 0u) {
    const float2 pos_lut[3] = {
        float2(-1.0f, -1.0f),
        float2(3.0f, -1.0f),
        float2(-1.0f, 3.0f),
    };
    const EdramRovVertex v0 = vertices[0];
    const float2 xy = pos_lut[min(vertex_id, 2u)];
    out.position = float4(xy.x, xy.y, v0.position.z, 1.0f);
    out.color0 = v0.color0;
    out.color1 = v0.color1;
    out.color2 = v0.color2;
    out.color3 = v0.color3;
    return out;
  }
  const EdramRovVertex v = vertices[vertex_id];
  out.position = v.position;
  out.color0 = v.color0;
  out.color1 = v.color1;
  out.color2 = v.color2;
  out.color3 = v.color3;
  return out;
}

fragment void edram_rov_om_fragment(EdramRovStageIn in [[stage_in]],
                                    bool front_facing [[front_facing]],
                                    uint in_sample_mask [[sample_mask]],
                                    constant EdramRovDrawParams& params [[buffer(0)]],
                                    device uint* edram_buf [[buffer(1), raster_order_group(0)]]) {
  // Compute screen-space depth derivatives in uniform quad control flow before early returns.
  const float dz_dx = dfdx(in.position.z);
  const float dz_dy = dfdy(in.position.z);
  const bool ps_export_z = (params.depth.flags & kDepthFlagPsExportZ) != 0u;
  const float poly_offset =
      ps_export_z ? 0.0f : xenos_rov_compute_poly_offset(dz_dx, dz_dy, front_facing, params);

  const int sx_i = int(in.position.x) + params.window_offset_x;
  const int sy_i = int(in.position.y) + params.window_offset_y;
  if (sx_i < 0 || sy_i < 0) {
    discard_fragment();
    return;
  }
  const uint px = uint(sx_i);
  const uint py = uint(sy_i);
  if (px >= params.surface_width || py >= params.surface_height) {
    discard_fragment();
    return;
  }
  if ((params.draw_flags & kDrawFlagScissorEnable) != 0u) {
    if (px < params.scissor_left || px >= params.scissor_right || py < params.scissor_top ||
        py >= params.scissor_bottom) {
      discard_fragment();
      return;
    }
  }

  // 1. Alpha Test (RB_COLORCONTROL).
  if ((params.color_control & (1u << 3u)) != 0u) {
    const uint alpha_func = params.color_control & 7u;
    if (!xenos_rov_compare_f32(in.color0.a, params.alpha_ref, alpha_func)) {
      discard_fragment();
      return;
    }
  }

  // 2. Sample Coverage & Alpha-to-Coverage (RB_COLORCONTROL::alpha_to_mask_enable).
  const uint num_samples = xenos_rov_msaa_sample_count(params.msaa_samples);
  const uint full_mask = (1u << num_samples) - 1u;
  uint cov_mask = in_sample_mask & full_mask;
  if ((params.color_control & (1u << 4u)) != 0u) {
    const bool use_dither = (params.draw_flags & kDrawFlagUseDitherA2C) != 0u;
    cov_mask &= xenos_rov_alpha_to_coverage_mask(in.color0.a, px, py, params.msaa_samples,
                                                 params.alpha_to_mask_offsets, use_dither);
  }
  if (cov_mask == 0u) {
    discard_fragment();
    return;
  }

  const float4 src_colors[4] = {in.color0, in.color1, in.color2, in.color3};
  const bool depth_active = (params.draw_flags & kDrawFlagDepthActive) != 0u;
  bool any_sample_passed = false;
  bool wrote_ds_on_fail = false;

  for (uint s = 0u; s < num_samples; ++s) {
    if ((cov_mask & (1u << s)) == 0u) {
      continue;
    }

    // 3. Per-Sample Depth Bounds + 20e4 / D24S8 Depth & Front/Back Stencil Test.
    if (depth_active) {
      const float2 off =
          ps_export_z ? float2(0.0f) : xenos_rov_msaa_sample_offset(params.msaa_samples, s);
      const float frag_z = in.position.z + dz_dx * off.x + dz_dy * off.y + poly_offset;
      const uint d_word_idx = xenos_rov_sample_word_index(
          params.depth.edram_base, params.depth.pitch_tiles, px + params.depth.subtile_offset_x,
          py + params.depth.subtile_offset_y, s, params.msaa_samples, false, true);
      const uint stored_ds = edram_buf[d_word_idx];
      const RovDepthStencilResult ds_res =
          xenos_rov_depth_stencil_test(stored_ds, frag_z, front_facing, params.depth);
      if (ds_res.write_ds) {
        edram_buf[d_word_idx] = ds_res.new_ds_word;
      }
      if (!ds_res.passed) {
        wrote_ds_on_fail = wrote_ds_on_fail || ds_res.write_ds;
        continue;
      }
    }
    any_sample_passed = true;

    // 4. Per-MRT Color Blending, Write Mask & Exact Pack into 10 MiB Raw eDRAM.
    for (uint rt_i = 0u; rt_i < 4u; ++rt_i) {
      if ((params.rt_active_mask & (1u << rt_i)) == 0u) {
        continue;
      }
      constant EdramRovRenderTargetParams& rt = params.rt[rt_i];
      const uint wmask = rt.write_mask & 0xFu;
      if (wmask == 0u) {
        continue;
      }

      const bool is_64bpp = xenos_rov_is_64bpp_rt(rt.color_format);
      const uint c_word_idx = xenos_rov_sample_word_index(
          rt.edram_base, rt.pitch_tiles, px + rt.subtile_offset_x, py + rt.subtile_offset_y, s,
          params.msaa_samples, is_64bpp, false);

      const bool need_dst_read = ((rt.blend_control & kBlendEnableBit) != 0u) || (wmask != 0xFu);
      float4 dst_color = float4(0.0f);
      if (need_dst_read) {
        const uint dst_lo = edram_buf[c_word_idx];
        const uint dst_hi = is_64bpp ? edram_buf[c_word_idx + 1u] : 0u;
        dst_color = xenos_rov_unpack_rt_color(rt.color_format, dst_lo, dst_hi);
      }

      const float4 src1 =
          ((rt.blend_control & kBlendDualSourceBit) != 0u) ? in.color1 : float4(0.0f);
      const float4 final_color = xenos_rov_apply_rt_blend_and_mask(
          src_colors[rt_i], src1, dst_color, rt, params.blend_constant);
      const uint2 packed = xenos_rov_pack_rt_color(rt.color_format, final_color);
      edram_buf[c_word_idx] = packed.x;
      if (is_64bpp) {
        edram_buf[c_word_idx + 1u] = packed.y;
      }
    }
  }
  if (!any_sample_passed) {
    if (wrote_ds_on_fail) {
      // S6-GPU-04: Preserve zfail_op / fail_op stencil writes to edram_buf without discarding.
      atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed, thread_scope_device);
      return;
    }
    discard_fragment();
  }
}

// =============================================================================
// On-Chip Apple Silicon Imageblock-Cached ROV Path (Tile Load / Frag / Tile Store)
// =============================================================================
//
// 16 B/sample explicit Imageblock caches Depth/Stencil + RT0 (32/64bpp) + RT1 (32bpp)
// in Apple Silicon's 32 KiB on-chip Tile Memory across all draws in a non-aliased pass:
//   - 1x MSAA: 32x32 tiles (32*32*1*16 = 16 KiB <= 32 KiB, native Apple Silicon TBDR tile size)
//   - 2x/4x MSAA: 16x16 tiles (16*16*4*16 = 16 KiB <= 32 KiB)

struct EdramRovImageblockSample {
  uint depth_stencil [[raster_order_group(0)]];
  uint rt0_lo [[raster_order_group(0)]];
  uint rt0_hi [[raster_order_group(0)]];
  uint rt1_lo [[raster_order_group(0)]];
};

struct EdramRovImageblockOut {
  EdramRovImageblockSample sample [[imageblock_data]];
};

// Dedicated ultra-lean 1x MSAA Tile Load (zero MSAA loop, constant /80u UMULHI -> minimal register
// pressure so Apple Silicon compiles with maxTotalThreadsPerThreadgroup == 1024 for 32x32 tiles).
kernel void edram_rov_tile_load_1x(
    imageblock<EdramRovImageblockSample, imageblock_layout_explicit> img_blk,
    ushort2 tid [[thread_position_in_threadgroup]], ushort2 gid [[thread_position_in_grid]],
    constant EdramRovDrawParams& params [[buffer(0)]], device const uint* edram_buf [[buffer(1)]]) {
  const uint px = uint(gid.x);
  const uint py = uint(gid.y);
  if (px >= params.surface_width || py >= params.surface_height) {
    return;
  }
  threadgroup_imageblock EdramRovImageblockSample* slot =
      img_blk.data(tid, ushort(0), imageblock_data_rate::sample);
  if ((params.draw_flags & kDrawFlagSkipTileLoad) != 0u) {
    slot->depth_stencil = 0u;
    slot->rt0_lo = 0u;
    slot->rt0_hi = 0u;
    slot->rt1_lo = 0u;
    return;
  }

  const uint tile_x = px / 80u;
  const uint tile_y = py >> 4u;
  const uint local_px = px - tile_x * 80u;
  const uint row_in_tile = (py & 15u) * 80u;

  uint ds_word = 0u;
  if ((params.draw_flags & kDrawFlagDepthActive) != 0u) {
    const uint d_tile =
        (params.depth.edram_base + tile_y * params.depth.pitch_tiles + tile_x) & 2047u;
    const uint d_col = (local_px < 40u) ? (local_px + 40u) : (local_px - 40u);
    ds_word = edram_buf[d_tile * 1280u + row_in_tile + d_col];
  }
  uint rt0_lo_word = 0u;
  uint rt0_hi_word = 0u;
  if ((params.rt_active_mask & 1u) != 0u) {
    if (xenos_rov_is_64bpp_rt(params.rt[0].color_format)) {
      const uint t64_x = px / 40u;
      const uint l64_x = (px - t64_x * 40u) << 1u;
      const uint c0_tile =
          (params.rt[0].edram_base + tile_y * params.rt[0].pitch_tiles + t64_x) & 2047u;
      const uint c0_idx = c0_tile * 1280u + row_in_tile + l64_x;
      rt0_lo_word = edram_buf[c0_idx];
      rt0_hi_word = edram_buf[c0_idx + 1u];
    } else {
      const uint c0_tile =
          (params.rt[0].edram_base + tile_y * params.rt[0].pitch_tiles + tile_x) & 2047u;
      rt0_lo_word = edram_buf[c0_tile * 1280u + row_in_tile + local_px];
    }
  }
  uint rt1_lo_word = 0u;
  if ((params.rt_active_mask & 2u) != 0u) {
    const uint c1_tile =
        (params.rt[1].edram_base + tile_y * params.rt[1].pitch_tiles + tile_x) & 2047u;
    rt1_lo_word = edram_buf[c1_tile * 1280u + row_in_tile + local_px];
  }
  slot->depth_stencil = ds_word;
  slot->rt0_lo = rt0_lo_word;
  slot->rt0_hi = rt0_hi_word;
  slot->rt1_lo = rt1_lo_word;
}

kernel void edram_rov_tile_load(
    imageblock<EdramRovImageblockSample, imageblock_layout_explicit> img_blk,
    ushort2 tid [[thread_position_in_threadgroup]], ushort2 gid [[thread_position_in_grid]],
    constant EdramRovDrawParams& params [[buffer(0)]], device const uint* edram_buf [[buffer(1)]]) {
  const uint px = uint(gid.x);
  const uint py = uint(gid.y);
  if (px >= params.surface_width || py >= params.surface_height) {
    return;
  }
  const bool skip_load = (params.draw_flags & kDrawFlagSkipTileLoad) != 0u;
  const bool depth_active = (params.draw_flags & kDrawFlagDepthActive) != 0u;
  const bool rt0_active = (params.rt_active_mask & 1u) != 0u;
  const bool rt1_active = (params.rt_active_mask & 2u) != 0u;
  const bool rt0_64bpp = rt0_active && xenos_rov_is_64bpp_rt(params.rt[0].color_format);

  const ushort num_samples = max(ushort(1), img_blk.get_num_samples());
  for (ushort s = 0u; s < num_samples; ++s) {
    threadgroup_imageblock EdramRovImageblockSample* slot =
        img_blk.data(tid, s, imageblock_data_rate::sample);
    uint ds_word = 0u;
    uint rt0_lo_word = 0u;
    uint rt0_hi_word = 0u;
    uint rt1_lo_word = 0u;
    if (!skip_load) {
      if (depth_active) {
        const uint d_idx = xenos_rov_sample_word_index(
            params.depth.edram_base, params.depth.pitch_tiles, px + params.depth.subtile_offset_x,
            py + params.depth.subtile_offset_y, uint(s), params.msaa_samples, false, true);
        ds_word = edram_buf[d_idx];
      }
      if (rt0_active) {
        const uint c0_idx = xenos_rov_sample_word_index(
            params.rt[0].edram_base, params.rt[0].pitch_tiles, px + params.rt[0].subtile_offset_x,
            py + params.rt[0].subtile_offset_y, uint(s), params.msaa_samples, rt0_64bpp, false);
        rt0_lo_word = edram_buf[c0_idx];
        if (rt0_64bpp) {
          rt0_hi_word = edram_buf[c0_idx + 1u];
        }
      }
      if (rt1_active) {
        const uint c1_idx = xenos_rov_sample_word_index(
            params.rt[1].edram_base, params.rt[1].pitch_tiles, px + params.rt[1].subtile_offset_x,
            py + params.rt[1].subtile_offset_y, uint(s), params.msaa_samples, false, false);
        rt1_lo_word = edram_buf[c1_idx];
      }
    }
    slot->depth_stencil = ds_word;
    slot->rt0_lo = rt0_lo_word;
    slot->rt0_hi = rt0_hi_word;
    slot->rt1_lo = rt1_lo_word;
  }
}

// =============================================================================
// Function-Constant Specialized Imageblock ROV Output-Merger (Zero Dead Branches)
// =============================================================================

inline RovDepthStencilResult xenos_rov_depth_stencil_test_spec(uint stored_ds, float frag_z,
                                                               bool front_facing,
                                                               constant EdramRovDepthParams& dp) {
  RovDepthStencilResult res;
  res.new_ds_word = stored_ds;
  res.passed = true;
  res.write_ds = false;

  const bool is_d24fs8 = (kSpecDepthFormat != 0u);
  const bool depth_bounds = (kSpecFeatureFlags & kSpecFeatDepthBounds) != 0u;
  const bool round_ne = (kSpecFeatureFlags & kSpecFeatRound20e4Ne) != 0u;
  const bool stencil_enable = (kSpecDepthControl & 1u) != 0u;
  const bool z_enable = ((kSpecDepthControl >> 1u) & 1u) != 0u;
  const bool z_write_enable = ((kSpecDepthControl >> 2u) & 1u) != 0u;
  const uint z_func = (kSpecDepthControl >> 4u) & 7u;

  // Fast path: z_func == kAlways, no stencil, no depth bounds -> pure branchless depth pack!
  if (!depth_bounds && !stencil_enable && z_enable && z_func == 7u) {
    if (z_write_enable) {
      const uint src_d24 =
          is_d24fs8 ? xenos_rov_float32_to_20e4(frag_z, round_ne) : xenos_rov_pack_unorm24(frag_z);
      res.new_ds_word = (src_d24 << 8u) | (stored_ds & 0xFFu);
      res.write_ds = true;
    }
    return res;
  }

  const uint stored_d24 = (stored_ds >> 8u) & 0xFFFFFFu;
  const uint stored_s8 = stored_ds & 0xFFu;

  if (depth_bounds) {
    const float stored_z =
        is_d24fs8 ? xenos_rov_20e4_to_float32(stored_d24) : (float(stored_d24) / 16777215.0f);
    if (stored_z < dp.depth_bounds_min || stored_z > dp.depth_bounds_max) {
      res.passed = false;
      return res;
    }
  }

  uint out_d24 = stored_d24;
  uint out_s8 = stored_s8;

  uint st_ref = 0u;
  uint st_write_mask = 0u;
  uint st_zpass_op = 0u;
  uint st_zfail_op = 0u;

  if (stencil_enable) {
    const bool backface_enable = ((kSpecDepthControl >> 7u) & 1u) != 0u;
    const bool use_bf = (!front_facing) && backface_enable;
    const uint st_func =
        use_bf ? ((kSpecDepthControl >> 20u) & 7u) : ((kSpecDepthControl >> 8u) & 7u);
    const uint st_fail_op =
        use_bf ? ((kSpecDepthControl >> 23u) & 7u) : ((kSpecDepthControl >> 11u) & 7u);
    st_zpass_op = use_bf ? ((kSpecDepthControl >> 26u) & 7u) : ((kSpecDepthControl >> 14u) & 7u);
    st_zfail_op = use_bf ? ((kSpecDepthControl >> 29u) & 7u) : ((kSpecDepthControl >> 17u) & 7u);

    const uint srm = use_bf ? dp.stencil_ref_mask_bf : dp.stencil_ref_mask;
    st_ref = srm & 0xFFu;
    const uint st_read_mask = (srm >> 8u) & 0xFFu;
    st_write_mask = (srm >> 16u) & 0xFFu;

    const bool st_pass =
        xenos_rov_compare_u32(st_ref & st_read_mask, stored_s8 & st_read_mask, st_func);
    if (!st_pass) {
      const uint updated = xenos_rov_apply_stencil_op(stored_s8, st_ref, st_fail_op);
      out_s8 = (stored_s8 & ~st_write_mask) | (updated & st_write_mask);
      res.new_ds_word = (out_d24 << 8u) | out_s8;
      res.passed = false;
      res.write_ds = (res.new_ds_word != stored_ds);
      return res;
    }
  }

  bool z_pass = true;
  uint src_d24 = stored_d24;
  if (z_enable) {
    src_d24 =
        is_d24fs8 ? xenos_rov_float32_to_20e4(frag_z, round_ne) : xenos_rov_pack_unorm24(frag_z);
    z_pass = xenos_rov_compare_u32(src_d24, stored_d24, z_func);
  }

  if (!z_pass) {
    if (stencil_enable) {
      const uint updated = xenos_rov_apply_stencil_op(stored_s8, st_ref, st_zfail_op);
      out_s8 = (stored_s8 & ~st_write_mask) | (updated & st_write_mask);
    }
    res.new_ds_word = (out_d24 << 8u) | out_s8;
    res.passed = false;
    res.write_ds = (res.new_ds_word != stored_ds);
    return res;
  }

  if (z_enable && z_write_enable) {
    out_d24 = src_d24;
  }
  if (stencil_enable) {
    const uint updated = xenos_rov_apply_stencil_op(stored_s8, st_ref, st_zpass_op);
    out_s8 = (stored_s8 & ~st_write_mask) | (updated & st_write_mask);
  }

  res.new_ds_word = (out_d24 << 8u) | out_s8;
  res.passed = true;
  res.write_ds = (res.new_ds_word != stored_ds);
  return res;
}

inline float4 xenos_rov_apply_rt0_blend_and_mask_spec(float4 src0, float4 src1, float4 dst,
                                                      constant EdramRovDrawParams& params) {
  float4 s = src0;
  if ((kSpecFeatureFlags & kSpecFeatRt0ExpBias) != 0u) {
    if (params.rt[0].exp_bias != 0) {
      s = ldexp(s, int4(params.rt[0].exp_bias));
    }
  }

  float4 out = s;
  if ((kSpecRt0BlendControl & kBlendEnableBit) != 0u) {
    const uint src_rgb = kSpecRt0BlendControl & 0x1Fu;
    const uint op_rgb = (kSpecRt0BlendControl >> 5u) & 7u;
    const uint dst_rgb = (kSpecRt0BlendControl >> 8u) & 0x1Fu;
    const uint src_a = (kSpecRt0BlendControl >> 16u) & 0x1Fu;
    const uint op_a = (kSpecRt0BlendControl >> 21u) & 7u;
    const uint dst_a = (kSpecRt0BlendControl >> 24u) & 0x1Fu;

    const bool uses_const =
        (src_rgb >= kBlendConstantColor && src_rgb <= kBlendOneMinusConstantAlpha) ||
        (dst_rgb >= kBlendConstantColor && dst_rgb <= kBlendOneMinusConstantAlpha) ||
        (src_a >= kBlendConstantColor && src_a <= kBlendOneMinusConstantAlpha) ||
        (dst_a >= kBlendConstantColor && dst_a <= kBlendOneMinusConstantAlpha);
    const float4 cnst = uses_const ? params.blend_constant : float4(0.0f);

    const float3 fr_s = xenos_rov_blend_factor_rgb(src_rgb, s, src1, dst, cnst);
    const float3 fr_d = xenos_rov_blend_factor_rgb(dst_rgb, s, src1, dst, cnst);
    const float fa_s = xenos_rov_blend_factor_alpha(src_a, s, src1, dst, cnst);
    const float fa_d = xenos_rov_blend_factor_alpha(dst_a, s, src1, dst, cnst);

    out.rgb = xenos_rov_blend_combine_rgb(s.rgb, dst.rgb, fr_s, fr_d, op_rgb);
    out.a = xenos_rov_blend_combine_alpha(s.a, dst.a, fa_s, fa_d, op_a);
  }

  const uint mask = kSpecRt0WriteMask & 0xFu;
  if (mask != 0xFu) {
    out.r = ((mask & 1u) != 0u) ? out.r : dst.r;
    out.g = ((mask & 2u) != 0u) ? out.g : dst.g;
    out.b = ((mask & 4u) != 0u) ? out.b : dst.b;
    out.a = ((mask & 8u) != 0u) ? out.a : dst.a;
  }
  return out;
}

inline EdramRovImageblockSample xenos_rov_execute_imageblock_spec_sample(
    EdramRovStageIn in, bool front_facing, uint sample_id, float poly_offset,
    EdramRovImageblockSample cur, constant EdramRovDrawParams& params) {
  EdramRovImageblockSample out = cur;

  const bool need_window_or_scissor =
      (kSpecFeatureFlags & (kSpecFeatScissor | kSpecFeatWindowOffset)) != 0u;
  const bool need_a2c = (kSpecColorControl & (1u << 4u)) != 0u;
  uint px = 0u;
  uint py = 0u;
  if (need_window_or_scissor || need_a2c) {
    const int sx_i = ((kSpecFeatureFlags & kSpecFeatWindowOffset) != 0u)
                         ? (int(in.position.x) + params.window_offset_x)
                         : int(in.position.x);
    const int sy_i = ((kSpecFeatureFlags & kSpecFeatWindowOffset) != 0u)
                         ? (int(in.position.y) + params.window_offset_y)
                         : int(in.position.y);
    if (sx_i < 0 || sy_i < 0) {
      discard_fragment();
      return out;
    }
    px = uint(sx_i);
    py = uint(sy_i);
    if (need_window_or_scissor) {
      if (px >= params.surface_width || py >= params.surface_height) {
        discard_fragment();
        return out;
      }
      if ((kSpecFeatureFlags & kSpecFeatScissor) != 0u) {
        if (px < params.scissor_left || px >= params.scissor_right || py < params.scissor_top ||
            py >= params.scissor_bottom) {
          discard_fragment();
          return out;
        }
      }
    }
  }

  // 1. Compile-time-specialized Alpha Test.
  if ((kSpecColorControl & (1u << 3u)) != 0u) {
    const uint alpha_func = kSpecColorControl & 7u;
    if (!xenos_rov_compare_f32(in.color0.a, params.alpha_ref, alpha_func)) {
      discard_fragment();
      return out;
    }
  }

  // 2. Compile-time-specialized Alpha-to-Coverage.
  if (need_a2c) {
    const bool use_dither = (kSpecFeatureFlags & kSpecFeatUseDitherA2C) != 0u;
    const uint a2c_mask = xenos_rov_alpha_to_coverage_mask(
        in.color0.a, px, py, params.msaa_samples, params.alpha_to_mask_offsets, use_dither);
    if ((a2c_mask & (1u << sample_id)) == 0u) {
      discard_fragment();
      return out;
    }
  }

  // 3. Compile-time-specialized Depth / Stencil Test (including PA_SU_POLY_OFFSET_* decal bias).
  if (kSpecDepthFormat != kSpecAttachmentInactive) {
    const RovDepthStencilResult ds_res = xenos_rov_depth_stencil_test_spec(
        cur.depth_stencil, in.position.z + poly_offset, front_facing, params.depth);
    if (ds_res.write_ds) {
      out.depth_stencil = ds_res.new_ds_word;
    }
    if (!ds_res.passed) {
      if (!ds_res.write_ds) {
        discard_fragment();
      }
      return out;
    }
  }

  // 4. Compile-time-specialized RT0 (32bpp or 64bpp, incl. optional dual-source blend).
  if (kSpecRt0Format != kSpecAttachmentInactive && (kSpecRt0WriteMask & 0xFu) != 0u) {
    const bool need_dst =
        ((kSpecRt0BlendControl & kBlendEnableBit) != 0u) || ((kSpecRt0WriteMask & 0xFu) != 0xFu);
    const bool is_64bpp = xenos_rov_is_64bpp_rt(kSpecRt0Format);
    const float4 dst0 =
        need_dst ? xenos_rov_unpack_rt_color(kSpecRt0Format, cur.rt0_lo, is_64bpp ? cur.rt0_hi : 0u)
                 : float4(0.0f);
    const float4 src1 =
        ((kSpecRt0BlendControl & kBlendDualSourceBit) != 0u) ? in.color1 : float4(0.0f);
    const float4 res0 = xenos_rov_apply_rt0_blend_and_mask_spec(in.color0, src1, dst0, params);
    const uint2 packed0 = xenos_rov_pack_rt_color(kSpecRt0Format, res0);
    out.rt0_lo = packed0.x;
    if (is_64bpp) {
      out.rt0_hi = packed0.y;
    }
  }

  // 5. Compile-time-specialized RT1 (32bpp; completely dead-code eliminated when inactive).
  if (kSpecRt1Format != kSpecAttachmentInactive) {
    constant EdramRovRenderTargetParams& rt1 = params.rt[1];
    if ((rt1.write_mask & 0xFu) != 0u) {
      const bool need_dst =
          ((rt1.blend_control & kBlendEnableBit) != 0u) || ((rt1.write_mask & 0xFu) != 0xFu);
      const float4 dst1 =
          need_dst ? xenos_rov_unpack_rt_color(kSpecRt1Format, cur.rt1_lo, 0u) : float4(0.0f);
      const float4 res1 = xenos_rov_apply_rt_blend_and_mask(in.color1, float4(0.0f), dst1, rt1,
                                                            params.blend_constant);
      const uint2 packed1 = xenos_rov_pack_rt_color(kSpecRt1Format, res1);
      out.rt1_lo = packed1.x;
    }
  }

  return out;
}

fragment EdramRovImageblockOut edram_rov_om_imageblock_1x_spec_fragment(
    EdramRovStageIn in [[stage_in]], bool front_facing [[front_facing]],
    EdramRovImageblockSample cur [[imageblock_data]],
    constant EdramRovDrawParams& params [[buffer(0)]]) {
  float poly_offset = 0.0f;
  if (kSpecDepthFormat != kSpecAttachmentInactive &&
      (params.depth.flags & kDepthFlagPsExportZ) == 0u &&
      (params.depth.flags & (kDepthFlagPolyOffsetFrontEnable | kDepthFlagPolyOffsetBackEnable)) !=
          0u) {
    const float dz_dx = dfdx(in.position.z);
    const float dz_dy = dfdy(in.position.z);
    poly_offset = xenos_rov_compute_poly_offset(dz_dx, dz_dy, front_facing, params);
  }
  EdramRovImageblockOut out;
  out.sample =
      xenos_rov_execute_imageblock_spec_sample(in, front_facing, 0u, poly_offset, cur, params);
  return out;
}

fragment EdramRovImageblockOut edram_rov_om_imageblock_msaa_spec_fragment(
    EdramRovStageIn in [[stage_in]], bool front_facing [[front_facing]],
    uint sample_id [[sample_id]], EdramRovImageblockSample cur [[imageblock_data]],
    constant EdramRovDrawParams& params [[buffer(0)]]) {
  float poly_offset = 0.0f;
  if (kSpecDepthFormat != kSpecAttachmentInactive &&
      (params.depth.flags & kDepthFlagPsExportZ) == 0u &&
      (params.depth.flags & (kDepthFlagPolyOffsetFrontEnable | kDepthFlagPolyOffsetBackEnable)) !=
          0u) {
    const float dz_dx = dfdx(in.position.z);
    const float dz_dy = dfdy(in.position.z);
    poly_offset = xenos_rov_compute_poly_offset(dz_dx, dz_dy, front_facing, params);
  }
  EdramRovImageblockOut out;
  out.sample = xenos_rov_execute_imageblock_spec_sample(in, front_facing, sample_id, poly_offset,
                                                        cur, params);
  return out;
}

inline EdramRovImageblockSample xenos_rov_execute_imageblock_sample(
    EdramRovStageIn in, bool front_facing, uint sample_id, float poly_offset,
    EdramRovImageblockSample cur, constant EdramRovDrawParams& params) {
  EdramRovImageblockSample out = cur;

  const int sx_i = int(in.position.x) + params.window_offset_x;
  const int sy_i = int(in.position.y) + params.window_offset_y;
  if (sx_i < 0 || sy_i < 0) {
    discard_fragment();
    return out;
  }
  const uint px = uint(sx_i);
  const uint py = uint(sy_i);
  if (px >= params.surface_width || py >= params.surface_height) {
    discard_fragment();
    return out;
  }
  if ((params.draw_flags & kDrawFlagScissorEnable) != 0u) {
    if (px < params.scissor_left || px >= params.scissor_right || py < params.scissor_top ||
        py >= params.scissor_bottom) {
      discard_fragment();
      return out;
    }
  }

  // 1. Alpha Test.
  if ((params.color_control & (1u << 3u)) != 0u) {
    const uint alpha_func = params.color_control & 7u;
    if (!xenos_rov_compare_f32(in.color0.a, params.alpha_ref, alpha_func)) {
      discard_fragment();
      return out;
    }
  }

  // 2. Alpha-to-Coverage per sample.
  if ((params.color_control & (1u << 4u)) != 0u) {
    const bool use_dither = (params.draw_flags & kDrawFlagUseDitherA2C) != 0u;
    const uint a2c_mask = xenos_rov_alpha_to_coverage_mask(
        in.color0.a, px, py, params.msaa_samples, params.alpha_to_mask_offsets, use_dither);
    if ((a2c_mask & (1u << sample_id)) == 0u) {
      discard_fragment();
      return out;
    }
  }

  // 3. Depth Bounds + 20e4 / D24S8 Depth & Front/Back Stencil Test (+ PA_SU_POLY_OFFSET_*).
  if ((params.draw_flags & kDrawFlagDepthActive) != 0u) {
    const RovDepthStencilResult ds_res = xenos_rov_depth_stencil_test(
        cur.depth_stencil, in.position.z + poly_offset, front_facing, params.depth);
    if (ds_res.write_ds) {
      out.depth_stencil = ds_res.new_ds_word;
    }
    if (!ds_res.passed) {
      if (!ds_res.write_ds) {
        discard_fragment();
      }
      return out;
    }
  }

  // 4. RT0 (32bpp or 64bpp, incl. dual-source blend via color1).
  if ((params.rt_active_mask & 1u) != 0u && (params.rt[0].write_mask & 0xFu) != 0u) {
    constant EdramRovRenderTargetParams& rt0 = params.rt[0];
    const bool need_dst =
        ((rt0.blend_control & kBlendEnableBit) != 0u) || ((rt0.write_mask & 0xFu) != 0xFu);
    const float4 dst0 = need_dst
                            ? xenos_rov_unpack_rt_color(rt0.color_format, cur.rt0_lo, cur.rt0_hi)
                            : float4(0.0f);
    const float4 src1 =
        ((rt0.blend_control & kBlendDualSourceBit) != 0u) ? in.color1 : float4(0.0f);
    const float4 res0 =
        xenos_rov_apply_rt_blend_and_mask(in.color0, src1, dst0, rt0, params.blend_constant);
    const uint2 packed0 = xenos_rov_pack_rt_color(rt0.color_format, res0);
    out.rt0_lo = packed0.x;
    if (xenos_rov_is_64bpp_rt(rt0.color_format)) {
      out.rt0_hi = packed0.y;
    }
  }

  // 5. RT1 (32bpp).
  if ((params.rt_active_mask & 2u) != 0u && (params.rt[1].write_mask & 0xFu) != 0u) {
    constant EdramRovRenderTargetParams& rt1 = params.rt[1];
    const bool need_dst =
        ((rt1.blend_control & kBlendEnableBit) != 0u) || ((rt1.write_mask & 0xFu) != 0xFu);
    const float4 dst1 =
        need_dst ? xenos_rov_unpack_rt_color(rt1.color_format, cur.rt1_lo, 0u) : float4(0.0f);
    const float4 res1 = xenos_rov_apply_rt_blend_and_mask(in.color1, float4(0.0f), dst1, rt1,
                                                          params.blend_constant);
    const uint2 packed1 = xenos_rov_pack_rt_color(rt1.color_format, res1);
    out.rt1_lo = packed1.x;
  }

  return out;
}

fragment EdramRovImageblockOut edram_rov_om_imageblock_1x_fragment(
    EdramRovStageIn in [[stage_in]], bool front_facing [[front_facing]],
    EdramRovImageblockSample cur [[imageblock_data]],
    constant EdramRovDrawParams& params [[buffer(0)]]) {
  float poly_offset = 0.0f;
  if ((params.draw_flags & kDrawFlagDepthActive) != 0u &&
      (params.depth.flags & kDepthFlagPsExportZ) == 0u &&
      (params.depth.flags & (kDepthFlagPolyOffsetFrontEnable | kDepthFlagPolyOffsetBackEnable)) !=
          0u) {
    const float dz_dx = dfdx(in.position.z);
    const float dz_dy = dfdy(in.position.z);
    poly_offset = xenos_rov_compute_poly_offset(dz_dx, dz_dy, front_facing, params);
  }
  EdramRovImageblockOut out;
  out.sample = xenos_rov_execute_imageblock_sample(in, front_facing, 0u, poly_offset, cur, params);
  return out;
}

fragment EdramRovImageblockOut edram_rov_om_imageblock_msaa_fragment(
    EdramRovStageIn in [[stage_in]], bool front_facing [[front_facing]],
    uint sample_id [[sample_id]], EdramRovImageblockSample cur [[imageblock_data]],
    constant EdramRovDrawParams& params [[buffer(0)]]) {
  float poly_offset = 0.0f;
  if ((params.draw_flags & kDrawFlagDepthActive) != 0u &&
      (params.depth.flags & kDepthFlagPsExportZ) == 0u &&
      (params.depth.flags & (kDepthFlagPolyOffsetFrontEnable | kDepthFlagPolyOffsetBackEnable)) !=
          0u) {
    const float dz_dx = dfdx(in.position.z);
    const float dz_dy = dfdy(in.position.z);
    poly_offset = xenos_rov_compute_poly_offset(dz_dx, dz_dy, front_facing, params);
  }
  EdramRovImageblockOut out;
  out.sample =
      xenos_rov_execute_imageblock_sample(in, front_facing, sample_id, poly_offset, cur, params);
  return out;
}

// Dedicated ultra-lean 1x MSAA Tile Store (zero MSAA loop, constant /80u UMULHI, full 128 B
// cache-line coalescing across 32x32 TBDR tiles with maxTotalThreadsPerThreadgroup == 1024).
kernel void edram_rov_tile_store_1x(
    imageblock<EdramRovImageblockSample, imageblock_layout_explicit> img_blk,
    ushort2 tid [[thread_position_in_threadgroup]], ushort2 gid [[thread_position_in_grid]],
    constant EdramRovDrawParams& params [[buffer(0)]], device uint* edram_buf [[buffer(1)]]) {
  const uint px = uint(gid.x);
  const uint py = uint(gid.y);
  if (px >= params.surface_width || py >= params.surface_height) {
    return;
  }
  threadgroup_imageblock const EdramRovImageblockSample* slot =
      img_blk.data(tid, ushort(0), imageblock_data_rate::sample);
  const uint tile_x = px / 80u;
  const uint tile_y = py >> 4u;
  const uint local_px = px - tile_x * 80u;
  const uint row_in_tile = (py & 15u) * 80u;

  if ((params.draw_flags & kDrawFlagDepthActive) != 0u) {
    const uint d_tile =
        (params.depth.edram_base + tile_y * params.depth.pitch_tiles + tile_x) & 2047u;
    const uint d_col = (local_px < 40u) ? (local_px + 40u) : (local_px - 40u);
    edram_buf[d_tile * 1280u + row_in_tile + d_col] = slot->depth_stencil;
  }
  if ((params.rt_active_mask & 1u) != 0u) {
    if (xenos_rov_is_64bpp_rt(params.rt[0].color_format)) {
      const uint t64_x = px / 40u;
      const uint l64_x = (px - t64_x * 40u) << 1u;
      const uint c0_tile =
          (params.rt[0].edram_base + tile_y * params.rt[0].pitch_tiles + t64_x) & 2047u;
      const uint c0_idx = c0_tile * 1280u + row_in_tile + l64_x;
      edram_buf[c0_idx] = slot->rt0_lo;
      edram_buf[c0_idx + 1u] = slot->rt0_hi;
    } else {
      const uint c0_tile =
          (params.rt[0].edram_base + tile_y * params.rt[0].pitch_tiles + tile_x) & 2047u;
      edram_buf[c0_tile * 1280u + row_in_tile + local_px] = slot->rt0_lo;
    }
  }
  if ((params.rt_active_mask & 2u) != 0u) {
    const uint c1_tile =
        (params.rt[1].edram_base + tile_y * params.rt[1].pitch_tiles + tile_x) & 2047u;
    edram_buf[c1_tile * 1280u + row_in_tile + local_px] = slot->rt1_lo;
  }
}

kernel void edram_rov_tile_store(
    imageblock<EdramRovImageblockSample, imageblock_layout_explicit> img_blk,
    ushort2 tid [[thread_position_in_threadgroup]], ushort2 gid [[thread_position_in_grid]],
    constant EdramRovDrawParams& params [[buffer(0)]], device uint* edram_buf [[buffer(1)]]) {
  const uint px = uint(gid.x);
  const uint py = uint(gid.y);
  if (px >= params.surface_width || py >= params.surface_height) {
    return;
  }
  const bool depth_active = (params.draw_flags & kDrawFlagDepthActive) != 0u;
  const bool rt0_active = (params.rt_active_mask & 1u) != 0u;
  const bool rt1_active = (params.rt_active_mask & 2u) != 0u;
  const bool rt0_64bpp = rt0_active && xenos_rov_is_64bpp_rt(params.rt[0].color_format);

  const ushort num_samples = max(ushort(1), img_blk.get_num_samples());
  for (ushort s = 0u; s < num_samples; ++s) {
    threadgroup_imageblock const EdramRovImageblockSample* slot =
        img_blk.data(tid, s, imageblock_data_rate::sample);
    if (depth_active) {
      const uint d_idx = xenos_rov_sample_word_index(
          params.depth.edram_base, params.depth.pitch_tiles, px + params.depth.subtile_offset_x,
          py + params.depth.subtile_offset_y, uint(s), params.msaa_samples, false, true);
      edram_buf[d_idx] = slot->depth_stencil;
    }
    if (rt0_active) {
      const uint c0_idx = xenos_rov_sample_word_index(
          params.rt[0].edram_base, params.rt[0].pitch_tiles, px + params.rt[0].subtile_offset_x,
          py + params.rt[0].subtile_offset_y, uint(s), params.msaa_samples, rt0_64bpp, false);
      edram_buf[c0_idx] = slot->rt0_lo;
      if (rt0_64bpp) {
        edram_buf[c0_idx + 1u] = slot->rt0_hi;
      }
    }
    if (rt1_active) {
      const uint c1_idx = xenos_rov_sample_word_index(
          params.rt[1].edram_base, params.rt[1].pitch_tiles, px + params.rt[1].subtile_offset_x,
          py + params.rt[1].subtile_offset_y, uint(s), params.msaa_samples, false, false);
      edram_buf[c1_idx] = slot->rt1_lo;
    }
  }
}

// =============================================================================
// Endian Swap, 32x32 Macro-Tiling & Guest RAM Load/Store Helpers
// =============================================================================

inline uint xenos_rov_swap_u32(uint v, uint endian) {
  switch (endian & 3u) {
    case 1u:
      return ((v & 0x00FF00FFu) << 8u) | ((v >> 8u) & 0x00FF00FFu);
    case 2u:
      return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) | ((v >> 8u) & 0x0000FF00u) |
             ((v >> 24u) & 0x000000FFu);
    case 3u:
      return (v << 16u) | (v >> 16u);
    default:
      return v;
  }
}

inline ushort xenos_rov_swap_u16(ushort v, uint endian) {
  const uint e = endian & 3u;
  if (e == 1u || e == 2u) {
    return ushort((uint(v) << 8u) | (uint(v) >> 8u));
  }
  return v;
}

inline uint xenos_rov_tiled_offset_2d_outer(uint y, uint width_aligned, uint log2_bpp) {
  const uint macro = ((y >> 5u) * (width_aligned >> 5u)) << (log2_bpp + 7u);
  const uint micro_y = ((y & 6u) << 2u) << log2_bpp;
  return macro + ((micro_y & ~15u) << 1u) + (micro_y & 15u) + ((y & 8u) << (3u + log2_bpp)) +
         ((y & 1u) << 4u);
}

inline uint xenos_rov_tiled_offset_2d_inner(uint x, uint y, uint log2_bpp, uint outer) {
  const uint macro_x = (x >> 5u) << (log2_bpp + 7u);
  const uint micro_x = (x & 7u) << log2_bpp;
  const uint offset = outer + macro_x + ((micro_x & ~15u) << 1u) + (micro_x & 15u);
  const uint bank = ((((y & 8u) >> 2u) + (x >> 3u)) & 3u) << 6u;
  const uint byte_off = ((offset & ~511u) << 3u) + ((offset & 448u) << 2u) + (offset & 63u) +
                        ((y & 16u) << 7u) + bank;
  return byte_off >> log2_bpp;
}

inline uint xenos_rov_surface_byte_offset(uint x, uint y, uint pitch_pixels, uint log2_bpp,
                                          bool tiled) {
  if (tiled) {
    const uint aligned_pitch = (pitch_pixels + 31u) & ~31u;
    const uint outer = xenos_rov_tiled_offset_2d_outer(y, aligned_pitch, log2_bpp);
    return xenos_rov_tiled_offset_2d_inner(x, y, log2_bpp, outer) << log2_bpp;
  }
  return (y * pitch_pixels + x) << log2_bpp;
}

inline uint xenos_rov_color_format_log2_bpp(uint fmt) {
  switch (fmt) {
    case kFmt8:
    case kFmt8_A:
    case kFmt8_B:
      return 0u;
    case kFmt1_5_5_5:
    case kFmt5_6_5:
    case kFmt6_5_5:
    case kFmt8_8:
    case kFmt4_4_4_4:
    case kFmt16:
    case kFmt16_Expand:
    case kFmt16_Float:
      return 1u;
    case kFmt16_16_16_16:
    case kFmt16_16_16_16_Expand:
    case kFmt16_16_16_16_Float:
    case kFmt32_32_Float:
      return 3u;
    case kFmt32_32_32_32_Float:
      return 4u;
    default:
      return 2u;
  }
}

inline void xenos_rov_store_u8(device uint* guest_ram, uint byte_offset, uchar value, uint endian) {
  uint xor_mask = 0u;
  switch (endian & 3u) {
    case 1u:
      xor_mask = 1u;
      break;
    case 2u:
      xor_mask = 3u;
      break;
    case 3u:
      xor_mask = 2u;
      break;
    default:
      xor_mask = 0u;
      break;
  }
  device uchar* ram8 = reinterpret_cast<device uchar*>(guest_ram);
  ram8[(byte_offset ^ xor_mask) & kGuestRamByteMask] = value;
}

inline uchar xenos_rov_load_u8(device const uint* guest_ram, uint byte_offset, uint endian) {
  uint xor_mask = 0u;
  switch (endian & 3u) {
    case 1u:
      xor_mask = 1u;
      break;
    case 2u:
      xor_mask = 3u;
      break;
    case 3u:
      xor_mask = 2u;
      break;
    default:
      xor_mask = 0u;
      break;
  }
  device const uchar* ram8 = reinterpret_cast<device const uchar*>(guest_ram);
  return ram8[(byte_offset ^ xor_mask) & kGuestRamByteMask];
}

inline void xenos_rov_store_u16(device uint* guest_ram, uint byte_offset, ushort value,
                                uint endian) {
  const uint half_idx = (byte_offset & kGuestRamByteMask) >> 1u;
  const uint e = endian & 3u;
  const uint dst_idx = (e == 2u || e == 3u) ? (half_idx ^ 1u) : half_idx;
  device ushort* ram16 = reinterpret_cast<device ushort*>(guest_ram);
  ram16[dst_idx] = xenos_rov_swap_u16(value, e);
}

inline ushort xenos_rov_load_u16(device const uint* guest_ram, uint byte_offset, uint endian) {
  const uint half_idx = (byte_offset & kGuestRamByteMask) >> 1u;
  const uint e = endian & 3u;
  const uint src_idx = (e == 2u || e == 3u) ? (half_idx ^ 1u) : half_idx;
  device const ushort* ram16 = reinterpret_cast<device const ushort*>(guest_ram);
  return xenos_rov_swap_u16(ram16[src_idx], e);
}

inline void xenos_rov_store_u32(device uint* guest_ram, uint byte_offset, uint value, uint endian) {
  const uint word_idx = (byte_offset >> 2u) & kGuestRamDwordMask;
  guest_ram[word_idx] = xenos_rov_swap_u32(value, endian);
}

inline uint xenos_rov_load_u32(device const uint* guest_ram, uint byte_offset, uint endian) {
  const uint word_idx = (byte_offset >> 2u) & kGuestRamDwordMask;
  return xenos_rov_swap_u32(guest_ram[word_idx], endian);
}

inline void xenos_rov_store_u64(device uint* guest_ram, uint byte_offset, uint2 value,
                                uint endian) {
  const uint word_idx = (byte_offset >> 2u) & kGuestRamDwordMask;
  guest_ram[word_idx] = xenos_rov_swap_u32(value.x, endian);
  guest_ram[(word_idx + 1u) & kGuestRamDwordMask] = xenos_rov_swap_u32(value.y, endian);
}

inline uint2 xenos_rov_load_u64(device const uint* guest_ram, uint byte_offset, uint endian) {
  const uint word_idx = (byte_offset >> 2u) & kGuestRamDwordMask;
  return uint2(xenos_rov_swap_u32(guest_ram[word_idx], endian),
               xenos_rov_swap_u32(guest_ram[(word_idx + 1u) & kGuestRamDwordMask], endian));
}

inline void xenos_rov_store_u128(device uint* guest_ram, uint byte_offset, uint4 value,
                                 uint endian) {
  const uint word_idx = (byte_offset >> 2u) & kGuestRamDwordMask;
  guest_ram[word_idx] = xenos_rov_swap_u32(value.x, endian);
  guest_ram[(word_idx + 1u) & kGuestRamDwordMask] = xenos_rov_swap_u32(value.y, endian);
  guest_ram[(word_idx + 2u) & kGuestRamDwordMask] = xenos_rov_swap_u32(value.z, endian);
  guest_ram[(word_idx + 3u) & kGuestRamDwordMask] = xenos_rov_swap_u32(value.w, endian);
}

// =============================================================================
// Unified Compute Clear Kernel (10 MiB Raw eDRAM Color + Depth/Stencil Clear)
// =============================================================================

kernel void edram_rov_clear_compute(uint2 gid [[thread_position_in_grid]],
                                    constant EdramRovClearParams& params [[buffer(0)]],
                                    device uint* edram_buf [[buffer(1)]]) {
  if (gid.x >= params.rect_width || gid.y >= params.rect_height) {
    return;
  }
  const uint px = params.rect_x + gid.x;
  const uint py = params.rect_y + gid.y;
  const uint num_samples = xenos_rov_msaa_sample_count(params.msaa_samples);

  if ((params.flags & kClearFlagColor) != 0u && (params.color_write_mask & 0xFu) != 0u) {
    const bool is_64bpp = xenos_rov_is_64bpp_rt(params.color_format);
    const bool raw_words = (params.flags & kClearFlagRawColorWords) != 0u;
    const uint wmask = params.color_write_mask & 0xFu;
    const uint2 packed_full =
        raw_words ? uint2(params.color_raw_lo, params.color_raw_hi)
                  : xenos_rov_pack_rt_color(params.color_format, params.clear_color);

    for (uint s = 0u; s < num_samples; ++s) {
      const uint idx = xenos_rov_sample_word_index(
          params.color_edram_base, params.color_pitch_tiles, px + params.color_subtile_x,
          py + params.color_subtile_y, s, params.msaa_samples, is_64bpp, false);
      if (wmask == 0xFu) {
        edram_buf[idx] = packed_full.x;
        if (is_64bpp) {
          edram_buf[idx + 1u] = packed_full.y;
        }
      } else {
        const uint cur_lo = edram_buf[idx];
        const uint cur_hi = is_64bpp ? edram_buf[idx + 1u] : 0u;
        float4 dst = xenos_rov_unpack_rt_color(params.color_format, cur_lo, cur_hi);
        const float4 src =
            raw_words ? xenos_rov_unpack_rt_color(params.color_format, packed_full.x, packed_full.y)
                      : params.clear_color;
        dst.r = ((wmask & 1u) != 0u) ? src.r : dst.r;
        dst.g = ((wmask & 2u) != 0u) ? src.g : dst.g;
        dst.b = ((wmask & 4u) != 0u) ? src.b : dst.b;
        dst.a = ((wmask & 8u) != 0u) ? src.a : dst.a;
        const uint2 merged = xenos_rov_pack_rt_color(params.color_format, dst);
        edram_buf[idx] = merged.x;
        if (is_64bpp) {
          edram_buf[idx + 1u] = merged.y;
        }
      }
    }
  }

  const bool clear_d = (params.flags & kClearFlagDepth) != 0u;
  const bool clear_s = (params.flags & kClearFlagStencil) != 0u;
  if (clear_d || clear_s) {
    for (uint s = 0u; s < num_samples; ++s) {
      const uint idx = xenos_rov_sample_word_index(
          params.depth_edram_base, params.depth_pitch_tiles, px + params.depth_subtile_x,
          py + params.depth_subtile_y, s, params.msaa_samples, false, true);
      if (clear_d && clear_s) {
        edram_buf[idx] = params.depth_raw_word;
      } else {
        const uint cur = edram_buf[idx];
        const uint out_d = clear_d ? (params.depth_raw_word & 0xFFFFFF00u) : (cur & 0xFFFFFF00u);
        const uint out_s = clear_s ? (params.depth_raw_word & 0x000000FFu) : (cur & 0x000000FFu);
        edram_buf[idx] = out_d | out_s;
      }
    }
  }
}

// =============================================================================
// Unified Compute Color Resolve Kernel (10 MiB Raw eDRAM -> Zero-Copy Guest RAM)
// =============================================================================

inline float4 xenos_rov_resolve_read_sample(device const uint* edram_buf,
                                            constant EdramRovColorResolveParams& params, uint px,
                                            uint py, uint sample_idx, bool is_64bpp) {
  const uint idx = xenos_rov_sample_word_index(
      params.edram_base, params.edram_pitch_tiles, px + params.subtile_offset_x,
      py + params.subtile_offset_y, sample_idx, params.msaa_samples, is_64bpp, false);
  const uint lo = edram_buf[idx];
  const uint hi = is_64bpp ? edram_buf[idx + 1u] : 0u;
  return xenos_rov_unpack_rt_color(params.src_rt_format, lo, hi);
}

inline uint xenos_rov_pack_uint(float v, uint max_val) {
  const float f = isnan(v) ? 0.0f : clamp(v, 0.0f, float(max_val));
  return uint(rint(f));
}

inline uint xenos_rov_pack_sint(float v, int min_val, int max_val, uint mask) {
  const float f = isnan(v) ? 0.0f : clamp(v, float(min_val), float(max_val));
  return uint(int(rint(f))) & mask;
}

inline uint xenos_rov_pack_channel(float v, uint umax, int smin, int smax, uint mask,
                                   bool is_signed, bool is_integer) {
  if (is_integer) {
    return is_signed ? xenos_rov_pack_sint(v, smin, smax, mask) : xenos_rov_pack_uint(v, umax);
  }
  return is_signed ? xenos_rov_pack_snorm(v, smax, mask) : xenos_rov_pack_unorm(v, umax);
}

inline void xenos_rov_store_resolved_color(float4 color, uint dest_x, uint dest_y,
                                           constant EdramRovColorResolveParams& params,
                                           device uint* guest_ram) {
  const bool tiled = (params.flags & kResolveFlagDestTiled) != 0u;
  const bool swap_rb = (params.flags & kResolveFlagDestSwapRB) != 0u;
  const bool src_pwl = (params.flags & kResolveFlagSrcPwlGamma) != 0u;
  const bool dst_pwl = (params.flags & kResolveFlagDstPwlGamma) != 0u;
  const bool is_signed = (params.flags & kResolveFlagSignedDest) != 0u;
  const bool is_expand32 = (params.flags & kResolveFlagEdramExpand32) != 0u;
  const bool is_integer = (params.flags & kResolveFlagIntegerDest) != 0u;

  float4 c = color;
  // Note: kRtFmt8_8_8_8_Gamma already unpacked PWL -> linear in xenos_rov_unpack_rt_color.
  if (src_pwl && params.src_rt_format != kRtFmt8_8_8_8_Gamma) {
    c = xenos_rov_pwl_to_linear(c);
  }
  if (params.exp_bias != 0) {
    c = ldexp(c, int4(params.exp_bias));
  }
  // S6-GPU-01: *_As16 formats are not implicitly PWL-encoded unless dst_pwl or kFmt8_8_8_8_Gamma.
  if (dst_pwl || params.dest_format == kFmt8_8_8_8_Gamma) {
    c = xenos_rov_linear_to_pwl(c);
  }
  if (swap_rb) {
    c = float4(c.b, c.g, c.r, c.a);
  }

  const uint log2_bpp = xenos_rov_color_format_log2_bpp(params.dest_format);
  const uint byte_off =
      params.dest_base_bytes +
      xenos_rov_surface_byte_offset(dest_x, dest_y, params.dest_pitch_pixels, log2_bpp, tiled);

  switch (params.dest_format) {
    case kFmt8:
    case kFmt8_A:
    case kFmt8_B: {
      const float ch = (params.dest_format == kFmt8_A) ? c.a : c.r;
      const uchar b =
          uchar(xenos_rov_pack_channel(ch, 255u, -128, 127, 0xFFu, is_signed, is_integer));
      xenos_rov_store_u8(guest_ram, byte_off, b, params.endian);
      break;
    }
    case kFmt8_8: {
      const uint r = xenos_rov_pack_channel(c.r, 255u, -128, 127, 0xFFu, is_signed, is_integer);
      const uint g = xenos_rov_pack_channel(c.g, 255u, -128, 127, 0xFFu, is_signed, is_integer);
      xenos_rov_store_u16(guest_ram, byte_off, ushort(r | (g << 8u)), params.endian);
      break;
    }
    case kFmt5_6_5: {
      const uint r = xenos_rov_pack_unorm(c.r, 31u);
      const uint g = xenos_rov_pack_unorm(c.g, 63u);
      const uint b = xenos_rov_pack_unorm(c.b, 31u);
      xenos_rov_store_u16(guest_ram, byte_off, ushort(r | (g << 5u) | (b << 11u)), params.endian);
      break;
    }
    case kFmt6_5_5: {
      const uint r = xenos_rov_pack_unorm(c.r, 63u);
      const uint g = xenos_rov_pack_unorm(c.g, 31u);
      const uint b = xenos_rov_pack_unorm(c.b, 31u);
      xenos_rov_store_u16(guest_ram, byte_off, ushort(r | (g << 6u) | (b << 11u)), params.endian);
      break;
    }
    case kFmt1_5_5_5: {
      const uint r = xenos_rov_pack_unorm(c.r, 31u);
      const uint g = xenos_rov_pack_unorm(c.g, 31u);
      const uint b = xenos_rov_pack_unorm(c.b, 31u);
      const uint a = xenos_rov_pack_unorm(c.a, 1u);
      xenos_rov_store_u16(guest_ram, byte_off, ushort(r | (g << 5u) | (b << 10u) | (a << 15u)),
                          params.endian);
      break;
    }
    case kFmt4_4_4_4: {
      const uint r = xenos_rov_pack_unorm(c.r, 15u);
      const uint g = xenos_rov_pack_unorm(c.g, 15u);
      const uint b = xenos_rov_pack_unorm(c.b, 15u);
      const uint a = xenos_rov_pack_unorm(c.a, 15u);
      xenos_rov_store_u16(guest_ram, byte_off, ushort(r | (g << 4u) | (b << 8u) | (a << 12u)),
                          params.endian);
      break;
    }
    case kFmt16:
    case kFmt16_Expand: {
      const bool exp32 = !is_integer && (params.dest_format == kFmt16_Expand || is_expand32);
      const ushort h = exp32 ? xenos_rov_float_to_expand16(c.r)
                             : ushort(xenos_rov_pack_channel(c.r, 65535u, -32768, 32767, 0xFFFFu,
                                                             is_signed, is_integer));
      xenos_rov_store_u16(guest_ram, byte_off, h, params.endian);
      break;
    }
    case kFmt16_Float: {
      xenos_rov_store_u16(guest_ram, byte_off, as_type<ushort>(half(c.r)), params.endian);
      break;
    }
    case kFmt2_10_10_10_Float: {
      const uint r = xenos_rov_float32_to_7e3(c.r, true);
      const uint g = xenos_rov_float32_to_7e3(c.g, true);
      const uint b = xenos_rov_float32_to_7e3(c.b, true);
      const uint a = xenos_rov_pack_unorm(c.a, 3u);
      xenos_rov_store_u32(guest_ram, byte_off, r | (g << 10u) | (b << 20u) | (a << 30u),
                          params.endian);
      break;
    }
    case kFmt2_10_10_10:
    case kFmt2_10_10_10_As16: {
      const uint r = xenos_rov_pack_channel(c.r, 1023u, -512, 511, 0x3FFu, is_signed, is_integer);
      const uint g = xenos_rov_pack_channel(c.g, 1023u, -512, 511, 0x3FFu, is_signed, is_integer);
      const uint b = xenos_rov_pack_channel(c.b, 1023u, -512, 511, 0x3FFu, is_signed, is_integer);
      const uint a = xenos_rov_pack_channel(c.a, 3u, -2, 1, 0x3u, is_signed, is_integer);
      xenos_rov_store_u32(guest_ram, byte_off, r | (g << 10u) | (b << 20u) | (a << 30u),
                          params.endian);
      break;
    }
    case kFmt10_11_11: {
      const uint r = xenos_rov_pack_channel(c.r, 2047u, -1024, 1023, 0x7FFu, is_signed, is_integer);
      const uint g = xenos_rov_pack_channel(c.g, 2047u, -1024, 1023, 0x7FFu, is_signed, is_integer);
      const uint b = xenos_rov_pack_channel(c.b, 1023u, -512, 511, 0x3FFu, is_signed, is_integer);
      xenos_rov_store_u32(guest_ram, byte_off, r | (g << 11u) | (b << 22u), params.endian);
      break;
    }
    case kFmt11_11_10: {
      const uint r = xenos_rov_pack_channel(c.r, 1023u, -512, 511, 0x3FFu, is_signed, is_integer);
      const uint g = xenos_rov_pack_channel(c.g, 2047u, -1024, 1023, 0x7FFu, is_signed, is_integer);
      const uint b = xenos_rov_pack_channel(c.b, 2047u, -1024, 1023, 0x7FFu, is_signed, is_integer);
      xenos_rov_store_u32(guest_ram, byte_off, r | (g << 10u) | (b << 21u), params.endian);
      break;
    }
    case kFmt16_16:
    case kFmt16_16_Expand: {
      const bool exp32 = !is_integer && (params.dest_format == kFmt16_16_Expand || is_expand32);
      const uint r = exp32 ? uint(xenos_rov_float_to_expand16(c.r))
                           : xenos_rov_pack_channel(c.r, 65535u, -32768, 32767, 0xFFFFu, is_signed,
                                                    is_integer);
      const uint g = exp32 ? uint(xenos_rov_float_to_expand16(c.g))
                           : xenos_rov_pack_channel(c.g, 65535u, -32768, 32767, 0xFFFFu, is_signed,
                                                    is_integer);
      xenos_rov_store_u32(guest_ram, byte_off, r | (g << 16u), params.endian);
      break;
    }
    case kFmt16_16_Float: {
      const uint lo = uint(as_type<ushort>(half(c.r)));
      const uint hi = uint(as_type<ushort>(half(c.g)));
      xenos_rov_store_u32(guest_ram, byte_off, lo | (hi << 16u), params.endian);
      break;
    }
    case kFmt16_16_16_16:
    case kFmt16_16_16_16_Expand: {
      const bool exp32 =
          !is_integer && (params.dest_format == kFmt16_16_16_16_Expand || is_expand32);
      const uint r = exp32 ? uint(xenos_rov_float_to_expand16(c.r))
                           : xenos_rov_pack_channel(c.r, 65535u, -32768, 32767, 0xFFFFu, is_signed,
                                                    is_integer);
      const uint g = exp32 ? uint(xenos_rov_float_to_expand16(c.g))
                           : xenos_rov_pack_channel(c.g, 65535u, -32768, 32767, 0xFFFFu, is_signed,
                                                    is_integer);
      const uint b = exp32 ? uint(xenos_rov_float_to_expand16(c.b))
                           : xenos_rov_pack_channel(c.b, 65535u, -32768, 32767, 0xFFFFu, is_signed,
                                                    is_integer);
      const uint a = exp32 ? uint(xenos_rov_float_to_expand16(c.a))
                           : xenos_rov_pack_channel(c.a, 65535u, -32768, 32767, 0xFFFFu, is_signed,
                                                    is_integer);
      xenos_rov_store_u64(guest_ram, byte_off, uint2(r | (g << 16u), b | (a << 16u)),
                          params.endian);
      break;
    }
    case kFmt16_16_16_16_Float: {
      const uint w0 = uint(as_type<ushort>(half(c.r))) | (uint(as_type<ushort>(half(c.g))) << 16u);
      const uint w1 = uint(as_type<ushort>(half(c.b))) | (uint(as_type<ushort>(half(c.a))) << 16u);
      xenos_rov_store_u64(guest_ram, byte_off, uint2(w0, w1), params.endian);
      break;
    }
    case kFmt32_Float: {
      xenos_rov_store_u32(guest_ram, byte_off, as_type<uint>(c.r), params.endian);
      break;
    }
    case kFmt32_32_Float: {
      xenos_rov_store_u64(guest_ram, byte_off, uint2(as_type<uint>(c.r), as_type<uint>(c.g)),
                          params.endian);
      break;
    }
    case kFmt32_32_32_32_Float: {
      xenos_rov_store_u128(
          guest_ram, byte_off,
          uint4(as_type<uint>(c.r), as_type<uint>(c.g), as_type<uint>(c.b), as_type<uint>(c.a)),
          params.endian);
      break;
    }
    case kFmt8_8_8_8:
    case kFmt8_8_8_8_A:
    case kFmt8_8_8_8_Gamma:
    case kFmt8_8_8_8_As16:
    default: {
      const uint r = xenos_rov_pack_channel(c.r, 255u, -128, 127, 0xFFu, is_signed, is_integer);
      const uint g = xenos_rov_pack_channel(c.g, 255u, -128, 127, 0xFFu, is_signed, is_integer);
      const uint b = xenos_rov_pack_channel(c.b, 255u, -128, 127, 0xFFu, is_signed, is_integer);
      const uint a = xenos_rov_pack_channel(c.a, 255u, -128, 127, 0xFFu, is_signed, is_integer);
      xenos_rov_store_u32(guest_ram, byte_off, r | (g << 8u) | (b << 16u) | (a << 24u),
                          params.endian);
      break;
    }
  }
}

kernel void edram_rov_resolve_color_compute(uint2 gid [[thread_position_in_grid]],
                                            constant EdramRovColorResolveParams& params
                                            [[buffer(0)]],
                                            device uint* edram_buf [[buffer(1)]],
                                            device uint* guest_ram [[buffer(2)]]) {
  if (gid.x >= params.rect_width || gid.y >= params.rect_height) {
    return;
  }
  const uint px = params.rect_x + gid.x;
  const uint py = params.rect_y + gid.y;
  const uint dest_x = params.dest_offset_x + gid.x;
  const uint dest_y = params.dest_offset_y + gid.y;
  const bool is_64bpp = xenos_rov_is_64bpp_rt(params.src_rt_format);
  const uint num_samples = xenos_rov_msaa_sample_count(params.msaa_samples);
  const uint max_s = num_samples - 1u;

  if ((params.flags & kResolveFlagRawCopy) != 0u) {
    const uint s_idx = (params.sample_select <= 3u) ? min(params.sample_select, max_s) : 0u;
    const uint idx = xenos_rov_sample_word_index(
        params.edram_base, params.edram_pitch_tiles, px + params.subtile_offset_x,
        py + params.subtile_offset_y, s_idx, params.msaa_samples, is_64bpp, false);
    const bool tiled = (params.flags & kResolveFlagDestTiled) != 0u;
    const uint log2_bpp = is_64bpp ? 3u : 2u;
    const uint byte_off =
        params.dest_base_bytes +
        xenos_rov_surface_byte_offset(dest_x, dest_y, params.dest_pitch_pixels, log2_bpp, tiled);
    if (is_64bpp) {
      xenos_rov_store_u64(guest_ram, byte_off, uint2(edram_buf[idx], edram_buf[idx + 1u]),
                          params.endian);
    } else {
      xenos_rov_store_u32(guest_ram, byte_off, edram_buf[idx], params.endian);
    }
  } else {
    float4 resolved = float4(0.0f);
    switch (params.sample_select & 7u) {
      case 0u:
      case 1u:
      case 2u:
      case 3u: {
        const uint s_idx = min(params.sample_select & 3u, max_s);
        resolved = xenos_rov_resolve_read_sample(edram_buf, params, px, py, s_idx, is_64bpp);
        break;
      }
      case 4u: {
        const float4 s0 = xenos_rov_resolve_read_sample(edram_buf, params, px, py, 0u, is_64bpp);
        if (num_samples >= 2u) {
          const float4 s1 = xenos_rov_resolve_read_sample(edram_buf, params, px, py, 1u, is_64bpp);
          resolved = 0.5f * (s0 + s1);
        } else {
          resolved = s0;
        }
        break;
      }
      case 5u: {
        if (num_samples >= 4u) {
          const float4 s2 = xenos_rov_resolve_read_sample(edram_buf, params, px, py, 2u, is_64bpp);
          const float4 s3 = xenos_rov_resolve_read_sample(edram_buf, params, px, py, 3u, is_64bpp);
          resolved = 0.5f * (s2 + s3);
        } else if (num_samples >= 2u) {
          const float4 s0 = xenos_rov_resolve_read_sample(edram_buf, params, px, py, 0u, is_64bpp);
          const float4 s1 = xenos_rov_resolve_read_sample(edram_buf, params, px, py, 1u, is_64bpp);
          resolved = 0.5f * (s0 + s1);
        } else {
          resolved = xenos_rov_resolve_read_sample(edram_buf, params, px, py, 0u, is_64bpp);
        }
        break;
      }
      case 6u:
      default: {
        float4 accum = float4(0.0f);
        for (uint s = 0u; s < num_samples; ++s) {
          accum += xenos_rov_resolve_read_sample(edram_buf, params, px, py, s, is_64bpp);
        }
        resolved = accum / float(num_samples);
        break;
      }
    }
    xenos_rov_store_resolved_color(resolved, dest_x, dest_y, params, guest_ram);
  }

  // Optional in-place eDRAM clear after resolve (RB_COPY_CONTROL::color_clear_enable).
  if ((params.flags & kResolveFlagClearEdram) != 0u && (params.clear_write_mask & 0xFu) != 0u) {
    const uint wmask = params.clear_write_mask & 0xFu;
    const uint2 packed_clear = xenos_rov_pack_rt_color(params.src_rt_format, params.clear_color);
    for (uint s = 0u; s < num_samples; ++s) {
      const uint idx = xenos_rov_sample_word_index(
          params.edram_base, params.edram_pitch_tiles, px + params.subtile_offset_x,
          py + params.subtile_offset_y, s, params.msaa_samples, is_64bpp, false);
      if (wmask == 0xFu) {
        edram_buf[idx] = packed_clear.x;
        if (is_64bpp) {
          edram_buf[idx + 1u] = packed_clear.y;
        }
      } else {
        float4 dst = xenos_rov_unpack_rt_color(params.src_rt_format, edram_buf[idx],
                                               is_64bpp ? edram_buf[idx + 1u] : 0u);
        dst.r = ((wmask & 1u) != 0u) ? params.clear_color.r : dst.r;
        dst.g = ((wmask & 2u) != 0u) ? params.clear_color.g : dst.g;
        dst.b = ((wmask & 4u) != 0u) ? params.clear_color.b : dst.b;
        dst.a = ((wmask & 8u) != 0u) ? params.clear_color.a : dst.a;
        const uint2 merged = xenos_rov_pack_rt_color(params.src_rt_format, dst);
        edram_buf[idx] = merged.x;
        if (is_64bpp) {
          edram_buf[idx + 1u] = merged.y;
        }
      }
    }
  }
}

// =============================================================================
// Unified Compute Depth Resolve & Upload (10 MiB Raw eDRAM <-> Zero-Copy Guest RAM)
// =============================================================================

kernel void edram_rov_resolve_depth_compute(uint2 gid [[thread_position_in_grid]],
                                            constant EdramRovDepthTransferParams& params
                                            [[buffer(0)]],
                                            device uint* edram_buf [[buffer(1)]],
                                            device uint* guest_ram [[buffer(2)]]) {
  if (gid.x >= params.rect_width || gid.y >= params.rect_height) {
    return;
  }
  const uint px = params.rect_x + gid.x;
  const uint py = params.rect_y + gid.y;
  const uint num_samples = xenos_rov_msaa_sample_count(params.msaa_samples);
  const uint s_idx =
      (params.sample_select <= 3u) ? min(params.sample_select, num_samples - 1u) : 0u;

  const uint d_idx = xenos_rov_sample_word_index(
      params.edram_base, params.edram_pitch_tiles, px + params.subtile_offset_x,
      py + params.subtile_offset_y, s_idx, params.msaa_samples, false, true);
  uint word = edram_buf[d_idx];
  if ((params.flags & kDepthXferFlagIncludeStencil) == 0u) {
    word &= 0xFFFFFF00u;
  }

  const bool tiled = (params.flags & kDepthXferFlagGuestTiled) != 0u;
  const uint byte_off =
      params.guest_base_bytes + xenos_rov_surface_byte_offset(params.guest_offset_x + gid.x,
                                                              params.guest_offset_y + gid.y,
                                                              params.guest_pitch_pixels, 2u, tiled);
  xenos_rov_store_u32(guest_ram, byte_off, word, params.endian);

  if ((params.flags & kDepthXferFlagClearAfterResolve) != 0u) {
    for (uint s = 0u; s < num_samples; ++s) {
      const uint clr_idx = xenos_rov_sample_word_index(
          params.edram_base, params.edram_pitch_tiles, px + params.subtile_offset_x,
          py + params.subtile_offset_y, s, params.msaa_samples, false, true);
      edram_buf[clr_idx] = params.clear_depth_word;
    }
  }
}

kernel void edram_rov_upload_depth_compute(uint2 gid [[thread_position_in_grid]],
                                           constant EdramRovDepthTransferParams& params
                                           [[buffer(0)]],
                                           device const uint* guest_ram [[buffer(1)]],
                                           device uint* edram_buf [[buffer(2)]]) {
  if (gid.x >= params.rect_width || gid.y >= params.rect_height) {
    return;
  }
  const uint px = params.rect_x + gid.x;
  const uint py = params.rect_y + gid.y;
  const bool tiled = (params.flags & kDepthXferFlagGuestTiled) != 0u;
  const uint byte_off =
      params.guest_base_bytes + xenos_rov_surface_byte_offset(params.guest_offset_x + gid.x,
                                                              params.guest_offset_y + gid.y,
                                                              params.guest_pitch_pixels, 2u, tiled);
  const uint word = xenos_rov_load_u32(guest_ram, byte_off, params.endian);
  const bool include_stencil = (params.flags & kDepthXferFlagIncludeStencil) != 0u;

  const uint num_samples = xenos_rov_msaa_sample_count(params.msaa_samples);
  const bool all_samples = (params.flags & kDepthXferFlagAllMsaaSamples) != 0u;
  const uint start_s = all_samples ? 0u : min(params.sample_select & 3u, num_samples - 1u);
  const uint end_s = all_samples ? num_samples : (start_s + 1u);

  for (uint s = start_s; s < end_s; ++s) {
    const uint d_idx = xenos_rov_sample_word_index(
        params.edram_base, params.edram_pitch_tiles, px + params.subtile_offset_x,
        py + params.subtile_offset_y, s, params.msaa_samples, false, true);
    if (include_stencil) {
      edram_buf[d_idx] = word;
    } else {
      edram_buf[d_idx] = (word & 0xFFFFFF00u) | (edram_buf[d_idx] & 0x000000FFu);
    }
  }
}

// =============================================================================
// Unified Compute Color Upload Kernel (Zero-Copy Guest RAM -> 10 MiB Raw eDRAM)
// =============================================================================

inline float4 xenos_rov_load_guest_color(device const uint* guest_ram,
                                         constant EdramRovColorUploadParams& params,
                                         uint byte_off) {
  const bool is_signed = (params.flags & kUploadFlagSignedSrc) != 0u;
  switch (params.src_format) {
    case kFmt8:
    case kFmt8_A:
    case kFmt8_B: {
      const uint b = uint(xenos_rov_load_u8(guest_ram, byte_off, params.endian));
      const float v = is_signed ? xenos_rov_unpack_snorm(b, 8u, 127.0f) : (float(b) / 255.0f);
      return (params.src_format == kFmt8_A) ? float4(0.0f, 0.0f, 0.0f, v)
                                            : float4(v, 0.0f, 0.0f, 1.0f);
    }
    case kFmt16: {
      const uint h = uint(xenos_rov_load_u16(guest_ram, byte_off, params.endian));
      const float r =
          is_signed ? xenos_rov_unpack_snorm(h, 16u, 32767.0f) : (float(h) * (1.0f / 65535.0f));
      return float4(r, 0.0f, 0.0f, 1.0f);
    }
    case kFmt16_Expand: {
      const ushort h = xenos_rov_load_u16(guest_ram, byte_off, params.endian);
      return float4(xenos_rov_expand16_to_float(h), 0.0f, 0.0f, 1.0f);
    }
    case kFmt16_Float: {
      const ushort h = xenos_rov_load_u16(guest_ram, byte_off, params.endian);
      return float4(float(as_type<half>(h)), 0.0f, 0.0f, 1.0f);
    }
    case kFmt16_16: {
      const uint w = xenos_rov_load_u32(guest_ram, byte_off, params.endian);
      const uint lo = w & 0xFFFFu;
      const uint hi = w >> 16u;
      const float r =
          is_signed ? xenos_rov_unpack_snorm(lo, 16u, 32767.0f) : (float(lo) * (1.0f / 65535.0f));
      const float g =
          is_signed ? xenos_rov_unpack_snorm(hi, 16u, 32767.0f) : (float(hi) * (1.0f / 65535.0f));
      return float4(r, g, 0.0f, 1.0f);
    }
    case kFmt16_16_Expand: {
      const uint w = xenos_rov_load_u32(guest_ram, byte_off, params.endian);
      return float4(xenos_rov_expand16_to_float(ushort(w & 0xFFFFu)),
                    xenos_rov_expand16_to_float(ushort(w >> 16u)), 0.0f, 1.0f);
    }
    case kFmt16_16_Float: {
      const uint w = xenos_rov_load_u32(guest_ram, byte_off, params.endian);
      return float4(float(as_type<half>(ushort(w & 0xFFFFu))),
                    float(as_type<half>(ushort(w >> 16u))), 0.0f, 1.0f);
    }
    case kFmt16_16_16_16: {
      const uint2 q = xenos_rov_load_u64(guest_ram, byte_off, params.endian);
      const uint c0 = q.x & 0xFFFFu;
      const uint c1 = q.x >> 16u;
      const uint c2 = q.y & 0xFFFFu;
      const uint c3 = q.y >> 16u;
      if (is_signed) {
        return float4(
            xenos_rov_unpack_snorm(c0, 16u, 32767.0f), xenos_rov_unpack_snorm(c1, 16u, 32767.0f),
            xenos_rov_unpack_snorm(c2, 16u, 32767.0f), xenos_rov_unpack_snorm(c3, 16u, 32767.0f));
      }
      return float4(float(c0), float(c1), float(c2), float(c3)) * (1.0f / 65535.0f);
    }
    case kFmt16_16_16_16_Expand: {
      const uint2 q = xenos_rov_load_u64(guest_ram, byte_off, params.endian);
      return float4(xenos_rov_expand16_to_float(ushort(q.x & 0xFFFFu)),
                    xenos_rov_expand16_to_float(ushort(q.x >> 16u)),
                    xenos_rov_expand16_to_float(ushort(q.y & 0xFFFFu)),
                    xenos_rov_expand16_to_float(ushort(q.y >> 16u)));
    }
    case kFmt16_16_16_16_Float: {
      const uint2 q = xenos_rov_load_u64(guest_ram, byte_off, params.endian);
      return float4(
          float(as_type<half>(ushort(q.x & 0xFFFFu))), float(as_type<half>(ushort(q.x >> 16u))),
          float(as_type<half>(ushort(q.y & 0xFFFFu))), float(as_type<half>(ushort(q.y >> 16u))));
    }
    case kFmt2_10_10_10_Float: {
      const uint w = xenos_rov_load_u32(guest_ram, byte_off, params.endian);
      return float4(xenos_rov_7e3_to_float32((w >> 0u) & 0x3FFu),
                    xenos_rov_7e3_to_float32((w >> 10u) & 0x3FFu),
                    xenos_rov_7e3_to_float32((w >> 20u) & 0x3FFu),
                    float((w >> 30u) & 0x3u) * (1.0f / 3.0f));
    }
    case kFmt2_10_10_10: {
      const uint w = xenos_rov_load_u32(guest_ram, byte_off, params.endian);
      return float4(float((w >> 0u) & 0x3FFu) * (1.0f / 1023.0f),
                    float((w >> 10u) & 0x3FFu) * (1.0f / 1023.0f),
                    float((w >> 20u) & 0x3FFu) * (1.0f / 1023.0f),
                    float((w >> 30u) & 0x3u) * (1.0f / 3.0f));
    }
    case kFmt32_Float: {
      return float4(as_type<float>(xenos_rov_load_u32(guest_ram, byte_off, params.endian)), 0.0f,
                    0.0f, 1.0f);
    }
    case kFmt32_32_Float: {
      const uint2 q = xenos_rov_load_u64(guest_ram, byte_off, params.endian);
      return float4(as_type<float>(q.x), as_type<float>(q.y), 0.0f, 1.0f);
    }
    case kFmt8_8_8_8_Gamma: {
      const uint w = xenos_rov_load_u32(guest_ram, byte_off, params.endian);
      const float4 g = float4(float((w >> 0u) & 0xFFu), float((w >> 8u) & 0xFFu),
                              float((w >> 16u) & 0xFFu), float((w >> 24u) & 0xFFu)) *
                       (1.0f / 255.0f);
      return xenos_rov_pwl_to_linear(g);
    }
    case kFmt8_8_8_8:
    case kFmt8_8_8_8_A:
    default: {
      const uint w = xenos_rov_load_u32(guest_ram, byte_off, params.endian);
      if (is_signed) {
        return float4(xenos_rov_unpack_snorm((w >> 0u) & 0xFFu, 8u, 127.0f),
                      xenos_rov_unpack_snorm((w >> 8u) & 0xFFu, 8u, 127.0f),
                      xenos_rov_unpack_snorm((w >> 16u) & 0xFFu, 8u, 127.0f),
                      xenos_rov_unpack_snorm((w >> 24u) & 0xFFu, 8u, 127.0f));
      }
      return float4(float((w >> 0u) & 0xFFu), float((w >> 8u) & 0xFFu), float((w >> 16u) & 0xFFu),
                    float((w >> 24u) & 0xFFu)) *
             (1.0f / 255.0f);
    }
  }
}

kernel void edram_rov_upload_color_compute(uint2 gid [[thread_position_in_grid]],
                                           constant EdramRovColorUploadParams& params [[buffer(0)]],
                                           device const uint* guest_ram [[buffer(1)]],
                                           device uint* edram_buf [[buffer(2)]]) {
  if (gid.x >= params.rect_width || gid.y >= params.rect_height) {
    return;
  }
  const uint px = params.rect_x + gid.x;
  const uint py = params.rect_y + gid.y;
  const bool is_64bpp = xenos_rov_is_64bpp_rt(params.dst_rt_format);
  const bool tiled = (params.flags & kUploadFlagGuestTiled) != 0u;
  const bool raw_copy = (params.flags & kUploadFlagRawCopy) != 0u;

  uint2 packed = uint2(0u);
  if (raw_copy) {
    const uint log2_bpp = is_64bpp ? 3u : 2u;
    const uint byte_off =
        params.guest_base_bytes +
        xenos_rov_surface_byte_offset(params.guest_offset_x + gid.x, params.guest_offset_y + gid.y,
                                      params.guest_pitch_pixels, log2_bpp, tiled);
    packed = is_64bpp ? xenos_rov_load_u64(guest_ram, byte_off, params.endian)
                      : uint2(xenos_rov_load_u32(guest_ram, byte_off, params.endian), 0u);
  } else {
    const uint log2_bpp = xenos_rov_color_format_log2_bpp(params.src_format);
    const uint byte_off =
        params.guest_base_bytes +
        xenos_rov_surface_byte_offset(params.guest_offset_x + gid.x, params.guest_offset_y + gid.y,
                                      params.guest_pitch_pixels, log2_bpp, tiled);
    float4 c = xenos_rov_load_guest_color(guest_ram, params, byte_off);
    if ((params.flags & kUploadFlagSwapRB) != 0u) {
      c = float4(c.b, c.g, c.r, c.a);
    }
    packed = xenos_rov_pack_rt_color(params.dst_rt_format, c);
  }

  const uint num_samples = xenos_rov_msaa_sample_count(params.msaa_samples);
  const bool all_samples = (params.flags & kUploadFlagAllMsaaSamples) != 0u;
  const uint start_s = all_samples ? 0u : min(params.sample_index, num_samples - 1u);
  const uint end_s = all_samples ? num_samples : (start_s + 1u);

  for (uint s = start_s; s < end_s; ++s) {
    const uint idx = xenos_rov_sample_word_index(
        params.edram_base, params.edram_pitch_tiles, px + params.subtile_offset_x,
        py + params.subtile_offset_y, s, params.msaa_samples, is_64bpp, false);
    edram_buf[idx] = packed.x;
    if (is_64bpp) {
      edram_buf[idx + 1u] = packed.y;
    }
  }
}
