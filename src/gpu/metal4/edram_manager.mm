// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/edram_manager.h"

#include "edram/edram_resolve_types.h"
#include "metal4_internal.h"
#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/texture_cache.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <unordered_map>
#include <vector>

namespace xello::gpu::metal4 {

namespace {

constexpr std::uint32_t k_min_edram_dim = 1U;
constexpr std::uint32_t k_max_edram_dim = 4096U;
constexpr std::uint32_t k_depth_staging_pitch_align = 64U;
constexpr std::uint32_t k_color_staging_row_align = 256U;
constexpr std::size_t k_edram_staging_trim_threshold_bytes = 32ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t k_edram_staging_idle_frames = 120ULL;

// Xenos R500 PA_SU Setup Unit measures depth slope on its 1/16-pixel subpixel grid.
constexpr float k_xenos_poly_offset_slope_scale = 1.0F / 16.0F;
// Constant offset scale mapping Xenos normalized offset units onto Metal Depth32Float_Stencil8:
//   D24S8  (24-bit fixed UNORM)              -> 2^24 (16,777,216)
//   D24FS8 (20e4 float depth, forward-Z)     -> 2^23 ( 8,388,608)
//   D24FS8 (20e4 float depth, reversed-Z): Metal scales Depth32Float depthBias by 2^(exp(z)-23),
//     shrinking far reversed-Z (z ~ 0.001..0.05) offsets by 32x..1024x relative to Xenos's linear
//     offset. For pure constant offsets (slope_scale == 0), pre-scaling by 2^10 (1024x -> 2^33)
//     and clamping to `finite_offset` yields exact constant bias across [2^-10, 1.0] with zero
//     near-Z over-bias. When slope_scale != 0, clamp stays 0 so grazing-angle slope bias is never
//     clipped, using a bounded 2^6 (64x -> 2^29) compensation factor.
constexpr float k_d24s8_depth_bias_scale = 16777216.0F;
constexpr float k_d24fs8_depth_bias_scale = 8388608.0F;
constexpr float k_d24fs8_reversed_z_const_comp = 1024.0F;
constexpr float k_d24fs8_reversed_z_sloped_comp = 64.0F;
constexpr float k_max_safe_depth_bias = 1.0e30F;

struct alignas(16) EdramTierSyncParams {
  std::uint32_t edram_base = 0U;
  std::uint32_t edram_pitch_tiles = 1U;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;

  std::uint32_t msaa_samples = 0U;  // 0=1x, 1=2x, 2=4x
  std::uint32_t format = 0U;        // ColorRenderTargetFormat or DepthRenderTargetFormat
  std::uint32_t mtl_pixel_format_kind = 0U;
  std::uint32_t buffer_pitch_pixels = 0U;

  std::uint32_t y_offset = 0U;  // Starting surface pixel row for partial tile-band sync
  std::uint32_t pad0 = 0U;
  std::uint32_t pad1 = 0U;
  std::uint32_t pad2 = 0U;
};
static_assert(sizeof(EdramTierSyncParams) == 48U, "EdramTierSyncParams MSL layout mismatch");

struct alignas(16) EdramTierSyncCombinedMsaaParams {
  EdramTierSyncParams color{};
  EdramTierSyncParams depth{};
};
static_assert(sizeof(EdramTierSyncCombinedMsaaParams) == 96U,
              "EdramTierSyncCombinedMsaaParams MSL layout mismatch");

struct alignas(16) EdramDepthRectClearParams {
  float clear_depth = 1.0F;
  std::uint32_t clear_stencil = 0U;
  std::uint32_t pad0 = 0U;
  std::uint32_t pad1 = 0U;
};
static_assert(sizeof(EdramDepthRectClearParams) == 16U,
              "EdramDepthRectClearParams MSL layout mismatch");

// Inline MSL 4.1 Tier-A <-> Tier-B 10 MiB raw eDRAM synchronization kernels (compiled lazily
// via EdramManager's MTL4Compiler using MakeMsl41CompileOptions()).
constexpr const char* k_edram_tier_sync_msl = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint kSyncEdramTileCount = 2048u;
constant uint kSyncEdramTileWidthSamples = 80u;
constant uint kSyncEdramTileWords = 1280u;
constant uint kSyncEdramDepthColumnSwap = 40u;

constant uint kSyncRtFmt8_8_8_8 = 0u;
constant uint kSyncRtFmt8_8_8_8_Gamma = 1u;
constant uint kSyncRtFmt2_10_10_10 = 2u;
constant uint kSyncRtFmt2_10_10_10_Float = 3u;
constant uint kSyncRtFmt16_16 = 4u;
constant uint kSyncRtFmt16_16_16_16 = 5u;
constant uint kSyncRtFmt16_16_Float = 6u;
constant uint kSyncRtFmt16_16_16_16_Float = 7u;
constant uint kSyncRtFmt2_10_10_10_As16 = 10u;
constant uint kSyncRtFmt2_10_10_10_Float_As16 = 12u;
constant uint kSyncRtFmt32_Float = 14u;
constant uint kSyncRtFmt32_32_Float = 15u;

struct alignas(16) EdramTierSyncParams {
  uint edram_base;
  uint edram_pitch_tiles;
  uint width;
  uint height;

  uint msaa_samples;
  uint format;
  uint mtl_pixel_format_kind;
  uint buffer_pitch_pixels;

  uint y_offset;
  uint pad0;
  uint pad1;
  uint pad2;
};

struct alignas(16) EdramTierSyncCombinedMsaaParams {
  EdramTierSyncParams color;
  EdramTierSyncParams depth;
};

inline bool sync_is_64bpp_rt(uint rt_format) {
  return rt_format == kSyncRtFmt16_16_16_16 || rt_format == kSyncRtFmt16_16_16_16_Float ||
         rt_format == kSyncRtFmt32_32_Float;
}

inline uint sync_msaa_count(uint msaa) {
  if (msaa == 2u) {
    return 4u;
  }
  if (msaa == 1u) {
    return 2u;
  }
  return 1u;
}

inline uint sync_sample_word_index(uint edram_base, uint pitch_tiles, uint px, uint py,
                                   uint sample_idx, uint msaa, bool is_64bpp, bool is_depth) {
  const uint w_shift = 2u - ((msaa == 2u) ? 1u : 0u) - (is_64bpp ? 1u : 0u);
  const uint tile_w = 20u << w_shift;
  const uint tile_x = (px / 20u) >> w_shift;
  const uint local_px = px - tile_x * tile_w;

  const uint h_shift = (msaa == 0u) ? 4u : 3u;
  const uint tile_y = py >> h_shift;
  const uint local_py = py & ((1u << h_shift) - 1u);

  const uint tile_idx = (edram_base + tile_y * pitch_tiles + tile_x) & (kSyncEdramTileCount - 1u);

  const uint msaa_x_scale = (msaa == 2u) ? 2u : 1u;
  const uint msaa_y_scale = (msaa == 0u) ? 1u : 2u;
  const uint sub_x = (msaa == 2u) ? ((sample_idx >> 1u) & 1u) : 0u;
  const uint sub_y = (msaa == 0u) ? 0u : (sample_idx & 1u);

  const uint sx = (local_px * msaa_x_scale + sub_x) * (is_64bpp ? 2u : 1u);
  const uint sy = local_py * msaa_y_scale + sub_y;
  const uint final_sx = is_depth
                            ? ((sx < kSyncEdramDepthColumnSwap) ? (sx + kSyncEdramDepthColumnSwap)
                                                                : (sx - kSyncEdramDepthColumnSwap))
                            : sx;
  return tile_idx * kSyncEdramTileWords + sy * kSyncEdramTileWidthSamples + final_sx;
}

inline uint sync_float32_to_7e3(float x) {
  const float c = clamp(select(0.0f, x, x > 0.0f), 0.0f, 31.875f);
  const uint bits = as_type<uint>(c);
  const uint sub_res = uint(rint(c * 512.0f));
  const uint shifted = bits - 0x3E000000u;
  const uint norm_res = min((shifted + 0x7FFFu + ((shifted >> 16u) & 1u)) >> 16u, 0x3FFu);
  return select(norm_res, sub_res, bits < 0x3E800000u);
}

inline float sync_7e3_to_float32(uint bits10) {
  const uint clamped = bits10 & 0x3FFu;
  const uint e = clamped >> 7u;
  const uint m = clamped & 0x7Fu;
  const float sub_val = float(m) * (1.0f / 512.0f);
  const float norm_val = as_type<float>(((e + 124u) << 23u) | (m << 16u));
  return select(norm_val, sub_val, e == 0u);
}

inline uint sync_float32_to_20e4(float x) {
  const float c = clamp(select(0.0f, x, x > 0.0f), 0.0f, as_type<float>(0x3FFFFFF8u));
  const uint bits = as_type<uint>(c);
  const uint sub_res = uint(trunc(c * as_type<float>(0x50800000u)));
  const uint norm_res = (bits - 0x38000000u) >> 3u;
  return select(norm_res, sub_res, bits < 0x38800000u);
}

inline float sync_20e4_to_float32(uint bits24) {
  const uint d24 = bits24 & 0xFFFFFFu;
  const float sub_val = float(d24) * as_type<float>(0x2E800000u);
  const float norm_val = as_type<float>((d24 + 0x07000000u) << 3u);
  return select(norm_val, sub_val, d24 < 0x100000u);
}

inline uint sync_pack_unorm(float v, uint max_val) {
  const float c = clamp(select(0.0f, v, v > 0.0f), 0.0f, 1.0f);
  return uint(rint(c * float(max_val)));
}

inline uint sync_pack_unorm24(float v) {
  const float c = clamp(select(0.0f, v, v > 0.0f), 0.0f, 1.0f);
  return min(uint(rint(c * 16777215.0f)), 0xFFFFFFu);
}

inline uint sync_pack_expand16(float v) {
  if (isnan(v)) {
    return 0u;
  }
  const int s = int(rint(clamp(v, -32.0f, 32.0f) * (32767.0f / 32.0f)));
  return uint(s) & 0xFFFFu;
}

inline float sync_unpack_expand16(uint raw16) {
  const int s = as_type<int>(raw16 << 16u) >> 16;
  return (s <= -32767) ? -32.0f : (float(s) * (32.0f / 32767.0f));
}

inline uint2 sync_pack_color_words(float4 c, uint rt_format) {
  // Tier-A stores k_8_8_8_8_GAMMA already PWL-encoded in RGBA16Float (matching raw eDRAM bytes),
  // so Tier-A <-> Tier-B sync packs/unpacks 8-bit UNORM directly without double-applying PWL.
  if (rt_format == kSyncRtFmt8_8_8_8 || rt_format == kSyncRtFmt8_8_8_8_Gamma) {
    const uint w = sync_pack_unorm(c.r, 255u) | (sync_pack_unorm(c.g, 255u) << 8u) |
                   (sync_pack_unorm(c.b, 255u) << 16u) | (sync_pack_unorm(c.a, 255u) << 24u);
    return uint2(w, 0u);
  }
  if (rt_format == kSyncRtFmt2_10_10_10 || rt_format == kSyncRtFmt2_10_10_10_As16) {
    const uint w = sync_pack_unorm(c.r, 1023u) | (sync_pack_unorm(c.g, 1023u) << 10u) |
                   (sync_pack_unorm(c.b, 1023u) << 20u) | (sync_pack_unorm(c.a, 3u) << 30u);
    return uint2(w, 0u);
  }
  if (rt_format == kSyncRtFmt2_10_10_10_Float || rt_format == kSyncRtFmt2_10_10_10_Float_As16) {
    const uint w = sync_float32_to_7e3(c.r) | (sync_float32_to_7e3(c.g) << 10u) |
                   (sync_float32_to_7e3(c.b) << 20u) | (sync_pack_unorm(c.a, 3u) << 30u);
    return uint2(w, 0u);
  }
  if (rt_format == kSyncRtFmt16_16) {
    const uint w = sync_pack_expand16(c.r) | (sync_pack_expand16(c.g) << 16u);
    return uint2(w, 0u);
  }
  if (rt_format == kSyncRtFmt16_16_16_16) {
    const uint lo = sync_pack_expand16(c.r) | (sync_pack_expand16(c.g) << 16u);
    const uint hi = sync_pack_expand16(c.b) | (sync_pack_expand16(c.a) << 16u);
    return uint2(lo, hi);
  }
  if (rt_format == kSyncRtFmt16_16_Float) {
    const uint w = uint(as_type<ushort>(half(c.r))) | (uint(as_type<ushort>(half(c.g))) << 16u);
    return uint2(w, 0u);
  }
  if (rt_format == kSyncRtFmt16_16_16_16_Float) {
    const uint lo = uint(as_type<ushort>(half(c.r))) | (uint(as_type<ushort>(half(c.g))) << 16u);
    const uint hi = uint(as_type<ushort>(half(c.b))) | (uint(as_type<ushort>(half(c.a))) << 16u);
    return uint2(lo, hi);
  }
  if (rt_format == kSyncRtFmt32_Float) {
    return uint2(as_type<uint>(c.r), 0u);
  }
  if (rt_format == kSyncRtFmt32_32_Float) {
    return uint2(as_type<uint>(c.r), as_type<uint>(c.g));
  }
  const uint w = sync_pack_unorm(c.r, 255u) | (sync_pack_unorm(c.g, 255u) << 8u) |
                 (sync_pack_unorm(c.b, 255u) << 16u) | (sync_pack_unorm(c.a, 255u) << 24u);
  return uint2(w, 0u);
}

inline float4 sync_unpack_color_words(uint2 words, uint rt_format) {
  const uint lo = words.x;
  const uint hi = words.y;
  if (rt_format == kSyncRtFmt8_8_8_8 || rt_format == kSyncRtFmt8_8_8_8_Gamma) {
    return float4(float(lo & 0xFFu), float((lo >> 8u) & 0xFFu), float((lo >> 16u) & 0xFFu),
                  float((lo >> 24u) & 0xFFu)) * (1.0f / 255.0f);
  }
  if (rt_format == kSyncRtFmt2_10_10_10 || rt_format == kSyncRtFmt2_10_10_10_As16) {
    return float4(float(lo & 0x3FFu) / 1023.0f, float((lo >> 10u) & 0x3FFu) / 1023.0f,
                  float((lo >> 20u) & 0x3FFu) / 1023.0f, float((lo >> 30u) & 3u) / 3.0f);
  }
  if (rt_format == kSyncRtFmt2_10_10_10_Float || rt_format == kSyncRtFmt2_10_10_10_Float_As16) {
    return float4(sync_7e3_to_float32(lo & 0x3FFu), sync_7e3_to_float32((lo >> 10u) & 0x3FFu),
                  sync_7e3_to_float32((lo >> 20u) & 0x3FFu), float((lo >> 30u) & 3u) / 3.0f);
  }
  if (rt_format == kSyncRtFmt16_16) {
    return float4(sync_unpack_expand16(lo & 0xFFFFu), sync_unpack_expand16(lo >> 16u), 0.0f, 1.0f);
  }
  if (rt_format == kSyncRtFmt16_16_16_16) {
    return float4(sync_unpack_expand16(lo & 0xFFFFu), sync_unpack_expand16(lo >> 16u),
                  sync_unpack_expand16(hi & 0xFFFFu), sync_unpack_expand16(hi >> 16u));
  }
  if (rt_format == kSyncRtFmt16_16_Float) {
    return float4(float(as_type<half>(ushort(lo & 0xFFFFu))),
                  float(as_type<half>(ushort(lo >> 16u))), 0.0f, 1.0f);
  }
  if (rt_format == kSyncRtFmt16_16_16_16_Float) {
    return float4(float(as_type<half>(ushort(lo & 0xFFFFu))),
                  float(as_type<half>(ushort(lo >> 16u))),
                  float(as_type<half>(ushort(hi & 0xFFFFu))),
                  float(as_type<half>(ushort(hi >> 16u))));
  }
  if (rt_format == kSyncRtFmt32_Float) {
    return float4(as_type<float>(lo), 0.0f, 0.0f, 1.0f);
  }
  if (rt_format == kSyncRtFmt32_32_Float) {
    return float4(as_type<float>(lo), as_type<float>(hi), 0.0f, 1.0f);
  }
  return float4(float(lo & 0xFFu), float((lo >> 8u) & 0xFFu), float((lo >> 16u) & 0xFFu),
                float((lo >> 24u) & 0xFFu)) * (1.0f / 255.0f);
}

kernel void edram_sync_tier_a_color_1x_to_rov(constant EdramTierSyncParams& params [[buffer(0)]],
                                              device uint* raw_edram [[buffer(1)]],
                                              texture2d<float, access::read> src_tex [[texture(0)]],
                                              uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  const uint py = params.y_offset + gid.y;
  const bool is_64bpp = sync_is_64bpp_rt(params.format);
  const float4 c = src_tex.read(uint2(gid.x, py));
  const uint2 words = sync_pack_color_words(c, params.format);
  const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, gid.x,
                                          py, 0u, params.msaa_samples, is_64bpp, false);
  raw_edram[idx] = words.x;
  if (is_64bpp) {
    raw_edram[idx + 1u] = words.y;
  }
}

kernel void edram_sync_tier_a_color_msaa_to_rov(
    constant EdramTierSyncParams& params [[buffer(0)]], device uint* raw_edram [[buffer(1)]],
    texture2d_ms<float, access::read> src_tex [[texture(0)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  const uint py = params.y_offset + gid.y;
  const bool is_64bpp = sync_is_64bpp_rt(params.format);
  const uint sc = sync_msaa_count(params.msaa_samples);
  for (uint s = 0u; s < sc; ++s) {
    const float4 c = src_tex.read(uint2(gid.x, py), s);
    const uint2 words = sync_pack_color_words(c, params.format);
    const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, gid.x,
                                            py, s, params.msaa_samples, is_64bpp, false);
    raw_edram[idx] = words.x;
    if (is_64bpp) {
      raw_edram[idx + 1u] = words.y;
    }
  }
}

kernel void edram_sync_tier_a_depth_buf_to_rov(constant EdramTierSyncParams& params [[buffer(0)]],
                                               device const float* depth_buf [[buffer(1)]],
                                               device const uchar* stencil_buf [[buffer(2)]],
                                               device uint* raw_edram [[buffer(3)]],
                                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  const uint py = params.y_offset + gid.y;
  const uint buf_idx = gid.y * params.buffer_pitch_pixels + gid.x;
  const float z = depth_buf[buf_idx];
  const uint st = uint(stencil_buf[buf_idx]);
  const uint d24 = (params.format == 1u) ? sync_float32_to_20e4(z) : sync_pack_unorm24(z);
  const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, gid.x,
                                          py, 0u, 0u, false, true);
  raw_edram[idx] = (d24 << 8u) | (st & 0xFFu);
}

kernel void edram_sync_tier_a_depth_msaa_to_rov(
    constant EdramTierSyncParams& params [[buffer(0)]], device uint* raw_edram [[buffer(1)]],
    texture2d_ms<float, access::read> depth_tex [[texture(0)]],
    texture2d_ms<uint, access::read> stencil_tex [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  const uint py = params.y_offset + gid.y;
  const uint sc = sync_msaa_count(params.msaa_samples);
  for (uint s = 0u; s < sc; ++s) {
    const float z = depth_tex.read(uint2(gid.x, py), s).x;
    const uint st = stencil_tex.read(uint2(gid.x, py), s).x & 0xFFu;
    const uint d24 = (params.format == 1u) ? sync_float32_to_20e4(z) : sync_pack_unorm24(z);
    const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, gid.x,
                                            py, s, params.msaa_samples, false, true);
    raw_edram[idx] = (d24 << 8u) | st;
  }
}

kernel void edram_sync_rov_to_tier_a_color_buf(constant EdramTierSyncParams& params [[buffer(0)]],
                                               device const uint* raw_edram [[buffer(1)]],
                                               device uint* dst_words [[buffer(2)]],
                                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  const uint py = params.y_offset + gid.y;
  const bool is_64bpp = sync_is_64bpp_rt(params.format);
  const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, gid.x,
                                          py, 0u, params.msaa_samples, is_64bpp, false);
  const uint2 raw_words = uint2(raw_edram[idx], is_64bpp ? raw_edram[idx + 1u] : 0u);
  const float4 c = sync_unpack_color_words(raw_words, params.format);

  const uint px_idx = gid.y * params.buffer_pitch_pixels + gid.x;
  const uint kind = params.mtl_pixel_format_kind;
  if (kind == 0u) {
    dst_words[px_idx] = sync_pack_unorm(c.r, 255u) | (sync_pack_unorm(c.g, 255u) << 8u) |
                        (sync_pack_unorm(c.b, 255u) << 16u) | (sync_pack_unorm(c.a, 255u) << 24u);
  } else if (kind == 1u) {
    dst_words[px_idx] = sync_pack_unorm(c.r, 1023u) | (sync_pack_unorm(c.g, 1023u) << 10u) |
                        (sync_pack_unorm(c.b, 1023u) << 20u) | (sync_pack_unorm(c.a, 3u) << 30u);
  } else if (kind == 2u) {
    const uint base = px_idx * 2u;
    dst_words[base] = uint(as_type<ushort>(half(c.r))) | (uint(as_type<ushort>(half(c.g))) << 16u);
    dst_words[base + 1u] =
        uint(as_type<ushort>(half(c.b))) | (uint(as_type<ushort>(half(c.a))) << 16u);
  } else if (kind == 3u) {
    dst_words[px_idx] =
        uint(as_type<ushort>(half(c.r))) | (uint(as_type<ushort>(half(c.g))) << 16u);
  } else if (kind == 4u) {
    dst_words[px_idx] = as_type<uint>(c.r);
  } else {
    const uint base = px_idx * 2u;
    dst_words[base] = as_type<uint>(c.r);
    dst_words[base + 1u] = as_type<uint>(c.g);
  }
}

kernel void edram_sync_rov_to_tier_a_depth_buf(constant EdramTierSyncParams& params [[buffer(0)]],
                                               device const uint* raw_edram [[buffer(1)]],
                                               device float* depth_buf [[buffer(2)]],
                                               device uchar* stencil_buf [[buffer(3)]],
                                               uint2 gid [[thread_position_in_grid]]) {
  if (gid.x >= params.width || gid.y >= params.height) {
    return;
  }
  const uint py = params.y_offset + gid.y;
  const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, gid.x,
                                          py, 0u, params.msaa_samples, false, true);
  const uint word = raw_edram[idx];
  const float z =
      (params.format == 1u) ? sync_20e4_to_float32(word >> 8u) : (float(word >> 8u) / 16777215.0f);
  const uint buf_idx = gid.y * params.buffer_pitch_pixels + gid.x;
  depth_buf[buf_idx] = z;
  stencil_buf[buf_idx] = uchar(word & 0xFFu);
}

struct SyncMsaaUnpackStage {
  float4 position [[position]];
};

vertex SyncMsaaUnpackStage edram_sync_rov_to_tier_a_msaa_vs(uint vid [[vertex_id]]) {
  const float2 pos_lut[3] = {float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f)};
  SyncMsaaUnpackStage out;
  out.position = float4(pos_lut[min(vid, 2u)], 0.0f, 1.0f);
  return out;
}

fragment float4 edram_sync_rov_to_tier_a_color_msaa_fs(
    SyncMsaaUnpackStage in [[stage_in]], uint sample_id [[sample_id]],
    constant EdramTierSyncParams& params [[buffer(0)]],
    device const uint* raw_edram [[buffer(1)]]) {
  const uint2 px = uint2(in.position.xy);
  if (px.x >= params.width || px.y < params.y_offset ||
      px.y >= (params.y_offset + params.height)) {
    discard_fragment();
    return float4(0.0f);
  }
  const bool is_64bpp = sync_is_64bpp_rt(params.format);
  const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, px.x, px.y,
                                          sample_id, params.msaa_samples, is_64bpp, false);
  const uint2 raw_words = uint2(raw_edram[idx], is_64bpp ? raw_edram[idx + 1u] : 0u);
  return sync_unpack_color_words(raw_words, params.format);
}

struct SyncMsaaDepthOut {
  float depth [[depth(any)]];
  uint stencil [[stencil]];
};

fragment SyncMsaaDepthOut edram_sync_rov_to_tier_a_depth_msaa_fs(
    SyncMsaaUnpackStage in [[stage_in]], uint sample_id [[sample_id]],
    constant EdramTierSyncParams& params [[buffer(0)]],
    device const uint* raw_edram [[buffer(1)]]) {
  const uint2 px = uint2(in.position.xy);
  SyncMsaaDepthOut out;
  out.depth = 0.0f;
  out.stencil = 0u;
  if (px.x >= params.width || px.y < params.y_offset ||
      px.y >= (params.y_offset + params.height)) {
    discard_fragment();
    return out;
  }
  const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, px.x, px.y,
                                          sample_id, params.msaa_samples, false, true);
  const uint word = raw_edram[idx];
  out.depth = (params.format == 1u) ? sync_20e4_to_float32(word >> 8u)
                                    : (float(word >> 8u) / 16777215.0f);
  out.stencil = word & 0xFFu;
  return out;
}

struct SyncMsaaColorDepthOut {
  float4 color0 [[color(0)]];
  float depth [[depth(any)]];
  uint stencil [[stencil]];
};

fragment SyncMsaaColorDepthOut edram_sync_rov_to_tier_a_color_depth_msaa_fs(
    SyncMsaaUnpackStage in [[stage_in]], uint sample_id [[sample_id]],
    constant EdramTierSyncCombinedMsaaParams& params [[buffer(0)]],
    device const uint* raw_edram [[buffer(1)]]) {
  const uint2 px = uint2(in.position.xy);
  SyncMsaaColorDepthOut out;
  out.color0 = float4(0.0f);
  out.depth = 0.0f;
  out.stencil = 0u;
  if (px.x >= params.color.width || px.y < params.color.y_offset ||
      px.y >= (params.color.y_offset + params.color.height)) {
    discard_fragment();
    return out;
  }
  const bool is_64bpp = sync_is_64bpp_rt(params.color.format);
  const uint c_idx = sync_sample_word_index(params.color.edram_base, params.color.edram_pitch_tiles,
                                            px.x, px.y, sample_id, params.color.msaa_samples,
                                            is_64bpp, false);
  const uint2 raw_words = uint2(raw_edram[c_idx], is_64bpp ? raw_edram[c_idx + 1u] : 0u);
  out.color0 = sync_unpack_color_words(raw_words, params.color.format);

  const uint d_idx = sync_sample_word_index(params.depth.edram_base, params.depth.edram_pitch_tiles,
                                            px.x, px.y, sample_id, params.depth.msaa_samples,
                                            false, true);
  const uint d_word = raw_edram[d_idx];
  out.depth = (params.depth.format == 1u) ? sync_20e4_to_float32(d_word >> 8u)
                                          : (float(d_word >> 8u) / 16777215.0f);
  out.stencil = d_word & 0xFFu;
  return out;
}

struct EdramDepthRectClearParams {
  float clear_depth;
  uint clear_stencil;
  uint pad0;
  uint pad1;
};

fragment SyncMsaaDepthOut edram_clear_depth_rect_fs(
    constant EdramDepthRectClearParams& params [[buffer(0)]]) {
  SyncMsaaDepthOut out;
  out.depth = params.clear_depth;
  out.stencil = params.clear_stencil & 0xFFu;
  return out;
}
)MSL";

[[nodiscard]] std::uint32_t MtlColorFormatKind(MTLPixelFormat fmt,
                                               std::uint32_t* out_bpp) noexcept {
  switch (fmt) {
    case MTLPixelFormatRGBA8Unorm:
      *out_bpp = 4U;
      return 0U;
    case MTLPixelFormatRGB10A2Unorm:
      *out_bpp = 4U;
      return 1U;
    case MTLPixelFormatRGBA16Float:
      *out_bpp = 8U;
      return 2U;
    case MTLPixelFormatRG16Float:
      *out_bpp = 4U;
      return 3U;
    case MTLPixelFormatR32Float:
      *out_bpp = 4U;
      return 4U;
    case MTLPixelFormatRG32Float:
      *out_bpp = 8U;
      return 5U;
    default:
      *out_bpp = 4U;
      return 0U;
  }
}

struct LiveTierASurfaceRecord {
  id<MTLTexture> texture = nil;
  id<MTLTexture> stencil_view = nil;
  std::uint32_t edram_base = 0U;
  std::uint32_t tile_count = 0U;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  std::uint32_t pitch_pixels = 0U;
  MsaaSamples msaa_samples = MsaaSamples::k1X;
  bool is_depth = false;
  bool cleared_before_load = false;
  ColorRenderTargetFormat color_format = ColorRenderTargetFormat::k_8_8_8_8;
  DepthRenderTargetFormat depth_format = DepthRenderTargetFormat::kD24S8;
};

[[nodiscard]] bool SurfaceContainedInTileSet(
    const LiveTierASurfaceRecord& rec,
    const std::array<std::uint64_t, edram_tile_count / 64U>& target_bits) noexcept {
  if (rec.texture == nil || rec.tile_count == 0U) {
    return true;
  }
  const std::uint32_t n = std::min(rec.tile_count, edram_tile_count);
  for (std::uint32_t i = 0U; i < n; ++i) {
    const std::uint32_t tile = (rec.edram_base + i) & (edram_tile_count - 1U);
    if ((target_bits[tile >> 6U] & (1ULL << (tile & 63U))) == 0ULL) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool SurfaceOverlapsTileSet(
    const LiveTierASurfaceRecord& rec,
    const std::array<std::uint64_t, edram_tile_count / 64U>& target_bits) noexcept {
  if (rec.texture == nil || rec.tile_count == 0U) {
    return false;
  }
  const std::uint32_t n = std::min(rec.tile_count, edram_tile_count);
  for (std::uint32_t i = 0U; i < n; ++i) {
    const std::uint32_t tile = (rec.edram_base + i) & (edram_tile_count - 1U);
    if ((target_bits[tile >> 6U] & (1ULL << (tile & 63U))) != 0ULL) {
      return true;
    }
  }
  return false;
}

struct SyncRowRange {
  std::uint32_t y_begin = 0U;
  std::uint32_t y_count = 0U;
};

[[nodiscard]] SyncRowRange ComputeSyncRowRange(std::uint32_t edram_base, std::uint32_t pitch_tiles,
                                               std::uint32_t surface_height_px, MsaaSamples msaa,
                                               std::uint32_t sync_tile_begin,
                                               std::uint32_t sync_tile_end) noexcept {
  if (surface_height_px == 0U || pitch_tiles == 0U) {
    return {};
  }
  if (sync_tile_begin >= sync_tile_end || sync_tile_end > edram_tile_count) {
    return SyncRowRange{.y_begin = 0U, .y_count = surface_height_px};
  }
  const std::uint32_t tile_h_px = (msaa == MsaaSamples::k1X) ? 16U : 8U;
  const std::uint32_t height_tiles =
      std::max<std::uint32_t>(1U, (surface_height_px + tile_h_px - 1U) / tile_h_px);
  const std::uint32_t surf_base = edram_base & (edram_tile_count - 1U);
  const std::uint32_t surf_tiles = pitch_tiles * height_tiles;
  if ((surf_base + surf_tiles) > edram_tile_count) {
    return SyncRowRange{.y_begin = 0U, .y_count = surface_height_px};
  }
  const std::uint32_t surf_end = surf_base + surf_tiles;
  const std::uint32_t ov_begin = std::max(surf_base, sync_tile_begin);
  const std::uint32_t ov_end = std::min(surf_end, sync_tile_end);
  if (ov_begin >= ov_end) {
    return {};
  }
  const std::uint32_t first_tile_row = (ov_begin - surf_base) / pitch_tiles;
  const std::uint32_t last_tile_row = (ov_end - 1U - surf_base) / pitch_tiles;
  const std::uint32_t y_begin = std::min(first_tile_row * tile_h_px, surface_height_px);
  const std::uint32_t y_end = std::min((last_tile_row + 1U) * tile_h_px, surface_height_px);
  if (y_begin >= y_end) {
    return {};
  }
  return SyncRowRange{.y_begin = y_begin, .y_count = y_end - y_begin};
}

[[nodiscard]] bool SurfaceHasResidentTierTiles(const EdramTileTracker& tracker,
                                               const EdramSurfaceDesc& surf,
                                               EdramTier tier) noexcept {
  if (!surf.active || surf.cleared_before_load) {
    return false;
  }
  const std::uint32_t n = std::min(surf.TileCount(), edram_tile_count);
  for (std::uint32_t i = 0U; i < n; ++i) {
    const std::uint32_t tile = (surf.edram_base + i) & (edram_tile_count - 1U);
    const TileOwnership& cur = tracker.tile(tile);
    if (cur.role != TileRole::kFree && cur.resident_tier == tier) {
      return true;
    }
  }
  return false;
}

struct SurfaceCacheKey {
  std::uint32_t edram_base = 0U;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  std::uint8_t sample_count = 1U;
  std::uint16_t pixel_format = 0U;
  bool is_depth = false;
  bool memoryless = false;

  [[nodiscard]] constexpr bool operator==(const SurfaceCacheKey&) const noexcept = default;
};

struct SurfaceCacheKeyHash {
  [[nodiscard]] std::size_t operator()(const SurfaceCacheKey& k) const noexcept {
    std::size_t h = std::hash<std::uint32_t>{}(k.edram_base);
    h ^= (static_cast<std::size_t>(k.width) << 16U) | static_cast<std::size_t>(k.height);
    const std::uint32_t meta = static_cast<std::uint32_t>(k.pixel_format) |
                               (static_cast<std::uint32_t>(k.sample_count) << 16U) |
                               (k.is_depth ? (1U << 24U) : 0U) | (k.memoryless ? (1U << 25U) : 0U);
    h ^= std::hash<std::uint32_t>{}(meta) + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
    return h;
  }
};

struct TilePsoKey {
  std::uint8_t rt_index = 0U;
  std::uint8_t sample_count = 1U;
  std::array<std::uint16_t, 4U> color_formats{};

  [[nodiscard]] constexpr bool operator==(const TilePsoKey&) const noexcept = default;
};

struct TilePsoKeyHash {
  [[nodiscard]] std::size_t operator()(const TilePsoKey& k) const noexcept {
    std::uint64_t packed = static_cast<std::uint64_t>(k.rt_index) |
                           (static_cast<std::uint64_t>(k.sample_count) << 8U) |
                           (static_cast<std::uint64_t>(k.color_formats[0]) << 16U) |
                           (static_cast<std::uint64_t>(k.color_formats[1]) << 32U) |
                           (static_cast<std::uint64_t>(k.color_formats[2]) << 48U);
    packed ^= std::hash<std::uint16_t>{}(k.color_formats[3]) + 0x9E3779B97F4A7C15ULL;
    return std::hash<std::uint64_t>{}(packed);
  }
};

struct CachedEdramSurface {
  id<MTLTexture> texture = nil;
  id<MTLTexture> stencil_view = nil;  // X32_Stencil8 view for MSAA depth compute reads
  std::uint64_t allocated_bytes = 0U;
  std::uint64_t last_used_seq = 0U;
  std::uint64_t last_used_fence = 0U;
  bool memoryless = false;
  bool is_depth = false;
  bool initialized = false;
};

[[nodiscard]] NSString* TileResolveEntryNameForRt(std::uint32_t rt_index) noexcept {
  switch (rt_index) {
    case 0U:
      return @"edram_tile_resolve_color";
    case 1U:
      return @"edram_tile_resolve_color_rt1";
    case 2U:
      return @"edram_tile_resolve_color_rt2";
    case 3U:
      return @"edram_tile_resolve_color_rt3";
    default:
      return @"edram_tile_resolve_color";
  }
}

[[nodiscard]] std::uint32_t ColorFormatBytesPerPixel(ColorFormat fmt) noexcept {
  switch (fmt) {
    case ColorFormat::k_8:
    case ColorFormat::k_8_A:
    case ColorFormat::k_8_B:
      return 1U;
    case ColorFormat::k_1_5_5_5:
    case ColorFormat::k_5_6_5:
    case ColorFormat::k_6_5_5:
    case ColorFormat::k_8_8:
    case ColorFormat::k_4_4_4_4:
    case ColorFormat::k_16:
    case ColorFormat::k_16_EXPAND:
    case ColorFormat::k_16_FLOAT:
      return 2U;
    case ColorFormat::k_16_16_16_16:
    case ColorFormat::k_16_16_16_16_EXPAND:
    case ColorFormat::k_16_16_16_16_FLOAT:
    case ColorFormat::k_32_32_FLOAT:
      return 8U;
    case ColorFormat::k_32_32_32_32_FLOAT:
      return 16U;
    default:
      return 4U;
  }
}

}  // namespace

TierADepthBiasParams ComputeTierADepthBias(const RegisterFile& regs) noexcept {
  TierADepthBiasParams out{};
  const PaSuScModeCntl su = regs.pa_su_sc_mode_cntl();
  const DepthRenderTargetFormat depth_fmt = regs.rb_depth_info().depth_format();
  out.depth_format = depth_fmt;

  const bool front_ena = su.poly_offset_front_enable();
  const bool back_ena = su.poly_offset_back_enable();
  if (!front_ena && !back_ena) {
    return out;
  }

  const bool cull_front = su.cull_front();
  const bool cull_back = su.cull_back();
  if (cull_front && cull_back) {
    return out;
  }

  bool use_back = false;
  if (cull_front) {
    if (!back_ena) {
      return out;
    }
    use_back = true;
  } else if (cull_back) {
    if (!front_ena) {
      return out;
    }
    use_back = false;
  } else {
    // CullMode::kNone: prefer front parameters when front offset is enabled; fall back to back.
    use_back = (!front_ena && back_ena);
  }

  const float raw_scale = regs.ReadFloat(use_back ? k_reg_pa_su_poly_offset_back_scale
                                                  : k_reg_pa_su_poly_offset_front_scale);
  const float raw_offset = regs.ReadFloat(use_back ? k_reg_pa_su_poly_offset_back_offset
                                                   : k_reg_pa_su_poly_offset_front_offset);

  const float finite_scale = std::isfinite(raw_scale) ? raw_scale : 0.0F;
  const float finite_offset = std::isfinite(raw_offset) ? raw_offset : 0.0F;

  const RbDepthControl dc = regs.rb_depth_control();
  const CompareFunction z_func = dc.z_func();
  const ViewportState vp = regs.GetViewport();
  const bool reversed_z = (dc.z_enable() && (z_func == CompareFunction::kGreater ||
                                             z_func == CompareFunction::kGreaterEqual)) ||
                          (std::isfinite(vp.z_scale) && vp.z_scale < 0.0F);

  out.enabled = true;
  out.using_back_face = use_back;
  out.reversed_z = reversed_z;
  out.slope_scale = finite_scale * k_xenos_poly_offset_slope_scale;

  if (depth_fmt == DepthRenderTargetFormat::kD24FS8 && reversed_z && finite_offset != 0.0F) {
    const float comp =
        (finite_scale == 0.0F) ? k_d24fs8_reversed_z_const_comp : k_d24fs8_reversed_z_sloped_comp;
    const float scaled = finite_offset * (k_d24fs8_depth_bias_scale * comp);
    out.depth_bias =
        std::isfinite(scaled)
            ? std::clamp(scaled, -k_max_safe_depth_bias, k_max_safe_depth_bias)
            : ((finite_offset > 0.0F) ? k_max_safe_depth_bias : -k_max_safe_depth_bias);
    out.clamp = (finite_scale == 0.0F) ? finite_offset : 0.0F;
  } else {
    const float offset_scale = (depth_fmt == DepthRenderTargetFormat::kD24FS8)
                                   ? k_d24fs8_depth_bias_scale
                                   : k_d24s8_depth_bias_scale;
    out.depth_bias = finite_offset * offset_scale;
    out.clamp = 0.0F;
  }
  return out;
}

struct EdramManager::Impl {
  bool initialized = false;
  EdramManagerConfig config{};
  Metal4Context* context = nullptr;
  xello::memory::Memory* memory = nullptr;
  EdramRovEngine* rov_engine = nullptr;
  Metal4BarrierTracker* barrier_tracker = nullptr;
  TextureCache* texture_cache = nullptr;

  EdramTierPolicy own_tier_policy{};
  EdramActivePassInfo active_pass{};
  EdramPassDesc active_pass_desc{};
  EdramManagerStats stats{};

  id<MTL4Compiler> compiler = nil;
  id<MTLLibrary> resolve_library = nil;
  id<MTLComputePipelineState> depth_resolve_1x_pso = nil;
  id<MTLComputePipelineState> depth_resolve_msaa_pso = nil;
  id<MTLComputePipelineState> depth_resolve_buf_pso = nil;
  id<MTLComputePipelineState> depth_upload_pso = nil;

  // Lazily compiled Tier-A <-> Tier-B 10 MiB raw eDRAM synchronization compute & MSAA unpack PSOs.
  id<MTLLibrary> tier_sync_library = nil;
  id<MTLComputePipelineState> sync_tier_a_color_1x_to_rov_pso = nil;
  id<MTLComputePipelineState> sync_tier_a_color_msaa_to_rov_pso = nil;
  id<MTLComputePipelineState> sync_tier_a_depth_buf_to_rov_pso = nil;
  id<MTLComputePipelineState> sync_tier_a_depth_msaa_to_rov_pso = nil;
  id<MTLComputePipelineState> sync_rov_to_tier_a_color_buf_pso = nil;
  id<MTLComputePipelineState> sync_rov_to_tier_a_depth_buf_pso = nil;
  std::unordered_map<std::uint32_t, id<MTLRenderPipelineState>> sync_rov_to_tier_a_color_msaa_psos;
  std::unordered_map<std::uint32_t, id<MTLRenderPipelineState>>
      sync_rov_to_tier_a_color_depth_msaa_psos;
  std::array<id<MTLRenderPipelineState>, 2U> sync_rov_to_tier_a_depth_msaa_psos{};
  std::array<id<MTLRenderPipelineState>, 3U> depth_rect_clear_psos{};
  id<MTLDepthStencilState> sync_msaa_depth_write_dss = nil;
  std::array<MTL4RenderPassDescriptor*, 2U> msaa_unpack_rp_descs{};
  std::array<MTL4RenderPassDescriptor*, 3U> depth_rect_clear_rp_descs{};

  std::unordered_map<TilePsoKey, id<MTLRenderPipelineState>, TilePsoKeyHash> tile_psos;
  std::unordered_map<SurfaceCacheKey, CachedEdramSurface, SurfaceCacheKeyHash> surface_cache;
  std::vector<LiveTierASurfaceRecord> live_tier_a_surfaces;
  std::vector<LiveTierASurfaceRecord> sync_scratch;
  std::vector<SyncRowRange> sync_row_ranges;
  std::vector<LiveTierASurfaceRecord> retained_tier_a_surfaces;
  // Exact per-tile Tier-A backing MTLTexture pointer identity (never dereferenced; cleared on
  // Tier-B claim, ClearSurface/ClearTiles, ResetTileTracker, eviction, and Shutdown). Ensures
  // partial-row UnpackRovToTierASurfaces only preserves rows still owned by the exact same texture.
  std::array<const void*, edram_tile_count> tile_tier_a_owner{};
  std::uint64_t use_seq = 0U;

  // Pre-allocated per-MSAA-count MTL4RenderPassDescriptors (0=1x, 1=2x, 2=4x; zero steady-state
  // Obj-C allocs, and avoids macOS 27 setSamplePositions:nullptr count:0 failing to clear custom
  // MSAA sample positions when transitioning 4x -> 1x).
  std::array<MTL4RenderPassDescriptor*, 3U> render_pass_descs{};
  MTL4RenderPassDescriptor* render_pass_desc = nil;
  std::array<id<MTLTexture>, 4U> active_color_textures{};
  std::array<id<MTLTexture>, 4U> active_resolve_textures{};
  std::array<MTLPixelFormat, 4U> active_color_pixel_formats = {
      MTLPixelFormatInvalid,
      MTLPixelFormatInvalid,
      MTLPixelFormatInvalid,
      MTLPixelFormatInvalid,
  };
  id<MTLTexture> active_depth_texture = nil;
  id<MTLTexture> active_depth_stencil_view = nil;

  // Reusable staging buffers for unified compute depth resolve/upload & Tier-B->Tier-A color
  // unpack (zero steady-state per-transfer allocation).
  id<MTLBuffer> depth_staging_buf = nil;
  id<MTLBuffer> stencil_staging_buf = nil;
  std::size_t depth_staging_pixels = 0U;
  std::size_t depth_staging_bytes = 0U;
  std::uint64_t depth_staging_last_used_fence = 0U;
  std::uint64_t depth_staging_last_used_frame = 0U;
  id<MTLBuffer> color_staging_buf = nil;
  std::size_t color_staging_bytes = 0U;
  std::uint64_t color_staging_last_used_fence = 0U;
  std::uint64_t color_staging_last_used_frame = 0U;

  [[nodiscard]] std::uint64_t CurrentContextFrame() const noexcept {
    return (context != nullptr && context->impl() != nullptr)
               ? context->impl()->stat_frames_begun.load(std::memory_order_relaxed)
               : 0U;
  }

  [[nodiscard]] EdramTierPolicy& ActiveTierPolicy() noexcept {
    return (rov_engine != nullptr) ? rov_engine->tier_policy() : own_tier_policy;
  }

  [[nodiscard]] const EdramTierPolicy& ActiveTierPolicy() const noexcept {
    return (rov_engine != nullptr) ? rov_engine->tier_policy() : own_tier_policy;
  }

  void RecordLiveTierASurface(LiveTierASurfaceRecord rec) {
    if (rec.texture == nil || rec.tile_count == 0U) {
      return;
    }
    if (!rec.cleared_before_load) {
      for (const auto& existing : live_tier_a_surfaces) {
        if (existing.texture == rec.texture && existing.edram_base == rec.edram_base &&
            existing.is_depth == rec.is_depth && existing.msaa_samples == rec.msaa_samples &&
            existing.pitch_pixels == rec.pitch_pixels) {
          rec.width = std::max(rec.width, existing.width);
          rec.height = std::max(rec.height, existing.height);
          rec.tile_count = std::max(rec.tile_count, existing.tile_count);
          break;
        }
      }
    }
    // Maintain strict chronological (oldest-to-newest) ordering so MaterializeTierASurfacesToRov
    // replays newer Tier-A surfaces over older overlapping ones, and prune any prior record
    // completely superseded by rec (e.g., an older depth surface at the same base).
    std::array<std::uint64_t, edram_tile_count / 64U> rec_bits{};
    const std::uint32_t n = std::min(rec.tile_count, edram_tile_count);
    for (std::uint32_t i = 0U; i < n; ++i) {
      const std::uint32_t tile = (rec.edram_base + i) & (edram_tile_count - 1U);
      rec_bits[tile >> 6U] |= (1ULL << (tile & 63U));
    }
    std::erase_if(live_tier_a_surfaces, [&](const LiveTierASurfaceRecord& existing) noexcept {
      return (existing.edram_base == rec.edram_base && existing.is_depth == rec.is_depth) ||
             SurfaceContainedInTileSet(existing, rec_bits);
    });
    live_tier_a_surfaces.push_back(rec);
  }

  void ClearLiveTierASurfacesInRange(std::uint32_t tile_begin, std::uint32_t tile_count) noexcept {
    if (tile_count == 0U || live_tier_a_surfaces.empty()) {
      return;
    }
    if (tile_count >= edram_tile_count) {
      live_tier_a_surfaces.clear();
      return;
    }
    std::array<std::uint64_t, edram_tile_count / 64U> cleared_bits{};
    for (std::uint32_t i = 0U; i < tile_count; ++i) {
      const std::uint32_t tile = (tile_begin + i) & (edram_tile_count - 1U);
      cleared_bits[tile >> 6U] |= (1ULL << (tile & 63U));
    }
    std::erase_if(live_tier_a_surfaces, [&](const LiveTierASurfaceRecord& rec) noexcept {
      return SurfaceOverlapsTileSet(rec, cleared_bits);
    });
  }

  void SetTileTierAOwner(std::uint32_t tile_begin, std::uint32_t tile_count,
                         const void* owner) noexcept {
    if (tile_count == 0U) {
      return;
    }
    if (tile_count >= edram_tile_count) {
      tile_tier_a_owner.fill(owner);
      return;
    }
    for (std::uint32_t i = 0U; i < tile_count; ++i) {
      const std::uint32_t tile = (tile_begin + i) & (edram_tile_count - 1U);
      tile_tier_a_owner[tile] = owner;
    }
  }

  void InvalidateTileTierAOwnerForTexture(const void* owner) noexcept {
    if (owner == nullptr) {
      return;
    }
    for (const void*& slot : tile_tier_a_owner) {
      if (slot == owner) {
        slot = nullptr;
      }
    }
  }

  bool EnsureColorStagingBuffer(std::size_t bytes) {
    color_staging_last_used_frame = CurrentContextFrame();
    if (bytes <= color_staging_bytes && color_staging_buf != nil) {
      return true;
    }
    @autoreleasepool {
      id<MTLDevice> device = context->impl()->device;
      if (color_staging_buf != nil) {
        context->impl()->RetireAllocation(color_staging_buf, color_staging_last_used_fence);
        color_staging_buf = nil;
        color_staging_last_used_fence = 0U;
      }
      const std::size_t alloc_bytes = std::max<std::size_t>(bytes, 256ULL * 1024ULL);
      const MTLResourceOptions opts =
          MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
      color_staging_buf = [device newBufferWithLength:alloc_bytes options:opts];
      if (color_staging_buf == nil) {
        color_staging_bytes = 0U;
        UpdateMemoryStats();
        return false;
      }
      color_staging_buf.label = @"Xello-eDRAM-TierSyncColorStaging";
      context->impl()->AddResidentAllocation(color_staging_buf);
      color_staging_bytes = std::max<std::size_t>(
          alloc_bytes, static_cast<std::size_t>(color_staging_buf.allocatedSize));
      UpdateMemoryStats();
      return true;
    }
  }

  id<MTLComputePipelineState> BuildComputePsoFromLibrary(id<MTLLibrary> lib, NSString* fn_name,
                                                         NSString* label) {
    if (lib == nil || compiler == nil) {
      return nil;
    }
    MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
    fn_desc.library = lib;
    fn_desc.name = fn_name;

    MTL4ComputePipelineDescriptor* desc = [[MTL4ComputePipelineDescriptor alloc] init];
    desc.computeFunctionDescriptor = fn_desc;
    desc.label = label;

    NSError* err = nil;
    id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
    if (pso == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu, "EdramManager: compute PSO '{}' failed: {}",
                      [fn_name UTF8String],
                      (err != nil&& err.localizedDescription != nil)
                          ? [err.localizedDescription UTF8String]
                          : "unknown");
      return nil;
    }
    ++stats.compute_pso_compilations;
    return pso;
  }

  bool EnsureTierSyncPipelines() {
    if (tier_sync_library != nil && sync_tier_a_color_1x_to_rov_pso != nil &&
        sync_tier_a_color_msaa_to_rov_pso != nil && sync_tier_a_depth_buf_to_rov_pso != nil &&
        sync_tier_a_depth_msaa_to_rov_pso != nil && sync_rov_to_tier_a_color_buf_pso != nil &&
        sync_rov_to_tier_a_depth_buf_pso != nil) {
      return true;
    }
    if (compiler == nil) {
      return false;
    }
    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:k_edram_tier_sync_msl];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = @"Xello-EdramTierSync";
      NSError* err = nil;
      tier_sync_library = [compiler newLibraryWithDescriptor:lib_desc error:&err];
      if (tier_sync_library == nil) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "EdramManager: failed to compile Tier-A<->Tier-B sync library: {}",
                        (err != nil && err.localizedDescription != nil)
                            ? [err.localizedDescription UTF8String]
                            : "unknown");
        return false;
      }

      sync_tier_a_color_1x_to_rov_pso = BuildComputePsoFromLibrary(
          tier_sync_library, @"edram_sync_tier_a_color_1x_to_rov", @"Xello-SyncTierAColor1xToRov");
      sync_tier_a_color_msaa_to_rov_pso =
          BuildComputePsoFromLibrary(tier_sync_library, @"edram_sync_tier_a_color_msaa_to_rov",
                                     @"Xello-SyncTierAColorMsaaToRov");
      sync_tier_a_depth_buf_to_rov_pso =
          BuildComputePsoFromLibrary(tier_sync_library, @"edram_sync_tier_a_depth_buf_to_rov",
                                     @"Xello-SyncTierADepthBufToRov");
      sync_tier_a_depth_msaa_to_rov_pso =
          BuildComputePsoFromLibrary(tier_sync_library, @"edram_sync_tier_a_depth_msaa_to_rov",
                                     @"Xello-SyncTierADepthMsaaToRov");
      sync_rov_to_tier_a_color_buf_pso =
          BuildComputePsoFromLibrary(tier_sync_library, @"edram_sync_rov_to_tier_a_color_buf",
                                     @"Xello-SyncRovToTierAColorBuf");
      sync_rov_to_tier_a_depth_buf_pso =
          BuildComputePsoFromLibrary(tier_sync_library, @"edram_sync_rov_to_tier_a_depth_buf",
                                     @"Xello-SyncRovToTierADepthBuf");

      if (sync_msaa_depth_write_dss == nil && context != nullptr &&
          context->impl()->device != nil) {
        MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
        dsd.depthCompareFunction = MTLCompareFunctionAlways;
        dsd.depthWriteEnabled = YES;
        MTLStencilDescriptor* sd = [[MTLStencilDescriptor alloc] init];
        sd.stencilCompareFunction = MTLCompareFunctionAlways;
        sd.stencilFailureOperation = MTLStencilOperationKeep;
        sd.depthFailureOperation = MTLStencilOperationKeep;
        sd.depthStencilPassOperation = MTLStencilOperationReplace;
        sd.readMask = 0xFFU;
        sd.writeMask = 0xFFU;
        dsd.frontFaceStencil = sd;
        dsd.backFaceStencil = sd;
        dsd.label = @"Xello-SyncRovToTierAMsaaDepthDSS";
        sync_msaa_depth_write_dss =
            [context->impl()->device newDepthStencilStateWithDescriptor:dsd];
      }

      return sync_tier_a_color_1x_to_rov_pso != nil && sync_tier_a_color_msaa_to_rov_pso != nil &&
             sync_tier_a_depth_buf_to_rov_pso != nil && sync_tier_a_depth_msaa_to_rov_pso != nil &&
             sync_rov_to_tier_a_color_buf_pso != nil && sync_rov_to_tier_a_depth_buf_pso != nil;
    }
  }

  id<MTLRenderPipelineState> GetOrCreateMsaaColorUnpackPso(std::uint8_t sample_count,
                                                           MTLPixelFormat fmt) {
    const std::uint32_t key = (static_cast<std::uint32_t>(sample_count) << 24U) |
                              (static_cast<std::uint32_t>(fmt) & 0xFFFFFFU);
    if (const auto it = sync_rov_to_tier_a_color_msaa_psos.find(key);
        it != sync_rov_to_tier_a_color_msaa_psos.end()) {
      return it->second;
    }
    if (tier_sync_library == nil || compiler == nil) {
      return nil;
    }
    @autoreleasepool {
      MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      vs_fn.library = tier_sync_library;
      vs_fn.name = @"edram_sync_rov_to_tier_a_msaa_vs";

      MTL4LibraryFunctionDescriptor* fs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      fs_fn.library = tier_sync_library;
      fs_fn.name = @"edram_sync_rov_to_tier_a_color_msaa_fs";

      MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];
      desc.vertexFunctionDescriptor = vs_fn;
      desc.fragmentFunctionDescriptor = fs_fn;
      desc.rasterizationEnabled = YES;
      desc.rasterSampleCount = sample_count;
      desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
      desc.colorAttachments[0].pixelFormat = fmt;
      desc.colorAttachments[0].blendingState = MTL4BlendStateDisabled;
      desc.label = [NSString stringWithFormat:@"Xello-SyncRovToTierAColorMsaa-%ux-%u", sample_count,
                                              static_cast<unsigned>(fmt)];

      NSError* err = nil;
      id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
      if (pso == nil) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "EdramManager: MSAA color unpack PSO ({}x) failed: {}", sample_count,
                        (err != nil && err.localizedDescription != nil)
                            ? [err.localizedDescription UTF8String]
                            : "unknown");
        return nil;
      }
      sync_rov_to_tier_a_color_msaa_psos.emplace(key, pso);
      return pso;
    }
  }

  id<MTLRenderPipelineState> GetOrCreateMsaaColorDepthUnpackPso(std::uint8_t sample_count,
                                                                MTLPixelFormat fmt) {
    const std::uint32_t key = (static_cast<std::uint32_t>(sample_count) << 24U) |
                              (static_cast<std::uint32_t>(fmt) & 0xFFFFFFU);
    if (const auto it = sync_rov_to_tier_a_color_depth_msaa_psos.find(key);
        it != sync_rov_to_tier_a_color_depth_msaa_psos.end()) {
      return it->second;
    }
    if (tier_sync_library == nil || compiler == nil) {
      return nil;
    }
    @autoreleasepool {
      MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      vs_fn.library = tier_sync_library;
      vs_fn.name = @"edram_sync_rov_to_tier_a_msaa_vs";

      MTL4LibraryFunctionDescriptor* fs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      fs_fn.library = tier_sync_library;
      fs_fn.name = @"edram_sync_rov_to_tier_a_color_depth_msaa_fs";

      MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];
      desc.vertexFunctionDescriptor = vs_fn;
      desc.fragmentFunctionDescriptor = fs_fn;
      desc.rasterizationEnabled = YES;
      desc.rasterSampleCount = sample_count;
      desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
      desc.colorAttachments[0].pixelFormat = fmt;
      desc.colorAttachments[0].blendingState = MTL4BlendStateDisabled;
      desc.label = [NSString stringWithFormat:@"Xello-SyncRovToTierAColorDepthMsaa-%ux-%u",
                                              sample_count, static_cast<unsigned>(fmt)];

      NSError* err = nil;
      id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
      if (pso == nil) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "EdramManager: MSAA color+depth unpack PSO ({}x) failed: {}", sample_count,
                        (err != nil && err.localizedDescription != nil)
                            ? [err.localizedDescription UTF8String]
                            : "unknown");
        return nil;
      }
      sync_rov_to_tier_a_color_depth_msaa_psos.emplace(key, pso);
      return pso;
    }
  }

  id<MTLRenderPipelineState> GetOrCreateMsaaDepthUnpackPso(std::uint8_t sample_count) {
    const std::size_t slot = (sample_count >= 4U) ? 1U : 0U;
    if (sync_rov_to_tier_a_depth_msaa_psos[slot] != nil) {
      return sync_rov_to_tier_a_depth_msaa_psos[slot];
    }
    if (tier_sync_library == nil || compiler == nil) {
      return nil;
    }
    @autoreleasepool {
      MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      vs_fn.library = tier_sync_library;
      vs_fn.name = @"edram_sync_rov_to_tier_a_msaa_vs";

      MTL4LibraryFunctionDescriptor* fs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      fs_fn.library = tier_sync_library;
      fs_fn.name = @"edram_sync_rov_to_tier_a_depth_msaa_fs";

      MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];
      desc.vertexFunctionDescriptor = vs_fn;
      desc.fragmentFunctionDescriptor = fs_fn;
      desc.rasterizationEnabled = YES;
      desc.rasterSampleCount = sample_count;
      desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
      desc.label = [NSString stringWithFormat:@"Xello-SyncRovToTierADepthMsaa-%ux", sample_count];

      NSError* err = nil;
      id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
      if (pso == nil) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "EdramManager: MSAA depth unpack PSO ({}x) failed: {}", sample_count,
                        (err != nil && err.localizedDescription != nil)
                            ? [err.localizedDescription UTF8String]
                            : "unknown");
        return nil;
      }
      sync_rov_to_tier_a_depth_msaa_psos[slot] = pso;
      return pso;
    }
  }

  id<MTLRenderPipelineState> GetOrCreateDepthRectClearPso(std::uint8_t sample_count) {
    const std::size_t slot = (sample_count >= 4U) ? 2U : ((sample_count == 2U) ? 1U : 0U);
    if (depth_rect_clear_psos[slot] != nil) {
      return depth_rect_clear_psos[slot];
    }
    if (!EnsureTierSyncPipelines() || tier_sync_library == nil || compiler == nil) {
      return nil;
    }
    @autoreleasepool {
      MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      vs_fn.library = tier_sync_library;
      vs_fn.name = @"edram_sync_rov_to_tier_a_msaa_vs";

      MTL4LibraryFunctionDescriptor* fs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      fs_fn.library = tier_sync_library;
      fs_fn.name = @"edram_clear_depth_rect_fs";

      MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];
      desc.vertexFunctionDescriptor = vs_fn;
      desc.fragmentFunctionDescriptor = fs_fn;
      desc.rasterizationEnabled = YES;
      desc.rasterSampleCount = sample_count;
      desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
      desc.label = [NSString stringWithFormat:@"Xello-EdramDepthRectClear-%ux", sample_count];

      NSError* err = nil;
      id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
      if (pso == nil) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "EdramManager: depth rect clear PSO ({}x) failed: {}", sample_count,
                        (err != nil && err.localizedDescription != nil)
                            ? [err.localizedDescription UTF8String]
                            : "unknown");
        return nil;
      }
      depth_rect_clear_psos[slot] = pso;
      return pso;
    }
  }

  bool ClearDepthTextureRect(id<MTLTexture> depth_tex, std::uint32_t rect_x, std::uint32_t rect_y,
                             std::uint32_t rect_width, std::uint32_t rect_height,
                             float clear_depth_value, std::uint8_t clear_stencil_value,
                             Metal4BarrierTracker* barrier_tracker) {
    if (depth_tex == nil || depth_tex.storageMode == MTLStorageModeMemoryless ||
        context == nullptr || !context->IsFrameActive()) {
      return false;
    }
    const auto tex_w = static_cast<std::uint32_t>(depth_tex.width);
    const auto tex_h = static_cast<std::uint32_t>(depth_tex.height);
    if (rect_x >= tex_w || rect_y >= tex_h || rect_width == 0U || rect_height == 0U) {
      return false;
    }
    const std::uint32_t eff_w = std::min(rect_width, tex_w - rect_x);
    const std::uint32_t eff_h = std::min(rect_height, tex_h - rect_y);
    const auto sc = static_cast<std::uint8_t>(std::max<NSUInteger>(1U, depth_tex.sampleCount));
    const std::size_t slot = (sc >= 4U) ? 2U : ((sc == 2U) ? 1U : 0U);
    id<MTLRenderPipelineState> pso = GetOrCreateDepthRectClearPso(sc);
    MTL4RenderPassDescriptor* rp = depth_rect_clear_rp_descs[slot];
    if (pso == nil || rp == nil || sync_msaa_depth_write_dss == nil) {
      return false;
    }

    EdramDepthRectClearParams params{};
    params.clear_depth = clear_depth_value;
    params.clear_stencil = static_cast<std::uint32_t>(clear_stencil_value);
    const ConstantRingSlice param_slice =
        context->AllocateConstants(sizeof(EdramDepthRectClearParams), 16U);
    if (!param_slice.valid()) {
      return false;
    }
    std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

    rp.colorAttachments[0].texture = nil;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionDontCare;
    rp.depthAttachment.texture = depth_tex;
    rp.depthAttachment.loadAction = MTLLoadActionLoad;
    rp.depthAttachment.storeAction = MTLStoreActionStore;
    rp.stencilAttachment.texture = depth_tex;
    rp.stencilAttachment.loadAction = MTLLoadActionLoad;
    rp.stencilAttachment.storeAction = MTLStoreActionStore;
    rp.renderTargetWidth = tex_w;
    rp.renderTargetHeight = tex_h;
    rp.defaultRasterSampleCount = sc;

    id<MTL4CommandBuffer> cmd_buf = context->impl()->ActiveCommandBuffer();
    id<MTL4RenderCommandEncoder> renc = [cmd_buf renderCommandEncoderWithDescriptor:rp];
    rp.depthAttachment.texture = nil;
    rp.stencilAttachment.texture = nil;
    if (renc == nil) {
      return false;
    }
    renc.label = @"Xello-EdramSubRectDepthClear";
    if (barrier_tracker != nullptr) {
      barrier_tracker->BeginEncoder(EncoderDomain::kRender);
      (void)EmitReadBarriersOnEncoder(renc, barrier_tracker, ResourceDomain::kRenderTarget,
                                      GpuStage::kFragment, /*aliased_read=*/false);
    } else {
      [renc barrierAfterQueueStages:(MTLStageFragment | MTLStageDispatch | MTLStageBlit)
                       beforeStages:MTLStageFragment
                  visibilityOptions:MTL4VisibilityOptionDevice];
    }

    id<MTL4ArgumentTable> fs_tbl = context->impl()->fragment_argument_table;
    [fs_tbl setAddress:param_slice.gpu_address atIndex:0];
    [renc setArgumentTable:fs_tbl atStages:MTLRenderStageFragment];
    [renc setRenderPipelineState:pso];
    [renc setDepthStencilState:sync_msaa_depth_write_dss];
    [renc setStencilReferenceValue:clear_stencil_value];
    [renc setViewport:MTLViewport{.originX = 0.0,
                                  .originY = 0.0,
                                  .width = static_cast<double>(tex_w),
                                  .height = static_cast<double>(tex_h),
                                  .znear = 0.0,
                                  .zfar = 1.0}];
    [renc setScissorRect:MTLScissorRect{.x = rect_x, .y = rect_y, .width = eff_w, .height = eff_h}];
    [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

    if (barrier_tracker != nullptr) {
      barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
    }
    [renc endEncoding];
    if (barrier_tracker != nullptr) {
      barrier_tracker->EndEncoder();
    }
    return true;
  }

  bool MaterializeTierASurfacesToRov(const EdramPassDesc& incoming_desc,
                                     const EdramTierDecision& decision, bool materialize_all) {
    if (rov_engine == nullptr || !rov_engine->IsInitialized() || context == nullptr ||
        !context->IsFrameActive() || live_tier_a_surfaces.empty()) {
      return false;
    }

    // Build tile masks for the incoming Tier-B pass so disjoint live Tier-A surfaces remain
    // untouched on Tier-A, fully cleared surfaces skip materialization, and contained surfaces
    // dispatch only the tight tile-row band intersecting [sync_tile_begin, sync_tile_end).
    std::array<std::uint64_t, edram_tile_count / 64U> claimed_bits{};
    std::array<std::uint64_t, edram_tile_count / 64U> cleared_bits{};
    std::array<std::uint64_t, edram_tile_count / 64U> non_cleared_bits{};
    if (!materialize_all) {
      const auto mark_surf = [&](const EdramSurfaceDesc& sd) noexcept {
        if (!sd.active || sd.TileCount() == 0U) {
          return;
        }
        const std::uint32_t n = std::min(sd.TileCount(), edram_tile_count);
        for (std::uint32_t i = 0U; i < n; ++i) {
          const std::uint32_t tile = (sd.edram_base + i) & (edram_tile_count - 1U);
          const std::uint64_t bit = 1ULL << (tile & 63U);
          claimed_bits[tile >> 6U] |= bit;
          if (sd.cleared_before_load) {
            cleared_bits[tile >> 6U] |= bit;
          } else {
            non_cleared_bits[tile >> 6U] |= bit;
          }
        }
      };
      for (const auto& ct : incoming_desc.color_targets) {
        mark_surf(ct);
      }
      mark_surf(incoming_desc.depth_target);
      for (std::size_t wi = 0U; wi < cleared_bits.size(); ++wi) {
        cleared_bits[wi] &= ~non_cleared_bits[wi];
      }
    }

    sync_scratch.clear();
    sync_row_ranges.clear();
    retained_tier_a_surfaces.clear();
    (void)decision;

    for (const auto& rec : live_tier_a_surfaces) {
      if (rec.texture == nil || rec.texture.storageMode == MTLStorageModeMemoryless ||
          rec.tile_count == 0U) {
        continue;
      }
      const std::uint32_t w =
          std::min<std::uint32_t>(rec.width, static_cast<std::uint32_t>(rec.texture.width));
      const std::uint32_t h =
          std::min<std::uint32_t>(rec.height, static_cast<std::uint32_t>(rec.texture.height));
      if (w == 0U || h == 0U) {
        continue;
      }
      if (materialize_all) {
        sync_scratch.push_back(rec);
        sync_row_ranges.push_back(SyncRowRange{.y_begin = 0U, .y_count = h});
        continue;
      }
      if (!SurfaceOverlapsTileSet(rec, claimed_bits)) {
        // Completely disjoint from the incoming Tier-B pass: keep resident on Tier-A!
        retained_tier_a_surfaces.push_back(rec);
        continue;
      }
      if (SurfaceContainedInTileSet(rec, cleared_bits)) {
        // 100% overwritten by cleared_before_load tiles in the incoming pass: drop without sync.
        continue;
      }
      // Materialize the full height [0, h) of any surviving overlapping surface before removing
      // `rec` from `live_tier_a_surfaces`, so no non-window rows are ever orphaned unmaterialized.
      sync_scratch.push_back(rec);
      sync_row_ranges.push_back(SyncRowRange{.y_begin = 0U, .y_count = h});
    }
    if (sync_scratch.empty()) {
      if (!materialize_all) {
        live_tier_a_surfaces.swap(retained_tier_a_surfaces);
      }
      return false;
    }

    if (!EnsureTierSyncPipelines()) {
      return false;
    }

    bool synced_any = false;
    @autoreleasepool {
      id<MTL4CommandBuffer> cmd_buf = context->impl()->ActiveCommandBuffer();
      id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
      if (comp_enc == nil) {
        return false;
      }
      if (context->IsCaptureActive()) {
        comp_enc.label = @"Xello-EdramMaterializeTierAToTierB";
      }

      if (barrier_tracker != nullptr) {
        barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
        (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kRenderTarget,
                                        GpuStage::kDispatch | GpuStage::kBlit,
                                        /*aliased_read=*/true);
      } else {
        [comp_enc
            barrierAfterQueueStages:MTLStageFragment
                       beforeStages:MTLStageDispatch | MTLStageBlit
                  visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
      }

      id<MTL4ArgumentTable> comp_tbl = context->impl()->compute_argument_table;
      id<MTLTextureViewPool> pool = context->impl()->texture_view_pool;
      const std::uint64_t raw_edram_addr = rov_engine->raw_edram_buffer_gpu_address();

      for (std::size_t si = 0U; si < sync_scratch.size(); ++si) {
        const auto& rec = sync_scratch[si];
        const SyncRowRange range = sync_row_ranges[si];
        const std::uint32_t w =
            std::min<std::uint32_t>(rec.width, static_cast<std::uint32_t>(rec.texture.width));
        const std::uint32_t row_h = range.y_count;
        if (w == 0U || row_h == 0U) {
          continue;
        }

        const bool is_64bpp = !rec.is_depth && IsColorRenderTargetFormat64Bpp(rec.color_format);
        const std::uint32_t pitch_px = (rec.pitch_pixels != 0U) ? rec.pitch_pixels : w;
        const std::uint32_t pitch_tiles = std::max<std::uint32_t>(
            1U, EdramSurfacePitchTiles(pitch_px, rec.msaa_samples, is_64bpp));
        const bool is_msaa = (rec.texture.sampleCount > 1U);

        EdramTierSyncParams params{};
        params.edram_base = rec.edram_base & (edram_tile_count - 1U);
        params.edram_pitch_tiles = pitch_tiles;
        params.width = w;
        params.height = row_h;
        params.msaa_samples = static_cast<std::uint32_t>(rec.msaa_samples);
        params.format = rec.is_depth ? static_cast<std::uint32_t>(rec.depth_format)
                                     : static_cast<std::uint32_t>(rec.color_format);
        params.y_offset = range.y_begin;

        if (!rec.is_depth) {
          const ConstantRingSlice param_slice =
              context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
          const std::uint32_t view_slot = context->impl()->AllocateTransientViewSlot();
          if (!param_slice.valid() || view_slot == 0U) {
            continue;
          }
          std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));
          const MTLResourceID tex_id = [pool setTextureView:rec.texture atIndex:view_slot];

          [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
          [comp_tbl setAddress:raw_edram_addr atIndex:1];
          [comp_tbl setTexture:tex_id atIndex:0];
          [comp_enc setArgumentTable:comp_tbl];
          [comp_enc setComputePipelineState:is_msaa ? sync_tier_a_color_msaa_to_rov_pso
                                                    : sync_tier_a_color_1x_to_rov_pso];
          [comp_enc dispatchThreads:MTLSizeMake(w, row_h, 1)
              threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
          synced_any = true;
        } else if (!is_msaa) {
          const std::uint32_t buf_pitch = xello::base::AlignUp(w, k_depth_staging_pitch_align);
          const std::size_t staging_pixels =
              static_cast<std::size_t>(buf_pitch) * static_cast<std::size_t>(row_h);
          if (!EnsureDepthStagingBuffers(staging_pixels)) {
            continue;
          }
          params.buffer_pitch_pixels = buf_pitch;
          const ConstantRingSlice param_slice =
              context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
          if (!param_slice.valid()) {
            continue;
          }
          std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

          // Guard against WAR on depth_staging_buf/stencil_staging_buf from any prior encoder.
          [comp_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                               beforeStages:MTLStageBlit
                          visibilityOptions:MTL4VisibilityOptionNone];
          const MTLOrigin origin = MTLOriginMake(0, range.y_begin, 0);
          const MTLSize size = MTLSizeMake(w, row_h, 1);
          [comp_enc copyFromTexture:rec.texture
                           sourceSlice:0
                           sourceLevel:0
                          sourceOrigin:origin
                            sourceSize:size
                              toBuffer:depth_staging_buf
                     destinationOffset:0
                destinationBytesPerRow:static_cast<NSUInteger>(buf_pitch) * sizeof(float)
              destinationBytesPerImage:0
                               options:MTLBlitOptionDepthFromDepthStencil];
          [comp_enc copyFromTexture:rec.texture
                           sourceSlice:0
                           sourceLevel:0
                          sourceOrigin:origin
                            sourceSize:size
                              toBuffer:stencil_staging_buf
                     destinationOffset:0
                destinationBytesPerRow:static_cast<NSUInteger>(buf_pitch)
              destinationBytesPerImage:0
                               options:MTLBlitOptionStencilFromDepthStencil];

          if (barrier_tracker != nullptr) {
            barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kBlit);
            (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker,
                                            ResourceDomain::kStagingBuffer, GpuStage::kDispatch);
          } else {
            [comp_enc barrierAfterEncoderStages:MTLStageBlit
                            beforeEncoderStages:MTLStageDispatch
                              visibilityOptions:MTL4VisibilityOptionDevice];
          }

          [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
          [comp_tbl setAddress:depth_staging_buf.gpuAddress atIndex:1];
          [comp_tbl setAddress:stencil_staging_buf.gpuAddress atIndex:2];
          [comp_tbl setAddress:raw_edram_addr atIndex:3];
          [comp_enc setArgumentTable:comp_tbl];
          [comp_enc setComputePipelineState:sync_tier_a_depth_buf_to_rov_pso];
          [comp_enc dispatchThreads:MTLSizeMake(w, row_h, 1)
              threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
          depth_staging_last_used_fence =
              std::max(depth_staging_last_used_fence, context->LastSubmittedFenceValue() + 1U);
          [comp_enc barrierAfterEncoderStages:MTLStageDispatch
                          beforeEncoderStages:MTLStageBlit
                            visibilityOptions:MTL4VisibilityOptionNone];
          synced_any = true;
        } else {
          const ConstantRingSlice param_slice =
              context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
          const std::uint32_t d_slot = context->impl()->AllocateTransientViewSlot();
          const std::uint32_t s_slot = context->impl()->AllocateTransientViewSlot();
          if (!param_slice.valid() || d_slot == 0U || s_slot == 0U) {
            continue;
          }
          std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));
          const MTLResourceID depth_id = [pool setTextureView:rec.texture atIndex:d_slot];
          const MTLResourceID stencil_id =
              (rec.stencil_view != nil) ? [pool setTextureView:rec.stencil_view atIndex:s_slot]
                                        : context->impl()->fallback_texture_view_id;

          [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
          [comp_tbl setAddress:raw_edram_addr atIndex:1];
          [comp_tbl setTexture:depth_id atIndex:0];
          [comp_tbl setTexture:stencil_id atIndex:1];
          [comp_enc setArgumentTable:comp_tbl];
          [comp_enc setComputePipelineState:sync_tier_a_depth_msaa_to_rov_pso];
          [comp_enc dispatchThreads:MTLSizeMake(w, row_h, 1)
              threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
          synced_any = true;
        }
      }

      if (synced_any) {
        if (barrier_tracker != nullptr) {
          barrier_tracker->RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kDispatch,
                                       /*resource_aliased=*/true);
          const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
              ResourceDomain::kEdramBuffer, GpuStage::kDispatch,
              GpuStage::kFragment | GpuStage::kDispatch, BarrierVisibility::kDeviceAndAlias);
          EmitBarrierOnEncoder(comp_enc, prod);
        } else {
          [comp_enc
              barrierAfterStages:MTLStageDispatch
               beforeQueueStages:MTLStageFragment | MTLStageDispatch
               visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
        }
        ++stats.tier_a_to_b_materializations;
        if (materialize_all) {
          live_tier_a_surfaces.clear();
        } else {
          live_tier_a_surfaces.swap(retained_tier_a_surfaces);
        }
      }

      [comp_enc endEncoding];
      if (barrier_tracker != nullptr) {
        barrier_tracker->EndEncoder();
      }
    }
    return synced_any;
  }

  bool UnpackRovToTierASurfaces(const EdramPassDesc& incoming_desc,
                                const EdramTierDecision& decision,
                                const std::array<bool, 4U>& unpack_color_mask, bool unpack_depth,
                                const std::array<bool, 4U>& color_first_init, bool depth_first_init,
                                std::uint32_t width, std::uint32_t height) {
    if (rov_engine == nullptr || !rov_engine->IsInitialized() || context == nullptr ||
        !context->IsFrameActive()) {
      return false;
    }

    bool any_1x_work = unpack_depth && active_depth_texture != nil &&
                       active_depth_texture.storageMode != MTLStorageModeMemoryless &&
                       active_depth_texture.sampleCount == 1U;
    bool any_msaa_work = unpack_depth && active_depth_texture != nil &&
                         active_depth_texture.storageMode != MTLStorageModeMemoryless &&
                         active_depth_texture.sampleCount > 1U;
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if (unpack_color_mask[i] && active_color_textures[i] != nil &&
          active_color_textures[i].storageMode != MTLStorageModeMemoryless) {
        if (active_color_textures[i].sampleCount == 1U) {
          any_1x_work = true;
        } else {
          any_msaa_work = true;
        }
      }
    }
    if ((!any_1x_work && !any_msaa_work) || !EnsureTierSyncPipelines()) {
      return false;
    }

    const auto compute_unpack_rows = [&](const EdramSurfaceDesc& sd, std::uint32_t pitch_tiles,
                                         std::uint32_t h, bool first_init,
                                         id<MTLTexture> dst_tex) noexcept -> SyncRowRange {
      if (first_init || dst_tex == nil || h == 0U || pitch_tiles == 0U) {
        return SyncRowRange{.y_begin = 0U, .y_count = h};
      }
      const void* const dst_ptr = (__bridge const void*)dst_tex;
      const std::uint32_t n = std::min(sd.TileCount(), edram_tile_count);
      const std::uint32_t surf_base = sd.edram_base & (edram_tile_count - 1U);
      if ((surf_base + n) > edram_tile_count) {
        return SyncRowRange{.y_begin = 0U, .y_count = h};
      }
      std::uint32_t min_dirty = edram_tile_count;
      std::uint32_t max_dirty = 0U;
      bool any_dirty = false;
      for (std::uint32_t i = 0U; i < n; ++i) {
        const std::uint32_t tile = surf_base + i;
        if (tile_tier_a_owner[tile] != dst_ptr) {
          min_dirty = std::min(min_dirty, tile);
          max_dirty = std::max(max_dirty, tile);
          any_dirty = true;
        }
      }
      if (!any_dirty) {
        if (decision.sync_tile_begin < decision.sync_tile_end) {
          return ComputeSyncRowRange(sd.edram_base, pitch_tiles, h, sd.msaa_samples,
                                     decision.sync_tile_begin, decision.sync_tile_end);
        }
        return SyncRowRange{.y_begin = 0U, .y_count = h};
      }
      if (decision.sync_tile_begin < decision.sync_tile_end) {
        const std::uint32_t surf_end = surf_base + n;
        const std::uint32_t ov_begin = std::max(surf_base, decision.sync_tile_begin);
        const std::uint32_t ov_end = std::min(surf_end, decision.sync_tile_end);
        if (ov_begin < ov_end) {
          min_dirty = std::min(min_dirty, ov_begin);
          max_dirty = std::max(max_dirty, ov_end - 1U);
        }
      }
      return ComputeSyncRowRange(sd.edram_base, pitch_tiles, h, sd.msaa_samples, min_dirty,
                                 max_dirty + 1U);
    };

    bool unpacked_any = false;
    @autoreleasepool {
      id<MTL4CommandBuffer> cmd_buf = context->impl()->ActiveCommandBuffer();
      const std::uint64_t raw_edram_addr = rov_engine->raw_edram_buffer_gpu_address();

      if (any_msaa_work) {
        id<MTL4ArgumentTable> fs_tbl = context->impl()->fragment_argument_table;
        bool rt0_and_depth_fused = false;

        // Fast path: fuse RT0 + Depth MSAA unpack into a single MTL4RenderCommandEncoder when both
        // target matching MSAA dimensions and row bounds (halves encoder/barrier overhead!).
        if (unpack_color_mask[0] && unpack_depth && active_color_textures[0] != nil &&
            active_depth_texture != nil &&
            active_color_textures[0].storageMode != MTLStorageModeMemoryless &&
            active_depth_texture.storageMode != MTLStorageModeMemoryless &&
            active_color_textures[0].sampleCount > 1U &&
            active_color_textures[0].sampleCount == active_depth_texture.sampleCount &&
            active_color_textures[0].width == active_depth_texture.width &&
            active_color_textures[0].height == active_depth_texture.height &&
            sync_msaa_depth_write_dss != nil) {
          id<MTLTexture> dst_ctex = active_color_textures[0];
          id<MTLTexture> dst_dtex = active_depth_texture;
          const auto sc = static_cast<std::uint8_t>(dst_ctex.sampleCount);
          const EdramSurfaceDesc& sd = incoming_desc.color_targets[0];
          const EdramSurfaceDesc& dd = incoming_desc.depth_target;
          const std::uint32_t cw = std::min<std::uint32_t>(
              (sd.pitch_pixels != 0U) ? std::min(width, sd.pitch_pixels) : width,
              static_cast<std::uint32_t>(dst_ctex.width));
          const std::uint32_t ch = std::min<std::uint32_t>(
              (sd.height_pixels != 0U) ? std::min(height, sd.height_pixels) : height,
              static_cast<std::uint32_t>(dst_ctex.height));
          const std::uint32_t dw = std::min<std::uint32_t>(
              (dd.pitch_pixels != 0U) ? std::min(width, dd.pitch_pixels) : width,
              static_cast<std::uint32_t>(dst_dtex.width));
          const std::uint32_t dh = std::min<std::uint32_t>(
              (dd.height_pixels != 0U) ? std::min(height, dd.height_pixels) : height,
              static_cast<std::uint32_t>(dst_dtex.height));
          const bool c_64bpp = IsColorRenderTargetFormat64Bpp(sd.color_format);
          const std::uint32_t c_pitch_tiles = std::max<std::uint32_t>(
              1U, EdramSurfacePitchTiles((sd.pitch_pixels != 0U) ? sd.pitch_pixels : cw,
                                         sd.msaa_samples, c_64bpp));
          const std::uint32_t d_pitch_tiles = std::max<std::uint32_t>(
              1U, EdramSurfacePitchTiles((dd.pitch_pixels != 0U) ? dd.pitch_pixels : dw,
                                         dd.msaa_samples, false));
          const SyncRowRange c_rows =
              compute_unpack_rows(sd, c_pitch_tiles, ch, color_first_init[0], dst_ctex);
          const SyncRowRange d_rows =
              compute_unpack_rows(dd, d_pitch_tiles, dh, depth_first_init, dst_dtex);
          if (cw > 0U && cw == dw && c_rows.y_count > 0U && c_rows.y_begin == d_rows.y_begin &&
              c_rows.y_count == d_rows.y_count) {
            id<MTLRenderPipelineState> pso =
                GetOrCreateMsaaColorDepthUnpackPso(sc, active_color_pixel_formats[0]);
            MTL4RenderPassDescriptor* mrp = msaa_unpack_rp_descs[(sc >= 4U) ? 1U : 0U];
            if (pso != nil && mrp != nil) {
              EdramTierSyncCombinedMsaaParams cparams{};
              cparams.color.edram_base = sd.edram_base & (edram_tile_count - 1U);
              cparams.color.edram_pitch_tiles = c_pitch_tiles;
              cparams.color.width = cw;
              cparams.color.height = c_rows.y_count;
              cparams.color.msaa_samples = static_cast<std::uint32_t>(sd.msaa_samples);
              cparams.color.format = static_cast<std::uint32_t>(sd.color_format);
              cparams.color.y_offset = c_rows.y_begin;

              cparams.depth.edram_base = dd.edram_base & (edram_tile_count - 1U);
              cparams.depth.edram_pitch_tiles = d_pitch_tiles;
              cparams.depth.width = dw;
              cparams.depth.height = d_rows.y_count;
              cparams.depth.msaa_samples = static_cast<std::uint32_t>(dd.msaa_samples);
              cparams.depth.format = static_cast<std::uint32_t>(dd.depth_format);
              cparams.depth.y_offset = d_rows.y_begin;

              const ConstantRingSlice param_slice =
                  context->AllocateConstants(sizeof(EdramTierSyncCombinedMsaaParams), 16U);
              if (param_slice.valid()) {
                std::memcpy(param_slice.cpu_ptr, &cparams, sizeof(cparams));
                const bool full_cover = (cw == dst_ctex.width && c_rows.y_begin == 0U &&
                                         c_rows.y_count == dst_ctex.height);
                const MTLLoadAction c_load =
                    full_cover ? MTLLoadActionDontCare
                               : (color_first_init[0] ? MTLLoadActionClear : MTLLoadActionLoad);
                const MTLLoadAction d_load =
                    full_cover ? MTLLoadActionDontCare
                               : (depth_first_init ? MTLLoadActionClear : MTLLoadActionLoad);
                mrp.colorAttachments[0].texture = dst_ctex;
                mrp.colorAttachments[0].loadAction = c_load;
                mrp.colorAttachments[0].storeAction = MTLStoreActionStore;
                mrp.depthAttachment.texture = dst_dtex;
                mrp.depthAttachment.clearDepth = 1.0;
                mrp.depthAttachment.loadAction = d_load;
                mrp.depthAttachment.storeAction = MTLStoreActionStore;
                mrp.stencilAttachment.texture = dst_dtex;
                mrp.stencilAttachment.clearStencil = 0U;
                mrp.stencilAttachment.loadAction = d_load;
                mrp.stencilAttachment.storeAction = MTLStoreActionStore;
                mrp.renderTargetWidth = dst_ctex.width;
                mrp.renderTargetHeight = dst_ctex.height;
                mrp.defaultRasterSampleCount = sc;

                id<MTL4RenderCommandEncoder> renc =
                    [cmd_buf renderCommandEncoderWithDescriptor:mrp];
                mrp.colorAttachments[0].texture = nil;
                mrp.depthAttachment.texture = nil;
                mrp.stencilAttachment.texture = nil;
                if (renc != nil) {
                  if (context->IsCaptureActive()) {
                    renc.label = @"Xello-EdramUnpackTierBToTierAMsaaColorDepth";
                  }
                  if (barrier_tracker != nullptr) {
                    barrier_tracker->BeginEncoder(EncoderDomain::kRender);
                    (void)EmitReadBarriersOnEncoder(renc, barrier_tracker,
                                                    ResourceDomain::kEdramBuffer,
                                                    GpuStage::kFragment, /*aliased_read=*/true);
                  } else {
                    [renc barrierAfterQueueStages:MTLStageFragment | MTLStageDispatch
                                     beforeStages:MTLStageFragment
                                visibilityOptions:MTL4VisibilityOptionDevice |
                                                  MTL4VisibilityOptionResourceAlias];
                  }
                  [fs_tbl setAddress:param_slice.gpu_address atIndex:0];
                  [fs_tbl setAddress:raw_edram_addr atIndex:1];
                  [renc setArgumentTable:fs_tbl atStages:MTLRenderStageFragment];
                  [renc setRenderPipelineState:pso];
                  [renc setDepthStencilState:sync_msaa_depth_write_dss];
                  [renc setViewport:MTLViewport{.originX = 0.0,
                                                .originY = static_cast<double>(c_rows.y_begin),
                                                .width = static_cast<double>(cw),
                                                .height = static_cast<double>(c_rows.y_count),
                                                .znear = 0.0,
                                                .zfar = 1.0}];
                  [renc setScissorRect:MTLScissorRect{
                                           .x = 0U,
                                           .y = c_rows.y_begin,
                                           .width = cw,
                                           .height = c_rows.y_count,
                                       }];
                  [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                  if (barrier_tracker != nullptr) {
                    barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment,
                                                 /*resource_aliased=*/true);
                    const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
                        ResourceDomain::kRenderTarget, GpuStage::kFragment, GpuStage::kFragment,
                        BarrierVisibility::kDeviceAndAlias);
                    EmitBarrierOnEncoder(renc, prod);
                  }
                  [renc endEncoding];
                  if (barrier_tracker != nullptr) {
                    barrier_tracker->EndEncoder();
                  }
                  rt0_and_depth_fused = true;
                  unpacked_any = true;
                }
              }
            }
          }
        }

        for (std::uint32_t i = rt0_and_depth_fused ? 1U : 0U; i < 4U; ++i) {
          id<MTLTexture> dst_tex = active_color_textures[i];
          if (!unpack_color_mask[i] || dst_tex == nil ||
              dst_tex.storageMode == MTLStorageModeMemoryless || dst_tex.sampleCount <= 1U) {
            continue;
          }
          const auto sc = static_cast<std::uint8_t>(dst_tex.sampleCount);
          const EdramSurfaceDesc& sd = incoming_desc.color_targets[i];
          const std::uint32_t sd_w =
              (sd.pitch_pixels != 0U) ? std::min(width, sd.pitch_pixels) : width;
          const std::uint32_t sd_h =
              (sd.height_pixels != 0U) ? std::min(height, sd.height_pixels) : height;
          const std::uint32_t w =
              std::min<std::uint32_t>(sd_w, static_cast<std::uint32_t>(dst_tex.width));
          const std::uint32_t h =
              std::min<std::uint32_t>(sd_h, static_cast<std::uint32_t>(dst_tex.height));
          if (w == 0U || h == 0U) {
            continue;
          }
          const bool is_64bpp = IsColorRenderTargetFormat64Bpp(sd.color_format);
          const std::uint32_t pitch_px = (sd.pitch_pixels != 0U) ? sd.pitch_pixels : w;
          const std::uint32_t pitch_tiles = std::max<std::uint32_t>(
              1U, EdramSurfacePitchTiles(pitch_px, sd.msaa_samples, is_64bpp));
          const SyncRowRange rows =
              compute_unpack_rows(sd, pitch_tiles, h, color_first_init[i], dst_tex);
          if (rows.y_count == 0U) {
            continue;
          }
          id<MTLRenderPipelineState> pso =
              GetOrCreateMsaaColorUnpackPso(sc, active_color_pixel_formats[i]);
          MTL4RenderPassDescriptor* mrp = msaa_unpack_rp_descs[(sc >= 4U) ? 1U : 0U];
          if (pso == nil || mrp == nil) {
            continue;
          }
          EdramTierSyncParams params{};
          params.edram_base = sd.edram_base & (edram_tile_count - 1U);
          params.edram_pitch_tiles = pitch_tiles;
          params.width = w;
          params.height = rows.y_count;
          params.msaa_samples = static_cast<std::uint32_t>(sd.msaa_samples);
          params.format = static_cast<std::uint32_t>(sd.color_format);
          params.y_offset = rows.y_begin;
          const ConstantRingSlice param_slice =
              context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
          if (!param_slice.valid()) {
            continue;
          }
          std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

          const bool full_cover =
              (w == dst_tex.width && rows.y_begin == 0U && rows.y_count == dst_tex.height);
          mrp.colorAttachments[0].texture = dst_tex;
          mrp.colorAttachments[0].loadAction =
              full_cover ? MTLLoadActionDontCare
                         : (color_first_init[i] ? MTLLoadActionClear : MTLLoadActionLoad);
          mrp.colorAttachments[0].storeAction = MTLStoreActionStore;
          mrp.depthAttachment.texture = nil;
          mrp.depthAttachment.loadAction = MTLLoadActionDontCare;
          mrp.depthAttachment.storeAction = MTLStoreActionDontCare;
          mrp.stencilAttachment.texture = nil;
          mrp.stencilAttachment.loadAction = MTLLoadActionDontCare;
          mrp.stencilAttachment.storeAction = MTLStoreActionDontCare;
          mrp.renderTargetWidth = dst_tex.width;
          mrp.renderTargetHeight = dst_tex.height;
          mrp.defaultRasterSampleCount = sc;

          id<MTL4RenderCommandEncoder> renc = [cmd_buf renderCommandEncoderWithDescriptor:mrp];
          mrp.colorAttachments[0].texture = nil;
          if (renc == nil) {
            continue;
          }
          if (context->IsCaptureActive()) {
            renc.label = @"Xello-EdramUnpackTierBToTierAMsaaColor";
          }
          if (barrier_tracker != nullptr) {
            barrier_tracker->BeginEncoder(EncoderDomain::kRender);
            (void)EmitReadBarriersOnEncoder(renc, barrier_tracker, ResourceDomain::kEdramBuffer,
                                            GpuStage::kFragment, /*aliased_read=*/true);
          } else {
            [renc barrierAfterQueueStages:MTLStageFragment | MTLStageDispatch
                             beforeStages:MTLStageFragment
                        visibilityOptions:MTL4VisibilityOptionDevice |
                                          MTL4VisibilityOptionResourceAlias];
          }
          [fs_tbl setAddress:param_slice.gpu_address atIndex:0];
          [fs_tbl setAddress:raw_edram_addr atIndex:1];
          [renc setArgumentTable:fs_tbl atStages:MTLRenderStageFragment];
          [renc setRenderPipelineState:pso];
          [renc setViewport:MTLViewport{.originX = 0.0,
                                        .originY = static_cast<double>(rows.y_begin),
                                        .width = static_cast<double>(w),
                                        .height = static_cast<double>(rows.y_count),
                                        .znear = 0.0,
                                        .zfar = 1.0}];
          [renc setScissorRect:MTLScissorRect{
                                   .x = 0U, .y = rows.y_begin, .width = w, .height = rows.y_count}];
          [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
          if (barrier_tracker != nullptr) {
            barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment,
                                         /*resource_aliased=*/true);
            const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
                ResourceDomain::kRenderTarget, GpuStage::kFragment, GpuStage::kFragment,
                BarrierVisibility::kDeviceAndAlias);
            EmitBarrierOnEncoder(renc, prod);
          }
          [renc endEncoding];
          if (barrier_tracker != nullptr) {
            barrier_tracker->EndEncoder();
          }
          unpacked_any = true;
        }

        if (!rt0_and_depth_fused && unpack_depth && active_depth_texture != nil &&
            active_depth_texture.storageMode != MTLStorageModeMemoryless &&
            active_depth_texture.sampleCount > 1U && sync_msaa_depth_write_dss != nil) {
          id<MTLTexture> dst_dtex = active_depth_texture;
          const auto sc = static_cast<std::uint8_t>(dst_dtex.sampleCount);
          const EdramSurfaceDesc& dd = incoming_desc.depth_target;
          const std::uint32_t dd_w =
              (dd.pitch_pixels != 0U) ? std::min(width, dd.pitch_pixels) : width;
          const std::uint32_t dd_h =
              (dd.height_pixels != 0U) ? std::min(height, dd.height_pixels) : height;
          const std::uint32_t w =
              std::min<std::uint32_t>(dd_w, static_cast<std::uint32_t>(dst_dtex.width));
          const std::uint32_t h =
              std::min<std::uint32_t>(dd_h, static_cast<std::uint32_t>(dst_dtex.height));
          const std::uint32_t pitch_px = (dd.pitch_pixels != 0U) ? dd.pitch_pixels : w;
          const std::uint32_t pitch_tiles =
              std::max<std::uint32_t>(1U, EdramSurfacePitchTiles(pitch_px, dd.msaa_samples, false));
          const SyncRowRange rows =
              compute_unpack_rows(dd, pitch_tiles, h, depth_first_init, dst_dtex);
          id<MTLRenderPipelineState> pso = GetOrCreateMsaaDepthUnpackPso(sc);
          MTL4RenderPassDescriptor* mrp = msaa_unpack_rp_descs[(sc >= 4U) ? 1U : 0U];
          if (w > 0U && rows.y_count > 0U && pso != nil && mrp != nil) {
            EdramTierSyncParams params{};
            params.edram_base = dd.edram_base & (edram_tile_count - 1U);
            params.edram_pitch_tiles = pitch_tiles;
            params.width = w;
            params.height = rows.y_count;
            params.msaa_samples = static_cast<std::uint32_t>(dd.msaa_samples);
            params.format = static_cast<std::uint32_t>(dd.depth_format);
            params.y_offset = rows.y_begin;
            const ConstantRingSlice param_slice =
                context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
            if (param_slice.valid()) {
              std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));
              const bool full_cover =
                  (w == dst_dtex.width && rows.y_begin == 0U && rows.y_count == dst_dtex.height);
              const MTLLoadAction ds_load =
                  full_cover ? MTLLoadActionDontCare
                             : (depth_first_init ? MTLLoadActionClear : MTLLoadActionLoad);
              mrp.colorAttachments[0].texture = nil;
              mrp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
              mrp.colorAttachments[0].storeAction = MTLStoreActionDontCare;
              mrp.depthAttachment.texture = dst_dtex;
              mrp.depthAttachment.clearDepth = 1.0;
              mrp.depthAttachment.loadAction = ds_load;
              mrp.depthAttachment.storeAction = MTLStoreActionStore;
              mrp.stencilAttachment.texture = dst_dtex;
              mrp.stencilAttachment.clearStencil = 0U;
              mrp.stencilAttachment.loadAction = ds_load;
              mrp.stencilAttachment.storeAction = MTLStoreActionStore;
              mrp.renderTargetWidth = dst_dtex.width;
              mrp.renderTargetHeight = dst_dtex.height;
              mrp.defaultRasterSampleCount = sc;

              id<MTL4RenderCommandEncoder> renc = [cmd_buf renderCommandEncoderWithDescriptor:mrp];
              mrp.depthAttachment.texture = nil;
              mrp.stencilAttachment.texture = nil;
              if (renc != nil) {
                if (context->IsCaptureActive()) {
                  renc.label = @"Xello-EdramUnpackTierBToTierAMsaaDepth";
                }
                if (barrier_tracker != nullptr) {
                  barrier_tracker->BeginEncoder(EncoderDomain::kRender);
                  (void)EmitReadBarriersOnEncoder(renc, barrier_tracker,
                                                  ResourceDomain::kEdramBuffer, GpuStage::kFragment,
                                                  /*aliased_read=*/true);
                } else {
                  [renc barrierAfterQueueStages:MTLStageFragment | MTLStageDispatch
                                   beforeStages:MTLStageFragment
                              visibilityOptions:MTL4VisibilityOptionDevice |
                                                MTL4VisibilityOptionResourceAlias];
                }
                [fs_tbl setAddress:param_slice.gpu_address atIndex:0];
                [fs_tbl setAddress:raw_edram_addr atIndex:1];
                [renc setArgumentTable:fs_tbl atStages:MTLRenderStageFragment];
                [renc setRenderPipelineState:pso];
                [renc setDepthStencilState:sync_msaa_depth_write_dss];
                [renc setViewport:MTLViewport{.originX = 0.0,
                                              .originY = static_cast<double>(rows.y_begin),
                                              .width = static_cast<double>(w),
                                              .height = static_cast<double>(rows.y_count),
                                              .znear = 0.0,
                                              .zfar = 1.0}];
                [renc setScissorRect:MTLScissorRect{.x = 0U,
                                                    .y = rows.y_begin,
                                                    .width = w,
                                                    .height = rows.y_count}];
                [renc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
                if (barrier_tracker != nullptr) {
                  barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment,
                                               /*resource_aliased=*/true);
                  const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
                      ResourceDomain::kRenderTarget, GpuStage::kFragment, GpuStage::kFragment,
                      BarrierVisibility::kDeviceAndAlias);
                  EmitBarrierOnEncoder(renc, prod);
                }
                [renc endEncoding];
                if (barrier_tracker != nullptr) {
                  barrier_tracker->EndEncoder();
                }
                unpacked_any = true;
              }
            }
          }
        }

        if (!any_1x_work) {
          if (unpacked_any) {
            ++stats.tier_b_to_a_unpacks;
          }
          return unpacked_any;
        }
      }

      id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
      if (comp_enc == nil) {
        if (unpacked_any) {
          ++stats.tier_b_to_a_unpacks;
        }
        return unpacked_any;
      }
      if (context->IsCaptureActive()) {
        comp_enc.label = @"Xello-EdramUnpackTierBToTierA";
      }

      if (barrier_tracker != nullptr) {
        barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
        (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kEdramBuffer,
                                        GpuStage::kDispatch, /*aliased_read=*/true);
      } else {
        [comp_enc
            barrierAfterQueueStages:MTLStageFragment | MTLStageDispatch
                       beforeStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
      }

      id<MTL4ArgumentTable> comp_tbl = context->impl()->compute_argument_table;

      // Guard against WAR on color_staging_buf / depth_staging_buf from any preceding encoder.
      [comp_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                           beforeStages:MTLStageDispatch
                      visibilityOptions:MTL4VisibilityOptionNone];

      for (std::uint32_t i = 0U; i < 4U; ++i) {
        if (!unpack_color_mask[i] || active_color_textures[i] == nil ||
            active_color_textures[i].storageMode == MTLStorageModeMemoryless ||
            active_color_textures[i].sampleCount != 1U) {
          continue;
        }
        const EdramSurfaceDesc& sd = incoming_desc.color_targets[i];
        const std::uint32_t sd_w =
            (sd.pitch_pixels != 0U) ? std::min(width, sd.pitch_pixels) : width;
        const std::uint32_t sd_h =
            (sd.height_pixels != 0U) ? std::min(height, sd.height_pixels) : height;
        const std::uint32_t w = std::min<std::uint32_t>(
            sd_w, static_cast<std::uint32_t>(active_color_textures[i].width));
        const std::uint32_t h = std::min<std::uint32_t>(
            sd_h, static_cast<std::uint32_t>(active_color_textures[i].height));
        if (w == 0U || h == 0U) {
          continue;
        }
        const bool is_64bpp = IsColorRenderTargetFormat64Bpp(sd.color_format);
        const std::uint32_t pitch_px = (sd.pitch_pixels != 0U) ? sd.pitch_pixels : w;
        const std::uint32_t pitch_tiles = std::max<std::uint32_t>(
            1U, EdramSurfacePitchTiles(pitch_px, sd.msaa_samples, is_64bpp));
        const SyncRowRange rows =
            compute_unpack_rows(sd, pitch_tiles, h, color_first_init[i], active_color_textures[i]);
        if (rows.y_count == 0U) {
          continue;
        }

        std::uint32_t bpp = 4U;
        const std::uint32_t fmt_kind = MtlColorFormatKind(active_color_pixel_formats[i], &bpp);
        const std::uint32_t row_bytes = xello::base::AlignUp(w * bpp, k_color_staging_row_align);
        const std::uint32_t buf_pitch_px = row_bytes / bpp;
        if (!EnsureColorStagingBuffer(static_cast<std::size_t>(row_bytes) *
                                      static_cast<std::size_t>(rows.y_count))) {
          continue;
        }

        EdramTierSyncParams params{};
        params.edram_base = sd.edram_base & (edram_tile_count - 1U);
        params.edram_pitch_tiles = pitch_tiles;
        params.width = w;
        params.height = rows.y_count;
        params.msaa_samples = static_cast<std::uint32_t>(sd.msaa_samples);
        params.format = static_cast<std::uint32_t>(sd.color_format);
        params.mtl_pixel_format_kind = fmt_kind;
        params.buffer_pitch_pixels = buf_pitch_px;
        params.y_offset = rows.y_begin;

        const ConstantRingSlice param_slice =
            context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
        if (!param_slice.valid()) {
          continue;
        }
        std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

        [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
        [comp_tbl setAddress:raw_edram_addr atIndex:1];
        [comp_tbl setAddress:color_staging_buf.gpuAddress atIndex:2];
        [comp_enc setArgumentTable:comp_tbl];
        [comp_enc setComputePipelineState:sync_rov_to_tier_a_color_buf_pso];
        [comp_enc dispatchThreads:MTLSizeMake(w, rows.y_count, 1)
            threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        if (barrier_tracker != nullptr) {
          barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kDispatch);
          (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kStagingBuffer,
                                          GpuStage::kBlit);
        } else {
          [comp_enc barrierAfterEncoderStages:MTLStageDispatch
                          beforeEncoderStages:MTLStageBlit
                            visibilityOptions:MTL4VisibilityOptionDevice];
        }

        [comp_enc copyFromBuffer:color_staging_buf
                    sourceOffset:0
               sourceBytesPerRow:static_cast<NSUInteger>(row_bytes)
             sourceBytesPerImage:0
                      sourceSize:MTLSizeMake(w, rows.y_count, 1)
                       toTexture:active_color_textures[i]
                destinationSlice:0
                destinationLevel:0
               destinationOrigin:MTLOriginMake(0, rows.y_begin, 0)];
        color_staging_last_used_fence =
            std::max(color_staging_last_used_fence, context->LastSubmittedFenceValue() + 1U);
        // Unconditional WAR barrier so subsequent MRT iterations do not overwrite color_staging_buf
        // before this blit finishes reading it.
        [comp_enc barrierAfterEncoderStages:MTLStageBlit
                        beforeEncoderStages:MTLStageDispatch
                          visibilityOptions:MTL4VisibilityOptionNone];
        unpacked_any = true;
      }

      if (unpack_depth && active_depth_texture != nil &&
          active_depth_texture.storageMode != MTLStorageModeMemoryless &&
          active_depth_texture.sampleCount == 1U) {
        const EdramSurfaceDesc& dd = incoming_desc.depth_target;
        const std::uint32_t dd_w =
            (dd.pitch_pixels != 0U) ? std::min(width, dd.pitch_pixels) : width;
        const std::uint32_t dd_h =
            (dd.height_pixels != 0U) ? std::min(height, dd.height_pixels) : height;
        const std::uint32_t w =
            std::min<std::uint32_t>(dd_w, static_cast<std::uint32_t>(active_depth_texture.width));
        const std::uint32_t h =
            std::min<std::uint32_t>(dd_h, static_cast<std::uint32_t>(active_depth_texture.height));
        const std::uint32_t pitch_px = (dd.pitch_pixels != 0U) ? dd.pitch_pixels : w;
        const std::uint32_t pitch_tiles =
            std::max<std::uint32_t>(1U, EdramSurfacePitchTiles(pitch_px, dd.msaa_samples, false));
        const SyncRowRange rows =
            compute_unpack_rows(dd, pitch_tiles, h, depth_first_init, active_depth_texture);
        if (w > 0U && rows.y_count > 0U) {
          const std::uint32_t buf_pitch = xello::base::AlignUp(w, k_depth_staging_pitch_align);
          const std::size_t staging_pixels =
              static_cast<std::size_t>(buf_pitch) * static_cast<std::size_t>(rows.y_count);
          if (EnsureDepthStagingBuffers(staging_pixels)) {
            EdramTierSyncParams params{};
            params.edram_base = dd.edram_base & (edram_tile_count - 1U);
            params.edram_pitch_tiles = pitch_tiles;
            params.width = w;
            params.height = rows.y_count;
            params.msaa_samples = static_cast<std::uint32_t>(dd.msaa_samples);
            params.format = static_cast<std::uint32_t>(dd.depth_format);
            params.buffer_pitch_pixels = buf_pitch;
            params.y_offset = rows.y_begin;

            const ConstantRingSlice param_slice =
                context->AllocateConstants(sizeof(EdramTierSyncParams), 16U);
            if (param_slice.valid()) {
              std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));
              [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
              [comp_tbl setAddress:raw_edram_addr atIndex:1];
              [comp_tbl setAddress:depth_staging_buf.gpuAddress atIndex:2];
              [comp_tbl setAddress:stencil_staging_buf.gpuAddress atIndex:3];
              [comp_enc setArgumentTable:comp_tbl];
              [comp_enc setComputePipelineState:sync_rov_to_tier_a_depth_buf_pso];
              [comp_enc dispatchThreads:MTLSizeMake(w, rows.y_count, 1)
                  threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

              if (barrier_tracker != nullptr) {
                barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kDispatch);
                (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker,
                                                ResourceDomain::kStagingBuffer, GpuStage::kBlit);
              } else {
                [comp_enc barrierAfterEncoderStages:MTLStageDispatch
                                beforeEncoderStages:MTLStageBlit
                                  visibilityOptions:MTL4VisibilityOptionDevice];
              }

              const MTLSize copy_size = MTLSizeMake(w, rows.y_count, 1);
              const MTLOrigin dst_origin = MTLOriginMake(0, rows.y_begin, 0);
              [comp_enc copyFromBuffer:depth_staging_buf
                          sourceOffset:0
                     sourceBytesPerRow:static_cast<NSUInteger>(buf_pitch) * sizeof(float)
                   sourceBytesPerImage:0
                            sourceSize:copy_size
                             toTexture:active_depth_texture
                      destinationSlice:0
                      destinationLevel:0
                     destinationOrigin:dst_origin
                               options:MTLBlitOptionDepthFromDepthStencil];
              [comp_enc copyFromBuffer:stencil_staging_buf
                          sourceOffset:0
                     sourceBytesPerRow:static_cast<NSUInteger>(buf_pitch)
                   sourceBytesPerImage:0
                            sourceSize:copy_size
                             toTexture:active_depth_texture
                      destinationSlice:0
                      destinationLevel:0
                     destinationOrigin:dst_origin
                               options:MTLBlitOptionStencilFromDepthStencil];
              depth_staging_last_used_fence =
                  std::max(depth_staging_last_used_fence, context->LastSubmittedFenceValue() + 1U);
              unpacked_any = true;
            }
          }
        }
      }

      if (unpacked_any) {
        if (barrier_tracker != nullptr) {
          barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kBlit,
                                       /*resource_aliased=*/true);
          const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
              ResourceDomain::kRenderTarget, GpuStage::kBlit, GpuStage::kFragment,
              BarrierVisibility::kDeviceAndAlias);
          EmitBarrierOnEncoder(comp_enc, prod);
        } else {
          [comp_enc
              barrierAfterStages:MTLStageBlit
               beforeQueueStages:MTLStageFragment
               visibilityOptions:MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias];
        }
        ++stats.tier_b_to_a_unpacks;
      }

      [comp_enc endEncoding];
      if (barrier_tracker != nullptr) {
        barrier_tracker->EndEncoder();
      }
    }
    return unpacked_any;
  }

  void UpdateMemoryStats() noexcept {
    std::uint64_t memless_bytes = 0U;
    std::uint64_t priv_bytes = 0U;
    for (const auto& [key, surf] : surface_cache) {
      (void)key;
      if (surf.memoryless) {
        memless_bytes += surf.allocated_bytes;
      } else {
        priv_bytes += surf.allocated_bytes;
      }
    }
    stats.memoryless_resident_bytes = memless_bytes;
    stats.private_resident_bytes = priv_bytes;
    stats.staging_buffer_bytes = static_cast<std::uint64_t>(depth_staging_bytes) +
                                 static_cast<std::uint64_t>(color_staging_bytes);
  }

  void TrimIdleStagingBuffers() {
    if (context == nullptr || context->impl() == nullptr) {
      return;
    }
    if (depth_staging_bytes <= k_edram_staging_trim_threshold_bytes &&
        color_staging_bytes <= k_edram_staging_trim_threshold_bytes) {
      return;
    }
    const std::uint64_t cur_frame = CurrentContextFrame();
    bool trimmed_any = false;

    if ((depth_staging_buf != nil || stencil_staging_buf != nil) &&
        depth_staging_bytes > k_edram_staging_trim_threshold_bytes &&
        cur_frame >= depth_staging_last_used_frame + k_edram_staging_idle_frames) {
      if (depth_staging_buf != nil) {
        context->impl()->RetireAllocation(depth_staging_buf, depth_staging_last_used_fence);
        depth_staging_buf = nil;
      }
      if (stencil_staging_buf != nil) {
        context->impl()->RetireAllocation(stencil_staging_buf, depth_staging_last_used_fence);
        stencil_staging_buf = nil;
      }
      depth_staging_pixels = 0U;
      depth_staging_bytes = 0U;
      depth_staging_last_used_fence = 0U;
      depth_staging_last_used_frame = 0U;
      ++stats.staging_trims;
      trimmed_any = true;
    }

    if (color_staging_buf != nil && color_staging_bytes > k_edram_staging_trim_threshold_bytes &&
        cur_frame >= color_staging_last_used_frame + k_edram_staging_idle_frames) {
      context->impl()->RetireAllocation(color_staging_buf, color_staging_last_used_fence);
      color_staging_buf = nil;
      color_staging_bytes = 0U;
      color_staging_last_used_fence = 0U;
      color_staging_last_used_frame = 0U;
      ++stats.staging_trims;
      trimmed_any = true;
    }

    if (trimmed_any) {
      stats.staging_buffer_bytes = static_cast<std::uint64_t>(depth_staging_bytes) +
                                   static_cast<std::uint64_t>(color_staging_bytes);
    }
  }

  void EvictSurfacesIfNeeded(bool reserve_one_slot = false) {
    TrimIdleStagingBuffers();

    const std::uint32_t cap = std::max<std::uint32_t>(config.max_cached_surfaces, 8U);
    const std::size_t count_limit =
        reserve_one_slot ? static_cast<std::size_t>(cap - 1U) : static_cast<std::size_t>(cap);
    if (stats.private_resident_bytes <= config.max_private_resident_bytes &&
        surface_cache.size() <= count_limit) {
      return;
    }
    const std::uint64_t submitted = context->LastSubmittedFenceValue();

    while (stats.private_resident_bytes > config.max_private_resident_bytes ||
           surface_cache.size() > count_limit) {
      const bool over_byte_budget =
          (stats.private_resident_bytes > config.max_private_resident_bytes);
      const bool over_count_cap = (surface_cache.size() > count_limit);

      auto oldest = surface_cache.end();
      for (auto it = surface_cache.begin(); it != surface_cache.end(); ++it) {
        if (it->second.last_used_fence > submitted) {
          // Still referenced by the current uncommitted frame; never evict mid-frame.
          continue;
        }
        if (over_byte_budget && !over_count_cap && it->second.memoryless) {
          // Memoryless transient surfaces consume 0 private UMA bytes.
          continue;
        }
        bool in_use = (it->second.texture == active_depth_texture);
        for (std::uint32_t i = 0U; i < 4U && !in_use; ++i) {
          if (it->second.texture == active_color_textures[i] ||
              it->second.texture == active_resolve_textures[i]) {
            in_use = true;
          }
        }
        if (in_use) {
          continue;
        }
        if (oldest == surface_cache.end()) {
          oldest = it;
          continue;
        }
        if (over_byte_budget && oldest->second.memoryless && !it->second.memoryless) {
          oldest = it;
          continue;
        }
        if (over_byte_budget && !oldest->second.memoryless && it->second.memoryless) {
          continue;
        }
        if (it->second.last_used_seq < oldest->second.last_used_seq) {
          oldest = it;
        }
      }
      if (oldest == surface_cache.end()) {
        break;
      }
      id<MTLTexture> evicted_tex = oldest->second.texture;
      const std::uint64_t retire_fence = oldest->second.last_used_fence;
      const std::uint64_t evicted_bytes = oldest->second.allocated_bytes;
      const bool evicted_memoryless = oldest->second.memoryless;
      if (!evicted_memoryless && evicted_tex != nil) {
        context->impl()->RetireAllocation(evicted_tex, retire_fence);
      }
      if (oldest->second.stencil_view != nil) {
        context->impl()->RetireAllocation(oldest->second.stencil_view, retire_fence);
      }
      if (evicted_tex != nil) {
        InvalidateTileTierAOwnerForTexture((__bridge const void*)evicted_tex);
        std::erase_if(live_tier_a_surfaces, [&](const LiveTierASurfaceRecord& rec) noexcept {
          return rec.texture == evicted_tex;
        });
      }
      surface_cache.erase(oldest);
      if (evicted_memoryless) {
        stats.memoryless_resident_bytes = (stats.memoryless_resident_bytes >= evicted_bytes)
                                              ? (stats.memoryless_resident_bytes - evicted_bytes)
                                              : 0U;
      } else {
        stats.private_resident_bytes = (stats.private_resident_bytes >= evicted_bytes)
                                           ? (stats.private_resident_bytes - evicted_bytes)
                                           : 0U;
      }
      ++stats.surface_evictions;
    }
  }

  CachedEdramSurface* GetOrCreateSurface(std::uint32_t edram_base, std::uint32_t width,
                                         std::uint32_t height, std::uint8_t sample_count,
                                         MTLPixelFormat pixel_format, bool is_depth,
                                         bool memoryless, std::uint32_t attachment_slot = 0U) {
    const std::uint32_t w = std::clamp(width, k_min_edram_dim, k_max_edram_dim);
    const std::uint32_t h = std::clamp(height, k_min_edram_dim, k_max_edram_dim);
    const std::uint8_t sc = (sample_count == 4U || sample_count == 2U) ? sample_count : 1U;
    const SurfaceCacheKey key{
        .edram_base = memoryless ? attachment_slot : (edram_base & (edram_tile_count - 1U)),
        .width = w,
        .height = h,
        .sample_count = sc,
        .pixel_format = static_cast<std::uint16_t>(pixel_format),
        .is_depth = is_depth,
        .memoryless = memoryless,
    };

    if (const auto it = surface_cache.find(key); it != surface_cache.end()) {
      it->second.last_used_seq = ++use_seq;
      it->second.last_used_fence = context->LastSubmittedFenceValue() + 1U;
      return &it->second;
    }

    EvictSurfacesIfNeeded(/*reserve_one_slot=*/true);

    @autoreleasepool {
      id<MTLDevice> device = context->impl()->device;
      MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
      desc.textureType = (sc > 1U) ? MTLTextureType2DMultisample : MTLTextureType2D;
      desc.pixelFormat = pixel_format;
      desc.width = w;
      desc.height = h;
      desc.depth = 1U;
      desc.mipmapLevelCount = 1U;
      desc.arrayLength = 1U;
      desc.sampleCount = sc;
      desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;

      if (memoryless) {
        desc.storageMode = MTLStorageModeMemoryless;
        desc.usage = MTLTextureUsageRenderTarget;
      } else {
        desc.storageMode = MTLStorageModePrivate;
        desc.compressionType = MTLTextureCompressionTypeLossless;
        desc.allowGPUOptimizedContents = YES;
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        if (is_depth) {
          desc.usage |= MTLTextureUsagePixelFormatView;
        }
      }

      id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
      if (tex == nil) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "EdramManager: failed to allocate {} {}x{} {}x surface (fmt={})",
                        memoryless ? "memoryless" : "private", w, h, sc,
                        static_cast<std::uint32_t>(pixel_format));
        return nullptr;
      }

      tex.label = [NSString
          stringWithFormat:@"Xello-eDRAM-%s-%s-%ux%u-%ux-b%u", is_depth ? "Depth" : "Color",
                           memoryless ? "Memoryless" : "PrivateLossless", w, h, sc, edram_base];

      const auto alloc_bytes = static_cast<std::uint64_t>([tex allocatedSize]);
      id<MTLTexture> stencil_view = nil;
      if (!memoryless) {
        context->impl()->AddResidentAllocation(tex);
        if (is_depth && pixel_format == MTLPixelFormatDepth32Float_Stencil8) {
          stencil_view = [tex newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8];
          if (stencil_view != nil) {
            stencil_view.label = @"Xello-eDRAM-X32Stencil8View";
            context->impl()->AddResidentAllocation(stencil_view);
          }
        }
      }

      if (memoryless) {
        if (is_depth) {
          ++stats.memoryless_depth_allocations;
        } else {
          ++stats.memoryless_color_allocations;
        }
      } else {
        if (is_depth) {
          ++stats.private_depth_allocations;
        } else {
          ++stats.private_color_allocations;
        }
      }

      CachedEdramSurface entry{
          .texture = tex,
          .stencil_view = stencil_view,
          .allocated_bytes = alloc_bytes,
          .last_used_seq = ++use_seq,
          .last_used_fence = context->LastSubmittedFenceValue() + 1U,
          .memoryless = memoryless,
          .is_depth = is_depth,
      };
      const auto [ins_it, inserted] = surface_cache.emplace(key, std::move(entry));
      if (!inserted) {
        if (!memoryless) {
          context->impl()->RetireAllocation(tex, 0U);
          if (stencil_view != nil) {
            context->impl()->RetireAllocation(stencil_view, 0U);
          }
        }
        return &ins_it->second;
      }
      if (memoryless) {
        stats.memoryless_resident_bytes += alloc_bytes;
      } else {
        stats.private_resident_bytes += alloc_bytes;
      }
      EvictSurfacesIfNeeded(/*reserve_one_slot=*/false);
      return &ins_it->second;
    }
  }

  id<MTLRenderPipelineState> GetOrCreateTileResolvePso(std::uint32_t rt_index) {
    if (rt_index >= 4U || resolve_library == nil || compiler == nil) {
      return nil;
    }
    const TilePsoKey key{
        .rt_index = static_cast<std::uint8_t>(rt_index),
        .sample_count = active_pass.sample_count,
        .color_formats =
            {
                static_cast<std::uint16_t>(active_color_pixel_formats[0]),
                static_cast<std::uint16_t>(active_color_pixel_formats[1]),
                static_cast<std::uint16_t>(active_color_pixel_formats[2]),
                static_cast<std::uint16_t>(active_color_pixel_formats[3]),
            },
    };
    if (const auto it = tile_psos.find(key); it != tile_psos.end()) {
      return it->second;
    }

    @autoreleasepool {
      MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
      fn_desc.library = resolve_library;
      fn_desc.name = TileResolveEntryNameForRt(rt_index);

      MTL4TileRenderPipelineDescriptor* tile_desc = [[MTL4TileRenderPipelineDescriptor alloc] init];
      tile_desc.tileFunctionDescriptor = fn_desc;
      tile_desc.rasterSampleCount = std::max<NSUInteger>(1U, active_pass.sample_count);
      tile_desc.threadgroupSizeMatchesTileSize = YES;
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        if (active_color_pixel_formats[i] != MTLPixelFormatInvalid) {
          tile_desc.colorAttachments[i].pixelFormat = active_color_pixel_formats[i];
        }
      }
      tile_desc.label = [NSString
          stringWithFormat:@"Xello-EdramTileResolve-RT%u-%ux", rt_index, active_pass.sample_count];

      NSError* err = nil;
      id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:tile_desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
      if (pso == nil) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "EdramManager: tile resolve PSO build failed (RT{} {}x): {}", rt_index,
                        active_pass.sample_count,
                        (err != nil && err.localizedDescription != nil)
                            ? [err.localizedDescription UTF8String]
                            : "unknown");
        return nil;
      }

      tile_psos.emplace(key, pso);
      ++stats.tile_pso_compilations;
      return pso;
    }
  }

  id<MTLComputePipelineState> BuildComputePso(NSString* fn_name, NSString* label) {
    if (resolve_library == nil || compiler == nil) {
      return nil;
    }
    MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
    fn_desc.library = resolve_library;
    fn_desc.name = fn_name;

    MTL4ComputePipelineDescriptor* desc = [[MTL4ComputePipelineDescriptor alloc] init];
    desc.computeFunctionDescriptor = fn_desc;
    desc.label = label;

    NSError* err = nil;
    id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
    if (pso == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu, "EdramManager: compute PSO '{}' failed: {}",
                      [fn_name UTF8String],
                      (err != nil&& err.localizedDescription != nil)
                          ? [err.localizedDescription UTF8String]
                          : "unknown");
      return nil;
    }
    ++stats.compute_pso_compilations;
    return pso;
  }

  bool EnsureDepthStagingBuffers(std::size_t pixel_count) {
    depth_staging_last_used_frame = CurrentContextFrame();
    if (pixel_count <= depth_staging_pixels && depth_staging_buf != nil &&
        stencil_staging_buf != nil) {
      return true;
    }
    @autoreleasepool {
      id<MTLDevice> device = context->impl()->device;
      if (depth_staging_buf != nil) {
        context->impl()->RetireAllocation(depth_staging_buf, depth_staging_last_used_fence);
        depth_staging_buf = nil;
      }
      if (stencil_staging_buf != nil) {
        context->impl()->RetireAllocation(stencil_staging_buf, depth_staging_last_used_fence);
        stencil_staging_buf = nil;
      }
      depth_staging_last_used_fence = 0U;

      const std::size_t alloc_pixels = std::max<std::size_t>(pixel_count, 65536U);
      const MTLResourceOptions opts =
          MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
      depth_staging_buf = [device newBufferWithLength:alloc_pixels * sizeof(float) options:opts];
      stencil_staging_buf = [device newBufferWithLength:alloc_pixels options:opts];
      if (depth_staging_buf == nil || stencil_staging_buf == nil) {
        depth_staging_buf = nil;
        stencil_staging_buf = nil;
        depth_staging_pixels = 0U;
        depth_staging_bytes = 0U;
        UpdateMemoryStats();
        return false;
      }
      depth_staging_buf.label = @"Xello-eDRAM-DepthStaging";
      stencil_staging_buf.label = @"Xello-eDRAM-StencilStaging";
      context->impl()->AddResidentAllocation(depth_staging_buf);
      context->impl()->AddResidentAllocation(stencil_staging_buf);
      depth_staging_pixels = alloc_pixels;
      depth_staging_bytes =
          std::max<std::size_t>(alloc_pixels * (sizeof(float) + 1U),
                                static_cast<std::size_t>(depth_staging_buf.allocatedSize +
                                                         stencil_staging_buf.allocatedSize));
      UpdateMemoryStats();
      return true;
    }
  }
};

EdramManager::EdramManager() : impl_(std::make_unique<Impl>()) {}

EdramManager::~EdramManager() {
  try {
    Shutdown();
  } catch (const std::exception& e) {
    (void)std::fputs("EdramManager::~EdramManager suppressed exception: ", stderr);
    (void)std::fputs(e.what(), stderr);
    (void)std::fputc('\n', stderr);
  } catch (...) {
    (void)std::fputs("EdramManager::~EdramManager suppressed unknown exception\n", stderr);
  }
}

bool EdramManager::Initialize(Metal4Context* context, xello::memory::Memory* memory,
                              const EdramManagerConfig& config) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "metal4_edram_manager_init");

  RegisterEdramModeCVar();

  if (impl_->initialized) {
    Shutdown();
  }

  if (context == nullptr || !context->IsInitialized() || context->impl() == nullptr ||
      context->impl()->device == nil) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "EdramManager: valid initialized Metal4Context required");
    return false;
  }

  @autoreleasepool {
    impl_->context = context;
    impl_->memory = memory;
    impl_->config = config;
    impl_->own_tier_policy.Reset();
    impl_->live_tier_a_surfaces.clear();
    impl_->stats = EdramManagerStats{};

    id<MTLDevice> device = context->impl()->device;
    MTL4CompilerDescriptor* comp_desc = [[MTL4CompilerDescriptor alloc] init];
    comp_desc.label = @"Xello-EdramShaderCompiler";
    NSError* comp_err = nil;
    impl_->compiler = [device newCompilerWithDescriptor:comp_desc error:&comp_err];
    if (impl_->compiler == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramManager: newCompilerWithDescriptor failed: {}",
                      (comp_err != nil && comp_err.localizedDescription != nil)
                          ? [comp_err.localizedDescription UTF8String]
                          : "unknown");
      Shutdown();
      return false;
    }

    NSArray<NSString*>* required_fns = @[
      @"edram_tile_resolve_color",
      @"edram_tile_resolve_color_rt1",
      @"edram_tile_resolve_color_rt2",
      @"edram_tile_resolve_color_rt3",
      @"edram_resolve_depth_compute",
      @"edram_resolve_depth_msaa_compute",
      @"edram_resolve_depth_buffer_compute",
      @"edram_upload_depth_compute",
    ];
    std::string load_err;
    impl_->resolve_library = LoadBuiltinMetalLibrary(
        device, impl_->compiler, "edram/edram_tile_resolve.metal", required_fns, &load_err);
    if (impl_->resolve_library == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramManager: failed to load edram_tile_resolve.metal: {}", load_err);
      Shutdown();
      return false;
    }

    impl_->depth_resolve_1x_pso =
        impl_->BuildComputePso(@"edram_resolve_depth_compute", @"Xello-DepthResolve1x");
    impl_->depth_resolve_msaa_pso =
        impl_->BuildComputePso(@"edram_resolve_depth_msaa_compute", @"Xello-DepthResolveMSAA");
    impl_->depth_resolve_buf_pso =
        impl_->BuildComputePso(@"edram_resolve_depth_buffer_compute", @"Xello-DepthResolveBuf");
    impl_->depth_upload_pso =
        impl_->BuildComputePso(@"edram_upload_depth_compute", @"Xello-DepthUpload");
    if (impl_->depth_resolve_1x_pso == nil || impl_->depth_resolve_msaa_pso == nil ||
        impl_->depth_resolve_buf_pso == nil || impl_->depth_upload_pso == nil) {
      Shutdown();
      return false;
    }

    impl_->tile_psos.reserve(32U);
    impl_->surface_cache.reserve(32U);
    impl_->live_tier_a_surfaces.reserve(16U);
    impl_->sync_scratch.reserve(16U);
    impl_->sync_row_ranges.reserve(16U);
    impl_->retained_tier_a_surfaces.reserve(16U);
    for (std::size_t si = 0U; si < impl_->render_pass_descs.size(); ++si) {
      MTL4RenderPassDescriptor* rp_slot = [[MTL4RenderPassDescriptor alloc] init];
      rp_slot.supportColorAttachmentMapping = YES;
      const std::uint8_t sc = (si == 2U) ? 4U : ((si == 1U) ? 2U : 1U);
      rp_slot.defaultRasterSampleCount = sc;
      // Pre-program exact Xenos 2x/4x MSAA sample positions once per descriptor slot (slot 0 for
      // 1x never programs custom positions, avoiding macOS 27 4x -> 1x validation assertions).
      if (sc >= 2U && device.areProgrammableSamplePositionsSupported) {
        const MsaaSamples ms = (sc == 4U) ? MsaaSamples::k4X : MsaaSamples::k2X;
        const auto positions = GetXenosMsaaSamplePositions(ms);
        if (positions.size() == sc && positions.size() <= 4U) {
          std::array<MTLSamplePosition, 4U> mtl_positions{};
          for (std::size_t pi = 0U; pi < positions.size(); ++pi) {
            mtl_positions[pi] = MTLSamplePositionMake(positions[pi].x, positions[pi].y);
          }
          [rp_slot setSamplePositions:mtl_positions.data() count:positions.size()];
        }
      }
      impl_->render_pass_descs[si] = rp_slot;
    }
    for (std::size_t si = 0U; si < impl_->msaa_unpack_rp_descs.size(); ++si) {
      MTL4RenderPassDescriptor* mrp = [[MTL4RenderPassDescriptor alloc] init];
      mrp.supportColorAttachmentMapping = NO;
      const MsaaSamples ms = (si == 0U) ? MsaaSamples::k2X : MsaaSamples::k4X;
      const std::uint8_t sc = (si == 0U) ? 2U : 4U;
      mrp.defaultRasterSampleCount = sc;
      if (device.areProgrammableSamplePositionsSupported) {
        const auto positions = GetXenosMsaaSamplePositions(ms);
        if (positions.size() == sc && positions.size() <= 4U) {
          std::array<MTLSamplePosition, 4U> mtl_positions{};
          for (std::size_t pi = 0U; pi < positions.size(); ++pi) {
            mtl_positions[pi] = MTLSamplePositionMake(positions[pi].x, positions[pi].y);
          }
          [mrp setSamplePositions:mtl_positions.data() count:positions.size()];
        }
      }
      impl_->msaa_unpack_rp_descs[si] = mrp;
    }
    for (std::size_t si = 0U; si < impl_->depth_rect_clear_rp_descs.size(); ++si) {
      MTL4RenderPassDescriptor* drp = [[MTL4RenderPassDescriptor alloc] init];
      drp.supportColorAttachmentMapping = NO;
      const std::uint8_t sc = (si == 2U) ? 4U : ((si == 1U) ? 2U : 1U);
      drp.defaultRasterSampleCount = sc;
      impl_->depth_rect_clear_rp_descs[si] = drp;
    }
    impl_->render_pass_desc = impl_->render_pass_descs[0];
    impl_->initialized = true;
    return true;
  }
}

void EdramManager::Shutdown() {
  if (!impl_) {
    return;
  }
  if (impl_->initialized) {
    const EdramTierPolicyStats pstats = impl_->ActiveTierPolicy().Stats();
    if ((pstats.tier_a_passes + pstats.tier_b_passes) > 0U) {
      const EdramRovStats rstats =
          (impl_->rov_engine != nullptr) ? impl_->rov_engine->Stats() : EdramRovStats{};
      std::array<char, 512U> reasons_buf{};
      std::size_t pos = 0U;
      for (std::uint32_t bit = 0U; bit < edram_escalation_reason_bit_count; ++bit) {
        const std::uint64_t cnt = pstats.escalation_reason_counts[bit];
        if (cnt == 0U || pos + 1U >= reasons_buf.size()) {
          continue;
        }
        const std::string_view name = EdramEscalationReasonBitName(bit);
        const int written =
            std::snprintf(reasons_buf.data() + pos, reasons_buf.size() - pos, "%s%.*s=%llu",
                          (pos > 0U) ? ", " : "", static_cast<int>(name.size()), name.data(),
                          static_cast<unsigned long long>(cnt));
        if (written > 0) {
          pos = std::min(pos + static_cast<std::size_t>(written), reasons_buf.size() - 1U);
        }
      }
      const std::string_view reasons_view =
          (pos > 0U) ? std::string_view(reasons_buf.data(), pos) : std::string_view("none");
      XELLO_LOG_INFO(xello::base::LogCategory::kGpu,
                     "EdramManager summary: tier_a_passes={} tier_b_passes={} "
                     "escalations_to_tier_b={} tier_a_to_b_transitions={} (mat={}) "
                     "tier_b_to_a_transitions={} (unpack={}) imageblock_cached_passes={} "
                     "direct_rov_passes={} escalation_reasons=[{}]",
                     pstats.tier_a_passes, pstats.tier_b_passes, pstats.escalations_to_tier_b,
                     pstats.tier_a_to_b_transitions, impl_->stats.tier_a_to_b_materializations,
                     pstats.tier_b_to_a_transitions, impl_->stats.tier_b_to_a_unpacks,
                     rstats.imageblock_cached_passes, rstats.direct_rov_passes, reasons_view);
    }
  }
  @autoreleasepool {
    if (impl_->context != nullptr && impl_->context->IsInitialized()) {
      impl_->context->WaitForIdle(5000U);
      for (auto& [key, surf] : impl_->surface_cache) {
        (void)key;
        if (!surf.memoryless && surf.texture != nil) {
          impl_->context->impl()->RetireAllocation(surf.texture, surf.last_used_fence);
        }
        if (surf.stencil_view != nil) {
          impl_->context->impl()->RetireAllocation(surf.stencil_view, surf.last_used_fence);
        }
      }
      if (impl_->depth_staging_buf != nil) {
        impl_->context->impl()->RetireAllocation(impl_->depth_staging_buf,
                                                 impl_->depth_staging_last_used_fence);
      }
      if (impl_->stencil_staging_buf != nil) {
        impl_->context->impl()->RetireAllocation(impl_->stencil_staging_buf,
                                                 impl_->depth_staging_last_used_fence);
      }
      if (impl_->color_staging_buf != nil) {
        impl_->context->impl()->RetireAllocation(impl_->color_staging_buf,
                                                 impl_->color_staging_last_used_fence);
      }
      (void)impl_->context->DrainCompletedRetirements();
    }
    impl_->live_tier_a_surfaces.clear();
    impl_->sync_scratch.clear();
    impl_->sync_row_ranges.clear();
    impl_->retained_tier_a_surfaces.clear();
    impl_->tile_tier_a_owner.fill(nullptr);
    impl_->surface_cache.clear();
    impl_->stats.memoryless_resident_bytes = 0U;
    impl_->stats.private_resident_bytes = 0U;
    impl_->stats.staging_buffer_bytes = 0U;
    impl_->tile_psos.clear();
    impl_->active_color_textures.fill(nil);
    impl_->active_resolve_textures.fill(nil);
    impl_->active_color_pixel_formats.fill(MTLPixelFormatInvalid);
    impl_->active_depth_texture = nil;
    impl_->active_depth_stencil_view = nil;
    impl_->depth_staging_buf = nil;
    impl_->stencil_staging_buf = nil;
    impl_->depth_staging_pixels = 0U;
    impl_->depth_staging_bytes = 0U;
    impl_->depth_staging_last_used_fence = 0U;
    impl_->depth_staging_last_used_frame = 0U;
    impl_->color_staging_buf = nil;
    impl_->color_staging_bytes = 0U;
    impl_->color_staging_last_used_fence = 0U;
    impl_->color_staging_last_used_frame = 0U;
    impl_->render_pass_desc = nil;
    impl_->render_pass_descs.fill(nil);
    impl_->msaa_unpack_rp_descs.fill(nil);
    impl_->depth_rect_clear_rp_descs.fill(nil);
    impl_->sync_rov_to_tier_a_color_msaa_psos.clear();
    impl_->sync_rov_to_tier_a_color_depth_msaa_psos.clear();
    impl_->sync_rov_to_tier_a_depth_msaa_psos.fill(nil);
    impl_->depth_rect_clear_psos.fill(nil);
    impl_->sync_msaa_depth_write_dss = nil;
    impl_->depth_resolve_1x_pso = nil;
    impl_->depth_resolve_msaa_pso = nil;
    impl_->depth_resolve_buf_pso = nil;
    impl_->depth_upload_pso = nil;
    impl_->sync_tier_a_color_1x_to_rov_pso = nil;
    impl_->sync_tier_a_color_msaa_to_rov_pso = nil;
    impl_->sync_tier_a_depth_buf_to_rov_pso = nil;
    impl_->sync_tier_a_depth_msaa_to_rov_pso = nil;
    impl_->sync_rov_to_tier_a_color_buf_pso = nil;
    impl_->sync_rov_to_tier_a_depth_buf_pso = nil;
    impl_->tier_sync_library = nil;
    impl_->resolve_library = nil;
    impl_->compiler = nil;
    impl_->rov_engine = nullptr;
    impl_->barrier_tracker = nullptr;
    impl_->texture_cache = nullptr;
    impl_->context = nullptr;
    impl_->memory = nullptr;
    impl_->initialized = false;
  }
}

bool EdramManager::IsInitialized() const noexcept { return impl_->initialized; }

void EdramManager::AttachRovEngine(EdramRovEngine* rov_engine,
                                   Metal4BarrierTracker* barrier_tracker) noexcept {
  impl_->rov_engine = rov_engine;
  impl_->barrier_tracker = barrier_tracker;
}

void EdramManager::AttachTextureCache(TextureCache* texture_cache) noexcept {
  impl_->texture_cache = texture_cache;
}

EdramRovEngine* EdramManager::rov_engine() noexcept { return impl_->rov_engine; }

const EdramRovEngine* EdramManager::rov_engine() const noexcept { return impl_->rov_engine; }

EdramTierPolicy& EdramManager::tier_policy() noexcept { return impl_->ActiveTierPolicy(); }

const EdramTierPolicy& EdramManager::tier_policy() const noexcept {
  return impl_->ActiveTierPolicy();
}

bool EdramManager::PrepareRenderPass(const EdramRenderPassRequest& request,
                                     EdramActivePassInfo* out_info) {
  if (!impl_->initialized || impl_->context == nullptr || impl_->render_pass_desc == nil) {
    return false;
  }

  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "edram_prepare_render_pass");

  EdramPassDesc eval_desc = request.pass_desc;

  // Ensure at least RT0 is marked active if no color or depth surface was explicitly active.
  bool any_color = false;
  for (const auto& ct : eval_desc.color_targets) {
    if (ct.active) {
      any_color = true;
      break;
    }
  }
  if (!any_color && !eval_desc.depth_target.active) {
    eval_desc.color_targets[0].active = true;
    eval_desc.color_targets[0].edram_base = 0U;
    eval_desc.color_targets[0].pitch_pixels = request.width;
    eval_desc.color_targets[0].height_pixels = request.height;
    eval_desc.color_targets[0].msaa_samples = request.msaa_samples;
    eval_desc.color_targets[0].cleared_before_load = request.clear_color[0];
  }

  EdramTierPolicy& policy = impl_->ActiveTierPolicy();

  // Inspect pre-commit tile residency so we know exactly which Tier-B surfaces need unpack back
  // into Tier-A if this pass transitions Tier-B -> Tier-A.
  std::array<bool, 4U> surface_needs_tier_b_unpack = {false, false, false, false};
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    surface_needs_tier_b_unpack[i] = SurfaceHasResidentTierTiles(
        policy.tile_tracker(), eval_desc.color_targets[i], EdramTier::kTierB_BitExactROV);
  }
  const bool depth_needs_tier_b_unpack = SurfaceHasResidentTierTiles(
      policy.tile_tracker(), eval_desc.depth_target, EdramTier::kTierB_BitExactROV);

  // Keep non-cleared 2x/4x MSAA surfaces resident on Tier-B ROV until cleared/resolved so MSAA
  // passes do not ping-pong Tier-B -> (expensive MSAA unpack) -> Tier-A -> (materialize) -> Tier-B
  // every few draws; cleared MSAA passes have `any_needs_tier_b_unpack == false` and de-escalate
  // immediately to Tier-A Native TBDR with zero unpack cost.
  const bool any_needs_tier_b_unpack =
      depth_needs_tier_b_unpack || surface_needs_tier_b_unpack[0] ||
      surface_needs_tier_b_unpack[1] || surface_needs_tier_b_unpack[2] ||
      surface_needs_tier_b_unpack[3];
  const bool rov_available = (impl_->rov_engine != nullptr && impl_->rov_engine->IsInitialized());
  const bool retain_msaa_on_tier_b = (MsaaSampleCount(request.msaa_samples) > 1U) &&
                                     any_needs_tier_b_unpack && !request.force_tier_a &&
                                     rov_available;
  const EdramModeOverride mode_override =
      request.force_tier_a
          ? EdramModeOverride::kTierA
          : ((request.force_tier_b || retain_msaa_on_tier_b) ? EdramModeOverride::kTierB
                                                             : GetConfiguredEdramModeOverride());

  // Evaluate and commit pass residency through the unified Two-Tier EdramTierPolicy.
  const EdramTierDecision decision = policy.BeginRenderPass(eval_desc, mode_override);
  EdramEscalationReason reason = decision.escalation_reason;

  // Preserve telemetry-only diagnostics when EdramManagerConfig::force_tier_b_telemetry is set
  // without forcing live Tier-B ROV execution away from Tier-A tests.
  const bool real_tier_b_selected = (decision.selected_tier == EdramTier::kTierB_BitExactROV);
  if (decision.natural_tier == EdramTier::kTierB_BitExactROV || real_tier_b_selected) {
    ++impl_->stats.tier_b_escalation_candidates;
    impl_->stats.seen_escalation_reasons_mask |= static_cast<std::uint32_t>(reason);
  } else if (impl_->config.force_tier_b_telemetry) {
    reason |= EdramEscalationReason::kForcedByProfile;
    ++impl_->stats.tier_b_escalation_candidates;
    impl_->stats.seen_escalation_reasons_mask |= static_cast<std::uint32_t>(reason);
  }

  const EdramTier executed_tier = (real_tier_b_selected && rov_available)
                                      ? EdramTier::kTierB_BitExactROV
                                      : EdramTier::kTierA_NativeTBDR;
  if (real_tier_b_selected && !rov_available) {
    XELLO_LOG_DEBUG(xello::base::LogCategory::kGpu,
                    "EdramManager: Tier-B ROV escalation requested (reason_mask=0x{:03X}), but no "
                    "initialized EdramRovEngine is attached; falling back to Tier-A Native TBDR",
                    static_cast<std::uint32_t>(reason));
  }

  const std::uint32_t width = std::clamp(request.width, k_min_edram_dim, k_max_edram_dim);
  const std::uint32_t height = std::clamp(request.height, k_min_edram_dim, k_max_edram_dim);
  const std::uint8_t sample_count = MsaaSampleCount(request.msaa_samples);

  impl_->active_color_textures.fill(nil);
  impl_->active_resolve_textures.fill(nil);
  impl_->active_color_pixel_formats.fill(MTLPixelFormatInvalid);
  impl_->active_depth_texture = nil;
  impl_->active_depth_stencil_view = nil;

  const std::size_t msaa_slot = (sample_count == 4U) ? 2U : ((sample_count == 2U) ? 1U : 0U);
  MTL4RenderPassDescriptor* rp = impl_->render_pass_descs[msaa_slot];
  impl_->render_pass_desc = rp;
  BarrierRecord transition_barrier{};

  std::uint8_t color_mask = 0U;
  std::uint64_t pass_memoryless_bytes = 0U;
  std::array<ColorRenderTargetFormat, 4U> active_fmts = {
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
  };
  bool color_is_memoryless = false;
  bool depth_is_memoryless = false;

  if (executed_tier == EdramTier::kTierB_BitExactROV) {
    // Live Tier-B Bit-Exact ROV Escalation Dispatch (P0-3):
    // 1. On Tier-A -> Tier-B transition (or partial overlap of a live Tier-A surface), materialize
    //    only the overlapping non-cleared live Tier-A surfaces into the 10 MiB raw eDRAM buffer
    //    with a single MTL4VisibilityOptionDevice | ResourceAlias producer barrier.
    const bool cpu_readback_materialize_all =
        (impl_->rov_engine->raw_edram_cpu_ptr() != nullptr) &&
        (decision.transition == EdramTierTransition::kMaterializeTierAToTierB);
    const bool materialized =
        !impl_->live_tier_a_surfaces.empty() &&
        impl_->MaterializeTierASurfacesToRov(eval_desc, decision, cpu_readback_materialize_all);
    if (materialized) {
      transition_barrier = BarrierRecord{
          .kind = BarrierKind::kProducerQueue,
          .after_stages = GpuStage::kDispatch,
          .before_stages = GpuStage::kFragment | GpuStage::kDispatch,
          .visibility = BarrierVisibility::kDeviceAndAlias,
      };
      ++impl_->stats.tier_transition_barriers;
    } else if (decision.transition == EdramTierTransition::kMaterializeTierAToTierB) {
      transition_barrier = impl_->rov_engine->RecordTierTransitionBarrier(
          EdramTier::kTierA_NativeTBDR, EdramTier::kTierB_BitExactROV, GpuStage::kFragment,
          GpuStage::kFragment);
      ++impl_->stats.tier_transition_barriers;
    }

    // Any tiles claimed by this Tier-B ROV pass are now authoritative in raw_edram; prune
    // overlapping stale Tier-A surface records so a future materialization never replays them.
    for (const auto& sd : eval_desc.color_targets) {
      if (sd.active && sd.TileCount() > 0U) {
        impl_->ClearLiveTierASurfacesInRange(sd.edram_base, sd.TileCount());
        impl_->SetTileTierAOwner(sd.edram_base, sd.TileCount(), nullptr);
      }
    }
    if (eval_desc.depth_target.active && eval_desc.depth_target.TileCount() > 0U) {
      impl_->ClearLiveTierASurfacesInRange(eval_desc.depth_target.edram_base,
                                           eval_desc.depth_target.TileCount());
      impl_->SetTileTierAOwner(eval_desc.depth_target.edram_base,
                               eval_desc.depth_target.TileCount(), nullptr);
    }

    // 2. Dispatch Tier-B ROV compute clears ONLY for surfaces explicitly marked cleared_before_load
    //    so materialized/aliased live tiles are never clobbered. Combine RT0 + Depth into a single
    //    compute dispatch when both clear matching dimensions.
    if (impl_->context->IsFrameActive()) {
      const EdramSurfaceDesc& sd0 = eval_desc.color_targets[0];
      const bool clear_rt0 = sd0.active && sd0.cleared_before_load && request.clear_color[0] &&
                             !request.clear_color_already_in_rov[0];
      const EdramSurfaceDesc& dd = eval_desc.depth_target;
      const bool clear_ds = request.enable_depth_stencil && dd.active && dd.cleared_before_load &&
                            (request.clear_depth || request.clear_stencil) &&
                            !request.clear_depth_already_in_rov;
      const std::uint32_t rt0_w =
          clear_rt0 ? ((sd0.pitch_pixels != 0U) ? std::min(width, sd0.pitch_pixels) : width) : 0U;
      const std::uint32_t rt0_h =
          clear_rt0 ? ((sd0.height_pixels != 0U) ? std::min(height, sd0.height_pixels) : height)
                    : 0U;
      const std::uint32_t ds_w =
          clear_ds ? ((dd.pitch_pixels != 0U) ? std::min(width, dd.pitch_pixels) : width) : 0U;
      const std::uint32_t ds_h =
          clear_ds ? ((dd.height_pixels != 0U) ? std::min(height, dd.height_pixels) : height) : 0U;
      const bool fuse_rt0_and_ds = clear_rt0 && clear_ds && (rt0_w == ds_w) && (rt0_h == ds_h);

      if (fuse_rt0_and_ds) {
        EdramRovClearRequest both_req{};
        both_req.rect_width = rt0_w;
        both_req.rect_height = rt0_h;
        both_req.msaa_samples = request.msaa_samples;
        both_req.clear_color = true;
        both_req.color_edram_base = sd0.edram_base;
        both_req.color_pitch_tiles = sd0.PitchTiles();
        both_req.color_format = sd0.color_format;
        both_req.color_write_mask = 0xFU;
        both_req.clear_color_value = request.clear_color_values[0];
        both_req.clear_depth = request.clear_depth;
        both_req.clear_stencil = request.clear_stencil;
        both_req.depth_edram_base = dd.edram_base;
        both_req.depth_pitch_tiles = dd.PitchTiles();
        both_req.depth_format = dd.depth_format;
        both_req.clear_depth_value = request.clear_depth_value;
        both_req.clear_stencil_value = request.clear_stencil_value;
        (void)impl_->rov_engine->EncodeRovClear(both_req);
      }

      for (std::uint32_t i = fuse_rt0_and_ds ? 1U : 0U; i < 4U; ++i) {
        const EdramSurfaceDesc& sd = eval_desc.color_targets[i];
        if (sd.active && sd.cleared_before_load && request.clear_color[i] &&
            !request.clear_color_already_in_rov[i]) {
          EdramRovClearRequest creq{};
          creq.rect_width = (sd.pitch_pixels != 0U) ? std::min(width, sd.pitch_pixels) : width;
          creq.rect_height = (sd.height_pixels != 0U) ? std::min(height, sd.height_pixels) : height;
          creq.msaa_samples = request.msaa_samples;
          creq.clear_color = true;
          creq.color_edram_base = sd.edram_base;
          creq.color_pitch_tiles = sd.PitchTiles();
          creq.color_format = sd.color_format;
          creq.color_write_mask = 0xFU;
          creq.clear_color_value = request.clear_color_values[i];
          (void)impl_->rov_engine->EncodeRovClear(creq);
        }
      }
      if (clear_ds && !fuse_rt0_and_ds) {
        EdramRovClearRequest dreq{};
        dreq.rect_width = ds_w;
        dreq.rect_height = ds_h;
        dreq.msaa_samples = request.msaa_samples;
        dreq.clear_depth = request.clear_depth;
        dreq.clear_stencil = request.clear_stencil;
        dreq.depth_edram_base = dd.edram_base;
        dreq.depth_pitch_tiles = dd.PitchTiles();
        dreq.depth_format = dd.depth_format;
        dreq.clear_depth_value = request.clear_depth_value;
        dreq.clear_stencil_value = request.clear_stencil_value;
        (void)impl_->rov_engine->EncodeRovClear(dreq);
      }
    }

    // 3. Configure attachmentless Metal 4.1 render pass descriptor for Tier-B ROV execution.
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      MTLRenderPassColorAttachmentDescriptor* att = rp.colorAttachments[i];
      att.texture = nil;
      att.resolveTexture = nil;
      att.loadAction = MTLLoadActionDontCare;
      att.storeAction = MTLStoreActionDontCare;
      const EdramSurfaceDesc& sd = eval_desc.color_targets[i];
      if (sd.active) {
        active_fmts[i] = sd.color_format;
        color_mask |= static_cast<std::uint8_t>(1U << i);
      }
    }
    rp.depthAttachment.texture = nil;
    rp.depthAttachment.loadAction = MTLLoadActionDontCare;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.stencilAttachment.texture = nil;
    rp.stencilAttachment.loadAction = MTLLoadActionDontCare;
    rp.stencilAttachment.storeAction = MTLStoreActionDontCare;

    rp.renderTargetWidth = width;
    rp.renderTargetHeight = height;
    rp.defaultRasterSampleCount = sample_count;
    rp.tileWidth = 0U;
    rp.tileHeight = 0U;
    rp.imageblockSampleLength = 0U;
    rp.supportColorAttachmentMapping = NO;

    XELLO_LOG_DEBUG(xello::base::LogCategory::kGpu,
                    "EdramManager: live Tier-B ROV escalation active (reason=0x{:03X}, "
                    "transition={}, sync_tiles={})",
                    static_cast<std::uint32_t>(reason),
                    static_cast<std::uint32_t>(decision.transition), decision.sync_tile_count);
  } else {
    // Tier-A Native TBDR path.
    const bool any_color_unpack =
        (decision.transition == EdramTierTransition::kUnpackTierBToTierA) &&
        (surface_needs_tier_b_unpack[0] || surface_needs_tier_b_unpack[1] ||
         surface_needs_tier_b_unpack[2] || surface_needs_tier_b_unpack[3]);
    const bool need_depth_unpack =
        (decision.transition == EdramTierTransition::kUnpackTierBToTierA) &&
        depth_needs_tier_b_unpack;

    // Never allocate a memoryless attachment when we must unpack live Tier-B tiles into it.
    const bool use_memoryless_color =
        request.transient_color && impl_->config.prefer_memoryless_transient && !any_color_unpack;
    const bool use_memoryless_depth =
        request.transient_depth && impl_->config.prefer_memoryless_transient && !need_depth_unpack;
    color_is_memoryless = use_memoryless_color;
    depth_is_memoryless = use_memoryless_depth;

    rp.renderTargetWidth = width;
    rp.renderTargetHeight = height;
    rp.defaultRasterSampleCount = sample_count;
    rp.tileWidth = 16U;
    rp.tileHeight = 16U;
    rp.imageblockSampleLength = 0U;
    rp.supportColorAttachmentMapping = YES;

    std::array<bool, 4U> color_first_init = {false, false, false, false};
    bool depth_first_init = false;
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      MTLRenderPassColorAttachmentDescriptor* att = rp.colorAttachments[i];
      const EdramSurfaceDesc& surf_desc = eval_desc.color_targets[i];
      if (!surf_desc.active) {
        att.texture = nil;
        att.resolveTexture = nil;
        att.loadAction = MTLLoadActionDontCare;
        att.storeAction = MTLStoreActionDontCare;
        continue;
      }

      const MTLPixelFormat mtl_fmt = MapXenosColorRenderTargetFormat(surf_desc.color_format);
      CachedEdramSurface* surf = impl_->GetOrCreateSurface(
          surf_desc.edram_base, width, height, sample_count, mtl_fmt,
          /*is_depth=*/false, use_memoryless_color, /*attachment_slot=*/i);
      if (surf == nullptr || surf->texture == nil) {
        return false;
      }
      // Metal forbids binding the exact same MTLTexture to multiple color attachments in one pass.
      if (!use_memoryless_color) {
        for (std::uint32_t prev = 0U; prev < i; ++prev) {
          if (impl_->active_color_textures[prev] == surf->texture) {
            surf = impl_->GetOrCreateSurface(
                (surf_desc.edram_base + 512U * (i + 1U)) & (edram_tile_count - 1U), width, height,
                sample_count, mtl_fmt,
                /*is_depth=*/false, /*memoryless=*/false,
                /*attachment_slot=*/i);
            if (surf == nullptr || surf->texture == nil) {
              return false;
            }
            break;
          }
        }
      }

      impl_->active_color_textures[i] = surf->texture;
      impl_->active_color_pixel_formats[i] = mtl_fmt;
      active_fmts[i] = surf_desc.color_format;
      color_mask |= static_cast<std::uint8_t>(1U << i);
      color_first_init[i] = !surf->initialized;
      surf->initialized = true;
      if (surf->memoryless) {
        pass_memoryless_bytes += surf->allocated_bytes;
      } else {
        const std::uint32_t eff_pitch =
            (surf_desc.pitch_pixels != 0U) ? surf_desc.pitch_pixels : width;
        const std::uint32_t eff_h =
            (surf_desc.height_pixels != 0U) ? std::min(height, surf_desc.height_pixels) : height;
        impl_->RecordLiveTierASurface(LiveTierASurfaceRecord{
            .texture = surf->texture,
            .stencil_view = nil,
            .edram_base = surf_desc.edram_base & (edram_tile_count - 1U),
            .tile_count = surf_desc.TileCount(),
            .width = std::min(width, eff_pitch),
            .height = eff_h,
            .pitch_pixels = eff_pitch,
            .msaa_samples = request.msaa_samples,
            .is_depth = false,
            .cleared_before_load = surf_desc.cleared_before_load,
            .color_format = surf_desc.color_format,
            .depth_format = DepthRenderTargetFormat::kD24S8,
        });
      }

      att.texture = surf->texture;
      if (use_memoryless_color) {
        att.loadAction = request.clear_color[i] ? MTLLoadActionClear : MTLLoadActionDontCare;
        if (request.enable_multisample_resolve_target && sample_count > 1U) {
          CachedEdramSurface* res_surf = impl_->GetOrCreateSurface(
              surf_desc.edram_base, width, height, /*sample_count=*/1U, mtl_fmt,
              /*is_depth=*/false, /*memoryless=*/false);
          if (res_surf != nullptr && res_surf->texture != nil) {
            impl_->active_resolve_textures[i] = res_surf->texture;
            att.resolveTexture = res_surf->texture;
            att.storeAction = MTLStoreActionMultisampleResolve;
          } else {
            att.resolveTexture = nil;
            att.storeAction = MTLStoreActionDontCare;
          }
        } else {
          att.resolveTexture = nil;
          att.storeAction = MTLStoreActionDontCare;
        }
      } else {
        const bool preserve_unpacked =
            (decision.transition == EdramTierTransition::kUnpackTierBToTierA) &&
            surface_needs_tier_b_unpack[i];
        att.loadAction =
            (request.clear_color[i] && !preserve_unpacked) ? MTLLoadActionClear : MTLLoadActionLoad;
        att.resolveTexture = nil;
        att.storeAction = MTLStoreActionStore;
      }

      const auto& c = request.clear_color_values[i];
      att.clearColor = MTLClearColorMake(static_cast<double>(c[0]), static_cast<double>(c[1]),
                                         static_cast<double>(c[2]), static_cast<double>(c[3]));
    }

    // Depth/stencil attachment: strictly Apple Silicon MTLPixelFormatDepth32Float_Stencil8.
    if (request.enable_depth_stencil) {
      const std::uint32_t depth_base =
          eval_desc.depth_target.active ? eval_desc.depth_target.edram_base : 0U;
      CachedEdramSurface* ds = impl_->GetOrCreateSurface(depth_base, width, height, sample_count,
                                                         MTLPixelFormatDepth32Float_Stencil8,
                                                         /*is_depth=*/true, use_memoryless_depth);
      if (ds == nullptr || ds->texture == nil) {
        return false;
      }

      impl_->active_depth_texture = ds->texture;
      impl_->active_depth_stencil_view = ds->stencil_view;
      const bool ds_first_init = !ds->initialized;
      depth_first_init = ds_first_init;
      ds->initialized = true;
      if (ds->memoryless) {
        pass_memoryless_bytes += ds->allocated_bytes;
      } else if (eval_desc.depth_target.active) {
        const std::uint32_t eff_dpitch = (eval_desc.depth_target.pitch_pixels != 0U)
                                             ? eval_desc.depth_target.pitch_pixels
                                             : width;
        const std::uint32_t eff_dh = (eval_desc.depth_target.height_pixels != 0U)
                                         ? std::min(height, eval_desc.depth_target.height_pixels)
                                         : height;
        impl_->RecordLiveTierASurface(LiveTierASurfaceRecord{
            .texture = ds->texture,
            .stencil_view = ds->stencil_view,
            .edram_base = depth_base & (edram_tile_count - 1U),
            .tile_count = eval_desc.depth_target.TileCount(),
            .width = std::min(width, eff_dpitch),
            .height = eff_dh,
            .pitch_pixels = eff_dpitch,
            .msaa_samples = request.msaa_samples,
            .is_depth = true,
            .cleared_before_load = eval_desc.depth_target.cleared_before_load,
            .color_format = ColorRenderTargetFormat::k_8_8_8_8,
            .depth_format = eval_desc.depth_target.depth_format,
        });
      }

      rp.depthAttachment.texture = ds->texture;
      rp.depthAttachment.clearDepth = static_cast<double>(request.clear_depth_value);
      rp.stencilAttachment.texture = ds->texture;
      rp.stencilAttachment.clearStencil = request.clear_stencil_value;
      if (use_memoryless_depth) {
        rp.depthAttachment.loadAction =
            request.clear_depth ? MTLLoadActionClear : MTLLoadActionDontCare;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        rp.stencilAttachment.loadAction =
            request.clear_stencil ? MTLLoadActionClear : MTLLoadActionDontCare;
        rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
      } else {
        // Initialize newly allocated private depth textures cleanly on first bind so Metal's
        // zero-initialized memory never rejects standard-Z (kLess/kLessEqual) draws when a prior
        // pass cleared a different depth_base or MSAA sample count.
        const bool do_clear_depth = (request.clear_depth || ds_first_init) && !need_depth_unpack;
        const bool do_clear_stencil =
            (request.clear_stencil || ds_first_init) && !need_depth_unpack;
        rp.depthAttachment.loadAction = do_clear_depth ? MTLLoadActionClear : MTLLoadActionLoad;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        rp.stencilAttachment.loadAction = do_clear_stencil ? MTLLoadActionClear : MTLLoadActionLoad;
        rp.stencilAttachment.storeAction = MTLStoreActionStore;
      }
    } else {
      rp.depthAttachment.texture = nil;
      rp.depthAttachment.loadAction = MTLLoadActionDontCare;
      rp.depthAttachment.storeAction = MTLStoreActionDontCare;
      rp.stencilAttachment.texture = nil;
      rp.stencilAttachment.loadAction = MTLLoadActionDontCare;
      rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
    }

    // If transitioning Tier-B -> Tier-A with live non-cleared tiles, unpack only the dirty
    // tile-row bands from raw eDRAM into Tier-A targets with a single Device|Alias barrier.
    if (decision.transition == EdramTierTransition::kUnpackTierBToTierA && rov_available) {
      const bool unpacked = impl_->UnpackRovToTierASurfaces(
          eval_desc, decision, surface_needs_tier_b_unpack, need_depth_unpack, color_first_init,
          depth_first_init, width, height);
      if (unpacked) {
        transition_barrier = BarrierRecord{
            .kind = BarrierKind::kProducerQueue,
            .after_stages = (sample_count > 1U) ? GpuStage::kFragment : GpuStage::kBlit,
            .before_stages = GpuStage::kFragment,
            .visibility = BarrierVisibility::kDeviceAndAlias,
        };
        ++impl_->stats.tier_transition_barriers;
      } else {
        transition_barrier = impl_->rov_engine->RecordTierTransitionBarrier(
            EdramTier::kTierB_BitExactROV, EdramTier::kTierA_NativeTBDR, GpuStage::kFragment,
            GpuStage::kFragment);
        ++impl_->stats.tier_transition_barriers;
      }
    }

    // Record exact per-tile Tier-A texture ownership AFTER unpack completes so subsequent
    // partial-row unpacks only skip rows still owned by the exact same Metal texture.
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const EdramSurfaceDesc& sd = eval_desc.color_targets[i];
      if (sd.active && sd.TileCount() > 0U) {
        id<MTLTexture> tex = impl_->active_color_textures[i];
        const void* const owner = (tex != nil && tex.storageMode != MTLStorageModeMemoryless)
                                      ? (__bridge const void*)tex
                                      : nullptr;
        impl_->SetTileTierAOwner(sd.edram_base, sd.TileCount(), owner);
      }
    }
    if (request.enable_depth_stencil && eval_desc.depth_target.active &&
        eval_desc.depth_target.TileCount() > 0U) {
      id<MTLTexture> dtex = impl_->active_depth_texture;
      const void* const owner = (dtex != nil && dtex.storageMode != MTLStorageModeMemoryless)
                                    ? (__bridge const void*)dtex
                                    : nullptr;
      impl_->SetTileTierAOwner(eval_desc.depth_target.edram_base,
                               eval_desc.depth_target.TileCount(), owner);
    }
  }

  // Exact Xenos 2x/4x MSAA sample positions are pre-programmed once per MSAA descriptor slot in
  // Initialize(); slot 0 (1x) never programs custom positions.
  if (sample_count >= 2U &&
      impl_->context->impl()->device.areProgrammableSamplePositionsSupported) {
    ++impl_->stats.msaa_custom_position_passes;
  }

  // Enforce private surface byte-budget LRU & idle staging trim after binding active attachments
  // so retired surfaces from prior frames are evicted even on 100% cache-hit or Tier-B passes.
  impl_->EvictSurfacesIfNeeded(/*reserve_one_slot=*/false);

  const EdramTierPolicyStats pstats = policy.Stats();
  impl_->stats.tracker = pstats.tracker;
  impl_->stats.tier_a_passes = pstats.tier_a_passes;
  impl_->stats.tier_b_passes = pstats.tier_b_passes;
  impl_->stats.tier_escalations = pstats.escalations_to_tier_b;
  impl_->stats.tier_deescalations = pstats.deescalations_to_tier_a;

  impl_->active_pass_desc = eval_desc;
  impl_->active_pass = EdramActivePassInfo{
      .evaluated_tier =
          (decision.natural_tier == EdramTier::kTierB_BitExactROV || real_tier_b_selected)
              ? EdramTier::kTierB_BitExactROV
              : EdramTier::kTierA_NativeTBDR,
      .executed_tier = executed_tier,
      .escalation_reason = reason,
      .tier_transition = decision.transition,
      .tier_transition_barrier = transition_barrier,
      .sync_tile_count = decision.sync_tile_count,
      .width = width,
      .height = height,
      .sample_count = sample_count,
      .color_target_mask = color_mask,
      .color_formats = active_fmts,
      .depth_format = eval_desc.depth_target.depth_format,
      .color_is_memoryless = color_is_memoryless,
      .depth_is_memoryless = depth_is_memoryless,
      .memoryless_allocated_bytes = pass_memoryless_bytes,
  };

  if (out_info != nullptr) {
    *out_info = impl_->active_pass;
  }
  return true;
}

EdramActivePassInfo EdramManager::ActivePassInfo() const noexcept { return impl_->active_pass; }

bool EdramManager::HasActiveColorAttachment(std::uint32_t rt_index) const noexcept {
  return rt_index < 4U && impl_->active_color_textures[rt_index] != nil;
}

bool EdramManager::HasActiveDepthAttachment() const noexcept {
  return impl_->active_depth_texture != nil;
}

void EdramManager::ClearSurface(const EdramSurfaceDesc& surface) noexcept {
  impl_->ActiveTierPolicy().NotifyClearSurface(surface);
  if (surface.active && surface.TileCount() > 0U) {
    impl_->ClearLiveTierASurfacesInRange(surface.edram_base, surface.TileCount());
    impl_->SetTileTierAOwner(surface.edram_base, surface.TileCount(), nullptr);
  }
  impl_->stats.tracker = impl_->ActiveTierPolicy().tile_tracker().stats();
}

void EdramManager::ClearTiles(std::uint32_t tile_begin, std::uint32_t tile_count) noexcept {
  impl_->ActiveTierPolicy().NotifyClearTiles(tile_begin, tile_count);
  impl_->ClearLiveTierASurfacesInRange(tile_begin, tile_count);
  impl_->SetTileTierAOwner(tile_begin, tile_count, nullptr);
  impl_->stats.tracker = impl_->ActiveTierPolicy().tile_tracker().stats();
}

void EdramManager::ResetTileTracker() noexcept {
  impl_->ActiveTierPolicy().Reset();
  impl_->live_tier_a_surfaces.clear();
  impl_->tile_tier_a_owner.fill(nullptr);
  impl_->stats.tracker = impl_->ActiveTierPolicy().tile_tracker().stats();
}

bool EdramManager::ResolveDepthToGuestRam(const EdramDepthTransferRequest& request,
                                          Metal4BarrierTracker* barrier_tracker) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      !impl_->context->HasGuestRamBuffer() || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }

  const std::uint8_t sample_count = MsaaSampleCount(request.msaa_samples);
  id<MTLTexture> depth_tex = impl_->active_depth_texture;
  id<MTLTexture> stencil_view = impl_->active_depth_stencil_view;

  // If the active depth texture is memoryless or nil, look up the matching persistent private
  // depth surface for this edram_base so compute/blit can read it safely.
  if (depth_tex == nil || depth_tex.storageMode == MTLStorageModeMemoryless) {
    const std::uint32_t req_w =
        std::max(request.rect_x + request.rect_width, impl_->active_pass.width);
    const std::uint32_t req_h =
        std::max(request.rect_y + request.rect_height, impl_->active_pass.height);
    CachedEdramSurface* surf = impl_->GetOrCreateSurface(
        request.edram_base, req_w, req_h, sample_count, MTLPixelFormatDepth32Float_Stencil8,
        /*is_depth=*/true, /*memoryless=*/false);
    if (surf == nullptr || surf->texture == nil) {
      return false;
    }
    depth_tex = surf->texture;
    stencil_view = surf->stencil_view;
  }

  id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }

  if (barrier_tracker != nullptr) {
    barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
  }

  const std::uint32_t pitch_pixels =
      (request.guest_pitch_pixels != 0U) ? request.guest_pitch_pixels : request.rect_width;
  const std::uint32_t buf_pitch =
      xello::base::AlignUp(request.rect_width, k_depth_staging_pitch_align);

  shaders::EdramDepthResolveParams params{};
  params.guest_base_bytes = request.guest_base_bytes & xello::memory::physical_address_mask;
  params.guest_pitch_pixels = pitch_pixels;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.guest_offset_x = request.guest_offset_x;
  params.guest_offset_y = request.guest_offset_y;
  params.is_d24fs8 = (request.depth_format == DepthRenderTargetFormat::kD24FS8) ? 1U : 0U;
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.sample_select = static_cast<std::uint32_t>(request.sample_select);
  params.flags = (request.guest_tiled ? shaders::k_edram_depth_flag_guest_tiled : 0U) |
                 (request.include_stencil ? shaders::k_edram_depth_flag_has_stencil : 0U);
  params.buffer_pitch_pixels = buf_pitch;

  const ConstantRingSlice param_slice =
      impl_->context->AllocateConstants(sizeof(shaders::EdramDepthResolveParams), 16U);
  if (!param_slice.valid()) {
    [comp_enc endEncoding];
    if (barrier_tracker != nullptr) {
      barrier_tracker->EndEncoder();
    }
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4ArgumentTable> comp_tbl = impl_->context->impl()->compute_argument_table;
  const bool is_msaa = (depth_tex.sampleCount > 1U);

  if (!is_msaa) {
    // 1x path: unified MTL4ComputeCommandEncoder blit extraction using
    // MTLBlitOptionDepthFromDepthStencil / MTLBlitOptionStencilFromDepthStencil -> intra-pass
    // barrier -> edram_resolve_depth_buffer_compute straight into guestRAMBuffer!
    const std::size_t staging_pixels =
        static_cast<std::size_t>(buf_pitch) * static_cast<std::size_t>(request.rect_height);
    if (!impl_->EnsureDepthStagingBuffers(staging_pixels)) {
      [comp_enc endEncoding];
      if (barrier_tracker != nullptr) {
        barrier_tracker->EndEncoder();
      }
      return false;
    }

    if (barrier_tracker != nullptr) {
      (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kRenderTarget,
                                      GpuStage::kBlit);
    }

    // Prevent WAR hazard on depth_staging_buf / stencil_staging_buf across back-to-back depth
    // resolves or preceding Tier-A<->Tier-B sync / depth uploads in the same command buffer.
    [comp_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                         beforeStages:MTLStageBlit
                    visibilityOptions:MTL4VisibilityOptionNone];

    const MTLOrigin origin = MTLOriginMake(request.rect_x, request.rect_y, 0);
    const MTLSize size = MTLSizeMake(request.rect_width, request.rect_height, 1);

    [comp_enc copyFromTexture:depth_tex
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:origin
                      sourceSize:size
                        toBuffer:impl_->depth_staging_buf
               destinationOffset:0
          destinationBytesPerRow:static_cast<NSUInteger>(buf_pitch) * sizeof(float)
        destinationBytesPerImage:0
                         options:MTLBlitOptionDepthFromDepthStencil];

    if (request.include_stencil) {
      [comp_enc copyFromTexture:depth_tex
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:origin
                        sourceSize:size
                          toBuffer:impl_->stencil_staging_buf
                 destinationOffset:0
            destinationBytesPerRow:static_cast<NSUInteger>(buf_pitch)
          destinationBytesPerImage:0
                           options:MTLBlitOptionStencilFromDepthStencil];
    }

    if (barrier_tracker != nullptr) {
      barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kBlit);
      (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kStagingBuffer,
                                      GpuStage::kDispatch);
    } else {
      [comp_enc barrierAfterEncoderStages:MTLStageBlit
                      beforeEncoderStages:MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];
    }

    [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
    [comp_tbl setAddress:impl_->depth_staging_buf.gpuAddress atIndex:1];
    [comp_tbl setAddress:impl_->stencil_staging_buf.gpuAddress atIndex:2];
    [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:3];

    [comp_enc setArgumentTable:comp_tbl];
    [comp_enc setComputePipelineState:impl_->depth_resolve_buf_pso];
    [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    impl_->depth_staging_last_used_fence = std::max(impl_->depth_staging_last_used_fence,
                                                    impl_->context->LastSubmittedFenceValue() + 1U);
  } else {
    // 2x / 4x MSAA depth path: read texture2d_ms<float> + X32_Stencil8 view via MTLTextureViewPool.
    if (barrier_tracker != nullptr) {
      (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kRenderTarget,
                                      GpuStage::kDispatch);
    }

    const std::uint32_t d_slot = impl_->context->impl()->AllocateTransientViewSlot();
    const std::uint32_t s_slot = impl_->context->impl()->AllocateTransientViewSlot();
    if (d_slot == 0U || s_slot == 0U) {
      [comp_enc endEncoding];
      if (barrier_tracker != nullptr) {
        barrier_tracker->EndEncoder();
      }
      return false;
    }

    id<MTLTextureViewPool> pool = impl_->context->impl()->texture_view_pool;
    const MTLResourceID depth_id = [pool setTextureView:depth_tex atIndex:d_slot];
    const MTLResourceID stencil_id = (stencil_view != nil)
                                         ? [pool setTextureView:stencil_view atIndex:s_slot]
                                         : impl_->context->impl()->fallback_texture_view_id;

    [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
    [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:1];
    [comp_tbl setTexture:depth_id atIndex:0];
    [comp_tbl setTexture:stencil_id atIndex:1];

    [comp_enc setArgumentTable:comp_tbl];
    [comp_enc setComputePipelineState:impl_->depth_resolve_msaa_pso];
    [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
  }

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kGuestRam, GpuStage::kDispatch,
                                 /*resource_aliased=*/true);
  }
  [comp_enc endEncoding];
  if (barrier_tracker != nullptr) {
    barrier_tracker->EndEncoder();
  }

  // Mark resolved guest RAM range dirty + GPU-written so TextureCache bypasses stale CPU CRC32.
  const std::uint32_t aligned_h =
      request.guest_tiled ? xello::base::AlignUp(request.guest_offset_y + request.rect_height, 32U)
                          : (request.guest_offset_y + request.rect_height);
  const std::uint32_t aligned_p =
      request.guest_tiled ? xello::base::AlignUp(pitch_pixels, 32U) : pitch_pixels;
  const std::uint32_t resolved_byte_len = aligned_p * aligned_h * 4U;
  if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
    impl_->memory->dirty_tracker().MarkRangeDirty(params.guest_base_bytes, resolved_byte_len);
  }
  if (impl_->texture_cache != nullptr) {
    impl_->texture_cache->MarkGpuWrittenRange(params.guest_base_bytes, resolved_byte_len);
  }

  if (request.clear_after_resolve) {
    // Clear the GPU depth+stencil texture over the exact resolved rect (preserving surrounding
    // depth/stencil pixels on sub-rect resolves!).
    (void)impl_->ClearDepthTextureRect(
        depth_tex, request.rect_x, request.rect_y, request.rect_width, request.rect_height,
        request.clear_depth_value, request.clear_stencil_value, barrier_tracker);
    const EdramSurfaceDesc& dt = impl_->active_pass_desc.depth_target;
    const std::uint32_t raw_w =
        (dt.active && dt.pitch_pixels != 0U)
            ? dt.pitch_pixels
            : ((impl_->active_pass.width != 0U) ? impl_->active_pass.width
                                                : static_cast<std::uint32_t>(depth_tex.width));
    const std::uint32_t surf_w =
        std::min<std::uint32_t>(raw_w, static_cast<std::uint32_t>(depth_tex.width));
    const std::uint32_t raw_h =
        (dt.active && dt.height_pixels != 0U)
            ? dt.height_pixels
            : ((impl_->active_pass.height != 0U) ? impl_->active_pass.height
                                                 : static_cast<std::uint32_t>(depth_tex.height));
    const std::uint32_t surf_h =
        std::min<std::uint32_t>(raw_h, static_cast<std::uint32_t>(depth_tex.height));
    const std::uint32_t tile_w_px = (request.msaa_samples == MsaaSamples::k4X) ? 40U : 80U;
    const bool is_full_surface = (request.rect_x == 0U && request.rect_y == 0U &&
                                  xello::base::AlignUp(request.rect_width, tile_w_px) >= surf_w &&
                                  request.rect_height >= surf_h);
    if (is_full_surface && dt.active) {
      ClearSurface(dt);
    }
  }

  ++impl_->stats.depth_resolves_dispatched;
  return true;
}

bool EdramManager::ClearDepthRect(std::uint32_t edram_base, MsaaSamples msaa_samples,
                                  std::uint32_t rect_x, std::uint32_t rect_y,
                                  std::uint32_t rect_width, std::uint32_t rect_height,
                                  float clear_depth_value, std::uint8_t clear_stencil_value,
                                  Metal4BarrierTracker* barrier_tracker) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      rect_width == 0U || rect_height == 0U) {
    return false;
  }
  const std::uint8_t sample_count = MsaaSampleCount(msaa_samples);
  const std::uint32_t masked_base = edram_base & (edram_tile_count - 1U);
  id<MTLTexture> depth_tex = nil;
  if (impl_->active_depth_texture != nil &&
      impl_->active_depth_texture.storageMode != MTLStorageModeMemoryless &&
      impl_->active_depth_texture.sampleCount == sample_count &&
      impl_->active_pass_desc.depth_target.active &&
      (impl_->active_pass_desc.depth_target.edram_base & (edram_tile_count - 1U)) == masked_base) {
    depth_tex = impl_->active_depth_texture;
  } else {
    std::uint64_t best_seq = 0U;
    for (const auto& [key, surf] : impl_->surface_cache) {
      if (key.is_depth && !key.memoryless && key.sample_count == sample_count &&
          (key.edram_base & (edram_tile_count - 1U)) == masked_base && surf.texture != nil &&
          surf.last_used_seq >= best_seq) {
        best_seq = surf.last_used_seq;
        depth_tex = surf.texture;
      }
    }
  }
  if (depth_tex == nil) {
    return false;
  }
  return impl_->ClearDepthTextureRect(depth_tex, rect_x, rect_y, rect_width, rect_height,
                                      clear_depth_value, clear_stencil_value, barrier_tracker);
}

bool EdramManager::UploadDepthFromGuestRam(const EdramDepthTransferRequest& request,
                                           std::uint32_t target_width, std::uint32_t target_height,
                                           Metal4BarrierTracker* barrier_tracker) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      !impl_->context->HasGuestRamBuffer() || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }

  const std::uint32_t dst_w = std::max(target_width, request.rect_x + request.rect_width);
  const std::uint32_t dst_h = std::max(target_height, request.rect_y + request.rect_height);
  CachedEdramSurface* surf = impl_->GetOrCreateSurface(
      request.edram_base, dst_w, dst_h, /*sample_count=*/1U, MTLPixelFormatDepth32Float_Stencil8,
      /*is_depth=*/true, /*memoryless=*/false);
  if (surf == nullptr || surf->texture == nil) {
    return false;
  }
  surf->initialized = true;

  const std::uint32_t buf_pitch =
      xello::base::AlignUp(request.rect_width, k_depth_staging_pitch_align);
  const std::size_t staging_pixels =
      static_cast<std::size_t>(buf_pitch) * static_cast<std::size_t>(request.rect_height);
  if (!impl_->EnsureDepthStagingBuffers(staging_pixels)) {
    return false;
  }

  const std::uint32_t guest_pitch =
      (request.guest_pitch_pixels != 0U) ? request.guest_pitch_pixels : request.rect_width;

  shaders::EdramDepthResolveParams params{};
  params.guest_base_bytes = request.guest_base_bytes & xello::memory::physical_address_mask;
  params.guest_pitch_pixels = guest_pitch;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.guest_offset_x = request.guest_offset_x;
  params.guest_offset_y = request.guest_offset_y;
  params.is_d24fs8 = (request.depth_format == DepthRenderTargetFormat::kD24FS8) ? 1U : 0U;
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.sample_select = static_cast<std::uint32_t>(request.sample_select);
  params.flags = (request.guest_tiled ? shaders::k_edram_depth_flag_guest_tiled : 0U) |
                 (request.include_stencil ? shaders::k_edram_depth_flag_has_stencil : 0U);
  params.buffer_pitch_pixels = buf_pitch;

  const ConstantRingSlice param_slice =
      impl_->context->AllocateConstants(sizeof(shaders::EdramDepthResolveParams), 16U);
  if (!param_slice.valid()) {
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }

  if (barrier_tracker != nullptr) {
    barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
    std::array<BarrierRecord, 2U> ram_barriers{};
    const std::size_t ram_count = barrier_tracker->PlanReadBarriers(
        ResourceDomain::kGuestRam, GpuStage::kDispatch, /*aliased_read=*/false, ram_barriers);
    for (std::size_t bi = 0U; bi < ram_count; ++bi) {
      EmitBarrierOnEncoder(comp_enc, ram_barriers[bi]);
    }
  }

  // Prevent WAR on depth_staging_buf / stencil_staging_buf from any prior encoder.
  [comp_enc barrierAfterQueueStages:(MTLStageDispatch | MTLStageBlit)
                       beforeStages:MTLStageDispatch
                  visibilityOptions:MTL4VisibilityOptionNone];

  id<MTL4ArgumentTable> comp_tbl = impl_->context->impl()->compute_argument_table;
  [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
  [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:1];
  [comp_tbl setAddress:impl_->depth_staging_buf.gpuAddress atIndex:2];
  [comp_tbl setAddress:impl_->stencil_staging_buf.gpuAddress atIndex:3];

  [comp_enc setArgumentTable:comp_tbl];
  [comp_enc setComputePipelineState:impl_->depth_upload_pso];
  [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
      threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kDispatch);
    (void)EmitReadBarriersOnEncoder(comp_enc, barrier_tracker, ResourceDomain::kStagingBuffer,
                                    GpuStage::kBlit);
  } else {
    [comp_enc barrierAfterEncoderStages:MTLStageDispatch
                    beforeEncoderStages:MTLStageBlit
                      visibilityOptions:MTL4VisibilityOptionDevice];
  }

  const MTLOrigin dst_origin = MTLOriginMake(request.rect_x, request.rect_y, 0);
  const MTLSize copy_size = MTLSizeMake(request.rect_width, request.rect_height, 1);

  [comp_enc copyFromBuffer:impl_->depth_staging_buf
              sourceOffset:0
         sourceBytesPerRow:static_cast<NSUInteger>(buf_pitch) * sizeof(float)
       sourceBytesPerImage:0
                sourceSize:copy_size
                 toTexture:surf->texture
          destinationSlice:0
          destinationLevel:0
         destinationOrigin:dst_origin
                   options:MTLBlitOptionDepthFromDepthStencil];

  if (request.include_stencil) {
    [comp_enc copyFromBuffer:impl_->stencil_staging_buf
                sourceOffset:0
           sourceBytesPerRow:static_cast<NSUInteger>(buf_pitch)
         sourceBytesPerImage:0
                  sourceSize:copy_size
                   toTexture:surf->texture
            destinationSlice:0
            destinationLevel:0
           destinationOrigin:dst_origin
                     options:MTLBlitOptionStencilFromDepthStencil];
  }

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kBlit);
  }
  impl_->depth_staging_last_used_fence = std::max(impl_->depth_staging_last_used_fence,
                                                  impl_->context->LastSubmittedFenceValue() + 1U);
  [comp_enc endEncoding];
  if (barrier_tracker != nullptr) {
    barrier_tracker->EndEncoder();
  }

  impl_->active_depth_texture = surf->texture;
  impl_->active_depth_stencil_view = surf->stencil_view;
  const EdramSurfaceDesc uploaded_desc{
      .active = true,
      .is_depth = true,
      .cleared_before_load = false,
      .edram_base = request.edram_base & (edram_tile_count - 1U),
      .pitch_pixels = dst_w,
      .height_pixels = dst_h,
      .msaa_samples = MsaaSamples::k1X,
      .depth_format = request.depth_format,
  };
  impl_->RecordLiveTierASurface(LiveTierASurfaceRecord{
      .texture = surf->texture,
      .stencil_view = surf->stencil_view,
      .edram_base = uploaded_desc.edram_base,
      .tile_count = uploaded_desc.TileCount(),
      .width = dst_w,
      .height = dst_h,
      .pitch_pixels = dst_w,
      .msaa_samples = MsaaSamples::k1X,
      .is_depth = true,
      .color_format = ColorRenderTargetFormat::k_8_8_8_8,
      .depth_format = request.depth_format,
  });
  ++impl_->stats.depth_uploads_dispatched;
  return true;
}

namespace {

struct ResolveSourceRect {
  std::uint32_t x = 0U;
  std::uint32_t y = 0U;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
};

[[nodiscard]] ResolveSourceRect ComputeResolveSourceRect(const ResolveInfo& info,
                                                         std::uint32_t rt_width,
                                                         std::uint32_t rt_height,
                                                         std::uint32_t dst_h) noexcept {
  std::int64_t left = 0;
  std::int64_t top = 0;
  auto right = static_cast<std::int64_t>(rt_width);
  auto bottom = static_cast<std::int64_t>(rt_height);

  const bool has_win = (info.window_scissor.right > info.window_scissor.left) &&
                       (info.window_scissor.bottom > info.window_scissor.top);
  if (has_win) {
    const std::int64_t ox = info.window_scissor.window_offset_disable
                                ? 0
                                : static_cast<std::int64_t>(info.window_offset.window_x_offset());
    const std::int64_t oy = info.window_scissor.window_offset_disable
                                ? 0
                                : static_cast<std::int64_t>(info.window_offset.window_y_offset());
    left = std::max<std::int64_t>(left, static_cast<std::int64_t>(info.window_scissor.left) + ox);
    top = std::max<std::int64_t>(top, static_cast<std::int64_t>(info.window_scissor.top) + oy);
    right =
        std::min<std::int64_t>(right, static_cast<std::int64_t>(info.window_scissor.right) + ox);
    bottom =
        std::min<std::int64_t>(bottom, static_cast<std::int64_t>(info.window_scissor.bottom) + oy);
  }

  const bool has_screen = (info.screen_scissor.right > info.screen_scissor.left) &&
                          (info.screen_scissor.bottom > info.screen_scissor.top);
  if (has_screen) {
    left = std::max<std::int64_t>(left, static_cast<std::int64_t>(info.screen_scissor.left));
    top = std::max<std::int64_t>(top, static_cast<std::int64_t>(info.screen_scissor.top));
    right = std::min<std::int64_t>(right, static_cast<std::int64_t>(info.screen_scissor.right));
    bottom = std::min<std::int64_t>(bottom, static_cast<std::int64_t>(info.screen_scissor.bottom));
  }

  left = std::clamp<std::int64_t>(left, 0, static_cast<std::int64_t>(rt_width));
  top = std::clamp<std::int64_t>(top, 0, static_cast<std::int64_t>(rt_height));
  right = std::clamp<std::int64_t>(right, left, static_cast<std::int64_t>(rt_width));
  bottom = std::clamp<std::int64_t>(bottom, top, static_cast<std::int64_t>(rt_height));

  const auto w = static_cast<std::uint32_t>(right - left);
  auto h = static_cast<std::uint32_t>(bottom - top);
  if (dst_h != 0U && h > dst_h) {
    h = dst_h;
  }
  return ResolveSourceRect{
      .x = static_cast<std::uint32_t>(left),
      .y = static_cast<std::uint32_t>(top),
      .width = w,
      .height = h,
  };
}

[[nodiscard]] std::uint32_t ApplyCopyDestSliceOffset(std::uint32_t base_phys,
                                                     const ResolveInfo& info,
                                                     std::uint32_t dest_pitch_pixels,
                                                     std::uint32_t slice_height_pixels,
                                                     std::uint32_t bytes_per_pixel) noexcept {
  if (!info.copy_dest_info.copy_dest_array()) {
    return base_phys & xello::memory::physical_address_mask;
  }
  const std::uint32_t slice = info.copy_dest_info.copy_dest_slice();
  if (slice == 0U || bytes_per_pixel == 0U) {
    return base_phys & xello::memory::physical_address_mask;
  }
  const std::uint32_t aligned_w = xello::base::AlignUp(std::max(dest_pitch_pixels, 1U), 32U);
  const std::uint32_t aligned_h = xello::base::AlignUp(std::max(slice_height_pixels, 1U), 32U);
  const std::uint64_t slice_bytes = xello::base::AlignUp(
      static_cast<std::uint64_t>(aligned_w) * static_cast<std::uint64_t>(aligned_h) *
          static_cast<std::uint64_t>(bytes_per_pixel),
      static_cast<std::uint64_t>(4096U));
  return static_cast<std::uint32_t>(
      (static_cast<std::uint64_t>(base_phys) + (static_cast<std::uint64_t>(slice) * slice_bytes)) &
      static_cast<std::uint64_t>(xello::memory::physical_address_mask));
}

}  // namespace

bool EdramManager::MaterializeLiveTierAToRovForResolve() {
  if (!impl_->initialized || impl_->rov_engine == nullptr || !impl_->rov_engine->IsInitialized()) {
    return false;
  }
  if (!impl_->MaterializeTierASurfacesToRov(EdramPassDesc{}, EdramTierDecision{},
                                            /*materialize_all=*/true)) {
    return false;
  }
  EdramTileTracker& tracker = impl_->ActiveTierPolicy().tile_tracker();
  for (const auto& rec : impl_->sync_scratch) {
    EdramPassDesc p{};
    if (rec.is_depth) {
      p.depth_target = EdramSurfaceDesc{
          .active = true,
          .is_depth = true,
          .cleared_before_load = false,
          .edram_base = rec.edram_base,
          .pitch_pixels = rec.pitch_pixels,
          .height_pixels = rec.height,
          .msaa_samples = rec.msaa_samples,
          .depth_format = rec.depth_format,
      };
    } else {
      p.color_targets[0] = EdramSurfaceDesc{
          .active = true,
          .is_depth = false,
          .cleared_before_load = false,
          .edram_base = rec.edram_base,
          .pitch_pixels = rec.pitch_pixels,
          .height_pixels = rec.height,
          .msaa_samples = rec.msaa_samples,
          .color_format = rec.color_format,
      };
    }
    tracker.CommitRenderPass(p, EdramTier::kTierB_BitExactROV);
  }
  return true;
}

EdramColorResolveRequest EdramManager::BuildColorResolveRequest(const ResolveInfo& info,
                                                                std::uint32_t rt_width,
                                                                std::uint32_t rt_height) noexcept {
  EdramColorResolveRequest req{};
  req.rt_index = std::min<std::uint32_t>(info.copy_control.copy_src_select(), 3U);

  const std::uint32_t pitch = info.copy_dest_pitch.copy_dest_pitch();
  const std::uint32_t dst_h = info.copy_dest_pitch.copy_dest_height();
  req.dest_pitch_pixels = (pitch != 0U) ? pitch : rt_width;

  const ResolveSourceRect src_rect = ComputeResolveSourceRect(info, rt_width, rt_height, dst_h);
  req.rect_x = src_rect.x;
  req.rect_y = src_rect.y;
  req.rect_width = src_rect.width;
  req.rect_height = src_rect.height;

  req.dest_offset_x = xello::base::ExtractBits(info.copy_dest_pixel_offset, 0U, 16U);
  req.dest_offset_y = xello::base::ExtractBits(info.copy_dest_pixel_offset, 16U, 16U);
  if (req.dest_offset_x >= req.dest_pitch_pixels) {
    req.dest_offset_x = 0U;
  }
  if (pitch != 0U && req.rect_width > (req.dest_pitch_pixels - req.dest_offset_x)) {
    req.rect_width = req.dest_pitch_pixels - req.dest_offset_x;
  }
  req.dest_format = info.copy_dest_info.copy_dest_format();
  req.src_rt_format = info.source_color_info.color_format();
  const std::uint32_t slice_h = (dst_h != 0U) ? dst_h : std::max(rt_height, req.rect_height);
  req.dest_base_bytes =
      ApplyCopyDestSliceOffset(info.copy_dest_base_phys, info, req.dest_pitch_pixels, slice_h,
                               ColorFormatBytesPerPixel(req.dest_format));
  req.endian = info.copy_dest_info.copy_dest_endian();
  req.sample_select = info.copy_control.copy_sample_select();
  req.exp_bias = info.copy_dest_info.copy_dest_exp_bias();
  // On ATI Xenos hardware, all RB_COPY eDRAM resolves write 32x32 tiled guest memory;
  // RB_COPY_DEST_INFO::copy_dest_array selects 2D-tiled (0) vs 3D/array-tiled (1), never linear.
  req.dest_tiled = true;
  req.dest_swap_rb = info.copy_dest_info.copy_dest_swap();
  req.src_pwl_gamma = (req.src_rt_format == ColorRenderTargetFormat::k_8_8_8_8_GAMMA);
  req.dst_pwl_gamma = (req.dest_format == ColorFormat::k_8_8_8_8_GAMMA);
  const std::uint32_t dest_num = info.copy_dest_info.copy_dest_number();
  req.signed_dest = (dest_num == 1U || dest_num == 3U);
  req.integer_dest = (dest_num == 2U || dest_num == 3U);
  // Xenos ColorFormat::k_16*_EXPAND (0x1B..0x1D = D3DFMT_*16F_EXPAND) are IEEE FP16, not signed
  // [-32, 32] fixed-point; signed eDRAM fixed-point is ColorRenderTargetFormat::k_16_16 (4) /
  // k_16_16_16_16 (5) and TextureFormat::k_16_16_EDRAM (0x0D) / k_16_16_16_16_EDRAM (0x15).
  req.edram_expand_32 = false;
  req.clear_edram_after_resolve = info.copy_control.color_clear_enable();
  const std::uint32_t clear_mask = info.copy_control.clear_mask();
  req.clear_write_mask = (clear_mask != 0U) ? static_cast<std::uint8_t>(clear_mask) : 0xFU;
  req.clear_color = UnpackEdramClearColor(info.source_color_info.color_format(), info.clear_color,
                                          info.clear_color_hi);
  return req;
}

EdramDepthTransferRequest EdramManager::BuildDepthResolveRequest(const ResolveInfo& info,
                                                                 std::uint32_t rt_width,
                                                                 std::uint32_t rt_height) noexcept {
  EdramDepthTransferRequest req{};
  req.edram_base = info.source_depth_info.depth_base();
  const std::uint32_t pitch = info.copy_dest_pitch.copy_dest_pitch();
  const std::uint32_t dst_h = info.copy_dest_pitch.copy_dest_height();
  req.guest_pitch_pixels = (pitch != 0U) ? pitch : rt_width;

  const ResolveSourceRect src_rect = ComputeResolveSourceRect(info, rt_width, rt_height, dst_h);
  req.rect_x = src_rect.x;
  req.rect_y = src_rect.y;
  req.rect_width = src_rect.width;
  req.rect_height = src_rect.height;
  const std::uint32_t slice_h = (dst_h != 0U) ? dst_h : std::max(rt_height, req.rect_height);
  req.guest_base_bytes =
      ApplyCopyDestSliceOffset(info.copy_dest_base_phys, info, req.guest_pitch_pixels, slice_h, 4U);
  req.guest_offset_x = xello::base::ExtractBits(info.copy_dest_pixel_offset, 0U, 16U);
  req.guest_offset_y = xello::base::ExtractBits(info.copy_dest_pixel_offset, 16U, 16U);
  if (req.guest_offset_x >= req.guest_pitch_pixels) {
    req.guest_offset_x = 0U;
  }
  if (pitch != 0U && req.rect_width > (req.guest_pitch_pixels - req.guest_offset_x)) {
    req.rect_width = req.guest_pitch_pixels - req.guest_offset_x;
  }
  req.msaa_samples = info.surface_info.msaa_samples();
  req.depth_format = info.source_depth_info.depth_format();
  req.endian = info.copy_dest_info.copy_dest_endian();
  req.sample_select = info.copy_control.copy_sample_select();
  req.guest_tiled = true;
  req.include_stencil = true;
  req.clear_after_resolve = info.copy_control.depth_clear_enable();
  req.clear_depth_value =
      (req.depth_format == DepthRenderTargetFormat::kD24FS8)
          ? Float20e4To32(info.depth_clear_value.depth_clear())
          : (static_cast<float>(info.depth_clear_value.depth_clear()) / 16777215.0F);
  req.clear_stencil_value = info.depth_clear_value.stencil_clear();
  return req;
}

EdramTier EdramManager::PredictRenderPassTier(const EdramPassDesc& pass_desc,
                                              MsaaSamples msaa_samples,
                                              bool force_tier_a) const noexcept {
  if (!impl_->initialized || force_tier_a) {
    return EdramTier::kTierA_NativeTBDR;
  }
  const bool rov_available = (impl_->rov_engine != nullptr && impl_->rov_engine->IsInitialized());
  if (!rov_available) {
    return EdramTier::kTierA_NativeTBDR;
  }
  const EdramTierPolicy& policy = impl_->ActiveTierPolicy();
  bool any_needs_tier_b_unpack = SurfaceHasResidentTierTiles(
      policy.tile_tracker(), pass_desc.depth_target, EdramTier::kTierB_BitExactROV);
  for (std::uint32_t i = 0U; i < 4U && !any_needs_tier_b_unpack; ++i) {
    any_needs_tier_b_unpack = SurfaceHasResidentTierTiles(
        policy.tile_tracker(), pass_desc.color_targets[i], EdramTier::kTierB_BitExactROV);
  }
  const bool retain_msaa_on_tier_b =
      (MsaaSampleCount(msaa_samples) > 1U) && any_needs_tier_b_unpack;
  const EdramModeOverride mode_override =
      retain_msaa_on_tier_b ? EdramModeOverride::kTierB : GetConfiguredEdramModeOverride();
  const EdramTierDecision eval = policy.EvaluateRenderPass(pass_desc, mode_override);
  return eval.selected_tier;
}

std::uint32_t EdramManager::LiveTierASurfaceHeight(std::uint32_t edram_base, bool is_depth,
                                                   std::uint32_t pitch_pixels,
                                                   MsaaSamples msaa_samples) const noexcept {
  if (!impl_->initialized) {
    return 0U;
  }
  std::uint32_t max_h = 0U;
  for (const auto& rec : impl_->live_tier_a_surfaces) {
    if (rec.edram_base == edram_base && rec.is_depth == is_depth &&
        rec.pitch_pixels == pitch_pixels && rec.msaa_samples == msaa_samples) {
      max_h = std::max(max_h, rec.height);
    }
  }
  return max_h;
}

EdramTileTracker& EdramManager::tile_tracker() noexcept {
  return impl_->ActiveTierPolicy().tile_tracker();
}

const EdramTileTracker& EdramManager::tile_tracker() const noexcept {
  return impl_->ActiveTierPolicy().tile_tracker();
}

std::uint64_t EdramManager::MemorylessResidentBytes() const noexcept {
  return impl_->stats.memoryless_resident_bytes;
}

std::uint64_t EdramManager::PrivateResidentBytes() const noexcept {
  return impl_->stats.private_resident_bytes;
}

std::uint64_t EdramManager::StagingBufferBytes() const noexcept {
  return impl_->stats.staging_buffer_bytes;
}

EdramManagerStats EdramManager::Stats() const noexcept {
  EdramManagerStats out = impl_->stats;
  const EdramTierPolicyStats pstats = impl_->ActiveTierPolicy().Stats();
  out.tracker = pstats.tracker;
  out.tier_a_passes = pstats.tier_a_passes;
  out.tier_b_passes = pstats.tier_b_passes;
  out.tier_escalations = pstats.escalations_to_tier_b;
  out.tier_deescalations = pstats.deescalations_to_tier_a;
  return out;
}

void EdramManager::ResetStats() noexcept {
  const std::uint64_t memless_bytes = impl_->stats.memoryless_resident_bytes;
  const std::uint64_t priv_bytes = impl_->stats.private_resident_bytes;
  const std::uint64_t stg_bytes = impl_->stats.staging_buffer_bytes;
  impl_->stats = EdramManagerStats{};
  impl_->stats.memoryless_resident_bytes = memless_bytes;
  impl_->stats.private_resident_bytes = priv_bytes;
  impl_->stats.staging_buffer_bytes = stg_bytes;
  impl_->stats.tracker = impl_->ActiveTierPolicy().tile_tracker().stats();
}

MTL4RenderPassDescriptor* GetEdramRenderPassDescriptor(const EdramManager& mgr) noexcept {
  return (mgr.impl() != nullptr) ? mgr.impl()->render_pass_desc : nil;
}

id<MTLTexture> GetEdramActiveColorTexture(const EdramManager& mgr,
                                          std::uint32_t rt_index) noexcept {
  if (mgr.impl() == nullptr || rt_index >= 4U) {
    return nil;
  }
  return mgr.impl()->active_color_textures[rt_index];
}

id<MTLTexture> GetEdramActiveDepthTexture(const EdramManager& mgr) noexcept {
  return (mgr.impl() != nullptr) ? mgr.impl()->active_depth_texture : nil;
}

bool DispatchEdramTileColorResolve(EdramManager& mgr, id<MTL4RenderCommandEncoder> render_enc,
                                   const EdramColorResolveRequest& request,
                                   Metal4BarrierTracker* barrier_tracker) {
  auto* impl = mgr.impl();
  if (impl == nullptr || !impl->initialized || render_enc == nil || impl->context == nullptr ||
      !impl->context->HasGuestRamBuffer() || request.rt_index >= 4U || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }

  if (impl->active_color_pixel_formats[request.rt_index] == MTLPixelFormatInvalid) {
    return false;
  }

  id<MTLRenderPipelineState> tile_pso = impl->GetOrCreateTileResolvePso(request.rt_index);
  if (tile_pso == nil) {
    return false;
  }

  const std::uint32_t pitch_pixels =
      (request.dest_pitch_pixels != 0U) ? request.dest_pitch_pixels : request.rect_width;

  shaders::EdramTileResolveParams params{};
  params.dest_base_bytes = request.dest_base_bytes & xello::memory::physical_address_mask;
  params.dest_pitch_pixels = pitch_pixels;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.dest_offset_x = request.dest_offset_x;
  params.dest_offset_y = request.dest_offset_y;
  params.dest_format = static_cast<std::uint32_t>(request.dest_format);
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.sample_select = static_cast<std::uint32_t>(request.sample_select);
  params.exp_bias = request.exp_bias;
  params.flags =
      (request.dest_tiled ? shaders::k_edram_resolve_flag_dest_tiled : 0U) |
      (request.dest_swap_rb ? shaders::k_edram_resolve_flag_dest_swap_rb : 0U) |
      (request.src_pwl_gamma ? shaders::k_edram_resolve_flag_src_pwl_gamma : 0U) |
      (request.dst_pwl_gamma ? shaders::k_edram_resolve_flag_dst_pwl_gamma : 0U) |
      (request.clear_edram_after_resolve ? shaders::k_edram_resolve_flag_clear_edram : 0U) |
      (request.signed_dest ? shaders::k_edram_resolve_flag_signed_dest : 0U) |
      (request.edram_expand_32 ? shaders::k_edram_resolve_flag_edram_expand_32 : 0U) |
      (request.integer_dest ? shaders::k_edram_resolve_flag_integer_dest : 0U);
  params.src_rt_format = static_cast<std::uint32_t>(request.src_rt_format);
  params.clear_write_mask = request.clear_write_mask & 0xFU;
  params.reserved = 0U;
  params.clear_color = request.clear_color;

  const ConstantRingSlice param_slice =
      impl->context->AllocateConstants(sizeof(shaders::EdramTileResolveParams), 16U);
  if (!param_slice.valid()) {
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4ArgumentTable> tile_tbl = impl->context->impl()->tile_argument_table;
  [tile_tbl setAddress:param_slice.gpu_address atIndex:0];
  [tile_tbl setAddress:impl->context->GuestRamGpuAddress() atIndex:1];

  [render_enc setArgumentTable:tile_tbl atStages:MTLRenderStageTile];
  [render_enc setRenderPipelineState:tile_pso];

  const NSUInteger tw = std::max<NSUInteger>(1U, render_enc.tileWidth);
  const NSUInteger th = std::max<NSUInteger>(1U, render_enc.tileHeight);
  [render_enc dispatchThreadsPerTile:MTLSizeMake(tw, th, 1)];

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kGuestRam, GpuStage::kTile,
                                 /*resource_aliased=*/true);
    const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
        ResourceDomain::kGuestRam, GpuStage::kTile | GpuStage::kFragment,
        GpuStage::kFragment | GpuStage::kDispatch | GpuStage::kVertex | GpuStage::kBlit,
        BarrierVisibility::kDeviceAndAlias);
    EmitBarrierOnEncoder(render_enc, prod);
  } else {
    [render_enc
        barrierAfterStages:(MTLStageTile | MTLStageFragment)
         beforeQueueStages:(MTLStageVertex | MTLStageFragment | MTLStageDispatch | MTLStageBlit)
         visibilityOptions:(MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias)];
  }

  // Mark resolved guest RAM region dirty + GPU-written so TextureCache bypasses stale CPU CRC32.
  const std::uint32_t bpp = ColorFormatBytesPerPixel(request.dest_format);
  const std::uint32_t eff_p =
      request.dest_tiled ? xello::base::AlignUp(pitch_pixels, 32U) : pitch_pixels;
  const std::uint32_t eff_h =
      request.dest_tiled ? xello::base::AlignUp(request.dest_offset_y + request.rect_height, 32U)
                         : (request.dest_offset_y + request.rect_height);
  const std::uint32_t resolved_bytes = eff_p * eff_h * bpp;
  if (impl->memory != nullptr && impl->memory->IsInitialized()) {
    impl->memory->dirty_tracker().MarkRangeDirty(params.dest_base_bytes, resolved_bytes);
  }
  if (impl->texture_cache != nullptr) {
    impl->texture_cache->MarkGpuWrittenRange(params.dest_base_bytes, resolved_bytes);
  }

  if (request.clear_edram_after_resolve &&
      impl->active_pass_desc.color_targets[request.rt_index].active) {
    mgr.ClearSurface(impl->active_pass_desc.color_targets[request.rt_index]);
  }

  ++impl->stats.tile_resolves_dispatched;
  return true;
}

void ApplyEdramDepthBounds(EdramManager& mgr, id<MTL4RenderCommandEncoder> render_enc,
                           float min_bound, float max_bound) noexcept {
  if (render_enc == nil) {
    return;
  }
  const float lo = std::clamp(min_bound, 0.0F, 1.0F);
  const float hi = std::clamp(std::max(lo, max_bound), 0.0F, 1.0F);
  [render_enc setDepthTestMinBound:lo maxBound:hi];
  if (mgr.impl() != nullptr) {
    ++mgr.impl()->stats.depth_bounds_applications;
  }
}

void ApplyEdramDepthBias(EdramManager& mgr, id<MTL4RenderCommandEncoder> render_enc,
                         const TierADepthBiasParams& bias) noexcept {
  if (render_enc == nil) {
    return;
  }
  if (bias.enabled) {
    [render_enc setDepthBias:bias.depth_bias slopeScale:bias.slope_scale clamp:bias.clamp];
  } else {
    [render_enc setDepthBias:0.0F slopeScale:0.0F clamp:0.0F];
  }
  if (mgr.impl() != nullptr) {
    ++mgr.impl()->stats.depth_bias_applications;
  }
}

}  // namespace xello::gpu::metal4
