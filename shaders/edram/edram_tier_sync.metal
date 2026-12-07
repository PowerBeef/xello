// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe) Tier-A <-> Tier-B 10 MiB raw eDRAM
// synchronization kernels and partial depth-rect clear shaders.
//
// Self-contained (only #include <metal_stdlib>) so it compiles identically both
// offline into XelloShaders.metallib and online via MTL4Compiler.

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
                  float((lo >> 24u) & 0xFFu)) *
           (1.0f / 255.0f);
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
    return float4(
        float(as_type<half>(ushort(lo & 0xFFFFu))), float(as_type<half>(ushort(lo >> 16u))),
        float(as_type<half>(ushort(hi & 0xFFFFu))), float(as_type<half>(ushort(hi >> 16u))));
  }
  if (rt_format == kSyncRtFmt32_Float) {
    return float4(as_type<float>(lo), 0.0f, 0.0f, 1.0f);
  }
  if (rt_format == kSyncRtFmt32_32_Float) {
    return float4(as_type<float>(lo), as_type<float>(hi), 0.0f, 1.0f);
  }
  return float4(float(lo & 0xFFu), float((lo >> 8u) & 0xFFu), float((lo >> 16u) & 0xFFu),
                float((lo >> 24u) & 0xFFu)) *
         (1.0f / 255.0f);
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
  const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, gid.x, py,
                                          0u, params.msaa_samples, is_64bpp, false);
  raw_edram[idx] = words.x;
  if (is_64bpp) {
    raw_edram[idx + 1u] = words.y;
  }
}

kernel void edram_sync_tier_a_color_msaa_to_rov(constant EdramTierSyncParams& params [[buffer(0)]],
                                                device uint* raw_edram [[buffer(1)]],
                                                texture2d_ms<float, access::read> src_tex
                                                [[texture(0)]],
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
    const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, gid.x, py,
                                            s, params.msaa_samples, is_64bpp, false);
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
  const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, gid.x, py,
                                          0u, 0u, false, true);
  raw_edram[idx] = (d24 << 8u) | (st & 0xFFu);
}

kernel void edram_sync_tier_a_depth_msaa_to_rov(constant EdramTierSyncParams& params [[buffer(0)]],
                                                device uint* raw_edram [[buffer(1)]],
                                                texture2d_ms<float, access::read> depth_tex
                                                [[texture(0)]],
                                                texture2d_ms<uint, access::read> stencil_tex
                                                [[texture(1)]],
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
    const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, gid.x, py,
                                            s, params.msaa_samples, false, true);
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
  const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, gid.x, py,
                                          0u, params.msaa_samples, is_64bpp, false);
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
  const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, gid.x, py,
                                          0u, params.msaa_samples, false, true);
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

fragment float4 edram_sync_rov_to_tier_a_color_msaa_fs(SyncMsaaUnpackStage in [[stage_in]],
                                                       uint sample_id [[sample_id]],
                                                       constant EdramTierSyncParams& params
                                                       [[buffer(0)]],
                                                       device const uint* raw_edram [[buffer(1)]]) {
  const uint2 px = uint2(in.position.xy);
  if (px.x >= params.width || px.y < params.y_offset || px.y >= (params.y_offset + params.height)) {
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
  if (px.x >= params.width || px.y < params.y_offset || px.y >= (params.y_offset + params.height)) {
    discard_fragment();
    return out;
  }
  const uint idx = sync_sample_word_index(params.edram_base, params.edram_pitch_tiles, px.x, px.y,
                                          sample_id, params.msaa_samples, false, true);
  const uint word = raw_edram[idx];
  out.depth =
      (params.format == 1u) ? sync_20e4_to_float32(word >> 8u) : (float(word >> 8u) / 16777215.0f);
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
  const uint c_idx =
      sync_sample_word_index(params.color.edram_base, params.color.edram_pitch_tiles, px.x, px.y,
                             sample_id, params.color.msaa_samples, is_64bpp, false);
  const uint2 raw_words = uint2(raw_edram[c_idx], is_64bpp ? raw_edram[c_idx + 1u] : 0u);
  out.color0 = sync_unpack_color_words(raw_words, params.color.format);

  const uint d_idx =
      sync_sample_word_index(params.depth.edram_base, params.depth.edram_pitch_tiles, px.x, px.y,
                             sample_id, params.depth.msaa_samples, false, true);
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

fragment SyncMsaaDepthOut edram_clear_depth_rect_fs(constant EdramDepthRectClearParams& params
                                                    [[buffer(0)]]) {
  SyncMsaaDepthOut out;
  out.depth = params.clear_depth;
  out.stencil = params.clear_stencil & 0xFFu;
  return out;
}
