// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe) Tier-A Native TBDR eDRAM
// Tile Shader Color Resolve & Compute Depth Resolve/Upload Kernels.
//
// Self-contained (only #include <metal_stdlib>) so it compiles identically both
// offline into XelloShaders.metallib and online via MTL4Compiler.
// Host-side parameter structs are mirrored in shaders/edram/edram_resolve_types.h.

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Shared Constants & Parameter Layouts
// =============================================================================

constant uint kGuestRamByteMask = 0x1FFFFFFFu;
constant uint kGuestRamDwordMask = 0x07FFFFFFu;

constant uint kEdramResolveFlagDestTiled = 1u << 0u;
constant uint kEdramResolveFlagDestSwapRB = 1u << 1u;
constant uint kEdramResolveFlagSrcPwlGamma = 1u << 2u;
constant uint kEdramResolveFlagDstPwlGamma = 1u << 3u;
constant uint kEdramResolveFlagClearEdram = 1u << 4u;
constant uint kEdramResolveFlagSignedDest = 1u << 5u;
constant uint kEdramResolveFlagEdramExpand32 = 1u << 6u;
constant uint kEdramResolveFlagIntegerDest = 1u << 7u;

constant uint kEdramDepthFlagGuestTiled = 1u << 0u;
constant uint kEdramDepthFlagHasStencil = 1u << 1u;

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

struct EdramTileResolveParams {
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
  uint src_rt_format;
  uint clear_write_mask;
  uint reserved;

  float4 clear_color;
};

struct EdramDepthResolveParams {
  uint guest_base_bytes;
  uint guest_pitch_pixels;
  uint rect_x;
  uint rect_y;

  uint rect_width;
  uint rect_height;
  uint guest_offset_x;
  uint guest_offset_y;

  uint is_d24fs8;
  uint endian;
  uint sample_select;
  uint flags;

  uint buffer_pitch_pixels;
  uint reserved_0;
  uint reserved_1;
  uint reserved_2;
};

// =============================================================================
// Endian Swap & Exact Xenos 32x32 Macro-Tile Addressing Helpers
// =============================================================================

inline uint xenos_swap_u32(uint v, uint endian) {
  switch (endian & 3u) {
    case 1u:  // k8in16
      return ((v & 0x00FF00FFu) << 8u) | ((v >> 8u) & 0x00FF00FFu);
    case 2u:  // k8in32
      return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) | ((v >> 8u) & 0x0000FF00u) |
             ((v >> 24u) & 0x000000FFu);
    case 3u:  // k16in32
      return (v << 16u) | (v >> 16u);
    default:  // kNone
      return v;
  }
}

inline ushort xenos_swap_u16(ushort v, uint endian) {
  const uint e = endian & 3u;
  if (e == 1u || e == 2u) {
    return ushort((uint(v) << 8u) | (uint(v) >> 8u));
  }
  return v;
}

// Exact Xenos 2D 32x32 macro-tile block offset (XGAddress2DTiledOffset).
// Returns block/pixel index (multiply by 1u << log2_bpp for byte offset).
inline uint xenos_tiled_offset_2d_outer(uint y, uint width_aligned, uint log2_bpp) {
  const uint macro = ((y >> 5u) * (width_aligned >> 5u)) << (log2_bpp + 7u);
  const uint micro_y = ((y & 6u) << 2u) << log2_bpp;
  return macro + ((micro_y & ~15u) << 1u) + (micro_y & 15u) + ((y & 8u) << (3u + log2_bpp)) +
         ((y & 1u) << 4u);
}

inline uint xenos_tiled_offset_2d_inner(uint x, uint y, uint log2_bpp, uint outer) {
  const uint macro_x = (x >> 5u) << (log2_bpp + 7u);
  const uint micro_x = (x & 7u) << log2_bpp;
  const uint offset = outer + macro_x + ((micro_x & ~15u) << 1u) + (micro_x & 15u);
  const uint bank = ((((y & 8u) >> 2u) + (x >> 3u)) & 3u) << 6u;
  const uint byte_off = ((offset & ~511u) << 3u) + ((offset & 448u) << 2u) + (offset & 63u) +
                        ((y & 16u) << 7u) + bank;
  return byte_off >> log2_bpp;
}

inline uint xenos_surface_byte_offset(uint x, uint y, uint pitch_pixels, uint log2_bpp,
                                      bool tiled) {
  if (tiled) {
    const uint aligned_pitch = (pitch_pixels + 31u) & ~31u;
    const uint outer = xenos_tiled_offset_2d_outer(y, aligned_pitch, log2_bpp);
    return xenos_tiled_offset_2d_inner(x, y, log2_bpp, outer) << log2_bpp;
  }
  return (y * pitch_pixels + x) << log2_bpp;
}

// =============================================================================
// Exact Xenos Format Conversion Helpers (7e3, 20e4, PWL Gamma, Expand16)
// =============================================================================

// Exact IEEE FP32 -> Xenos 7e3 (10-bit unsigned float: 3-bit exp bias 3, 7-bit mantissa).
// Range [0.0, 31.875]; negative/NaN clamp to 0; >= 31.875 clamps to 0x3FF.
inline uint xenos_float32_to_7e3(float x) {
  if (!(x > 0.0f)) {
    return 0u;
  }
  if (x >= 31.875f) {
    return 0x3FFu;
  }
  const uint bits = as_type<uint>(x);
  if (bits < 0x3E800000u) {
    // Denormal range [0.0, 0.25): step is 2^-9 = 1/512; 128 seamlessly maps to 0x080 (0.25).
    return uint(rint(x * 512.0f));
  }
  // Normal range [0.25, 31.875): exp_fp32 in [125..131] -> exp_7e3 = exp_fp32 - 124.
  const uint shifted = bits - 0x3E000000u;
  const uint round_bias = 0x7FFFu + ((shifted >> 16u) & 1u);
  return min((shifted + round_bias) >> 16u, 0x3FFu);
}

// Exact Xenos 7e3 -> IEEE FP32 (bit-exact across all 1,024 values 0x000..0x3FF).
inline float xenos_7e3_to_float32(uint v) {
  const uint clamped = v & 0x3FFu;
  const uint e = clamped >> 7u;
  const uint m = clamped & 0x7Fu;
  if (e == 0u) {
    return float(m) * (1.0f / 512.0f);
  }
  return as_type<float>(((e + 124u) << 23u) | (m << 16u));
}

// Exact IEEE FP32 -> Xenos 20e4 (24-bit unsigned float depth: 4-bit exp bias 15, 20-bit mantissa).
// Range [0.0, 2.0 - 2^-20]; negative/NaN -> 0; >= 2.0 - 2^-20 -> 0xFFFFFF.
inline uint xenos_float32_to_20e4(float x) {
  if (!(x > 0.0f)) {
    return 0u;
  }
  const uint bits = as_type<uint>(x);
  if (bits >= 0x3FFFFFF8u) {
    return 0xFFFFFFu;
  }
  if (bits < 0x38800000u) {
    // Denormal range [0.0, 2^-14): step is 2^-34; 2^34 = as_type<float>(0x50800000u).
    return uint(rint(x * as_type<float>(0x50800000u)));
  }
  // Normal range [2^-14, 2.0): exp_fp32 in [113..127] -> exp_20e4 = exp_fp32 - 112.
  const uint shifted = bits - 0x38000000u;
  const uint round_bias = 3u + ((shifted >> 3u) & 1u);
  return min((shifted + round_bias) >> 3u, 0xFFFFFFu);
}

// Exact Xenos 20e4 -> IEEE FP32 (bit-exact across all 2^24 values 0x000000..0xFFFFFF).
inline float xenos_20e4_to_float32(uint v) {
  const uint d24 = v & 0xFFFFFFu;
  if (d24 < 0x100000u) {
    // Denormal: m * 2^-34 (2^-34 = as_type<float>(0x2E800000u)).
    return float(d24) * as_type<float>(0x2E800000u);
  }
  return as_type<float>((d24 + 0x07000000u) << 3u);
}

// Exact Xbox 360 4-segment Piecewise-Linear (PWL) Gamma Curve.
inline float xenos_pwl_linear_to_gamma_scalar(float x) {
  const float c = saturate(x);
  if (c < 0.0625f) {
    return c * 4.0f;
  }
  if (c < 0.125f) {
    return c * 2.0f + 0.125f;
  }
  if (c < 0.5f) {
    return c + 0.25f;
  }
  return c * 0.5f + 0.5f;
}

inline float xenos_pwl_gamma_to_linear_scalar(float y) {
  const float c = saturate(y);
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

inline float4 xenos_pwl_linear_to_gamma(float4 c) {
  return float4(xenos_pwl_linear_to_gamma_scalar(c.r), xenos_pwl_linear_to_gamma_scalar(c.g),
                xenos_pwl_linear_to_gamma_scalar(c.b), saturate(c.a));
}

inline float4 xenos_pwl_gamma_to_linear(float4 c) {
  return float4(xenos_pwl_gamma_to_linear_scalar(c.r), xenos_pwl_gamma_to_linear_scalar(c.g),
                xenos_pwl_gamma_to_linear_scalar(c.b), saturate(c.a));
}

inline uint xenos_pack_unorm(float v, uint max_val) {
  return uint(rint(saturate(v) * float(max_val)));
}

inline uint xenos_pack_snorm(float v, int max_val, uint mask) {
  const int s = int(rint(clamp(v, -1.0f, 1.0f) * float(max_val)));
  return uint(s) & mask;
}

inline uint xenos_pack_uint(float v, uint max_val) {
  const float f = isnan(v) ? 0.0f : clamp(v, 0.0f, float(max_val));
  return uint(rint(f));
}

inline uint xenos_pack_sint(float v, int min_val, int max_val, uint mask) {
  const float f = isnan(v) ? 0.0f : clamp(v, float(min_val), float(max_val));
  return uint(int(rint(f))) & mask;
}

inline uint xenos_pack_channel(float v, uint umax, int smin, int smax, uint mask, bool is_signed,
                               bool is_integer) {
  if (is_integer) {
    return is_signed ? xenos_pack_sint(v, smin, smax, mask) : xenos_pack_uint(v, umax);
  }
  return is_signed ? xenos_pack_snorm(v, smax, mask) : xenos_pack_unorm(v, umax);
}

inline ushort xenos_pack_expand16(float v) {
  const int s = int(rint(clamp(v, -32.0f, 32.0f) * (32767.0f / 32.0f)));
  return ushort(short(s));
}

// =============================================================================
// Byte / Halfword / Word Writeback Helpers into Zero-Copy UMA Guest RAM
// =============================================================================

inline void xenos_store_u8(device uint* guest_ram, uint byte_offset, uchar value, uint endian) {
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

inline void xenos_store_u16(device uint* guest_ram, uint byte_offset, ushort value, uint endian) {
  const uint half_idx = (byte_offset & kGuestRamByteMask) >> 1u;
  const uint e = endian & 3u;
  const uint dst_idx = (e == 2u || e == 3u) ? (half_idx ^ 1u) : half_idx;
  device ushort* ram16 = reinterpret_cast<device ushort*>(guest_ram);
  ram16[dst_idx] = xenos_swap_u16(value, e);
}

inline void xenos_store_u32(device uint* guest_ram, uint byte_offset, uint value, uint endian) {
  const uint word_idx = (byte_offset >> 2u) & kGuestRamDwordMask;
  guest_ram[word_idx] = xenos_swap_u32(value, endian);
}

inline void xenos_store_u64(device uint* guest_ram, uint byte_offset, uint2 value, uint endian) {
  const uint word_idx = (byte_offset >> 2u) & kGuestRamDwordMask;
  guest_ram[word_idx] = xenos_swap_u32(value.x, endian);
  guest_ram[(word_idx + 1u) & kGuestRamDwordMask] = xenos_swap_u32(value.y, endian);
}

inline void xenos_store_u128(device uint* guest_ram, uint byte_offset, uint4 value, uint endian) {
  const uint word_idx = (byte_offset >> 2u) & kGuestRamDwordMask;
  guest_ram[word_idx] = xenos_swap_u32(value.x, endian);
  guest_ram[(word_idx + 1u) & kGuestRamDwordMask] = xenos_swap_u32(value.y, endian);
  guest_ram[(word_idx + 2u) & kGuestRamDwordMask] = xenos_swap_u32(value.z, endian);
  guest_ram[(word_idx + 3u) & kGuestRamDwordMask] = xenos_swap_u32(value.w, endian);
}

inline uint xenos_dest_format_log2_bpp(uint fmt) {
  switch (fmt) {
    case kFmt8:
    case kFmt8_A:
    case kFmt8_B:
      return 0u;  // 1 Bpp
    case kFmt1_5_5_5:
    case kFmt5_6_5:
    case kFmt6_5_5:
    case kFmt8_8:
    case kFmt4_4_4_4:
    case kFmt16:
    case kFmt16_Expand:
    case kFmt16_Float:
      return 1u;  // 2 Bpp
    case kFmt16_16_16_16:
    case kFmt16_16_16_16_Expand:
    case kFmt16_16_16_16_Float:
    case kFmt32_32_Float:
      return 3u;  // 8 Bpp
    case kFmt32_32_32_32_Float:
      return 4u;  // 16 Bpp
    default:
      return 2u;  // 4 Bpp
  }
}

// =============================================================================
// Shared Tile Color Resolve Core (1x / 2x / 4x MSAA -> Guest RAM)
// =============================================================================

inline void xenos_pack_and_store_color(float4 color, uint dest_x, uint dest_y,
                                       constant EdramTileResolveParams& params,
                                       device uint* guest_ram) {
  const bool tiled = (params.flags & kEdramResolveFlagDestTiled) != 0u;
  const bool swap_rb = (params.flags & kEdramResolveFlagDestSwapRB) != 0u;
  const bool src_pwl = (params.flags & kEdramResolveFlagSrcPwlGamma) != 0u;
  const bool dst_pwl = (params.flags & kEdramResolveFlagDstPwlGamma) != 0u;
  const bool is_signed = (params.flags & kEdramResolveFlagSignedDest) != 0u;
  const bool is_expand32 = (params.flags & kEdramResolveFlagEdramExpand32) != 0u;
  const bool is_integer = (params.flags & kEdramResolveFlagIntegerDest) != 0u;

  float4 c = color;
  if (src_pwl) {
    c = xenos_pwl_gamma_to_linear(c);
  }
  if (params.exp_bias != 0) {
    c = ldexp(c, int4(params.exp_bias));
  }
  // S6-GPU-01: *_As16 formats are not implicitly PWL-encoded unless dst_pwl or kFmt8_8_8_8_Gamma.
  if (dst_pwl || params.dest_format == kFmt8_8_8_8_Gamma) {
    c = xenos_pwl_linear_to_gamma(c);
  }
  if (swap_rb) {
    c = float4(c.b, c.g, c.r, c.a);
  }

  const uint log2_bpp = xenos_dest_format_log2_bpp(params.dest_format);
  const uint byte_off =
      params.dest_base_bytes +
      xenos_surface_byte_offset(dest_x, dest_y, params.dest_pitch_pixels, log2_bpp, tiled);

  switch (params.dest_format) {
    case kFmt8:
    case kFmt8_A:
    case kFmt8_B: {
      const float ch =
          (params.dest_format == kFmt8_A) ? c.a : ((params.dest_format == kFmt8_B) ? c.b : c.r);
      const uchar b = uchar(xenos_pack_channel(ch, 255u, -128, 127, 0xFFu, is_signed, is_integer));
      xenos_store_u8(guest_ram, byte_off, b, params.endian);
      break;
    }

    case kFmt8_8: {
      const uint r = xenos_pack_channel(c.r, 255u, -128, 127, 0xFFu, is_signed, is_integer);
      const uint g = xenos_pack_channel(c.g, 255u, -128, 127, 0xFFu, is_signed, is_integer);
      xenos_store_u16(guest_ram, byte_off, ushort(r | (g << 8u)), params.endian);
      break;
    }

    case kFmt5_6_5: {
      const uint r = xenos_pack_unorm(c.r, 31u);
      const uint g = xenos_pack_unorm(c.g, 63u);
      const uint b = xenos_pack_unorm(c.b, 31u);
      xenos_store_u16(guest_ram, byte_off, ushort(r | (g << 5u) | (b << 11u)), params.endian);
      break;
    }

    case kFmt6_5_5: {
      const uint r = xenos_pack_unorm(c.r, 63u);
      const uint g = xenos_pack_unorm(c.g, 31u);
      const uint b = xenos_pack_unorm(c.b, 31u);
      xenos_store_u16(guest_ram, byte_off, ushort(r | (g << 6u) | (b << 11u)), params.endian);
      break;
    }

    case kFmt1_5_5_5: {
      const uint r = xenos_pack_unorm(c.r, 31u);
      const uint g = xenos_pack_unorm(c.g, 31u);
      const uint b = xenos_pack_unorm(c.b, 31u);
      const uint a = xenos_pack_unorm(c.a, 1u);
      xenos_store_u16(guest_ram, byte_off, ushort(r | (g << 5u) | (b << 10u) | (a << 15u)),
                      params.endian);
      break;
    }

    case kFmt4_4_4_4: {
      const uint r = xenos_pack_unorm(c.r, 15u);
      const uint g = xenos_pack_unorm(c.g, 15u);
      const uint b = xenos_pack_unorm(c.b, 15u);
      const uint a = xenos_pack_unorm(c.a, 15u);
      xenos_store_u16(guest_ram, byte_off, ushort(r | (g << 4u) | (b << 8u) | (a << 12u)),
                      params.endian);
      break;
    }

    case kFmt16: {
      const bool exp32 = !is_integer && is_expand32;
      const ushort h = exp32 ? xenos_pack_expand16(c.r)
                             : ushort(xenos_pack_channel(c.r, 65535u, -32768, 32767, 0xFFFFu,
                                                         is_signed, is_integer));
      xenos_store_u16(guest_ram, byte_off, h, params.endian);
      break;
    }

    case kFmt16_Float:
    case kFmt16_Expand: {
      // Xenos ColorFormat::k_16_EXPAND (0x1B = D3DFMT_R16F_EXPAND) stores IEEE FP16.
      xenos_store_u16(guest_ram, byte_off, as_type<ushort>(half(c.r)), params.endian);
      break;
    }

    case kFmt2_10_10_10_Float: {
      const uint r = xenos_float32_to_7e3(c.r);
      const uint g = xenos_float32_to_7e3(c.g);
      const uint b = xenos_float32_to_7e3(c.b);
      const uint a = xenos_pack_unorm(c.a, 3u);
      const uint packed = r | (g << 10u) | (b << 20u) | (a << 30u);
      xenos_store_u32(guest_ram, byte_off, packed, params.endian);
      break;
    }

    case kFmt2_10_10_10:
    case kFmt2_10_10_10_As16: {
      const uint r = xenos_pack_channel(c.r, 1023u, -512, 511, 0x3FFu, is_signed, is_integer);
      const uint g = xenos_pack_channel(c.g, 1023u, -512, 511, 0x3FFu, is_signed, is_integer);
      const uint b = xenos_pack_channel(c.b, 1023u, -512, 511, 0x3FFu, is_signed, is_integer);
      const uint a = xenos_pack_channel(c.a, 3u, -2, 1, 0x3u, is_signed, is_integer);
      const uint packed = r | (g << 10u) | (b << 20u) | (a << 30u);
      xenos_store_u32(guest_ram, byte_off, packed, params.endian);
      break;
    }

    case kFmt10_11_11: {
      const uint r = xenos_pack_channel(c.r, 2047u, -1024, 1023, 0x7FFu, is_signed, is_integer);
      const uint g = xenos_pack_channel(c.g, 2047u, -1024, 1023, 0x7FFu, is_signed, is_integer);
      const uint b = xenos_pack_channel(c.b, 1023u, -512, 511, 0x3FFu, is_signed, is_integer);
      xenos_store_u32(guest_ram, byte_off, r | (g << 11u) | (b << 22u), params.endian);
      break;
    }

    case kFmt11_11_10: {
      const uint r = xenos_pack_channel(c.r, 1023u, -512, 511, 0x3FFu, is_signed, is_integer);
      const uint g = xenos_pack_channel(c.g, 2047u, -1024, 1023, 0x7FFu, is_signed, is_integer);
      const uint b = xenos_pack_channel(c.b, 2047u, -1024, 1023, 0x7FFu, is_signed, is_integer);
      xenos_store_u32(guest_ram, byte_off, r | (g << 10u) | (b << 21u), params.endian);
      break;
    }

    case kFmt16_16: {
      const bool exp32 = !is_integer && is_expand32;
      const uint r =
          exp32 ? uint(xenos_pack_expand16(c.r))
                : xenos_pack_channel(c.r, 65535u, -32768, 32767, 0xFFFFu, is_signed, is_integer);
      const uint g =
          exp32 ? uint(xenos_pack_expand16(c.g))
                : xenos_pack_channel(c.g, 65535u, -32768, 32767, 0xFFFFu, is_signed, is_integer);
      xenos_store_u32(guest_ram, byte_off, r | (g << 16u), params.endian);
      break;
    }

    case kFmt16_16_Float:
    case kFmt16_16_Expand: {
      // Xenos ColorFormat::k_16_16_EXPAND (0x1C = D3DFMT_G16R16F_EXPAND) stores IEEE FP16.
      const uint lo = uint(as_type<ushort>(half(c.r)));
      const uint hi = uint(as_type<ushort>(half(c.g)));
      xenos_store_u32(guest_ram, byte_off, lo | (hi << 16u), params.endian);
      break;
    }

    case kFmt16_16_16_16: {
      const bool exp32 = !is_integer && is_expand32;
      const uint r =
          exp32 ? uint(xenos_pack_expand16(c.r))
                : xenos_pack_channel(c.r, 65535u, -32768, 32767, 0xFFFFu, is_signed, is_integer);
      const uint g =
          exp32 ? uint(xenos_pack_expand16(c.g))
                : xenos_pack_channel(c.g, 65535u, -32768, 32767, 0xFFFFu, is_signed, is_integer);
      const uint b =
          exp32 ? uint(xenos_pack_expand16(c.b))
                : xenos_pack_channel(c.b, 65535u, -32768, 32767, 0xFFFFu, is_signed, is_integer);
      const uint a =
          exp32 ? uint(xenos_pack_expand16(c.a))
                : xenos_pack_channel(c.a, 65535u, -32768, 32767, 0xFFFFu, is_signed, is_integer);
      xenos_store_u64(guest_ram, byte_off, uint2(r | (g << 16u), b | (a << 16u)), params.endian);
      break;
    }

    case kFmt16_16_16_16_Float:
    case kFmt16_16_16_16_Expand: {
      // Xenos ColorFormat::k_16_16_16_16_EXPAND (0x1D = D3DFMT_A16B16G16R16F_EXPAND) stores
      // IEEE FP16.
      const uint w0 = uint(as_type<ushort>(half(c.r))) | (uint(as_type<ushort>(half(c.g))) << 16u);
      const uint w1 = uint(as_type<ushort>(half(c.b))) | (uint(as_type<ushort>(half(c.a))) << 16u);
      xenos_store_u64(guest_ram, byte_off, uint2(w0, w1), params.endian);
      break;
    }

    case kFmt32_Float: {
      xenos_store_u32(guest_ram, byte_off, as_type<uint>(c.r), params.endian);
      break;
    }

    case kFmt32_32_Float: {
      xenos_store_u64(guest_ram, byte_off, uint2(as_type<uint>(c.r), as_type<uint>(c.g)),
                      params.endian);
      break;
    }

    case kFmt32_32_32_32_Float: {
      xenos_store_u128(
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
      const uint r = xenos_pack_channel(c.r, 255u, -128, 127, 0xFFu, is_signed, is_integer);
      const uint g = xenos_pack_channel(c.g, 255u, -128, 127, 0xFFu, is_signed, is_integer);
      const uint b = xenos_pack_channel(c.b, 255u, -128, 127, 0xFFu, is_signed, is_integer);
      const uint a = xenos_pack_channel(c.a, 255u, -128, 127, 0xFFu, is_signed, is_integer);
      xenos_store_u32(guest_ram, byte_off, r | (g << 8u) | (b << 16u) | (a << 24u), params.endian);
      break;
    }
  }
}

template <typename TileColorT>
inline float4 xenos_read_tile_msaa_sample(
    imageblock<TileColorT, imageblock_layout_implicit> img_blk, ushort2 tid, uint sample_select) {
  const ushort num_samples = max(ushort(1), img_blk.get_num_samples());
  const ushort max_idx = ushort(num_samples - 1u);

  switch (sample_select & 7u) {
    case 0u:  // kSample0
      return img_blk.read(tid, ushort(0), imageblock_data_rate::sample).color;
    case 1u:  // kSample1
      return img_blk.read(tid, min(ushort(1), max_idx), imageblock_data_rate::sample).color;
    case 2u:  // kSample2
      return img_blk.read(tid, min(ushort(2), max_idx), imageblock_data_rate::sample).color;
    case 3u:  // kSample3
      return img_blk.read(tid, min(ushort(3), max_idx), imageblock_data_rate::sample).color;
    case 4u: {  // kAverage2Samples01
      const float4 s0 = img_blk.read(tid, ushort(0), imageblock_data_rate::sample).color;
      if (num_samples < 2u) {
        return s0;
      }
      const float4 s1 = img_blk.read(tid, ushort(1), imageblock_data_rate::sample).color;
      return 0.5f * (s0 + s1);
    }
    case 5u: {  // kAverage2Samples23
      if (num_samples >= 4u) {
        const float4 s2 = img_blk.read(tid, ushort(2), imageblock_data_rate::sample).color;
        const float4 s3 = img_blk.read(tid, ushort(3), imageblock_data_rate::sample).color;
        return 0.5f * (s2 + s3);
      }
      if (num_samples >= 2u) {
        const float4 s0 = img_blk.read(tid, ushort(0), imageblock_data_rate::sample).color;
        const float4 s1 = img_blk.read(tid, ushort(1), imageblock_data_rate::sample).color;
        return 0.5f * (s0 + s1);
      }
      return img_blk.read(tid, ushort(0), imageblock_data_rate::sample).color;
    }
    case 6u:  // kAverage4Samples (averages all active MSAA samples: 1x, 2x, or 4x)
    default: {
      float4 accum = float4(0.0f);
      for (ushort s = 0u; s < num_samples; ++s) {
        accum += img_blk.read(tid, s, imageblock_data_rate::sample).color;
      }
      return accum / float(num_samples);
    }
  }
}

template <typename TileColorT>
inline void xenos_clear_tile_attachment(imageblock<TileColorT, imageblock_layout_implicit> img_blk,
                                        ushort2 tid, float4 clear_color, uint write_mask) {
  const ushort num_samples = max(ushort(1), img_blk.get_num_samples());
  const uint mask = write_mask & 0xFu;
  for (ushort s = 0u; s < num_samples; ++s) {
    TileColorT data;
    if (mask == 0xFu) {
      data.color = clear_color;
    } else {
      float4 cur = img_blk.read(tid, s, imageblock_data_rate::sample).color;
      if ((mask & 0x1u) != 0u) {
        cur.r = clear_color.r;
      }
      if ((mask & 0x2u) != 0u) {
        cur.g = clear_color.g;
      }
      if ((mask & 0x4u) != 0u) {
        cur.b = clear_color.b;
      }
      if ((mask & 0x8u) != 0u) {
        cur.a = clear_color.a;
      }
      data.color = cur;
    }
    img_blk.write(data, tid, s, imageblock_data_rate::sample);
  }
}

template <typename TileColorT>
inline void xenos_tile_resolve_impl(imageblock<TileColorT, imageblock_layout_implicit> img_blk,
                                    ushort2 tid, ushort2 gid,
                                    constant EdramTileResolveParams& params,
                                    device uint* guest_ram) {
  const uint px = uint(gid.x);
  const uint py = uint(gid.y);
  if (px < params.rect_x || py < params.rect_y) {
    return;
  }
  const uint rel_x = px - params.rect_x;
  const uint rel_y = py - params.rect_y;
  if (rel_x >= params.rect_width || rel_y >= params.rect_height) {
    return;
  }

  const uint dest_x = params.dest_offset_x + rel_x;
  if (dest_x < params.dest_pitch_pixels) {
    const float4 resolved = xenos_read_tile_msaa_sample(img_blk, tid, params.sample_select);
    xenos_pack_and_store_color(resolved, dest_x, params.dest_offset_y + rel_y, params, guest_ram);
  }

  if ((params.flags & kEdramResolveFlagClearEdram) != 0u) {
    xenos_clear_tile_attachment(img_blk, tid, params.clear_color, params.clear_write_mask);
  }
}

// =============================================================================
// Metal 4.1 Tile Shader Entry Points (MTL4TileRenderPipelineDescriptor)
// =============================================================================

struct EdramTileColor0 {
  float4 color [[color(0)]];
};

struct EdramTileColor1 {
  float4 color [[color(1)]];
};

struct EdramTileColor2 {
  float4 color [[color(2)]];
};

struct EdramTileColor3 {
  float4 color [[color(3)]];
};

kernel void edram_tile_resolve_color(
    imageblock<EdramTileColor0, imageblock_layout_implicit> img_blk,
    ushort2 tid [[thread_position_in_threadgroup]], ushort2 gid [[thread_position_in_grid]],
    constant EdramTileResolveParams& params [[buffer(0)]], device uint* guest_ram [[buffer(1)]]) {
  xenos_tile_resolve_impl(img_blk, tid, gid, params, guest_ram);
}

kernel void edram_tile_resolve_color_rt1(
    imageblock<EdramTileColor1, imageblock_layout_implicit> img_blk,
    ushort2 tid [[thread_position_in_threadgroup]], ushort2 gid [[thread_position_in_grid]],
    constant EdramTileResolveParams& params [[buffer(0)]], device uint* guest_ram [[buffer(1)]]) {
  xenos_tile_resolve_impl(img_blk, tid, gid, params, guest_ram);
}

kernel void edram_tile_resolve_color_rt2(
    imageblock<EdramTileColor2, imageblock_layout_implicit> img_blk,
    ushort2 tid [[thread_position_in_threadgroup]], ushort2 gid [[thread_position_in_grid]],
    constant EdramTileResolveParams& params [[buffer(0)]], device uint* guest_ram [[buffer(1)]]) {
  xenos_tile_resolve_impl(img_blk, tid, gid, params, guest_ram);
}

kernel void edram_tile_resolve_color_rt3(
    imageblock<EdramTileColor3, imageblock_layout_implicit> img_blk,
    ushort2 tid [[thread_position_in_threadgroup]], ushort2 gid [[thread_position_in_grid]],
    constant EdramTileResolveParams& params [[buffer(0)]], device uint* guest_ram [[buffer(1)]]) {
  xenos_tile_resolve_impl(img_blk, tid, gid, params, guest_ram);
}

// =============================================================================
// Compute Depth Resolve & Upload Kernels (Depth32Float_Stencil8 <-> D24FS8/D24S8)
// =============================================================================

inline uint xenos_pack_depth_stencil_word(float depth_f, uint stencil8, uint is_d24fs8) {
  const uint depth24 =
      (is_d24fs8 != 0u) ? xenos_float32_to_20e4(depth_f) : xenos_pack_unorm(depth_f, 0xFFFFFFu);
  return (depth24 << 8u) | (stencil8 & 0xFFu);
}

inline void xenos_unpack_depth_stencil_word(uint word, uint is_d24fs8, thread float& out_depth,
                                            thread uchar& out_stencil) {
  const uint depth24 = word >> 8u;
  out_depth =
      (is_d24fs8 != 0u) ? xenos_20e4_to_float32(depth24) : (float(depth24) * (1.0f / 16777215.0f));
  out_stencil = uchar(word & 0xFFu);
}

// 1x Depth32Float_Stencil8 (+ X32_Stencil8 view) -> Guest RAM D24FS8 / D24S8.
kernel void edram_resolve_depth_compute(uint2 gid [[thread_position_in_grid]],
                                        constant EdramDepthResolveParams& params [[buffer(0)]],
                                        device uint* guest_ram [[buffer(1)]],
                                        texture2d<float, access::read> depth_tex [[texture(0)]],
                                        texture2d<uint, access::read> stencil_tex [[texture(1)]]) {
  if (gid.x >= params.rect_width || gid.y >= params.rect_height) {
    return;
  }
  const uint2 src_coord = uint2(params.rect_x + gid.x, params.rect_y + gid.y);
  const float depth_f = depth_tex.read(src_coord).x;
  const uint stencil8 = ((params.flags & kEdramDepthFlagHasStencil) != 0u)
                            ? (stencil_tex.read(src_coord).x & 0xFFu)
                            : 0u;
  const uint packed = xenos_pack_depth_stencil_word(depth_f, stencil8, params.is_d24fs8);

  const bool tiled = (params.flags & kEdramDepthFlagGuestTiled) != 0u;
  const uint byte_off =
      params.guest_base_bytes + xenos_surface_byte_offset(params.guest_offset_x + gid.x,
                                                          params.guest_offset_y + gid.y,
                                                          params.guest_pitch_pixels, 2u, tiled);
  xenos_store_u32(guest_ram, byte_off, packed, params.endian);
}

// 2x / 4x MSAA Depth32Float_Stencil8 (+ X32_Stencil8 view) -> Guest RAM D24FS8 / D24S8.
kernel void edram_resolve_depth_msaa_compute(uint2 gid [[thread_position_in_grid]],
                                             constant EdramDepthResolveParams& params [[buffer(0)]],
                                             device uint* guest_ram [[buffer(1)]],
                                             texture2d_ms<float, access::read> depth_tex
                                             [[texture(0)]],
                                             texture2d_ms<uint, access::read> stencil_tex
                                             [[texture(1)]]) {
  if (gid.x >= params.rect_width || gid.y >= params.rect_height) {
    return;
  }
  const uint2 src_coord = uint2(params.rect_x + gid.x, params.rect_y + gid.y);
  const uint num_samples = max(1u, depth_tex.get_num_samples());
  const uint sample_idx =
      (params.sample_select <= 3u) ? min(params.sample_select, num_samples - 1u) : 0u;
  const float depth_f = depth_tex.read(src_coord, sample_idx).x;
  const uint stencil8 = ((params.flags & kEdramDepthFlagHasStencil) != 0u)
                            ? (stencil_tex.read(src_coord, sample_idx).x & 0xFFu)
                            : 0u;
  const uint packed = xenos_pack_depth_stencil_word(depth_f, stencil8, params.is_d24fs8);

  const bool tiled = (params.flags & kEdramDepthFlagGuestTiled) != 0u;
  const uint byte_off =
      params.guest_base_bytes + xenos_surface_byte_offset(params.guest_offset_x + gid.x,
                                                          params.guest_offset_y + gid.y,
                                                          params.guest_pitch_pixels, 2u, tiled);
  xenos_store_u32(guest_ram, byte_off, packed, params.endian);
}

// Buffer-based depth resolve (paired with MTLBlitOptionDepthFromDepthStencil /
// StencilFromDepthStencil).
kernel void edram_resolve_depth_buffer_compute(uint2 gid [[thread_position_in_grid]],
                                               constant EdramDepthResolveParams& params
                                               [[buffer(0)]],
                                               device const float* src_depth_buf [[buffer(1)]],
                                               device const uchar* src_stencil_buf [[buffer(2)]],
                                               device uint* guest_ram [[buffer(3)]]) {
  if (gid.x >= params.rect_width || gid.y >= params.rect_height) {
    return;
  }
  const uint pitch =
      (params.buffer_pitch_pixels != 0u) ? params.buffer_pitch_pixels : params.rect_width;
  const uint src_idx = gid.y * pitch + gid.x;
  const float depth_f = src_depth_buf[src_idx];
  const uint stencil8 =
      ((params.flags & kEdramDepthFlagHasStencil) != 0u) ? uint(src_stencil_buf[src_idx]) : 0u;
  const uint packed = xenos_pack_depth_stencil_word(depth_f, stencil8, params.is_d24fs8);

  const bool tiled = (params.flags & kEdramDepthFlagGuestTiled) != 0u;
  const uint byte_off =
      params.guest_base_bytes + xenos_surface_byte_offset(params.guest_offset_x + gid.x,
                                                          params.guest_offset_y + gid.y,
                                                          params.guest_pitch_pixels, 2u, tiled);
  xenos_store_u32(guest_ram, byte_off, packed, params.endian);
}

// Guest RAM D24FS8 (20e4) / D24S8 -> linear Depth32Float + Stencil8 staging buffers
// (followed by unified MTL4ComputeCommandEncoder copyFromBuffer:toTexture: with
// MTLBlitOptionDepthFromDepthStencil / MTLBlitOptionStencilFromDepthStencil).
kernel void edram_upload_depth_compute(uint2 gid [[thread_position_in_grid]],
                                       constant EdramDepthResolveParams& params [[buffer(0)]],
                                       device const uint* guest_ram [[buffer(1)]],
                                       device float* dst_depth_buf [[buffer(2)]],
                                       device uchar* dst_stencil_buf [[buffer(3)]]) {
  if (gid.x >= params.rect_width || gid.y >= params.rect_height) {
    return;
  }
  const bool tiled = (params.flags & kEdramDepthFlagGuestTiled) != 0u;
  const uint byte_off =
      params.guest_base_bytes + xenos_surface_byte_offset(params.guest_offset_x + gid.x,
                                                          params.guest_offset_y + gid.y,
                                                          params.guest_pitch_pixels, 2u, tiled);
  const uint raw = guest_ram[(byte_off >> 2u) & kGuestRamDwordMask];
  const uint word = xenos_swap_u32(raw, params.endian);

  float depth_f = 0.0f;
  uchar stencil8 = 0u;
  xenos_unpack_depth_stencil_word(word, params.is_d24fs8, depth_f, stencil8);

  const uint pitch =
      (params.buffer_pitch_pixels != 0u) ? params.buffer_pitch_pixels : params.rect_width;
  const uint dst_idx = gid.y * pitch + gid.x;
  dst_depth_buf[dst_idx] = depth_f;
  if ((params.flags & kEdramDepthFlagHasStencil) != 0u) {
    dst_stencil_buf[dst_idx] = stencil8;
  }
}
