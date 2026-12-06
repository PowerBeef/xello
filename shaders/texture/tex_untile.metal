// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe) GPU Compute Texture Untiling
// & Uncompressed Format Conversion directly from zero-copy UMA guestRAMBuffer.
//
// Self-contained (only #include <metal_stdlib>) for both offline XelloShaders.metallib
// and online MTL4Compiler compilation. Host structs: shaders/texture/texture_compute_types.h.

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Shared Constants & Parameter Layout
// =============================================================================

constant uint kGuestRamByteMask = 0x1FFFFFFFu;
constant uint kGuestRamDwordMask = 0x07FFFFFFu;

constant uint kTexUntileFlagTiled = 1u << 0u;
constant uint kTexUntileFlagIs3D = 1u << 1u;
constant uint kTexUntileFlagSigned = 1u << 2u;
constant uint kTexUntileFlagDecodePwl = 1u << 3u;
constant uint kTexUntileFlagExpand32 = 1u << 4u;
constant uint kTexUntileFlagSwapRB = 1u << 5u;
constant uint kTexUntileFlagPerChannelSign = 1u << 14u;
constant uint kTexUntileFlagLinearRowBytes = 1u << 15u;
constant uint kTexUntileFlagInteger = 1u << 16u;
constant uint kTexUntileExpAdjustShift = 17u;

constant uint kTexSignUnsigned = 0u;
constant uint kTexSignSigned = 1u;
constant uint kTexSignUnsignedBiased = 2u;
constant uint kTexSignGamma = 3u;

// Xenos TextureFormat 6-bit codes (matching xello::gpu::TextureFormat).
constant uint kTexFmt1_Reverse = 0x00u;
constant uint kTexFmt1 = 0x01u;
constant uint kTexFmt8 = 0x02u;
constant uint kTexFmt1_5_5_5 = 0x03u;
constant uint kTexFmt5_6_5 = 0x04u;
constant uint kTexFmt6_5_5 = 0x05u;
constant uint kTexFmt8_8_8_8 = 0x06u;
constant uint kTexFmt2_10_10_10 = 0x07u;
constant uint kTexFmt8_A = 0x08u;
constant uint kTexFmt8_B = 0x09u;
constant uint kTexFmt8_8 = 0x0Au;
constant uint kTexFmtCrY1CbY0Rep = 0x0Bu;
constant uint kTexFmtY1CrY0CbRep = 0x0Cu;
constant uint kTexFmt16_16_Edram = 0x0Du;
constant uint kTexFmt8_8_8_8_A = 0x0Eu;
constant uint kTexFmt4_4_4_4 = 0x0Fu;
constant uint kTexFmt10_11_11 = 0x10u;
constant uint kTexFmt11_11_10 = 0x11u;
constant uint kTexFmt16_16_16_16_Edram = 0x15u;
constant uint kTexFmt24_8 = 0x16u;
constant uint kTexFmt24_8_Float = 0x17u;
constant uint kTexFmt16 = 0x18u;
constant uint kTexFmt16_16 = 0x19u;
constant uint kTexFmt16_16_16_16 = 0x1Au;
constant uint kTexFmt16_Expand = 0x1Bu;
constant uint kTexFmt16_16_Expand = 0x1Cu;
constant uint kTexFmt16_16_16_16_Expand = 0x1Du;
constant uint kTexFmt16_Float = 0x1Eu;
constant uint kTexFmt16_16_Float = 0x1Fu;
constant uint kTexFmt16_16_16_16_Float = 0x20u;
constant uint kTexFmt32 = 0x21u;
constant uint kTexFmt32_32 = 0x22u;
constant uint kTexFmt32_32_32_32 = 0x23u;
constant uint kTexFmt32_Float = 0x24u;
constant uint kTexFmt32_32_Float = 0x25u;
constant uint kTexFmt32_32_32_32_Float = 0x26u;
constant uint kTexFmt8_8_8_8_As16 = 0x32u;
constant uint kTexFmt2_10_10_10_As16 = 0x36u;
constant uint kTexFmt10_11_11_As16 = 0x37u;
constant uint kTexFmt11_11_10_As16 = 0x38u;
constant uint kTexFmt32_32_32_Float = 0x39u;
constant uint kTexFmt8_8_8_8_GammaEdram = 0x3Eu;
constant uint kTexFmt2_10_10_10_FloatEdram = 0x3Fu;

struct TexUntileParams {
  uint guest_base_bytes;
  uint guest_pitch_blocks;
  uint guest_height_blocks;
  uint width_blocks;

  uint height_blocks;
  uint depth_slices;
  uint bytes_per_block;
  uint log2_bpb;

  uint xenos_format;
  uint endian;
  uint dst_row_bytes;
  uint dst_slice_bytes;

  uint flags;
  uint packed_mip_offset_x;
  uint packed_mip_offset_y;
  uint packed_mip_offset_z;
};

// =============================================================================
// Endian Swap & Exact Xenos 2D (32x32) / 3D (32x16x4) Tiling Helpers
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
inline uint xenos_tiled_offset_2d_outer(uint y, uint width_blocks_aligned, uint log2_bpb) {
  const uint macro = ((y >> 5u) * (width_blocks_aligned >> 5u)) << (log2_bpb + 7u);
  const uint micro_y = ((y & 6u) << 2u) << log2_bpb;
  return macro + ((micro_y & ~15u) << 1u) + (micro_y & 15u) + ((y & 8u) << (3u + log2_bpb)) +
         ((y & 1u) << 4u);
}

inline uint xenos_tiled_offset_2d_inner(uint x, uint y, uint log2_bpb, uint outer) {
  const uint macro_x = (x >> 5u) << (log2_bpb + 7u);
  const uint micro_x = (x & 7u) << log2_bpb;
  const uint offset = outer + macro_x + ((micro_x & ~15u) << 1u) + (micro_x & 15u);
  const uint bank = ((((y & 8u) >> 2u) + (x >> 3u)) & 3u) << 6u;
  const uint byte_off = ((offset & ~511u) << 3u) + ((offset & 448u) << 2u) + (offset & 63u) +
                        ((y & 16u) << 7u) + bank;
  return byte_off >> log2_bpb;
}

// Exact Xenos 3D 32x16x4 volume macro-tile block offset (matches xello::gpu::TiledOffset3D).
inline uint xenos_tiled_offset_3d(uint x, uint y, uint z, uint width_blocks_aligned,
                                  uint height_blocks_aligned, uint log2_bpb) {
  const uint macro_outer =
      ((z >> 2u) * (height_blocks_aligned >> 4u) + (y >> 4u)) * (width_blocks_aligned >> 5u) +
      (x >> 5u);
  const uint micro = (((x & 7u) + ((y & 6u) << 2u)) << log2_bpb);
  const uint yz = ((y >> 3u) ^ (z >> 2u)) & 1u;
  const uint bank = (((x >> 3u) + (yz << 1u)) & 3u) << 6u;
  if (log2_bpb == 0u) {
    return (macro_outer << 11u) + (yz << 10u) + ((z & 3u) << 8u) + bank + ((micro & ~15u) << 1u) +
           ((y & 1u) << 4u) + (micro & 15u);
  }
  const uint offset = (macro_outer << (log2_bpb + 8u)) + ((micro & ~15u) << 1u) + (micro & 15u) +
                      ((y & 1u) << 4u) + ((z & 3u) << (log2_bpb + 6u));
  const uint byte_off =
      ((offset & ~511u) << 3u) + ((offset & 448u) << 2u) + (offset & 63u) + (yz << 11u) + bank;
  return byte_off >> log2_bpb;
}

inline uint xenos_compute_guest_byte_offset(uint x, uint y, uint z,
                                            constant TexUntileParams& params) {
  const uint gx = x + params.packed_mip_offset_x;
  const uint gy = y + params.packed_mip_offset_y;
  const uint gz = z + params.packed_mip_offset_z;
  const uint log2_bpb = params.log2_bpb & 7u;
  const bool tiled = (params.flags & kTexUntileFlagTiled) != 0u;
  const bool is_3d = (params.flags & kTexUntileFlagIs3D) != 0u;

  if (tiled) {
    const uint aligned_w = (params.guest_pitch_blocks + 31u) & ~31u;
    if (is_3d) {
      const uint aligned_h = (params.guest_height_blocks + 31u) & ~31u;
      const uint blk = xenos_tiled_offset_3d(gx, gy, gz, aligned_w, aligned_h, log2_bpb);
      return params.guest_base_bytes + (blk << log2_bpb);
    }
    // 2D / 2D-Array / Cube: each slice is aligned to 32-row 2D macro-tiles (min 4 KiB page).
    const uint aligned_h = (params.guest_height_blocks + 31u) & ~31u;
    const uint slice_bytes = max(4096u, (aligned_w * aligned_h) << log2_bpb);
    const uint outer = xenos_tiled_offset_2d_outer(gy, aligned_w, log2_bpb);
    const uint blk = xenos_tiled_offset_2d_inner(gx, gy, log2_bpb, outer);
    return params.guest_base_bytes + gz * slice_bytes + (blk << log2_bpb);
  }

  // Linear guest layout (also handles non-power-of-two block sizes such as 12-byte 32_32_32_FLOAT).
  const uint bpb = (params.bytes_per_block != 0u) ? params.bytes_per_block : (1u << log2_bpb);
  if ((params.flags & kTexUntileFlagLinearRowBytes) != 0u) {
    const uint slice_bytes = params.guest_pitch_blocks * params.guest_height_blocks;
    return params.guest_base_bytes + gz * slice_bytes + gy * params.guest_pitch_blocks + gx * bpb;
  }
  const uint slice_stride = params.guest_pitch_blocks * params.guest_height_blocks;
  const uint blk = gz * slice_stride + gy * params.guest_pitch_blocks + gx;
  return params.guest_base_bytes + blk * bpb;
}

// Endian-aware guest UMA reads.
inline uchar xenos_load_u8(device const uint* guest_ram, uint byte_offset, uint endian) {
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

inline ushort xenos_load_u16(device const uint* guest_ram, uint byte_offset, uint endian) {
  const uint half_idx = (byte_offset & kGuestRamByteMask) >> 1u;
  const uint e = endian & 3u;
  const uint src_idx = (e == 2u || e == 3u) ? (half_idx ^ 1u) : half_idx;
  device const ushort* ram16 = reinterpret_cast<device const ushort*>(guest_ram);
  return xenos_swap_u16(ram16[src_idx], e);
}

inline uint xenos_load_u32(device const uint* guest_ram, uint byte_offset, uint endian) {
  const uint word_idx = (byte_offset >> 2u) & kGuestRamDwordMask;
  return xenos_swap_u32(guest_ram[word_idx], endian);
}

inline uint2 xenos_load_u64(device const uint* guest_ram, uint byte_offset, uint endian) {
  const uint word_idx = (byte_offset >> 2u) & kGuestRamDwordMask;
  return uint2(xenos_swap_u32(guest_ram[word_idx], endian),
               xenos_swap_u32(guest_ram[(word_idx + 1u) & kGuestRamDwordMask], endian));
}

inline uint4 xenos_load_u128(device const uint* guest_ram, uint byte_offset, uint endian) {
  const uint word_idx = (byte_offset >> 2u) & kGuestRamDwordMask;
  return uint4(xenos_swap_u32(guest_ram[word_idx], endian),
               xenos_swap_u32(guest_ram[(word_idx + 1u) & kGuestRamDwordMask], endian),
               xenos_swap_u32(guest_ram[(word_idx + 2u) & kGuestRamDwordMask], endian),
               xenos_swap_u32(guest_ram[(word_idx + 3u) & kGuestRamDwordMask], endian));
}

// =============================================================================
// Exact Uncompressed Texel Unpacking Helpers (7e3, 20e4, PWL, Expand16)
// =============================================================================

inline float xenos_7e3_to_float32(uint v) {
  const uint clamped = v & 0x3FFu;
  const uint e = clamped >> 7u;
  const uint m = clamped & 0x7Fu;
  if (e == 0u) {
    return float(m) * (1.0f / 512.0f);
  }
  return as_type<float>(((e + 124u) << 23u) | (m << 16u));
}

inline float xenos_20e4_to_float32(uint v) {
  const uint d24 = v & 0xFFFFFFu;
  if (d24 < 0x100000u) {
    return float(d24) * as_type<float>(0x2E800000u);
  }
  return as_type<float>((d24 + 0x07000000u) << 3u);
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

inline float xenos_unpack_snorm(uint raw, uint bits, float inv_max) {
  const uint shift = 32u - bits;
  const int s = int(raw << shift) >> int(shift);
  return max(float(s) * inv_max, -1.0f);
}

inline float xenos_unpack_expand16(ushort raw) {
  const short s = short(raw);
  return max(float(s), -32767.0f) * (32.0f / 32767.0f);
}

inline uint xenos_channel_sign(constant TexUntileParams& params, uint channel) {
  if ((params.flags & kTexUntileFlagPerChannelSign) != 0u) {
    return (params.flags >> (6u + channel * 2u)) & 3u;
  }
  if ((params.flags & kTexUntileFlagSigned) != 0u) {
    return kTexSignSigned;
  }
  if ((params.flags & kTexUntileFlagDecodePwl) != 0u && channel < 3u) {
    return kTexSignGamma;
  }
  return kTexSignUnsigned;
}

inline float xenos_decode_norm_channel(uint raw, uint bits, float inv_umax, float inv_smax,
                                       uint sign_mode) {
  if (sign_mode == kTexSignSigned) {
    return xenos_unpack_snorm(raw, bits, inv_smax);
  }
  const float u = float(raw) * inv_umax;
  if (sign_mode == kTexSignUnsignedBiased) {
    return u * 2.0f - 1.0f;
  }
  if (sign_mode == kTexSignGamma) {
    return xenos_pwl_gamma_to_linear_scalar(u);
  }
  return u;
}

// D3D9-GAP-08: Unpacks one 32-bit 4:2:2 macro-pixel (2 horizontal texels) for
// k_Cr_Y1_Cb_Y0_REP (0x0B, D3DFMT_YUY2) and k_Y1_Cr_Y0_Cb_REP (0x0C, D3DFMT_UYVY).
// Xenos hardware maps R=Cr, G=Y (Y0 even / Y1 odd), B=Cb, A=1.0 (before SQ_TEX swizzle).
inline void xenos_unpack_yuv422_pair(device const uint* guest_ram, uint byte_off,
                                     constant TexUntileParams& params, thread float4& out_even,
                                     thread float4& out_odd) {
  const uint w = xenos_load_u32(guest_ram, byte_off, params.endian);
  uint y0_raw = 0u;
  uint y1_raw = 0u;
  uint cb_raw = 0u;
  uint cr_raw = 0u;
  if (params.xenos_format == kTexFmtCrY1CbY0Rep) {
    // Cr[31:24] Y1[23:16] Cb[15:8] Y0[7:0] (D3DFMT_YUY2)
    y0_raw = w & 0xFFu;
    cb_raw = (w >> 8u) & 0xFFu;
    y1_raw = (w >> 16u) & 0xFFu;
    cr_raw = (w >> 24u) & 0xFFu;
  } else {
    // Y1[31:24] Cr[23:16] Y0[15:8] Cb[7:0] (D3DFMT_UYVY)
    cb_raw = w & 0xFFu;
    y0_raw = (w >> 8u) & 0xFFu;
    cr_raw = (w >> 16u) & 0xFFu;
    y1_raw = (w >> 24u) & 0xFFu;
  }

  const uint sx = xenos_channel_sign(params, 0u);
  const uint sy = xenos_channel_sign(params, 1u);
  const uint sz = xenos_channel_sign(params, 2u);
  const float cr = xenos_decode_norm_channel(cr_raw, 8u, 1.0f / 255.0f, 1.0f / 127.0f, sx);
  const float y0 = xenos_decode_norm_channel(y0_raw, 8u, 1.0f / 255.0f, 1.0f / 127.0f, sy);
  const float y1 = xenos_decode_norm_channel(y1_raw, 8u, 1.0f / 255.0f, 1.0f / 127.0f, sy);
  const float cb = xenos_decode_norm_channel(cb_raw, 8u, 1.0f / 255.0f, 1.0f / 127.0f, sz);
  out_even = float4(cr, y0, cb, 1.0f);
  out_odd = float4(cr, y1, cb, 1.0f);
  if ((params.flags & kTexUntileFlagSwapRB) != 0u) {
    out_even = float4(out_even.b, out_even.g, out_even.r, out_even.a);
    out_odd = float4(out_odd.b, out_odd.g, out_odd.r, out_odd.a);
  }
}

inline float xenos_decode_channel(uint raw, uint bits, float inv_umax, float inv_smax,
                                  uint sign_mode, bool is_integer) {
  if (is_integer) {
    if (sign_mode == kTexSignSigned) {
      const uint shift = 32u - bits;
      return float(int(raw << shift) >> int(shift));
    }
    return float(raw);
  }
  return xenos_decode_norm_channel(raw, bits, inv_umax, inv_smax, sign_mode);
}

inline float xenos_decode_1bit(uint bit, uint sign_mode, bool is_integer) {
  const uint b = bit & 1u;
  if (is_integer) {
    return (sign_mode == kTexSignSigned) ? (b != 0u ? -1.0f : 0.0f) : float(b);
  }
  if (sign_mode == kTexSignSigned) {
    return (b != 0u) ? -1.0f : 0.0f;
  }
  if (sign_mode == kTexSignUnsignedBiased) {
    return (b != 0u) ? 1.0f : -1.0f;
  }
  // Both unsigned (0/1) and PWL gamma (pwl(0)=0, pwl(1)=1) evaluate to float(b).
  return float(b);
}

inline float4 xenos_unpack_1bit_texel(uint byte_val, uint bit_index,
                                      constant TexUntileParams& params) {
  const bool is_integer = (params.flags & kTexUntileFlagInteger) != 0u;
  const uint sx = xenos_channel_sign(params, 0u);
  const uint shift = (params.xenos_format == kTexFmt1_Reverse) ? (7u - bit_index) : bit_index;
  float v = xenos_decode_1bit((byte_val >> shift) & 1u, sx, is_integer);
  const int tex_exp_adjust =
      int(params.flags << (32u - (kTexUntileExpAdjustShift + 6u))) >> (32 - 6);
  if (tex_exp_adjust != 0) {
    v = ldexp(v, tex_exp_adjust);
  }
  return float4(v, 0.0f, 0.0f, 1.0f);
}

inline float4 xenos_unpack_texel(device const uint* guest_ram, uint byte_off,
                                 constant TexUntileParams& params) {
  const bool is_expand32 = (params.flags & kTexUntileFlagExpand32) != 0u;
  const bool decode_pwl = (params.flags & kTexUntileFlagDecodePwl) != 0u;
  const bool swap_rb = (params.flags & kTexUntileFlagSwapRB) != 0u;
  const bool is_integer = (params.flags & kTexUntileFlagInteger) != 0u;
  const uint sx = xenos_channel_sign(params, 0u);
  const uint sy = xenos_channel_sign(params, 1u);
  const uint sz = xenos_channel_sign(params, 2u);
  const uint sw = xenos_channel_sign(params, 3u);
  bool pwl_already_applied = false;

  float4 c = float4(0.0f, 0.0f, 0.0f, 1.0f);
  switch (params.xenos_format) {
    case kTexFmt8:
    case kTexFmt8_A:
    case kTexFmt8_B: {
      const uint b = uint(xenos_load_u8(guest_ram, byte_off, params.endian));
      // Xenos k_8_A (default swizzle 000r -> alpha) and k_8_B (default swizzle 00r1 -> blue) may
      // carry their SQ_TEX_0 channel sign in sign_w / sign_z respectively, or in sign_x.
      uint eff_sign = sx;
      if (params.xenos_format == kTexFmt8_A && sw != kTexSignUnsigned) {
        eff_sign = sw;
      } else if (params.xenos_format == kTexFmt8_B && sz != kTexSignUnsigned) {
        eff_sign = sz;
      }
      const float v =
          xenos_decode_channel(b, 8u, 1.0f / 255.0f, 1.0f / 127.0f, eff_sign, is_integer);
      c = float4(v, v, v, v);
      pwl_already_applied = true;
      break;
    }

    case kTexFmt8_8: {
      const uint w = uint(xenos_load_u16(guest_ram, byte_off, params.endian));
      const float r =
          xenos_decode_channel(w & 0xFFu, 8u, 1.0f / 255.0f, 1.0f / 127.0f, sx, is_integer);
      const float g =
          xenos_decode_channel(w >> 8u, 8u, 1.0f / 255.0f, 1.0f / 127.0f, sy, is_integer);
      c = float4(r, g, 0.0f, 1.0f);
      pwl_already_applied = true;
      break;
    }

    case kTexFmt5_6_5: {
      const uint w = uint(xenos_load_u16(guest_ram, byte_off, params.endian));
      c = float4(
          xenos_decode_channel(w & 0x1Fu, 5u, 1.0f / 31.0f, 1.0f / 15.0f, sx, is_integer),
          xenos_decode_channel((w >> 5u) & 0x3Fu, 6u, 1.0f / 63.0f, 1.0f / 31.0f, sy, is_integer),
          xenos_decode_channel((w >> 11u) & 0x1Fu, 5u, 1.0f / 31.0f, 1.0f / 15.0f, sz, is_integer),
          1.0f);
      pwl_already_applied = true;
      break;
    }

    case kTexFmt6_5_5: {
      const uint w = uint(xenos_load_u16(guest_ram, byte_off, params.endian));
      c = float4(
          xenos_decode_channel(w & 0x3Fu, 6u, 1.0f / 63.0f, 1.0f / 31.0f, sx, is_integer),
          xenos_decode_channel((w >> 6u) & 0x1Fu, 5u, 1.0f / 31.0f, 1.0f / 15.0f, sy, is_integer),
          xenos_decode_channel((w >> 11u) & 0x1Fu, 5u, 1.0f / 31.0f, 1.0f / 15.0f, sz, is_integer),
          1.0f);
      pwl_already_applied = true;
      break;
    }

    case kTexFmt1_5_5_5: {
      const uint w = uint(xenos_load_u16(guest_ram, byte_off, params.endian));
      c = float4(
          xenos_decode_channel(w & 0x1Fu, 5u, 1.0f / 31.0f, 1.0f / 15.0f, sx, is_integer),
          xenos_decode_channel((w >> 5u) & 0x1Fu, 5u, 1.0f / 31.0f, 1.0f / 15.0f, sy, is_integer),
          xenos_decode_channel((w >> 10u) & 0x1Fu, 5u, 1.0f / 31.0f, 1.0f / 15.0f, sz, is_integer),
          xenos_decode_1bit((w >> 15u) & 1u, sw, is_integer));
      pwl_already_applied = true;
      break;
    }

    case kTexFmt4_4_4_4: {
      const uint w = uint(xenos_load_u16(guest_ram, byte_off, params.endian));
      c = float4(
          xenos_decode_channel(w & 0xFu, 4u, 1.0f / 15.0f, 1.0f / 7.0f, sx, is_integer),
          xenos_decode_channel((w >> 4u) & 0xFu, 4u, 1.0f / 15.0f, 1.0f / 7.0f, sy, is_integer),
          xenos_decode_channel((w >> 8u) & 0xFu, 4u, 1.0f / 15.0f, 1.0f / 7.0f, sz, is_integer),
          xenos_decode_channel((w >> 12u) & 0xFu, 4u, 1.0f / 15.0f, 1.0f / 7.0f, sw, is_integer));
      pwl_already_applied = true;
      break;
    }

    case kTexFmt16: {
      const ushort h = xenos_load_u16(guest_ram, byte_off, params.endian);
      const float v = is_expand32 ? xenos_unpack_expand16(h)
                                  : xenos_decode_channel(uint(h), 16u, 1.0f / 65535.0f,
                                                         1.0f / 32767.0f, sx, is_integer);
      c = float4(v, 0.0f, 0.0f, 1.0f);
      pwl_already_applied = true;
      break;
    }

    case kTexFmt16_Float:
    case kTexFmt16_Expand: {
      // Xenos TextureFormat::k_16_EXPAND (0x1B = D3DFMT_R16F_EXPAND) stores IEEE FP16 values
      // (bilinear-filterable half float expanded to FP32 on fetch), not signed [-32, 32] eDRAM.
      const ushort h = xenos_load_u16(guest_ram, byte_off, params.endian);
      c = float4(float(as_type<half>(h)), 0.0f, 0.0f, 1.0f);
      break;
    }

    case kTexFmt2_10_10_10_FloatEdram: {
      const uint w = xenos_load_u32(guest_ram, byte_off, params.endian);
      c = float4(xenos_7e3_to_float32(w & 0x3FFu), xenos_7e3_to_float32((w >> 10u) & 0x3FFu),
                 xenos_7e3_to_float32((w >> 20u) & 0x3FFu), float(w >> 30u) / 3.0f);
      break;
    }

    case kTexFmt2_10_10_10:
    case kTexFmt2_10_10_10_As16: {
      // S6-GPU-01: *_AS_16_16_16_16 specifies high-precision texture filtering only; PWL gamma is
      // controlled exclusively by SQ_TEX_0 per-channel TextureSign::kGamma (sx/sy/sz).
      const uint w = xenos_load_u32(guest_ram, byte_off, params.endian);
      c = float4(
          xenos_decode_channel(w & 0x3FFu, 10u, 1.0f / 1023.0f, 1.0f / 511.0f, sx, is_integer),
          xenos_decode_channel((w >> 10u) & 0x3FFu, 10u, 1.0f / 1023.0f, 1.0f / 511.0f, sy,
                               is_integer),
          xenos_decode_channel((w >> 20u) & 0x3FFu, 10u, 1.0f / 1023.0f, 1.0f / 511.0f, sz,
                               is_integer),
          xenos_decode_channel(w >> 30u, 2u, 1.0f / 3.0f, 1.0f, sw, is_integer));
      pwl_already_applied = true;
      break;
    }

    case kTexFmt10_11_11:
    case kTexFmt10_11_11_As16: {
      const uint w = xenos_load_u32(guest_ram, byte_off, params.endian);
      c = float4(
          xenos_decode_channel(w & 0x7FFu, 11u, 1.0f / 2047.0f, 1.0f / 1023.0f, sx, is_integer),
          xenos_decode_channel((w >> 11u) & 0x7FFu, 11u, 1.0f / 2047.0f, 1.0f / 1023.0f, sy,
                               is_integer),
          xenos_decode_channel(w >> 22u, 10u, 1.0f / 1023.0f, 1.0f / 511.0f, sz, is_integer), 1.0f);
      pwl_already_applied = true;
      break;
    }

    case kTexFmt11_11_10:
    case kTexFmt11_11_10_As16: {
      const uint w = xenos_load_u32(guest_ram, byte_off, params.endian);
      c = float4(
          xenos_decode_channel(w & 0x3FFu, 10u, 1.0f / 1023.0f, 1.0f / 511.0f, sx, is_integer),
          xenos_decode_channel((w >> 10u) & 0x7FFu, 11u, 1.0f / 2047.0f, 1.0f / 1023.0f, sy,
                               is_integer),
          xenos_decode_channel(w >> 21u, 11u, 1.0f / 2047.0f, 1.0f / 1023.0f, sz, is_integer),
          1.0f);
      pwl_already_applied = true;
      break;
    }

    case kTexFmt24_8: {
      const uint w = xenos_load_u32(guest_ram, byte_off, params.endian);
      const float d = float(w >> 8u) * (1.0f / 16777215.0f);
      const float s = float(w & 0xFFu) / 255.0f;
      c = float4(d, s, 0.0f, 1.0f);
      break;
    }

    case kTexFmt24_8_Float: {
      const uint w = xenos_load_u32(guest_ram, byte_off, params.endian);
      const float d = xenos_20e4_to_float32(w >> 8u);
      const float s = float(w & 0xFFu) / 255.0f;
      c = float4(d, s, 0.0f, 1.0f);
      break;
    }

    case kTexFmt16_16:
    case kTexFmt16_16_Edram: {
      const uint w = xenos_load_u32(guest_ram, byte_off, params.endian);
      const bool exp32 = (params.xenos_format == kTexFmt16_16_Edram || is_expand32);
      const float r = exp32 ? xenos_unpack_expand16(ushort(w & 0xFFFFu))
                            : xenos_decode_channel(w & 0xFFFFu, 16u, 1.0f / 65535.0f,
                                                   1.0f / 32767.0f, sx, is_integer);
      const float g = exp32 ? xenos_unpack_expand16(ushort(w >> 16u))
                            : xenos_decode_channel(w >> 16u, 16u, 1.0f / 65535.0f, 1.0f / 32767.0f,
                                                   sy, is_integer);
      c = float4(r, g, 0.0f, 1.0f);
      pwl_already_applied = true;
      break;
    }

    case kTexFmt16_16_Float:
    case kTexFmt16_16_Expand: {
      // Xenos TextureFormat::k_16_16_EXPAND (0x1C = D3DFMT_G16R16F_EXPAND) stores IEEE FP16.
      const uint w = xenos_load_u32(guest_ram, byte_off, params.endian);
      const half2 h = as_type<half2>(w);
      c = float4(float(h.x), float(h.y), 0.0f, 1.0f);
      break;
    }

    case kTexFmt16_16_16_16:
    case kTexFmt16_16_16_16_Edram: {
      const uint2 w = xenos_load_u64(guest_ram, byte_off, params.endian);
      const bool exp32 = (params.xenos_format == kTexFmt16_16_16_16_Edram || is_expand32);
      if (exp32) {
        c = float4(xenos_unpack_expand16(ushort(w.x & 0xFFFFu)),
                   xenos_unpack_expand16(ushort(w.x >> 16u)),
                   xenos_unpack_expand16(ushort(w.y & 0xFFFFu)),
                   xenos_unpack_expand16(ushort(w.y >> 16u)));
      } else {
        c = float4(
            xenos_decode_channel(w.x & 0xFFFFu, 16u, 1.0f / 65535.0f, 1.0f / 32767.0f, sx,
                                 is_integer),
            xenos_decode_channel(w.x >> 16u, 16u, 1.0f / 65535.0f, 1.0f / 32767.0f, sy, is_integer),
            xenos_decode_channel(w.y & 0xFFFFu, 16u, 1.0f / 65535.0f, 1.0f / 32767.0f, sz,
                                 is_integer),
            xenos_decode_channel(w.y >> 16u, 16u, 1.0f / 65535.0f, 1.0f / 32767.0f, sw,
                                 is_integer));
      }
      pwl_already_applied = true;
      break;
    }

    case kTexFmt16_16_16_16_Float:
    case kTexFmt16_16_16_16_Expand: {
      // Xenos TextureFormat::k_16_16_16_16_EXPAND (0x1D = D3DFMT_A16B16G16R16F_EXPAND) stores
      // IEEE FP16 (e.g. UE3 bloom/HDR post-process textures), not signed [-32, 32] eDRAM.
      const uint2 w = xenos_load_u64(guest_ram, byte_off, params.endian);
      const half2 lo = as_type<half2>(w.x);
      const half2 hi = as_type<half2>(w.y);
      c = float4(float(lo.x), float(lo.y), float(hi.x), float(hi.y));
      break;
    }

    case kTexFmt32: {
      const uint w = xenos_load_u32(guest_ram, byte_off, params.endian);
      const float r = is_integer ? ((sx == kTexSignSigned) ? float(int(w)) : float(w))
                                 : ((sx == kTexSignSigned) ? (float(int(w)) / 2147483647.0f)
                                                           : (float(w) / 4294967295.0f));
      c = float4(r, 0.0f, 0.0f, 1.0f);
      break;
    }

    case kTexFmt32_32: {
      const uint2 w = xenos_load_u64(guest_ram, byte_off, params.endian);
      const float r = is_integer ? ((sx == kTexSignSigned) ? float(int(w.x)) : float(w.x))
                                 : ((sx == kTexSignSigned) ? (float(int(w.x)) / 2147483647.0f)
                                                           : (float(w.x) / 4294967295.0f));
      const float g = is_integer ? ((sy == kTexSignSigned) ? float(int(w.y)) : float(w.y))
                                 : ((sy == kTexSignSigned) ? (float(int(w.y)) / 2147483647.0f)
                                                           : (float(w.y) / 4294967295.0f));
      c = float4(r, g, 0.0f, 1.0f);
      break;
    }

    case kTexFmt32_32_32_32: {
      const uint4 w = xenos_load_u128(guest_ram, byte_off, params.endian);
      const float r = is_integer ? ((sx == kTexSignSigned) ? float(int(w.x)) : float(w.x))
                                 : ((sx == kTexSignSigned) ? (float(int(w.x)) / 2147483647.0f)
                                                           : (float(w.x) / 4294967295.0f));
      const float g = is_integer ? ((sy == kTexSignSigned) ? float(int(w.y)) : float(w.y))
                                 : ((sy == kTexSignSigned) ? (float(int(w.y)) / 2147483647.0f)
                                                           : (float(w.y) / 4294967295.0f));
      const float b = is_integer ? ((sz == kTexSignSigned) ? float(int(w.z)) : float(w.z))
                                 : ((sz == kTexSignSigned) ? (float(int(w.z)) / 2147483647.0f)
                                                           : (float(w.z) / 4294967295.0f));
      const float a = is_integer ? ((sw == kTexSignSigned) ? float(int(w.w)) : float(w.w))
                                 : ((sw == kTexSignSigned) ? (float(int(w.w)) / 2147483647.0f)
                                                           : (float(w.w) / 4294967295.0f));
      c = float4(r, g, b, a);
      break;
    }

    case kTexFmt32_Float: {
      const uint w = xenos_load_u32(guest_ram, byte_off, params.endian);
      c = float4(as_type<float>(w), 0.0f, 0.0f, 1.0f);
      break;
    }

    case kTexFmt32_32_Float: {
      const uint2 w = xenos_load_u64(guest_ram, byte_off, params.endian);
      c = float4(as_type<float>(w.x), as_type<float>(w.y), 0.0f, 1.0f);
      break;
    }

    case kTexFmt32_32_32_Float: {
      const uint w0 = xenos_load_u32(guest_ram, byte_off, params.endian);
      const uint w1 = xenos_load_u32(guest_ram, byte_off + 4u, params.endian);
      const uint w2 = xenos_load_u32(guest_ram, byte_off + 8u, params.endian);
      c = float4(as_type<float>(w0), as_type<float>(w1), as_type<float>(w2), 1.0f);
      break;
    }

    case kTexFmt32_32_32_32_Float: {
      const uint4 w = xenos_load_u128(guest_ram, byte_off, params.endian);
      c = float4(as_type<float>(w.x), as_type<float>(w.y), as_type<float>(w.z),
                 as_type<float>(w.w));
      break;
    }

    case kTexFmt8_8_8_8:
    case kTexFmt8_8_8_8_A:
    case kTexFmt8_8_8_8_As16:
    case kTexFmt8_8_8_8_GammaEdram:
    default: {
      const uint w = xenos_load_u32(guest_ram, byte_off, params.endian);
      const bool force_pwl = (params.xenos_format == kTexFmt8_8_8_8_GammaEdram);
      c = float4(xenos_decode_channel(w & 0xFFu, 8u, 1.0f / 255.0f, 1.0f / 127.0f,
                                      force_pwl ? kTexSignGamma : sx, is_integer),
                 xenos_decode_channel((w >> 8u) & 0xFFu, 8u, 1.0f / 255.0f, 1.0f / 127.0f,
                                      force_pwl ? kTexSignGamma : sy, is_integer),
                 xenos_decode_channel((w >> 16u) & 0xFFu, 8u, 1.0f / 255.0f, 1.0f / 127.0f,
                                      force_pwl ? kTexSignGamma : sz, is_integer),
                 xenos_decode_channel(w >> 24u, 8u, 1.0f / 255.0f, 1.0f / 127.0f, sw, is_integer));
      pwl_already_applied = true;
      break;
    }
  }

  if (!pwl_already_applied) {
    if (decode_pwl || sx == kTexSignGamma) {
      c.r = xenos_pwl_gamma_to_linear_scalar(c.r);
    }
    if (decode_pwl || sy == kTexSignGamma) {
      c.g = xenos_pwl_gamma_to_linear_scalar(c.g);
    }
    if (decode_pwl || sz == kTexSignGamma) {
      c.b = xenos_pwl_gamma_to_linear_scalar(c.b);
    }
    if (sw == kTexSignGamma) {
      c.a = xenos_pwl_gamma_to_linear_scalar(c.a);
    }
  }
  const int tex_exp_adjust =
      int(params.flags << (32u - (kTexUntileExpAdjustShift + 6u))) >> (32 - 6);
  if (tex_exp_adjust != 0) {
    c = ldexp(c, int4(tex_exp_adjust));
  }
  if (swap_rb) {
    c = float4(c.b, c.g, c.r, c.a);
  }
  return c;
}

// =============================================================================
// Metal 4.1 Compute Entry Points (MTL4ComputeCommandEncoder)
// =============================================================================

// Untiles & endian-swaps raw 1/2/4/8/16-byte blocks (including BC1-BC5, DXT5A->BC4, DXN->BC5)
// directly from zero-copy guest_ram into a linear staging buffer for zero-CPU-copy
// copyFromBuffer:toTexture: into MTLStorageModePrivate + MTLTextureCompressionTypeLossless.
kernel void tex_untile_blocks_to_buffer(uint3 gid [[thread_position_in_grid]],
                                        constant TexUntileParams& params [[buffer(0)]],
                                        device const uint* guest_ram [[buffer(1)]],
                                        device uint* dst_linear_buf [[buffer(2)]]) {
  if (gid.x >= params.width_blocks || gid.y >= params.height_blocks ||
      gid.z >= params.depth_slices) {
    return;
  }

  const uint src_byte_off = xenos_compute_guest_byte_offset(gid.x, gid.y, gid.z, params);
  const uint bpb = params.bytes_per_block;
  const uint row_bytes =
      (params.dst_row_bytes != 0u) ? params.dst_row_bytes : (params.width_blocks * bpb);
  const uint slice_bytes =
      (params.dst_slice_bytes != 0u) ? params.dst_slice_bytes : (row_bytes * params.height_blocks);
  const uint dst_byte_off = gid.z * slice_bytes + gid.y * row_bytes + gid.x * bpb;

  switch (bpb) {
    case 1u: {
      device uchar* dst8 = reinterpret_cast<device uchar*>(dst_linear_buf);
      dst8[dst_byte_off] = xenos_load_u8(guest_ram, src_byte_off, params.endian);
      break;
    }
    case 2u: {
      device ushort* dst16 = reinterpret_cast<device ushort*>(dst_linear_buf);
      dst16[dst_byte_off >> 1u] = xenos_load_u16(guest_ram, src_byte_off, params.endian);
      break;
    }
    case 4u: {
      dst_linear_buf[dst_byte_off >> 2u] = xenos_load_u32(guest_ram, src_byte_off, params.endian);
      break;
    }
    case 8u: {
      const uint2 blk = xenos_load_u64(guest_ram, src_byte_off, params.endian);
      const uint dst_w = dst_byte_off >> 2u;
      dst_linear_buf[dst_w] = blk.x;
      dst_linear_buf[dst_w + 1u] = blk.y;
      break;
    }
    case 16u:
    default: {
      const uint4 blk = xenos_load_u128(guest_ram, src_byte_off, params.endian);
      const uint dst_w = dst_byte_off >> 2u;
      dst_linear_buf[dst_w] = blk.x;
      dst_linear_buf[dst_w + 1u] = blk.y;
      dst_linear_buf[dst_w + 2u] = blk.z;
      dst_linear_buf[dst_w + 3u] = blk.w;
      break;
    }
  }
}

// Directly untiles & converts uncompressed Xenos 1D textures straight into texture1d<float, write>.
kernel void tex_untile_uncompressed_1d(uint gid [[thread_position_in_grid]],
                                       constant TexUntileParams& params [[buffer(0)]],
                                       device const uint* guest_ram [[buffer(1)]],
                                       texture1d<float, access::write> dst_tex [[texture(0)]]) {
  if (gid >= params.width_blocks) {
    return;
  }
  const uint byte_off = xenos_compute_guest_byte_offset(gid, 0u, 0u, params);
  if (params.xenos_format == kTexFmt1_Reverse || params.xenos_format == kTexFmt1) {
    const uint b = uint(xenos_load_u8(guest_ram, byte_off, params.endian));
    const uint px0 = gid * 8u;
    const uint dst_w = dst_tex.get_width();
    for (uint bit_i = 0u; bit_i < 8u && (px0 + bit_i) < dst_w; ++bit_i) {
      dst_tex.write(xenos_unpack_1bit_texel(b, bit_i, params), px0 + bit_i);
    }
    return;
  }
  if (params.xenos_format == kTexFmtCrY1CbY0Rep || params.xenos_format == kTexFmtY1CrY0CbRep) {
    float4 c_even;
    float4 c_odd;
    xenos_unpack_yuv422_pair(guest_ram, byte_off, params, c_even, c_odd);
    const uint px0 = gid * 2u;
    const uint dst_w = dst_tex.get_width();
    if (px0 < dst_w) {
      dst_tex.write(c_even, px0);
    }
    if (px0 + 1u < dst_w) {
      dst_tex.write(c_odd, px0 + 1u);
    }
    return;
  }
  const float4 color = xenos_unpack_texel(guest_ram, byte_off, params);
  dst_tex.write(color, gid);
}

// Directly untiles & converts uncompressed Xenos 2D textures straight into texture2d<float, write>.
kernel void tex_untile_uncompressed_2d(uint2 gid [[thread_position_in_grid]],
                                       constant TexUntileParams& params [[buffer(0)]],
                                       device const uint* guest_ram [[buffer(1)]],
                                       texture2d<float, access::write> dst_tex [[texture(0)]]) {
  if (gid.x >= params.width_blocks || gid.y >= params.height_blocks) {
    return;
  }
  const uint byte_off = xenos_compute_guest_byte_offset(gid.x, gid.y, 0u, params);
  if (params.xenos_format == kTexFmt1_Reverse || params.xenos_format == kTexFmt1) {
    const uint b = uint(xenos_load_u8(guest_ram, byte_off, params.endian));
    const uint px0 = gid.x * 8u;
    const uint dst_w = dst_tex.get_width();
    for (uint bit_i = 0u; bit_i < 8u && (px0 + bit_i) < dst_w; ++bit_i) {
      dst_tex.write(xenos_unpack_1bit_texel(b, bit_i, params), uint2(px0 + bit_i, gid.y));
    }
    return;
  }
  if (params.xenos_format == kTexFmtCrY1CbY0Rep || params.xenos_format == kTexFmtY1CrY0CbRep) {
    float4 c_even;
    float4 c_odd;
    xenos_unpack_yuv422_pair(guest_ram, byte_off, params, c_even, c_odd);
    const uint px0 = gid.x * 2u;
    const uint dst_w = dst_tex.get_width();
    if (px0 < dst_w) {
      dst_tex.write(c_even, uint2(px0, gid.y));
    }
    if (px0 + 1u < dst_w) {
      dst_tex.write(c_odd, uint2(px0 + 1u, gid.y));
    }
    return;
  }
  const float4 color = xenos_unpack_texel(guest_ram, byte_off, params);
  dst_tex.write(color, gid);
}

// Directly untiles & converts uncompressed Xenos 3D textures straight into texture3d<float, write>.
kernel void tex_untile_uncompressed_3d(uint3 gid [[thread_position_in_grid]],
                                       constant TexUntileParams& params [[buffer(0)]],
                                       device const uint* guest_ram [[buffer(1)]],
                                       texture3d<float, access::write> dst_tex [[texture(0)]]) {
  if (gid.x >= params.width_blocks || gid.y >= params.height_blocks ||
      gid.z >= params.depth_slices) {
    return;
  }
  const uint byte_off = xenos_compute_guest_byte_offset(gid.x, gid.y, gid.z, params);
  if (params.xenos_format == kTexFmt1_Reverse || params.xenos_format == kTexFmt1) {
    const uint b = uint(xenos_load_u8(guest_ram, byte_off, params.endian));
    const uint px0 = gid.x * 8u;
    const uint dst_w = dst_tex.get_width();
    for (uint bit_i = 0u; bit_i < 8u && (px0 + bit_i) < dst_w; ++bit_i) {
      dst_tex.write(xenos_unpack_1bit_texel(b, bit_i, params), uint3(px0 + bit_i, gid.y, gid.z));
    }
    return;
  }
  if (params.xenos_format == kTexFmtCrY1CbY0Rep || params.xenos_format == kTexFmtY1CrY0CbRep) {
    float4 c_even;
    float4 c_odd;
    xenos_unpack_yuv422_pair(guest_ram, byte_off, params, c_even, c_odd);
    const uint px0 = gid.x * 2u;
    const uint dst_w = dst_tex.get_width();
    if (px0 < dst_w) {
      dst_tex.write(c_even, uint3(px0, gid.y, gid.z));
    }
    if (px0 + 1u < dst_w) {
      dst_tex.write(c_odd, uint3(px0 + 1u, gid.y, gid.z));
    }
    return;
  }
  const float4 color = xenos_unpack_texel(guest_ram, byte_off, params);
  dst_tex.write(color, gid);
}
