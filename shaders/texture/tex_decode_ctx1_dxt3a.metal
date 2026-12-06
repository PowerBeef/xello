// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Metal 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe) GPU Compute Decompressors for
// Xenos-Exclusive Block Formats: CTX1 (2-channel normal maps), DXT3A (4-bit explicit alpha),
// and DXT3A_AS_1_1_1_1 (4-bit 1:1:1:1 RGBA), reading straight from zero-copy guestRAMBuffer.
//
// Self-contained (only #include <metal_stdlib>) for both offline XelloShaders.metallib
// and online MTL4Compiler compilation. Host structs: shaders/texture/texture_compute_types.h.

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Shared Constants & Parameter Layout
// =============================================================================

constant uint kGuestRamDwordMask = 0x07FFFFFFu;
constant uint kLog2BlockBytes8 = 3u;  // 8 bytes per 4x4 block (CTX1 / DXT3A)

constant uint kTexDecodeFlagTiled = 1u << 0u;
constant uint kTexDecodeFlagIs3D = 1u << 1u;
constant uint kTexDecodeFlagDxt3a1111 = 1u << 2u;
constant uint kTexDecodeFlagCtx1ReconstructZ = 1u << 3u;

struct TexDecodeBlockParams {
  uint guest_base_bytes;
  uint guest_pitch_blocks;
  uint guest_height_blocks;
  uint width_texels;

  uint height_texels;
  uint depth_slices;
  uint endian;
  uint flags;

  uint packed_mip_offset_x;
  uint packed_mip_offset_y;
  uint packed_mip_offset_z;
  uint reserved;
};

// =============================================================================
// Endian Swap & Exact Xenos 2D (32x32) / 3D (32x16x4) 8-Byte Block Addressing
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

inline uint2 xenos_fetch_8byte_block(uint bx, uint by, uint bz,
                                     constant TexDecodeBlockParams& params,
                                     device const uint* guest_ram) {
  const uint gx = bx + params.packed_mip_offset_x;
  const uint gy = by + params.packed_mip_offset_y;
  const uint gz = bz + params.packed_mip_offset_z;
  const bool tiled = (params.flags & kTexDecodeFlagTiled) != 0u;
  const bool is_3d = (params.flags & kTexDecodeFlagIs3D) != 0u;

  uint byte_off = params.guest_base_bytes;
  if (tiled) {
    const uint aligned_w = (params.guest_pitch_blocks + 31u) & ~31u;
    if (is_3d) {
      const uint aligned_h = (params.guest_height_blocks + 31u) & ~31u;
      const uint blk = xenos_tiled_offset_3d(gx, gy, gz, aligned_w, aligned_h, kLog2BlockBytes8);
      byte_off += blk << kLog2BlockBytes8;
    } else {
      const uint aligned_h = (params.guest_height_blocks + 31u) & ~31u;
      const uint slice_bytes = max(4096u, (aligned_w * aligned_h) << kLog2BlockBytes8);
      const uint outer = xenos_tiled_offset_2d_outer(gy, aligned_w, kLog2BlockBytes8);
      const uint blk = xenos_tiled_offset_2d_inner(gx, gy, kLog2BlockBytes8, outer);
      byte_off += gz * slice_bytes + (blk << kLog2BlockBytes8);
    }
  } else {
    const uint slice_stride = params.guest_pitch_blocks * params.guest_height_blocks;
    const uint blk = gz * slice_stride + gy * params.guest_pitch_blocks + gx;
    byte_off += blk << kLog2BlockBytes8;
  }

  const uint word_idx = (byte_off >> 2u) & kGuestRamDwordMask;
  return uint2(xenos_swap_u32(guest_ram[word_idx], params.endian),
               xenos_swap_u32(guest_ram[(word_idx + 1u) & kGuestRamDwordMask], params.endian));
}

// =============================================================================
// CTX1 Block Decoder (8 bytes / 4x4 texels -> RG8Unorm / RGBA8Unorm)
// =============================================================================
//
// CTX1 block layout (after guest endian swap, typically k8in16):
//   w0[7:0]   = r0 (uint8)    w0[15:8]  = g0 (uint8)
//   w0[23:16] = r1 (uint8)    w0[31:24] = g1 (uint8)
//   w1        = 16 x 2-bit palette indices, row-major (ly * 4 + lx) * 2:
//                 0 -> c0, 1 -> c1, 2 -> (2*c0 + c1) / 3, 3 -> (c0 + 2*c1) / 3

inline float4 xenos_ctx1_eval_texel(uint2 blk, uint lx, uint ly, bool reconstruct_z) {
  const float2 c0 = float2(float(blk.x & 0xFFu), float((blk.x >> 8u) & 0xFFu)) * (1.0f / 255.0f);
  const float2 c1 =
      float2(float((blk.x >> 16u) & 0xFFu), float((blk.x >> 24u) & 0xFFu)) * (1.0f / 255.0f);
  const uint bit_pos = (ly * 4u + lx) * 2u;
  const uint code = (blk.y >> bit_pos) & 0x3u;

  float2 xy = c0;
  switch (code) {
    case 0u:
      xy = c0;
      break;
    case 1u:
      xy = c1;
      break;
    case 2u:
      xy = (2.0f * c0 + c1) * (1.0f / 3.0f);
      break;
    default:
      xy = (c0 + 2.0f * c1) * (1.0f / 3.0f);
      break;
  }

  float z = 0.0f;
  if (reconstruct_z) {
    const float2 n = xy * 2.0f - 1.0f;
    z = sqrt(saturate(1.0f - dot(n, n))) * 0.5f + 0.5f;
  }
  return float4(xy.x, xy.y, z, 1.0f);
}

kernel void tex_decode_ctx1(uint2 gid [[thread_position_in_grid]],
                            constant TexDecodeBlockParams& params [[buffer(0)]],
                            device const uint* guest_ram [[buffer(1)]],
                            texture2d<float, access::write> dst_tex [[texture(0)]]) {
  const uint width_blocks = (params.width_texels + 3u) >> 2u;
  const uint height_blocks = (params.height_texels + 3u) >> 2u;
  if (gid.x >= width_blocks || gid.y >= height_blocks) {
    return;
  }

  const uint2 blk = xenos_fetch_8byte_block(gid.x, gid.y, 0u, params, guest_ram);
  const bool reconstruct_z = (params.flags & kTexDecodeFlagCtx1ReconstructZ) != 0u;

  for (uint ly = 0u; ly < 4u; ++ly) {
    const uint py = gid.y * 4u + ly;
    if (py >= params.height_texels) {
      continue;
    }
    for (uint lx = 0u; lx < 4u; ++lx) {
      const uint px = gid.x * 4u + lx;
      if (px >= params.width_texels) {
        continue;
      }
      dst_tex.write(xenos_ctx1_eval_texel(blk, lx, ly, reconstruct_z), uint2(px, py));
    }
  }
}

kernel void tex_decode_ctx1_3d(uint3 gid [[thread_position_in_grid]],
                               constant TexDecodeBlockParams& params [[buffer(0)]],
                               device const uint* guest_ram [[buffer(1)]],
                               texture3d<float, access::write> dst_tex [[texture(0)]]) {
  const uint width_blocks = (params.width_texels + 3u) >> 2u;
  const uint height_blocks = (params.height_texels + 3u) >> 2u;
  if (gid.x >= width_blocks || gid.y >= height_blocks || gid.z >= params.depth_slices) {
    return;
  }

  const uint2 blk = xenos_fetch_8byte_block(gid.x, gid.y, gid.z, params, guest_ram);
  const bool reconstruct_z = (params.flags & kTexDecodeFlagCtx1ReconstructZ) != 0u;

  for (uint ly = 0u; ly < 4u; ++ly) {
    const uint py = gid.y * 4u + ly;
    if (py >= params.height_texels) {
      continue;
    }
    for (uint lx = 0u; lx < 4u; ++lx) {
      const uint px = gid.x * 4u + lx;
      if (px >= params.width_texels) {
        continue;
      }
      dst_tex.write(xenos_ctx1_eval_texel(blk, lx, ly, reconstruct_z), uint3(px, py, gid.z));
    }
  }
}

// =============================================================================
// DXT3A & DXT3A_AS_1_1_1_1 Block Decoders (8 bytes / 4x4 texels)
// =============================================================================
//
// Each 4x4 block holds 16 x 4-bit nibbles row-major:
//   ly in {0, 1} -> w0 at bit ((ly & 1) * 16 + lx * 4)
//   ly in {2, 3} -> w1 at bit ((ly & 1) * 16 + lx * 4)
// - DXT3A:           4-bit explicit alpha/intensity -> float4(a, a, a, a)
// - DXT3A_AS_1_1_1_1: 1-bit-per-channel unpack -> float4(b0, b1, b2, b3)

inline float4 xenos_dxt3a_eval_texel(uint2 blk, uint lx, uint ly, bool as_1_1_1_1) {
  const uint word = (ly < 2u) ? blk.x : blk.y;
  const uint shift = ((ly & 1u) * 16u) + (lx * 4u);
  const uint nibble = (word >> shift) & 0xFu;

  if (as_1_1_1_1) {
    return float4(float(nibble & 1u), float((nibble >> 1u) & 1u), float((nibble >> 2u) & 1u),
                  float((nibble >> 3u) & 1u));
  }
  const float a = float(nibble) * (1.0f / 15.0f);
  return float4(a, a, a, a);
}

inline void xenos_dxt3a_decode_2d_impl(uint2 gid, constant TexDecodeBlockParams& params,
                                       device const uint* guest_ram,
                                       texture2d<float, access::write> dst_tex, bool as_1_1_1_1) {
  const uint width_blocks = (params.width_texels + 3u) >> 2u;
  const uint height_blocks = (params.height_texels + 3u) >> 2u;
  if (gid.x >= width_blocks || gid.y >= height_blocks) {
    return;
  }

  const uint2 blk = xenos_fetch_8byte_block(gid.x, gid.y, 0u, params, guest_ram);

  for (uint ly = 0u; ly < 4u; ++ly) {
    const uint py = gid.y * 4u + ly;
    if (py >= params.height_texels) {
      continue;
    }
    for (uint lx = 0u; lx < 4u; ++lx) {
      const uint px = gid.x * 4u + lx;
      if (px >= params.width_texels) {
        continue;
      }
      dst_tex.write(xenos_dxt3a_eval_texel(blk, lx, ly, as_1_1_1_1), uint2(px, py));
    }
  }
}

kernel void tex_decode_dxt3a(uint2 gid [[thread_position_in_grid]],
                             constant TexDecodeBlockParams& params [[buffer(0)]],
                             device const uint* guest_ram [[buffer(1)]],
                             texture2d<float, access::write> dst_tex [[texture(0)]]) {
  const bool as_1_1_1_1 = (params.flags & kTexDecodeFlagDxt3a1111) != 0u;
  xenos_dxt3a_decode_2d_impl(gid, params, guest_ram, dst_tex, as_1_1_1_1);
}

kernel void tex_decode_dxt3a_as_1_1_1_1(uint2 gid [[thread_position_in_grid]],
                                        constant TexDecodeBlockParams& params [[buffer(0)]],
                                        device const uint* guest_ram [[buffer(1)]],
                                        texture2d<float, access::write> dst_tex [[texture(0)]]) {
  xenos_dxt3a_decode_2d_impl(gid, params, guest_ram, dst_tex, true);
}

kernel void tex_decode_dxt3a_3d(uint3 gid [[thread_position_in_grid]],
                                constant TexDecodeBlockParams& params [[buffer(0)]],
                                device const uint* guest_ram [[buffer(1)]],
                                texture3d<float, access::write> dst_tex [[texture(0)]]) {
  const uint width_blocks = (params.width_texels + 3u) >> 2u;
  const uint height_blocks = (params.height_texels + 3u) >> 2u;
  if (gid.x >= width_blocks || gid.y >= height_blocks || gid.z >= params.depth_slices) {
    return;
  }

  const uint2 blk = xenos_fetch_8byte_block(gid.x, gid.y, gid.z, params, guest_ram);
  const bool as_1_1_1_1 = (params.flags & kTexDecodeFlagDxt3a1111) != 0u;

  for (uint ly = 0u; ly < 4u; ++ly) {
    const uint py = gid.y * 4u + ly;
    if (py >= params.height_texels) {
      continue;
    }
    for (uint lx = 0u; lx < 4u; ++lx) {
      const uint px = gid.x * 4u + lx;
      if (px >= params.width_texels) {
        continue;
      }
      dst_tex.write(xenos_dxt3a_eval_texel(blk, lx, ly, as_1_1_1_1), uint3(px, py, gid.z));
    }
  }
}
