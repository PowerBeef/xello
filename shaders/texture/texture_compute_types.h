// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

namespace xmetal::gpu::shaders {

// =============================================================================
// Shared Host/GPU Parameter Layouts for shaders/texture/*.metal
// =============================================================================
//
// Buffer / Texture Binding Contract (MTL4ComputeCommandEncoder + MTL4ArgumentTable):
//
// 1. shaders/texture/tex_untile.metal:
//      - tex_untile_blocks_to_buffer (3D dispatch: width_blocks x height_blocks x depth_slices)
//          [[buffer(0)]] constant TexUntileParams& params
//          [[buffer(1)]] device const uint* guest_ram   (zero-copy 512 MiB UMA buffer)
//          [[buffer(2)]] device uint* dst_linear_buf    (linear staging buffer for BC1-BC5 / blit)
//      - tex_untile_uncompressed_2d (2D dispatch: width x height)
//          [[buffer(0)]]  constant TexUntileParams& params
//          [[buffer(1)]]  device const uint* guest_ram
//          [[texture(0)]] texture2d<float, access::write> dst_tex
//      - tex_untile_uncompressed_3d (3D dispatch: width x height x depth_slices)
//          [[buffer(0)]]  constant TexUntileParams& params
//          [[buffer(1)]]  device const uint* guest_ram
//          [[texture(0)]] texture3d<float, access::write> dst_tex
//
// 2. shaders/texture/tex_decode_ctx1_dxt3a.metal:
//      - tex_decode_ctx1 (2D dispatch: width_blocks x height_blocks; 1 thread = 4x4 block)
//      - tex_decode_dxt3a (2D dispatch: width_blocks x height_blocks; 1 thread = 4x4 block)
//      - tex_decode_dxt3a_as_1_1_1_1 (2D dispatch: width_blocks x height_blocks; 1 thread = 4x4)
//          [[buffer(0)]]  constant TexDecodeBlockParams& params
//          [[buffer(1)]]  device const uint* guest_ram
//          [[texture(0)]] texture2d<float, access::write> dst_tex
//      - tex_decode_ctx1_3d / tex_decode_dxt3a_3d (3D dispatch: w_blocks x h_blocks x depth)
//          [[buffer(0)]]  constant TexDecodeBlockParams& params
//          [[buffer(1)]]  device const uint* guest_ram
//          [[texture(0)]] texture3d<float, access::write> dst_tex
//

inline constexpr std::uint32_t k_tex_untile_flag_tiled = 1U << 0U;
inline constexpr std::uint32_t k_tex_untile_flag_is_3d = 1U << 1U;
inline constexpr std::uint32_t k_tex_untile_flag_signed = 1U << 2U;
inline constexpr std::uint32_t k_tex_untile_flag_decode_pwl = 1U << 3U;
inline constexpr std::uint32_t k_tex_untile_flag_expand_32 = 1U << 4U;
inline constexpr std::uint32_t k_tex_untile_flag_swap_rb = 1U << 5U;

struct alignas(16) TexUntileParams {
  std::uint32_t guest_base_bytes = 0U;
  std::uint32_t guest_pitch_blocks = 0U;
  std::uint32_t guest_height_blocks = 0U;
  std::uint32_t width_blocks = 0U;

  std::uint32_t height_blocks = 0U;
  std::uint32_t depth_slices = 1U;
  std::uint32_t bytes_per_block = 4U;  // 1, 2, 4, 8, or 16
  std::uint32_t log2_bpb = 2U;         // 0, 1, 2, 3, or 4

  std::uint32_t xenos_format = 0x06U;  // xmetal::gpu::TextureFormat
  std::uint32_t endian = 0U;           // xmetal::gpu::Endian
  std::uint32_t dst_row_bytes = 0U;    // Staging bytesPerRow (for tex_untile_blocks_to_buffer)
  std::uint32_t dst_slice_bytes = 0U;  // Staging bytesPerImage (for 3D/array buffer output)

  std::uint32_t flags = 0U;
  std::uint32_t packed_mip_offset_x = 0U;
  std::uint32_t packed_mip_offset_y = 0U;
  std::uint32_t packed_mip_offset_z = 0U;
};

static_assert(sizeof(TexUntileParams) == 64U,
              "TexUntileParams must match MSL struct layout (64 bytes).");

inline constexpr std::uint32_t k_tex_decode_flag_tiled = 1U << 0U;
inline constexpr std::uint32_t k_tex_decode_flag_is_3d = 1U << 1U;
inline constexpr std::uint32_t k_tex_decode_flag_dxt3a_1111 = 1U << 2U;
inline constexpr std::uint32_t k_tex_decode_flag_ctx1_reconstruct_z = 1U << 3U;

struct alignas(16) TexDecodeBlockParams {
  std::uint32_t guest_base_bytes = 0U;
  std::uint32_t guest_pitch_blocks = 0U;
  std::uint32_t guest_height_blocks = 0U;
  std::uint32_t width_texels = 0U;

  std::uint32_t height_texels = 0U;
  std::uint32_t depth_slices = 1U;
  std::uint32_t endian = 1U;  // Default k8in16 for Xbox 360 4x4 block formats
  std::uint32_t flags = 0U;

  std::uint32_t packed_mip_offset_x = 0U;
  std::uint32_t packed_mip_offset_y = 0U;
  std::uint32_t packed_mip_offset_z = 0U;
  std::uint32_t reserved = 0U;
};

static_assert(sizeof(TexDecodeBlockParams) == 48U,
              "TexDecodeBlockParams must match MSL struct layout (48 bytes).");

}  // namespace xmetal::gpu::shaders
