// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

namespace xello::gpu::shaders {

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
// D3D9-GAP-08: Per-channel Xenos TextureSign encoding in TexUntileParams::flags[13:6]:
//   bits [7:6]=sign_x, [9:8]=sign_y, [11:10]=sign_z, [13:12]=sign_w
//   (0=Unsigned, 1=Signed, 2=UnsignedBiased, 3=Gamma PWL), enabled by bit 14.
inline constexpr std::uint32_t k_tex_untile_sign_x_shift = 6U;
inline constexpr std::uint32_t k_tex_untile_sign_y_shift = 8U;
inline constexpr std::uint32_t k_tex_untile_sign_z_shift = 10U;
inline constexpr std::uint32_t k_tex_untile_sign_w_shift = 12U;
inline constexpr std::uint32_t k_tex_untile_flag_per_channel_sign = 1U << 14U;
// When set on linear (!tiled) surfaces whose bytes_per_block does not divide 256 (12-byte
// k_32_32_32_FLOAT), guest_pitch_blocks encodes exact 256B-aligned row_pitch_bytes.
inline constexpr std::uint32_t k_tex_untile_flag_linear_row_bytes = 1U << 15U;
// When set, SQ_TEX_3::num_format == 1 (integer unnormalized texel values scaled by exp_adjust).
inline constexpr std::uint32_t k_tex_untile_flag_integer = 1U << 16U;
// Signed 6-bit SQ_TEX_3::exp_adjust packed in flags[22:17] (applied via ldexp after unpack).
inline constexpr std::uint32_t k_tex_untile_exp_adjust_shift = 17U;

[[nodiscard]] constexpr std::uint32_t PackTexUntileChannelSigns(std::uint32_t sx, std::uint32_t sy,
                                                                std::uint32_t sz,
                                                                std::uint32_t sw) noexcept {
  return k_tex_untile_flag_per_channel_sign | ((sx & 0x3U) << k_tex_untile_sign_x_shift) |
         ((sy & 0x3U) << k_tex_untile_sign_y_shift) | ((sz & 0x3U) << k_tex_untile_sign_z_shift) |
         ((sw & 0x3U) << k_tex_untile_sign_w_shift);
}

[[nodiscard]] constexpr std::uint32_t PackTexUntileExpAdjust(std::int32_t exp_adjust) noexcept {
  return (static_cast<std::uint32_t>(exp_adjust) & 0x3FU) << k_tex_untile_exp_adjust_shift;
}

struct alignas(16) TexUntileParams {
  std::uint32_t guest_base_bytes = 0U;
  std::uint32_t guest_pitch_blocks = 0U;
  std::uint32_t guest_height_blocks = 0U;
  std::uint32_t width_blocks = 0U;

  std::uint32_t height_blocks = 0U;
  std::uint32_t depth_slices = 1U;
  std::uint32_t bytes_per_block = 4U;  // 1, 2, 4, 8, or 16
  std::uint32_t log2_bpb = 2U;         // 0, 1, 2, 3, or 4

  std::uint32_t xenos_format = 0x06U;  // xello::gpu::TextureFormat
  std::uint32_t endian = 0U;           // xello::gpu::Endian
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

}  // namespace xello::gpu::shaders
