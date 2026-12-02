// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstdint>

namespace xello::gpu::shaders {

// =============================================================================
// Shared Host/GPU Parameter Layouts for shaders/edram/edram_tile_resolve.metal
// =============================================================================
//
// Buffer / Texture Binding Contract:
//
// 1. Tile Shaders (MTL4TileRenderPipelineDescriptor + dispatchThreadsPerTile:):
//      Entry points:
//        - edram_tile_resolve_color      (reads/clears [[color(0)]] on-chip tile memory)
//        - edram_tile_resolve_color_rt1  (reads/clears [[color(1)]] on-chip tile memory)
//        - edram_tile_resolve_color_rt2  (reads/clears [[color(2)]] on-chip tile memory)
//        - edram_tile_resolve_color_rt3  (reads/clears [[color(3)]] on-chip tile memory)
//      Bindings (MTL4ArgumentTable at MTLRenderStageTile):
//        [[buffer(0)]] constant EdramTileResolveParams& params
//        [[buffer(1)]] device uint* guest_ram   (zero-copy 512 MiB UMA buffer)
//
// 2. Depth Resolve & Upload Compute Kernels (MTL4ComputeCommandEncoder):
//      Entry points:
//        - edram_resolve_depth_compute
//            [[buffer(0)]]  constant EdramDepthResolveParams& params
//            [[buffer(1)]]  device uint* guest_ram
//            [[texture(0)]] texture2d<float, access::read> depth_tex (Depth32Float_Stencil8)
//            [[texture(1)]] texture2d<uint, access::read>  stencil_tex (X32_Stencil8 view)
//        - edram_resolve_depth_msaa_compute
//            [[buffer(0)]]  constant EdramDepthResolveParams& params
//            [[buffer(1)]]  device uint* guest_ram
//            [[texture(0)]] texture2d_ms<float, access::read> depth_tex
//            [[texture(1)]] texture2d_ms<uint, access::read>  stencil_tex
//        - edram_resolve_depth_buffer_compute
//            [[buffer(0)]]  constant EdramDepthResolveParams& params
//            [[buffer(1)]]  device const float* src_depth_buf
//            [[buffer(2)]]  device const uchar* src_stencil_buf
//            [[buffer(3)]]  device uint* guest_ram
//        - edram_upload_depth_compute
//            [[buffer(0)]]  constant EdramDepthResolveParams& params
//            [[buffer(1)]]  device const uint* guest_ram
//            [[buffer(2)]]  device float* dst_depth_buf
//            [[buffer(3)]]  device uchar* dst_stencil_buf
//

inline constexpr std::uint32_t k_edram_resolve_flag_dest_tiled = 1U << 0U;
inline constexpr std::uint32_t k_edram_resolve_flag_dest_swap_rb = 1U << 1U;
inline constexpr std::uint32_t k_edram_resolve_flag_src_pwl_gamma = 1U << 2U;
inline constexpr std::uint32_t k_edram_resolve_flag_dst_pwl_gamma = 1U << 3U;
inline constexpr std::uint32_t k_edram_resolve_flag_clear_edram = 1U << 4U;
inline constexpr std::uint32_t k_edram_resolve_flag_signed_dest = 1U << 5U;
inline constexpr std::uint32_t k_edram_resolve_flag_edram_expand_32 = 1U << 6U;
inline constexpr std::uint32_t k_edram_resolve_flag_integer_dest = 1U << 7U;

struct alignas(16) EdramTileResolveParams {
  std::uint32_t dest_base_bytes = 0U;
  std::uint32_t dest_pitch_pixels = 0U;
  std::uint32_t rect_x = 0U;
  std::uint32_t rect_y = 0U;

  std::uint32_t rect_width = 0U;
  std::uint32_t rect_height = 0U;
  std::uint32_t dest_offset_x = 0U;
  std::uint32_t dest_offset_y = 0U;

  std::uint32_t dest_format = 0x06U;  // xello::gpu::ColorFormat::k_8_8_8_8
  std::uint32_t endian = 0U;          // xello::gpu::Endian
  std::uint32_t sample_select = 0U;   // xello::gpu::CopySampleSelect
  std::int32_t exp_bias = 0;          // Signed 6-bit RB_COPY_DEST_INFO::copy_dest_exp_bias

  std::uint32_t flags = 0U;
  std::uint32_t src_rt_format = 0U;       // xello::gpu::ColorRenderTargetFormat
  std::uint32_t clear_write_mask = 0xFU;  // 4-bit RGBA write mask for clear_edram_after_resolve
  std::uint32_t reserved = 0U;

  std::array<float, 4U> clear_color = {0.0F, 0.0F, 0.0F, 0.0F};
};

static_assert(sizeof(EdramTileResolveParams) == 80U,
              "EdramTileResolveParams must match MSL struct layout (80 bytes).");

inline constexpr std::uint32_t k_edram_depth_flag_guest_tiled = 1U << 0U;
inline constexpr std::uint32_t k_edram_depth_flag_has_stencil = 1U << 1U;

struct alignas(16) EdramDepthResolveParams {
  std::uint32_t guest_base_bytes = 0U;
  std::uint32_t guest_pitch_pixels = 0U;
  std::uint32_t rect_x = 0U;
  std::uint32_t rect_y = 0U;

  std::uint32_t rect_width = 0U;
  std::uint32_t rect_height = 0U;
  std::uint32_t guest_offset_x = 0U;
  std::uint32_t guest_offset_y = 0U;

  std::uint32_t is_d24fs8 = 0U;      // 0 = D24S8 fixed-point, 1 = D24FS8 20e4 float
  std::uint32_t endian = 0U;         // xello::gpu::Endian
  std::uint32_t sample_select = 0U;  // xello::gpu::CopySampleSelect (sample index for MSAA)
  std::uint32_t flags = 0U;

  std::uint32_t buffer_pitch_pixels = 0U;
  std::uint32_t reserved_0 = 0U;
  std::uint32_t reserved_1 = 0U;
  std::uint32_t reserved_2 = 0U;
};

static_assert(sizeof(EdramDepthResolveParams) == 64U,
              "EdramDepthResolveParams must match MSL struct layout (64 bytes).");

}  // namespace xello::gpu::shaders
