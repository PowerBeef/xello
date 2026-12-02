// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#if defined(__METAL_VERSION__)

#include <metal_stdlib>

#define XELLO_ROV_UINT32 uint
#define XELLO_ROV_INT32 int
#define XELLO_ROV_ALIGN16 alignas(16)
#define XELLO_ROV_CONST constant constexpr

#else

#include <array>
#include <cstdint>

namespace xello::gpu::shaders {

#define XELLO_ROV_UINT32 std::uint32_t
#define XELLO_ROV_INT32 std::int32_t
#define XELLO_ROV_ALIGN16 alignas(16)
#define XELLO_ROV_CONST inline constexpr

#endif

// =============================================================================
// Shared Host/GPU Parameter Layouts for shaders/edram/edram_rov_om.metal
// =============================================================================
//
// Buffer Binding Contract (Pure Metal 4.1 MTL4ArgumentTable):
//
// 1. Direct 10 MiB ROV Render Pass (supports arbitrary aliasing, 4 MRTs, 1x/2x/4x MSAA):
//      Vertex (`edram_rov_passthrough_vs`):
//        [[buffer(0)]] constant EdramRovDrawParams& params
//        [[buffer(2)]] device const EdramRovVertex* vertices
//      Fragment (`edram_rov_om_fragment`):
//        [[buffer(0)]] constant EdramRovDrawParams& params
//        [[buffer(1)]] device uint* edram_buf [[raster_order_group(0)]]   (10 MiB raw eDRAM)
//
// 2. On-Chip Imageblock-Cached ROV Render Pass (non-aliased RT0/RT1 + Depth, Tile Memory speed):
//      Tile Size: 32x32 for 1x MSAA (16 KiB <= 32 KiB tile SRAM), 16x16 for 2x/4x MSAA.
//      Tile Prologue (`edram_rov_tile_load_1x` for 1x / `edram_rov_tile_load` for MSAA) &
//      Tile Epilogue (`edram_rov_tile_store_1x` for 1x / `edram_rov_tile_store` for MSAA):
//        [[buffer(0)]] constant EdramRovDrawParams& params
//        [[buffer(1)]] device uint* edram_buf                             (10 MiB raw eDRAM)
//      Fragment (`edram_rov_om_imageblock_1x_spec_fragment` / `_msaa_spec_fragment`,
//                compiled via MTL4SpecializedFunctionDescriptor + MTLFunctionConstantValues[0..7],
//                or unspecialized fallback `edram_rov_om_imageblock_1x_fragment`):
//        [[buffer(0)]] constant EdramRovDrawParams& params
//        `[[imageblock_data]]` EdramRovImageblockSample (16 B/sample on-chip Tile Memory)
//
// 3. Unified MTL4ComputeCommandEncoder Kernels:
//      - `edram_rov_clear_compute`:
//          [[buffer(0)]] constant EdramRovClearParams& params
//          [[buffer(1)]] device uint* edram_buf
//      - `edram_rov_resolve_color_compute`:
//          [[buffer(0)]] constant EdramRovColorResolveParams& params
//          [[buffer(1)]] device uint* edram_buf
//          [[buffer(2)]] device uint* guest_ram
//      - `edram_rov_resolve_depth_compute`:
//          [[buffer(0)]] constant EdramRovDepthTransferParams& params
//          [[buffer(1)]] device uint* edram_buf
//          [[buffer(2)]] device uint* guest_ram
//      - `edram_rov_upload_color_compute`:
//          [[buffer(0)]] constant EdramRovColorUploadParams& params
//          [[buffer(1)]] device const uint* guest_ram
//          [[buffer(2)]] device uint* edram_buf
//      - `edram_rov_upload_depth_compute`:
//          [[buffer(0)]] constant EdramRovDepthTransferParams& params
//          [[buffer(1)]] device const uint* guest_ram
//          [[buffer(2)]] device uint* edram_buf

XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_size_bytes = 10485760U;  // 2048 * 5120
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_size_words = 2621440U;   // 10 MiB / 4
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_tile_count = 2048U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_tile_words = 1280U;  // 80 * 16
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_tile_width_samples = 80U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_tile_height_samples = 16U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_depth_column_swap = 40U;

// Packed blend_control flags (compatible with Xenos RB_BLENDCONTROL bits [0..28]).
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_blend_dual_source_bit = 1U << 14U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_blend_enable_bit = 1U << 15U;

// Extended 5-bit dual-source BlendFactor codes (beyond Xenos 0..16).
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_blend_factor_src1_color = 17U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_blend_factor_one_minus_src1_color = 18U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_blend_factor_src1_alpha = 19U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_blend_factor_one_minus_src1_alpha = 20U;

// EdramRovDepthParams::flags bits.
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_depth_flag_bounds_enable = 1U << 0U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_depth_flag_round_nearest_even = 1U << 1U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_depth_flag_ps_export_z = 1U << 2U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_depth_flag_poly_offset_front_enable = 1U << 3U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_depth_flag_poly_offset_back_enable = 1U << 4U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_depth_flag_poly_offset_separate_back = 1U << 5U;

// EdramRovDrawParams::draw_flags bits.
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_draw_flag_depth_active = 1U << 0U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_draw_flag_scissor_enable = 1U << 1U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_draw_flag_fullscreen_tri = 1U << 2U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_draw_flag_use_dither_a2c = 1U << 3U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_draw_flag_skip_tile_load = 1U << 4U;

// EdramRovClearParams::flags bits.
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_clear_flag_color = 1U << 0U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_clear_flag_depth = 1U << 1U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_clear_flag_stencil = 1U << 2U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_clear_flag_raw_color_words = 1U << 3U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_clear_flag_raw_depth_word = 1U << 4U;

// EdramRovColorResolveParams::flags bits.
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_resolve_flag_dest_tiled = 1U << 0U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_resolve_flag_dest_swap_rb = 1U << 1U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_resolve_flag_src_pwl_gamma = 1U << 2U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_resolve_flag_dst_pwl_gamma = 1U << 3U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_resolve_flag_clear_edram = 1U << 4U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_resolve_flag_signed_dest = 1U << 5U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_resolve_flag_edram_expand_32 = 1U << 6U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_resolve_flag_raw_copy = 1U << 7U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_resolve_flag_integer_dest = 1U << 8U;

// EdramRovDepthTransferParams::flags bits.
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_depth_xfer_flag_guest_tiled = 1U << 0U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_depth_xfer_flag_include_stencil = 1U << 1U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_depth_xfer_flag_clear_after_resolve = 1U << 2U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_depth_xfer_flag_all_msaa_samples = 1U << 3U;

// Function constant indices (MTLDataTypeUInt, range [0..7]) for specialized Imageblock ROV
// fragment shaders (`edram_rov_om_imageblock_1x_spec_fragment` / `_msaa_spec_fragment`).
// Shared between C++ EdramRovEngine and Swift EDRamGoldenPhase7Harness so Metal's AGX compiler
// dead-code-eliminates all unused RT formats, blend factors, depth/stencil ops, and interpolators.
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_fc_rt0_format = 0U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_fc_rt1_format = 1U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_fc_rt0_blend_control = 2U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_fc_rt0_write_mask = 3U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_fc_depth_format = 4U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_fc_depth_control = 5U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_fc_color_control = 6U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_fc_feature_flags = 7U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_fc_count = 8U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_fc_attachment_inactive = 0xFFU;

// Bitmask values for function constant k_edram_rov_fc_feature_flags (index 7).
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_spec_feat_depth_bounds = 1U << 0U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_spec_feat_round_20e4_ne = 1U << 1U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_spec_feat_scissor = 1U << 2U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_spec_feat_window_offset = 1U << 3U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_spec_feat_rt0_exp_bias = 1U << 4U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_spec_feat_use_dither_a2c = 1U << 5U;

// Preferred Apple Silicon Imageblock tile dimensions (16 B/sample <= 32 KiB on-chip tile SRAM).
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_imageblock_tile_dim_1x = 32U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_imageblock_tile_dim_msaa = 16U;

// EdramRovColorUploadParams::flags bits.
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_upload_flag_guest_tiled = 1U << 0U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_upload_flag_swap_rb = 1U << 1U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_upload_flag_raw_copy = 1U << 2U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_upload_flag_signed_src = 1U << 3U;
XELLO_ROV_CONST XELLO_ROV_UINT32 k_edram_rov_upload_flag_all_msaa_samples = 1U << 4U;

struct XELLO_ROV_ALIGN16 EdramRovRenderTargetParams {
  XELLO_ROV_UINT32 edram_base;
  XELLO_ROV_UINT32 pitch_tiles;
  XELLO_ROV_UINT32 color_format;
  XELLO_ROV_UINT32 write_mask;

  XELLO_ROV_UINT32 blend_control;
  XELLO_ROV_INT32 exp_bias;
  XELLO_ROV_UINT32 subtile_offset_x;
  XELLO_ROV_UINT32 subtile_offset_y;
};

struct XELLO_ROV_ALIGN16 EdramRovDepthParams {
  XELLO_ROV_UINT32 edram_base;
  XELLO_ROV_UINT32 pitch_tiles;
  XELLO_ROV_UINT32 depth_format;   // 0 = D24S8, 1 = D24FS8 (20e4)
  XELLO_ROV_UINT32 depth_control;  // Raw Xenos RB_DEPTHCONTROL

  XELLO_ROV_UINT32 stencil_ref_mask;     // Raw Xenos RB_STENCILREFMASK
  XELLO_ROV_UINT32 stencil_ref_mask_bf;  // Raw Xenos RB_STENCILREFMASK_BF
  XELLO_ROV_UINT32 subtile_offset_x;
  XELLO_ROV_UINT32 subtile_offset_y;

  float depth_bounds_min;
  float depth_bounds_max;
  XELLO_ROV_UINT32 flags;
  XELLO_ROV_UINT32 poly_offset_back_packed;  // Optional half2(back_scale, back_offset)
};

struct XELLO_ROV_ALIGN16 EdramRovDrawParams {
  XELLO_ROV_UINT32 rt_active_mask;
  XELLO_ROV_UINT32 msaa_samples;
  XELLO_ROV_UINT32 surface_width;
  XELLO_ROV_UINT32 surface_height;

  XELLO_ROV_UINT32 color_control;  // Raw Xenos RB_COLORCONTROL
  float alpha_ref;
  XELLO_ROV_UINT32 alpha_to_mask_offsets;
  XELLO_ROV_UINT32 draw_flags;

#if defined(__METAL_VERSION__)
  float4 blend_constant;
#else
  std::array<float, 4U> blend_constant;
#endif

  XELLO_ROV_INT32 window_offset_x;
  XELLO_ROV_INT32 window_offset_y;
  XELLO_ROV_UINT32 scissor_left;
  XELLO_ROV_UINT32 scissor_top;

  XELLO_ROV_UINT32 scissor_right;
  XELLO_ROV_UINT32 scissor_bottom;
  float poly_offset_scale;   // PA_SU_POLY_OFFSET_{FRONT,BACK}_SCALE
  float poly_offset_offset;  // PA_SU_POLY_OFFSET_{FRONT,BACK}_OFFSET

#if defined(__METAL_VERSION__)
  EdramRovRenderTargetParams rt[4];
#else
  std::array<EdramRovRenderTargetParams, 4U> rt;
#endif
  EdramRovDepthParams depth;
};

struct XELLO_ROV_ALIGN16 EdramRovVertex {
#if defined(__METAL_VERSION__)
  float4 position;
  float4 color0;
  float4 color1;
  float4 color2;
  float4 color3;
#else
  std::array<float, 4U> position;
  std::array<float, 4U> color0;
  std::array<float, 4U> color1;
  std::array<float, 4U> color2;
  std::array<float, 4U> color3;
#endif
};

struct XELLO_ROV_ALIGN16 EdramRovClearParams {
  XELLO_ROV_UINT32 rect_x;
  XELLO_ROV_UINT32 rect_y;
  XELLO_ROV_UINT32 rect_width;
  XELLO_ROV_UINT32 rect_height;

  XELLO_ROV_UINT32 msaa_samples;
  XELLO_ROV_UINT32 flags;
  XELLO_ROV_UINT32 color_edram_base;
  XELLO_ROV_UINT32 color_pitch_tiles;

  XELLO_ROV_UINT32 color_format;
  XELLO_ROV_UINT32 color_write_mask;
  XELLO_ROV_UINT32 color_raw_lo;
  XELLO_ROV_UINT32 color_raw_hi;

  XELLO_ROV_UINT32 depth_edram_base;
  XELLO_ROV_UINT32 depth_pitch_tiles;
  XELLO_ROV_UINT32 depth_format;
  XELLO_ROV_UINT32 depth_raw_word;

  XELLO_ROV_UINT32 color_subtile_x;
  XELLO_ROV_UINT32 color_subtile_y;
  XELLO_ROV_UINT32 depth_subtile_x;
  XELLO_ROV_UINT32 depth_subtile_y;

#if defined(__METAL_VERSION__)
  float4 clear_color;
#else
  std::array<float, 4U> clear_color;
#endif
};

struct XELLO_ROV_ALIGN16 EdramRovColorResolveParams {
  XELLO_ROV_UINT32 edram_base;
  XELLO_ROV_UINT32 edram_pitch_tiles;
  XELLO_ROV_UINT32 src_rt_format;
  XELLO_ROV_UINT32 msaa_samples;

  XELLO_ROV_UINT32 dest_base_bytes;
  XELLO_ROV_UINT32 dest_pitch_pixels;
  XELLO_ROV_UINT32 rect_x;
  XELLO_ROV_UINT32 rect_y;

  XELLO_ROV_UINT32 rect_width;
  XELLO_ROV_UINT32 rect_height;
  XELLO_ROV_UINT32 dest_offset_x;
  XELLO_ROV_UINT32 dest_offset_y;

  XELLO_ROV_UINT32 dest_format;
  XELLO_ROV_UINT32 endian;
  XELLO_ROV_UINT32 sample_select;
  XELLO_ROV_INT32 exp_bias;

  XELLO_ROV_UINT32 flags;
  XELLO_ROV_UINT32 clear_write_mask;
  XELLO_ROV_UINT32 subtile_offset_x;
  XELLO_ROV_UINT32 subtile_offset_y;

#if defined(__METAL_VERSION__)
  float4 clear_color;
#else
  std::array<float, 4U> clear_color;
#endif
};

struct XELLO_ROV_ALIGN16 EdramRovDepthTransferParams {
  XELLO_ROV_UINT32 edram_base;
  XELLO_ROV_UINT32 edram_pitch_tiles;
  XELLO_ROV_UINT32 msaa_samples;
  XELLO_ROV_UINT32 depth_format;

  XELLO_ROV_UINT32 guest_base_bytes;
  XELLO_ROV_UINT32 guest_pitch_pixels;
  XELLO_ROV_UINT32 rect_x;
  XELLO_ROV_UINT32 rect_y;

  XELLO_ROV_UINT32 rect_width;
  XELLO_ROV_UINT32 rect_height;
  XELLO_ROV_UINT32 guest_offset_x;
  XELLO_ROV_UINT32 guest_offset_y;

  XELLO_ROV_UINT32 endian;
  XELLO_ROV_UINT32 sample_select;
  XELLO_ROV_UINT32 flags;
  XELLO_ROV_UINT32 clear_depth_word;

  XELLO_ROV_UINT32 subtile_offset_x;
  XELLO_ROV_UINT32 subtile_offset_y;
  XELLO_ROV_UINT32 reserved_0;
  XELLO_ROV_UINT32 reserved_1;
};

struct XELLO_ROV_ALIGN16 EdramRovColorUploadParams {
  XELLO_ROV_UINT32 edram_base;
  XELLO_ROV_UINT32 edram_pitch_tiles;
  XELLO_ROV_UINT32 dst_rt_format;
  XELLO_ROV_UINT32 msaa_samples;

  XELLO_ROV_UINT32 guest_base_bytes;
  XELLO_ROV_UINT32 guest_pitch_pixels;
  XELLO_ROV_UINT32 rect_x;
  XELLO_ROV_UINT32 rect_y;

  XELLO_ROV_UINT32 rect_width;
  XELLO_ROV_UINT32 rect_height;
  XELLO_ROV_UINT32 guest_offset_x;
  XELLO_ROV_UINT32 guest_offset_y;

  XELLO_ROV_UINT32 src_format;
  XELLO_ROV_UINT32 endian;
  XELLO_ROV_UINT32 flags;
  XELLO_ROV_UINT32 sample_index;

  XELLO_ROV_UINT32 subtile_offset_x;
  XELLO_ROV_UINT32 subtile_offset_y;
  XELLO_ROV_UINT32 reserved_0;
  XELLO_ROV_UINT32 reserved_1;
};

#if !defined(__METAL_VERSION__)

static_assert(sizeof(EdramRovRenderTargetParams) == 32U,
              "EdramRovRenderTargetParams must match MSL 4.1 layout (32 bytes).");
static_assert(sizeof(EdramRovDepthParams) == 48U,
              "EdramRovDepthParams must match MSL 4.1 layout (48 bytes).");
static_assert(sizeof(EdramRovDrawParams) == 256U,
              "EdramRovDrawParams must match MSL 4.1 layout (256 bytes).");
static_assert(sizeof(EdramRovVertex) == 80U,
              "EdramRovVertex must match MSL 4.1 layout (80 bytes).");
static_assert(sizeof(EdramRovClearParams) == 96U,
              "EdramRovClearParams must match MSL 4.1 layout (96 bytes).");
static_assert(sizeof(EdramRovColorResolveParams) == 96U,
              "EdramRovColorResolveParams must match MSL 4.1 layout (96 bytes).");
static_assert(sizeof(EdramRovDepthTransferParams) == 80U,
              "EdramRovDepthTransferParams must match MSL 4.1 layout (80 bytes).");
static_assert(sizeof(EdramRovColorUploadParams) == 80U,
              "EdramRovColorUploadParams must match MSL 4.1 layout (80 bytes).");

}  // namespace xello::gpu::shaders

#endif

#undef XELLO_ROV_UINT32
#undef XELLO_ROV_INT32
#undef XELLO_ROV_ALIGN16
#undef XELLO_ROV_CONST
