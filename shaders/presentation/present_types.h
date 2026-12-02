// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

namespace xello::gpu::shaders {

// =============================================================================
// Shared Host/GPU Parameter Layouts for shaders/presentation/present_blit.metal
// =============================================================================
//
// Entry Points:
//   1. Legacy passthrough blit (preserved for HardwareCheck & default SDR path):
//        - present_blit_vertex
//        - present_blit_fragment
//
//   2. Phase 8 Native EDR/HDR & SDR Tone-Mapping Presentation:
//        - present_edr_vertex
//            [[buffer(0)]] constant PresentBlitParams& params
//        - present_edr_fragment
//            [[buffer(0)]]  constant PresentBlitParams& params
//            [[texture(0)]] texture2d<float, access::sample> source_texture
//            [[sampler(0)]] sampler source_sampler
//
//   3. Optional M5/M6 Apple10+ Optical-Flow Research Helper Stub (OFF default path):
//        - present_research_optical_flow_stub
//            [[buffer(0)]]  constant OpticalFlowResearchParams& params
//            [[texture(0)]] texture2d<half, access::read> prev_luma
//            [[texture(1)]] texture2d<half, access::read> curr_luma
//            [[texture(2)]] texture2d<half, access::write> out_motion
//

inline constexpr std::uint32_t k_present_output_sdr_passthrough = 0U;
inline constexpr std::uint32_t k_present_output_sdr_aces = 1U;
inline constexpr std::uint32_t k_present_output_sdr_reinhard = 2U;
inline constexpr std::uint32_t k_present_output_edr_linear = 3U;
inline constexpr std::uint32_t k_present_output_linear_hdr_passthrough = 4U;

// Source decode & destination encoding / gamut control flags.
inline constexpr std::uint32_t k_present_flag_src_7e3_decode = 1U << 0U;
inline constexpr std::uint32_t k_present_flag_src_srgb_to_linear = 1U << 1U;
inline constexpr std::uint32_t k_present_flag_src_rec709_to_p3 = 1U << 2U;
inline constexpr std::uint32_t k_present_flag_dst_srgb_encode = 1U << 3U;
inline constexpr std::uint32_t k_present_flag_edr_soft_clip = 1U << 4U;
inline constexpr std::uint32_t k_present_flag_bgr10_xr_range = 1U << 5U;
inline constexpr std::uint32_t k_present_flag_force_opaque_alpha = 1U << 6U;
inline constexpr std::uint32_t k_present_flag_src_pwl_to_linear = 1U << 7U;
inline constexpr std::uint32_t k_present_flag_clamp_sub_lsb_black = 1U << 8U;

struct alignas(16) PresentBlitParams {
  std::uint32_t output_mode = k_present_output_sdr_passthrough;
  std::uint32_t flags = 0U;
  float exposure = 1.0F;
  float edr_headroom = 1.0F;

  float sdr_white_nits = 100.0F;
  float max_luminance_nits = 1000.0F;
  float paper_white_scale = 1.0F;
  float reinhard_white_point = 4.0F;

  float uv_offset_x = 0.0F;
  float uv_offset_y = 0.0F;
  float uv_scale_x = 1.0F;
  float uv_scale_y = 1.0F;

  std::uint32_t src_width = 0U;
  std::uint32_t src_height = 0U;
  std::uint32_t dst_width = 0U;
  std::uint32_t dst_height = 0U;
};

static_assert(sizeof(PresentBlitParams) == 64U,
              "PresentBlitParams must match MSL struct layout (64 bytes).");
static_assert(alignof(PresentBlitParams) == 16U, "PresentBlitParams must be 16-byte aligned.");

// Strictly off-default-path research helper parameters for Apple10+ (M5/M6)
// FP8/FP4 MTLTensor optical-flow experiments.
inline constexpr std::uint32_t k_optical_flow_flag_invert_y = 1U << 0U;
inline constexpr std::uint32_t k_optical_flow_flag_clamp_motion = 1U << 1U;

struct alignas(16) OpticalFlowResearchParams {
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  std::uint32_t block_size = 32U;
  std::uint32_t flags = 0U;

  float motion_scale_x = 1.0F;
  float motion_scale_y = 1.0F;
  float max_motion_pixels = 32.0F;
  float epsilon = 1e-4F;
};

static_assert(sizeof(OpticalFlowResearchParams) == 32U,
              "OpticalFlowResearchParams must match MSL struct layout (32 bytes).");
static_assert(alignof(OpticalFlowResearchParams) == 16U,
              "OpticalFlowResearchParams must be 16-byte aligned.");

}  // namespace xello::gpu::shaders
