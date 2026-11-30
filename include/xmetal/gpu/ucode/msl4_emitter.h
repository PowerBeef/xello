// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/gpu/ucode/ucode_analyzer.h"
#include "xmetal/gpu/ucode/ucode_decoder.h"
#include "xmetal/gpu/ucode/ucode_ir.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace xmetal::gpu::ucode {

// =============================================================================
// Canonical Metal 4.1 Bindless Argument-Table Contract (Shared with metal4!)
// =============================================================================
//
// Buffer bindings in MTL4ArgumentTable (vertex & fragment stages):
//   [[buffer(0)]] constant XMetalSystemConstants& sys
//   [[buffer(1)]] constant float4* float_consts        (256 x float4 per stage)
//   [[buffer(2)]] constant XMetalFetchConstants& fetch_consts
//   [[buffer(3)]] device [const] uint32_t* guest_ram   (zero-copy 512 MiB UMA buffer)
//
// Texture & Sampler bindings in MTL4ArgumentTable / MTLTextureViewPool:
//   [[texture(0..31)]]   texture1d / texture2d / texture3d / texturecube
//                        (only declared for texture slots actually used by the shader)
//   [[texture(32..127)]] Optional Phase 5 read-only texture_buffer<float, access::read>
//                        views for packed 3-component Metal 4.1 RGB8/16/32* vfetch streams
//                        (slot = vfetch_texture_buffer_base + vfetch_slot)
//   [[sampler(0..15)]]   sampler (slot = texture_fetch_slot & 15, only used slots declared)
//
inline constexpr std::uint32_t system_constants_buffer_index = 0U;
inline constexpr std::uint32_t float_constants_buffer_index = 1U;
inline constexpr std::uint32_t fetch_constants_buffer_index = 2U;
inline constexpr std::uint32_t guest_ram_buffer_index = 3U;

inline constexpr std::uint32_t texture_binding_base = 0U;
inline constexpr std::uint32_t max_texture_bindings = 32U;
inline constexpr std::uint32_t vfetch_texture_buffer_base = 32U;
inline constexpr std::uint32_t sampler_binding_base = 0U;
inline constexpr std::uint32_t max_sampler_bindings = 16U;

// Bit 15 in XMetalSystemConstantsLayout::edram_format_flags enables programmable Tile Memory
// blending in pixel shaders emitted with a non-kNone EdramBlendMode and
// enable_programmable_blend_read == true. Bits [4:0]/[7:5]/[12:8] encode color src/op/dst and
// bits [20:16]/[23:21]/[28:24] encode alpha src/op/dst (matching Xenos RB_BLENDCONTROL).
inline constexpr std::uint32_t edram_blend_control_enable_bit = 1U << 15U;

// Packs Xenos RB_BLENDCONTROL fields into XMetalSystemConstantsLayout::edram_format_flags.
[[nodiscard]] constexpr std::uint32_t PackEdramBlendControl(
    bool blend_enabled, std::uint8_t color_src_blend, std::uint8_t color_comb_fcn,
    std::uint8_t color_dest_blend, std::uint8_t alpha_src_blend, std::uint8_t alpha_comb_fcn,
    std::uint8_t alpha_dest_blend) noexcept {
  return (static_cast<std::uint32_t>(color_src_blend & 0x1FU) << 0U) |
         (static_cast<std::uint32_t>(color_comb_fcn & 0x7U) << 5U) |
         (static_cast<std::uint32_t>(color_dest_blend & 0x1FU) << 8U) |
         (blend_enabled ? edram_blend_control_enable_bit : 0U) |
         (static_cast<std::uint32_t>(alpha_src_blend & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(alpha_comb_fcn & 0x7U) << 21U) |
         (static_cast<std::uint32_t>(alpha_dest_blend & 0x1FU) << 24U);
}

// Per-render-target Apple Silicon Programmable Blending & Xenos eDRAM quantization mode.
enum class EdramBlendMode : std::uint8_t {
  kNone = 0U,              // Standard fixed-function hardware blending
  k7e3ClampQuantize = 1U,  // Xenos 7e3 FP10: clamp [0, 31.875], 7-bit mantissa + 2-bit alpha
  kPwlGamma = 2U,          // Xenos 4-segment PWL linear <-> gamma curve blending & encode
  k16Expand = 3U,          // Xenos EDRAM 16_16 / 16_16_16_16_EXPAND signed [-32, 32] quantize
};

// Describes a packed 3-component vertex stream bound as a Metal 4.1 read-only
// texture_buffer<float, access::read> at [[texture(vfetch_texture_buffer_base + fetch_slot)]].
struct RgbVFetchBinding {
  std::uint32_t fetch_slot = 0U;
  std::uint32_t texture_index = 0U;
  VertexFormat format = VertexFormat::kUndefined;
  std::uint8_t stride_dwords = 0U;
  std::int32_t offset_dwords = 0;
  bool is_signed = false;
  bool is_normalized = true;

  [[nodiscard]] constexpr bool operator==(const RgbVFetchBinding&) const noexcept = default;
};

// Host/GPU shared layout for [[buffer(0)]] XMetalSystemConstants (16-byte aligned).
struct alignas(16) XMetalSystemConstantsLayout {
  std::array<float, 4U> viewport_scale = {1.0F, 1.0F, 1.0F, 1.0F};
  std::array<float, 4U> viewport_offset = {0.0F, 0.0F, 0.0F, 0.0F};
  float ndc_z_scale = 1.0F;
  float ndc_z_offset = 0.0F;
  std::int32_t vfetch_base_vertex = 0;
  float alpha_test_ref = 0.0F;
  std::array<float, 2U> pixel_pos_offset = {0.0F, 0.0F};
  std::uint32_t edram_format_flags = 0U;
  std::uint32_t padding_0 = 0U;
  // 256 bool constants packed into 8 x uint32_t (bit i => bool constant i).
  std::array<std::uint32_t, 8U> bool_constants = {};
  // 32 loop constants (bits[7:0]=count, bits[15:8]=start, bits[23:16]=step [signed]).
  std::array<std::uint32_t, 32U> loop_constants = {};
};

static_assert(sizeof(XMetalSystemConstantsLayout) == 224U,
              "XMetalSystemConstantsLayout size must match MSL struct layout.");

// Host/GPU shared layout for [[buffer(2)]] XMetalFetchConstants (16-byte aligned).
// Each vertex fetch entry is a uint2:
//   x: base_address (physical byte offset into guest_ram, 4-byte aligned)
//   y: bits[29:0] = size_in_dwords, bits[31:30] = Endian mode (0=none, 1=8in16, 2=8in32, 3=16in32)
// Each texture fetch entry is a uint4:
//   x: width | (height << 16)
//   y: depth | (mip_levels << 16)
//   z: format_flags | (endian << 8)
//   w: swizzle_and_lod_bias
struct alignas(16) XMetalFetchConstantsLayout {
  std::array<std::array<std::uint32_t, 2U>, max_vertex_fetch_slots> vertex_fetch = {};
  std::array<std::array<std::uint32_t, 4U>, max_texture_fetch_slots> texture_fetch = {};
};

static_assert(sizeof(XMetalFetchConstantsLayout) == 1280U,
              "XMetalFetchConstantsLayout size must match MSL struct layout.");

struct EmitOptions {
  // Entry point function name. When empty, defaults to "xenos_vs_main" / "xenos_ps_main".
  std::string entry_point_name;

  // Phase 5 hook: when true, emit Metal 4.1 read-only texture_buffer<float, access::read>
  // bindings (MTLPixelFormatRGB8/16/32*) for packed 3-component vfetch streams.
  bool use_rgb_texture_buffers_vfetch = false;

  // Emit [[invariant]] on StageInOut::position for multi-pass Z-prepass depth invariance
  // (paired with MTLCompileOptions.preserveInvariance = YES).
  bool enable_invariant_position = true;

  // Include concise Xenos slot comments in generated MSL 4.1 for debugging / golden inspection.
  bool emit_debug_comments = true;

  // When true, declare all 16 interpolators in StageInOut so arbitrary VS/PS pairs link
  // directly even if the PS consumes a strict subset of VS outputs.
  bool emit_all_interpolators = false;

  // Phase 5 Apple Silicon Programmable Blending ([[color(n)]]) for pixel shaders:
  // Default eDRAM quantization/blend mode applied to every active RT whose bit is set in
  // edram_blend_rt_mask and whose per-RT entry in rt_blend_modes is kNone.
  EdramBlendMode edram_blend_mode = EdramBlendMode::kNone;

  // 4-bit mask (bit N => RT N) selecting which color targets inherit edram_blend_mode.
  std::uint8_t edram_blend_rt_mask = 0xFU;

  // Per-RT eDRAM format quantization/blending overrides (takes precedence over edram_blend_mode).
  std::array<EdramBlendMode, max_color_targets> rt_blend_modes = {
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
  };

  // When true (default), pixel shaders with a non-kNone EdramBlendMode declare programmable
  // destination color reads (`float4 dst_colorN [[color(N)]]`) so RGBA16Float attachments execute
  // exact Xenos 7e3 / PWL / 16_EXPAND blending directly inside Apple Silicon's on-chip Tile Memory.
  // When false, only output clamping/quantization/PWL encoding is emitted.
  bool enable_programmable_blend_read = true;

  [[nodiscard]] constexpr EdramBlendMode EffectiveEdramBlendMode(
      std::uint32_t rt_index) const noexcept {
    if (rt_index >= max_color_targets) {
      return EdramBlendMode::kNone;
    }
    if (rt_blend_modes[rt_index] != EdramBlendMode::kNone) {
      return rt_blend_modes[rt_index];
    }
    if (((edram_blend_rt_mask & (1U << rt_index)) != 0U) &&
        edram_blend_mode != EdramBlendMode::kNone) {
      return edram_blend_mode;
    }
    return EdramBlendMode::kNone;
  }
};

struct EmitResult {
  bool ok = false;
  std::string msl_source;
  std::string entry_point_name;
  std::vector<RgbVFetchBinding> rgb_vfetch_bindings;
  std::uint8_t programmable_blend_rt_mask = 0U;
  std::vector<std::string> warnings;
  std::string error;
};

struct CompiledShader {
  bool ok = false;
  DecodedShader decoded{};
  ShaderModule ir_module{};
  std::string msl_source;
  std::string entry_point_name;
  std::vector<RgbVFetchBinding> rgb_vfetch_bindings;
  std::uint8_t programmable_blend_rt_mask = 0U;
  std::vector<std::string> warnings;
  std::string error;
};

// Emits clean, warning-free Metal Shading Language 4.1 (MTLLanguageVersion4_1) directly from
// a structured ShaderModule.
[[nodiscard]] EmitResult EmitMsl4(const ShaderModule& module, const EmitOptions& options = {});

// End-to-end compilation helper: UCODE dwords -> DecodedShader -> SSA IR -> Optimize -> MSL 4.1.
[[nodiscard]] CompiledShader CompileUcodeToMsl4(std::span<const std::uint32_t> dwords,
                                                ShaderType type,
                                                const EmitOptions& emit_options = {},
                                                DecodeOptions decode_options = {},
                                                AnalyzeOptions analyze_options = {});

}  // namespace xmetal::gpu::ucode
