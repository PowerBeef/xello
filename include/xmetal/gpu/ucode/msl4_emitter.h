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
// Buffer bindings in MTL4ArgumentTable (vertex, fragment, mesh & compute stages):
//   [[buffer(0)]] constant XMetalSystemConstants& sys    (224 bytes, 16-byte aligned)
//   [[buffer(1)]] constant float4* float_consts          (256 x float4 per stage)
//   [[buffer(2)]] constant XMetalFetchConstants& fetch_consts (1344 bytes: vfetch + tfetch +
//   memexport)
//   [[buffer(3)]] device [const] uint32_t* guest_ram     (zero-copy 512 MiB UMA buffer;
//                                                         automatically non-const when memexport
//                                                         active)
//   [[buffer(4)]] constant XMetalRovOmParams& rov_params (Tier-B ROV fragment shaders only, 112 B)
//   [[buffer(5)]] device uint32_t* edram_rov_buffer [[raster_order_group(0)]]
//                                                        (Tier-B ROV 10 MiB raw eDRAM buffer)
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
inline constexpr std::uint32_t rov_om_params_buffer_index = 4U;
inline constexpr std::uint32_t rov_edram_buffer_index = 5U;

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

// 6-bit Xenos memexport element formats (matching Xenos ColorFormat / VertexFormat codes).
enum class MemExportFormat : std::uint8_t {
  kUndefined = 0x00U,
  k_8_8_8_8 = 0x06U,
  k_2_10_10_10 = 0x07U,
  k_10_11_11 = 0x10U,
  k_11_11_10 = 0x11U,
  k_16_16 = 0x19U,
  k_16_16_16_16 = 0x1AU,
  k_16_16_FLOAT = 0x1FU,
  k_16_16_16_16_FLOAT = 0x20U,
  k_32_FLOAT = 0x24U,
  k_32_32_FLOAT = 0x25U,
  k_32_32_32_32_FLOAT = 0x26U,
  k_32_32_32_FLOAT = 0x39U,
};

[[nodiscard]] constexpr std::uint32_t MemExportFormatDwordCount(MemExportFormat fmt) noexcept {
  switch (fmt) {
    case MemExportFormat::k_8_8_8_8:
    case MemExportFormat::k_2_10_10_10:
    case MemExportFormat::k_10_11_11:
    case MemExportFormat::k_11_11_10:
    case MemExportFormat::k_16_16:
    case MemExportFormat::k_16_16_FLOAT:
    case MemExportFormat::k_32_FLOAT:
      return 1U;
    case MemExportFormat::k_16_16_16_16:
    case MemExportFormat::k_16_16_16_16_FLOAT:
    case MemExportFormat::k_32_32_FLOAT:
      return 2U;
    case MemExportFormat::k_32_32_32_FLOAT:
      return 3U;
    case MemExportFormat::k_32_32_32_32_FLOAT:
      return 4U;
    default:
      return 4U;
  }
}

// High-level descriptor for a Xenos memexport stream packed into
// XMetalFetchConstantsLayout::memexport_streams[0..3].
struct MemExportStreamDesc {
  std::uint32_t base_address_bytes =
      0U;                           // Physical byte address in 512 MiB UMA guest RAM (4B aligned)
  std::uint32_t max_elements = 0U;  // Strict element bound (0 disables writes)
  MemExportFormat format = MemExportFormat::k_32_32_32_32_FLOAT;
  Endian endian = Endian::k8in32;
  bool is_signed = false;
  bool is_normalized = true;
  bool swap_rb = false;
  std::uint8_t element_stride_dwords = 0U;  // 0 => tightly packed (MemExportFormatDwordCount)
  std::int8_t exp_adjust = 0;               // Optional power-of-2 scale before packing

  [[nodiscard]] constexpr bool operator==(const MemExportStreamDesc&) const noexcept = default;
};

[[nodiscard]] constexpr std::array<std::uint32_t, 4U> PackMemExportStreamConstant(
    const MemExportStreamDesc& desc) noexcept {
  const std::uint32_t base_dwords = (desc.base_address_bytes >> 2U) & 0x07FFFFFFU;
  const std::uint32_t word_z = (static_cast<std::uint32_t>(desc.format) & 0x3FU) |
                               ((static_cast<std::uint32_t>(desc.endian) & 0x3U) << 6U) |
                               (desc.is_signed ? (1U << 8U) : 0U) |
                               (desc.is_normalized ? (1U << 9U) : 0U) |
                               (desc.swap_rb ? (1U << 10U) : 0U) |
                               (static_cast<std::uint32_t>(desc.element_stride_dwords) << 16U);
  const std::uint32_t word_w =
      static_cast<std::uint32_t>(static_cast<std::uint8_t>(desc.exp_adjust));
  return {base_dwords, desc.max_elements, word_z, word_w};
}

// Guest physical byte range dirtied by an active memexport stream, used by Metal4GraphicsSystem
// for Metal4BarrierTracker + DirtyTracker + MTLSharedEvent coherence.
struct MemExportDirtyRange {
  std::uint32_t physical_base_bytes = 0U;
  std::uint32_t size_bytes = 0U;
  std::uint8_t stream_index = 0U;

  [[nodiscard]] constexpr bool operator==(const MemExportDirtyRange&) const noexcept = default;
};

[[nodiscard]] constexpr MemExportDirtyRange ComputeMemExportDirtyRange(
    const std::array<std::uint32_t, 4U>& stream_const, std::uint8_t stream_index) noexcept {
  const std::uint32_t base_dwords = stream_const[0] & 0x07FFFFFFU;
  const std::uint32_t max_elems = stream_const[1];
  if (max_elems == 0U) {
    return MemExportDirtyRange{
        .physical_base_bytes = base_dwords << 2U,
        .size_bytes = 0U,
        .stream_index = stream_index,
    };
  }
  const auto fmt = static_cast<MemExportFormat>(stream_const[2] & 0x3FU);
  const std::uint32_t natural_dwords = MemExportFormatDwordCount(fmt);
  const std::uint32_t explicit_stride = (stream_const[2] >> 16U) & 0xFFU;
  const std::uint32_t stride_dwords = (explicit_stride != 0U) ? explicit_stride : natural_dwords;
  const std::uint64_t base_bytes = static_cast<std::uint64_t>(base_dwords) << 2ULL;
  const std::uint64_t uma_limit = 512ULL * 1024ULL * 1024ULL;
  const std::uint64_t max_bytes = (base_bytes < uma_limit) ? (uma_limit - base_bytes) : 0ULL;
  const std::uint64_t req_bytes =
      static_cast<std::uint64_t>(max_elems) * static_cast<std::uint64_t>(stride_dwords) * 4ULL;
  const std::uint64_t clamped_bytes = (req_bytes < max_bytes) ? req_bytes : max_bytes;
  return MemExportDirtyRange{
      .physical_base_bytes = static_cast<std::uint32_t>(base_bytes),
      .size_bytes = static_cast<std::uint32_t>(clamped_bytes),
      .stream_index = stream_index,
  };
}

// Emitted memexport barrier & coherence metadata for Metal4GraphicsSystem.
struct MemExportEmitInfo {
  bool active = false;                         // Shader emits writable guest_ram scatter-writes
  bool requires_device_alias_barrier = false;  // Emit MTL4VisibilityOptionDevice | ResourceAlias
  bool requires_shared_event_signal = false;   // Signal MTLSharedEvent when CPU reads output
  std::uint8_t stream_mask = 0U;               // Bit N (0..3) => fetch_consts.memexport_streams[N]
  std::uint8_t data_register_mask = 0U;        // Bit M (0..4) => eM0..eM4 written
  std::array<std::int16_t, max_memexport_streams> stream_const_indices = {-1, -1, -1, -1};

  [[nodiscard]] constexpr bool operator==(const MemExportEmitInfo&) const noexcept = default;
};

// Host/GPU shared layout for [[buffer(4)]] XMetalRovOmParams (Tier-B Bit-Exact ROV Output-Merger).
struct alignas(16) XMetalRovOmParamsLayout {
  std::uint32_t edram_pitch_tiles = 16U;
  std::uint32_t msaa_samples = 0U;        // 0=1x, 1=2x, 2=4x
  std::uint32_t color_rt_mask = 0x1U;     // 4-bit active RT mask
  std::uint32_t depth_control = 0U;       // b0=test, b1=write, b[4:2]=cmp_func, b5=is_d24fs8
  std::uint32_t depth_edram_base = 720U;  // Tile base for depth/stencil
  std::array<std::uint32_t, max_color_targets> color_edram_base = {0U, 0U, 0U, 0U};
  std::array<std::uint32_t, max_color_targets> color_formats = {0U, 0U, 0U, 0U};
  std::array<std::uint32_t, max_color_targets> color_write_masks = {0xFU, 0xFU, 0xFU, 0xFU};
  std::array<std::uint32_t, max_color_targets> blend_controls = {0U, 0U, 0U, 0U};
  std::uint32_t blend_constant_rgba8 = 0U;
  std::uint32_t flags = 1U;  // bit 0 = enable Xenos depth column swap (0..39 <-> 40..79)
  std::array<std::uint32_t, 5U> reserved = {0U, 0U, 0U, 0U, 0U};
};

static_assert(sizeof(XMetalRovOmParamsLayout) == 112U,
              "XMetalRovOmParamsLayout size must match MSL struct layout (112 bytes).");

// Host/GPU shared layout for [[buffer(2)]] XMetalFetchConstants (16-byte aligned).
// Each vertex fetch entry is a uint2 (offset 0, 768 bytes):
//   x: base_address (physical byte offset into guest_ram, 4-byte aligned)
//   y: bits[29:0] = size_in_dwords, bits[31:30] = Endian mode (0=none, 1=8in16, 2=8in32, 3=16in32)
// Each texture fetch entry is a uint4 (offset 768, 512 bytes):
//   x: width | (height << 16)
//   y: depth | (mip_levels << 16)
//   z: format_flags | (endian << 8)
//   w: swizzle_and_lod_bias
// Each memexport stream entry is a uint4 (offset 1280, 64 bytes; packed via
// PackMemExportStreamConstant):
//   x: base_address_dwords (physical byte offset >> 2, masked to 0x07FFFFFF)
//   y: max_elements (strict bounds guard; 0 disables writes)
//   z: bits[5:0]=MemExportFormat, bits[7:6]=Endian, b8=signed, b9=norm, b10=swap_rb,
//   b[23:16]=stride w: bits[7:0]=signed int8 exp_adjust
struct alignas(16) XMetalFetchConstantsLayout {
  std::array<std::array<std::uint32_t, 2U>, max_vertex_fetch_slots> vertex_fetch = {};
  std::array<std::array<std::uint32_t, 4U>, max_texture_fetch_slots> texture_fetch = {};
  std::array<std::array<std::uint32_t, 4U>, max_memexport_streams> memexport_streams = {};
};

static_assert(sizeof(XMetalFetchConstantsLayout) == 1344U,
              "XMetalFetchConstantsLayout size must match MSL struct layout (1344 bytes).");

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

  // Phase 7: Enable zero-copy UMA memexport lowering (auto-activated whenever a vertex or pixel
  // shader uses AllocType::kMemory / eA / eM0..eM4). Automatically switches `guest_ram`
  // [[buffer(3)]] to writable `device uint*` and populates EmitResult::memexport_info so
  // Metal4GraphicsSystem emits MTL4VisibilityOptionDevice | ResourceAlias barriers and signals
  // MTLSharedEvent when CPU reads occur.
  bool enable_memexport = true;

  // Phase 7: Emit a rasterization-disabled `vertex void` entry point (`xenos_vs_memexport_main`)
  // for Xenos `EdramMode::kNop` render-pass memexport draws (`rasterizationEnabled = NO`),
  // satisfying Apple Silicon AGXMetalG18G (no return struct, zero writable-resource warnings).
  bool rasterization_disabled_memexport = false;

  // Phase 7: Emit a compute kernel (`kernel void`) entry point for rasterization-disabled vertex
  // memexport / GPU skinning / tessellation+memexport dispatch via MTL4ComputeCommandEncoder.
  bool compute_memexport_mode = false;

  // Phase 7: Emit a callable MSL 4.1 domain-evaluation helper function (`inline
  // XMetalDomainVertexOut xenos_domain_eval(...)`) for Xenos hardware tessellation callable from
  // `tess_patch_mesh.metal` or compute tessellation+memexport kernels.
  bool tessellation_domain_mode = false;

  // Phase 7: Emit a Tier-B Bit-Exact ROV fragment shader variant returning `void` that writes
  // RT0..RT3 + depth/kill into `device uint* edram_rov_buffer [[buffer(5), raster_order_group(0)]]`
  // via `xenos_rov_edram_om_commit(...)` instead of hardware `[[color(n)]]` attachments.
  bool rov_edram_mode = false;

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

using MslEmitOptions = EmitOptions;

struct EmitResult {
  bool ok = false;
  std::string msl_source;
  std::string entry_point_name;
  std::vector<RgbVFetchBinding> rgb_vfetch_bindings;
  std::uint8_t programmable_blend_rt_mask = 0U;
  MemExportEmitInfo memexport_info{};
  bool uses_rov_edram = false;
  bool is_tessellation_domain = false;
  bool is_compute_memexport = false;
  bool is_rasterization_disabled_memexport = false;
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
  MemExportEmitInfo memexport_info{};
  bool uses_rov_edram = false;
  bool is_tessellation_domain = false;
  bool is_compute_memexport = false;
  bool is_rasterization_disabled_memexport = false;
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
