// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/xenos.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string_view>

namespace xello::memory {
class Memory;
}  // namespace xello::memory

namespace xello::gpu::metal4 {

class Metal4Context;
class TextureCache;

// =============================================================================
// Exact 80x16 eDRAM Sample Addressing (Matches shaders/edram/edram_rov_om.metal)
// =============================================================================

// Exact byte offset [0, 10,485,760) of sample (px, py, sample_idx) within the 10 MiB raw Xenos
// eDRAM buffer across 1x/2x/4x MSAA, 32bpp/64bpp, and exact depth column swap (0..39 <-> 40..79).
// For 64bpp color surfaces, the returned offset points to word 0 (low 32 bits); word 1 is at +4 B.
[[nodiscard]] constexpr std::uint32_t EdramSampleOffsetBytes(
    std::uint32_t edram_base, std::uint32_t pitch_tiles, std::uint32_t px, std::uint32_t py,
    std::uint32_t sample_idx, MsaaSamples msaa, bool is_64bpp, bool is_depth) noexcept {
  const EdramTileSize tile = EdramTileDimensions(msaa, is_64bpp);
  const std::uint32_t tile_x = px / tile.width_px;
  const std::uint32_t tile_y = py / tile.height_px;
  const std::uint32_t local_px = px - (tile_x * tile.width_px);
  const std::uint32_t local_py = py - (tile_y * tile.height_px);

  const std::uint32_t tile_idx = EdramTileIndex(edram_base, pitch_tiles, tile_x, tile_y);

  const std::uint32_t msaa_x_scale = (msaa == MsaaSamples::k4X) ? 2U : 1U;
  const std::uint32_t msaa_y_scale = (msaa == MsaaSamples::k1X) ? 1U : 2U;
  const std::uint32_t sub_x = (msaa == MsaaSamples::k4X) ? ((sample_idx >> 1U) & 1U) : 0U;
  const std::uint32_t sub_y = (msaa == MsaaSamples::k1X) ? 0U : (sample_idx & 1U);

  const std::uint32_t sx = (local_px * msaa_x_scale + sub_x) * (is_64bpp ? 2U : 1U);
  const std::uint32_t sy = (local_py * msaa_y_scale) + sub_y;
  const std::uint32_t in_tile =
      is_depth ? EdramDepthTileOffset(sx, sy) : EdramColorTileOffset(sx, sy);
  return (tile_idx * edram_tile_bytes) + in_tile;
}

// =============================================================================
// ROV Extended Blend Factor (Xenos BlendFactor + Dual-Source Src1 Extensions)
// =============================================================================

enum class RovBlendFactor : std::uint8_t {
  kZero = 0U,
  kOne = 1U,
  kSrcColor = 4U,
  kOneMinusSrcColor = 5U,
  kSrcAlpha = 6U,
  kOneMinusSrcAlpha = 7U,
  kDstColor = 8U,
  kOneMinusDstColor = 9U,
  kDstAlpha = 10U,
  kOneMinusDstAlpha = 11U,
  kConstantColor = 12U,
  kOneMinusConstantColor = 13U,
  kConstantAlpha = 14U,
  kOneMinusConstantAlpha = 15U,
  kSrcAlphaSaturate = 16U,
  kSrc1Color = 17U,
  kOneMinusSrc1Color = 18U,
  kSrc1Alpha = 19U,
  kOneMinusSrc1Alpha = 20U,
};

[[nodiscard]] constexpr RovBlendFactor ToRovBlendFactor(BlendFactor factor) noexcept {
  return static_cast<RovBlendFactor>(static_cast<std::uint8_t>(factor));
}

[[nodiscard]] constexpr bool IsDualSourceBlendFactor(RovBlendFactor factor) noexcept {
  const auto raw = static_cast<std::uint8_t>(factor);
  return raw >= static_cast<std::uint8_t>(RovBlendFactor::kSrc1Color) &&
         raw <= static_cast<std::uint8_t>(RovBlendFactor::kOneMinusSrc1Alpha);
}

[[nodiscard]] constexpr std::uint32_t PackRovBlendControl(
    bool blend_enabled, bool dual_source_enabled, RovBlendFactor src_rgb, BlendOp rgb_op,
    RovBlendFactor dst_rgb, RovBlendFactor src_alpha, BlendOp alpha_op,
    RovBlendFactor dst_alpha) noexcept {
  const bool eff_dual = dual_source_enabled || IsDualSourceBlendFactor(src_rgb) ||
                        IsDualSourceBlendFactor(dst_rgb) || IsDualSourceBlendFactor(src_alpha) ||
                        IsDualSourceBlendFactor(dst_alpha);
  return (static_cast<std::uint32_t>(src_rgb) & 0x1FU) |
         ((static_cast<std::uint32_t>(rgb_op) & 0x7U) << 5U) |
         ((static_cast<std::uint32_t>(dst_rgb) & 0x1FU) << 8U) | (eff_dual ? (1U << 14U) : 0U) |
         (blend_enabled ? (1U << 15U) : 0U) |
         ((static_cast<std::uint32_t>(src_alpha) & 0x1FU) << 16U) |
         ((static_cast<std::uint32_t>(alpha_op) & 0x7U) << 21U) |
         ((static_cast<std::uint32_t>(dst_alpha) & 0x1FU) << 24U);
}

// =============================================================================
// Automatic Tier-A <-> Tier-B Escalation Policy & `gpu.edram_mode` CVar
// =============================================================================

// CVar `gpu.edram_mode` values ("auto" | "tier_a" | "tier_b").
enum class EdramModeOverride : std::uint8_t {
  kAuto = 0U,   // Default: Tier-A Native TBDR with automatic per-pass Tier-B ROV escalation
  kTierA = 1U,  // Force Tier-A Native TBDR (telemetry still records natural escalation reasons)
  kTierB = 2U,  // Force Tier-B Bit-Exact ROV on every render pass
};

// Cross-tier residency sync required before executing the chosen tier.
enum class EdramTierTransition : std::uint8_t {
  kNone = 0U,
  kMaterializeTierAToTierB = 1U,  // Sync live Tier-A textures -> 10 MiB raw eDRAM + Device|Alias
  kUnpackTierBToTierA = 2U,       // Sync live 10 MiB raw eDRAM -> Tier-A textures + Device|Alias
};

// Registers CVar `gpu.edram_mode` (default "auto") in CVarRegistry::Instance() (idempotent).
void RegisterEdramModeCVar();

[[nodiscard]] EdramModeOverride ParseEdramModeOverride(std::string_view value) noexcept;
[[nodiscard]] std::string_view EdramModeOverrideName(EdramModeOverride mode) noexcept;
[[nodiscard]] EdramModeOverride GetConfiguredEdramModeOverride() noexcept;

// Per-render-pass tier selection & transition result consumed by EdramManager / Wave 7B.
struct EdramTierDecision {
  EdramTier selected_tier = EdramTier::kTierA_NativeTBDR;
  EdramTier natural_tier = EdramTier::kTierA_NativeTBDR;
  EdramEscalationReason escalation_reason = EdramEscalationReason::kNone;
  EdramTierTransition transition = EdramTierTransition::kNone;
  EdramModeOverride mode_override = EdramModeOverride::kAuto;
  bool has_intrapass_aliasing = false;
  std::uint32_t sync_tile_count = 0U;
  std::uint32_t sync_tile_begin = 0U;
  std::uint32_t sync_tile_end = 0U;

  [[nodiscard]] constexpr bool operator==(const EdramTierDecision&) const noexcept = default;
};

struct EdramTierPolicyStats {
  EdramTrackerStats tracker{};
  std::uint64_t tier_a_passes = 0U;
  std::uint64_t tier_b_passes = 0U;
  std::uint64_t escalations_to_tier_b = 0U;
  std::uint64_t deescalations_to_tier_a = 0U;
  std::uint64_t tier_a_to_b_transitions = 0U;
  std::uint64_t tier_b_to_a_transitions = 0U;
  std::uint64_t tier_b_forced_by_cvar_passes = 0U;
  std::uint64_t tier_a_forced_by_cvar_passes = 0U;
  std::uint64_t clear_deescalation_events = 0U;
  std::uint32_t seen_escalation_reasons_mask = 0U;
  std::uint32_t last_escalation_reason_mask = 0U;
  std::array<std::uint64_t, edram_escalation_reason_bit_count> escalation_reason_counts{};

  [[nodiscard]] constexpr bool operator==(const EdramTierPolicyStats&) const noexcept = default;
};

// Tracks an active eDRAM surface span written inside an open attachmentless Tier-B ROV encoder.
// Same (edram_base, pitch_tiles, is_depth, is_64bpp) is pixel-coherent via
// [[raster_order_group(0)]]; disjoint tile intervals have zero byte overlap; overlapping tiles with
// a DIFFERENT mapping require closing and reopening the ROV encoder for a legal Metal 4.1
// kConsumerQueue barrier (CRIT-03: MTL4RenderCommandEncoder::barrierAfterEncoderStages forbids
// MTLStageFragment).
struct RovInPassSurfaceSpan {
  std::uint32_t edram_base = 0U;  // masked to [0, edram_tile_count)
  std::uint32_t tile_count = 0U;  // [0, edram_tile_count]
  std::uint32_t pitch_tiles = 0U;
  bool is_depth = false;
  bool is_64bpp = false;

  [[nodiscard]] constexpr bool SamePixelMapping(const RovInPassSurfaceSpan& other) const noexcept {
    return edram_base == other.edram_base && pitch_tiles == other.pitch_tiles &&
           is_depth == other.is_depth && is_64bpp == other.is_64bpp;
  }

  [[nodiscard]] constexpr bool operator==(const RovInPassSurfaceSpan&) const noexcept = default;
};

[[nodiscard]] RovInPassSurfaceSpan MakeRovInPassSurfaceSpan(
    const EdramSurfaceDesc& surface) noexcept;

[[nodiscard]] bool RovSpansAliasWithDifferentMapping(
    std::span<const RovInPassSurfaceSpan> written_spans,
    const RovInPassSurfaceSpan& incoming) noexcept;

// Pure C++23 Two-Tier 10 MiB eDRAM escalation & de-escalation state machine.
// Wraps EdramTileTracker (TileOwnership[2048]) + `gpu.edram_mode` override + cross-tier sync
// detection so EdramManager (Wave 7B) can promote passes to Tier-B ROV and de-escalate cleanly
// back to Tier-A Native TBDR after full/resolve clears.
class EdramTierPolicy {
 public:
  EdramTierPolicy() = default;

  void Reset() noexcept;

  // Non-mutating evaluation of `pass` under an explicit mode override or live `gpu.edram_mode`.
  // When `retain_tier_b_if_resident == true` under `EdramModeOverride::kAuto`, keeps the pass on
  // Tier-B ROV (e.g. live non-cleared 2x/4x MSAA surfaces already resident in Tier-B) WITHOUT
  // stamping `EdramEscalationReason::kForcedByProfile` or incrementing
  // `tier_b_forced_by_cvar_passes`.
  [[nodiscard]] EdramTierDecision EvaluateRenderPass(
      const EdramPassDesc& pass, EdramModeOverride mode_override,
      bool retain_tier_b_if_resident = false) const noexcept;
  [[nodiscard]] EdramTierDecision EvaluateRenderPass(const EdramPassDesc& pass) const noexcept;

  // Evaluates `pass`, commits updated TileOwnership[2048] residency for the selected tier, and
  // updates escalation/de-escalation telemetry.
  EdramTierDecision BeginRenderPass(const EdramPassDesc& pass, EdramModeOverride mode_override,
                                    bool retain_tier_b_if_resident = false) noexcept;
  EdramTierDecision BeginRenderPass(const EdramPassDesc& pass) noexcept;

  // Updates TileOwnership[2048] in-place for additional surfaces touched while continuing an
  // already-open attachmentless Tier-B ROV render encoder (no encoder break or pass-count
  // inflation).
  void RecordInPassRovSurfaceUsage(const EdramPassDesc& pass) noexcept;

  // Resets tile ownership to TileRole::kFree on full/partial/resolve clears so subsequent passes
  // de-escalate cleanly back to Tier-A Native TBDR.
  void NotifyClearTiles(std::uint32_t tile_begin, std::uint32_t tile_count) noexcept;
  void NotifyClearSurface(const EdramSurfaceDesc& surface) noexcept;
  void NotifyResolveClear(const EdramSurfaceDesc& surface) noexcept;
  void NotifyFullClear() noexcept;

  [[nodiscard]] EdramTileTracker& tile_tracker() noexcept { return tracker_; }
  [[nodiscard]] const EdramTileTracker& tile_tracker() const noexcept { return tracker_; }
  [[nodiscard]] EdramTier last_executed_tier() const noexcept { return last_executed_tier_; }
  [[nodiscard]] bool has_executed_pass() const noexcept { return has_executed_pass_; }
  [[nodiscard]] EdramTierPolicyStats Stats() const noexcept;

 private:
  EdramTileTracker tracker_{};
  EdramTierPolicyStats stats_{};
  EdramTier last_executed_tier_ = EdramTier::kTierA_NativeTBDR;
  bool has_executed_pass_ = false;
};

// =============================================================================
// Tier-B Bit-Exact ROV eDRAM Engine (Pure C++23 PIMPL — Zero Metal Headers)
// =============================================================================

enum class EdramRovExecutionMode : std::uint8_t {
  kAuto = 0U,       // Imageblock-cached for non-aliased RT0/RT1+Depth; Direct ROV otherwise
  kDirectRov = 1U,  // Always execute directly against 10 MiB buffer via raster_order_group(0)
  kImageblockCached = 2U,  // Prefer on-chip Imageblock Tile Load -> Frag -> Tile Store when legal
};

struct EdramRovConfig {
  // False (default production): MTLStorageModePrivate 10 MiB raw eDRAM buffer.
  // True (tests / diagnostics): MTLStorageModeShared for zero-copy CPU bit inspection.
  bool enable_cpu_readback = false;
  // Enable Apple Silicon on-chip Imageblock caching on non-aliased passes.
  bool prefer_imageblock_cache = true;
  // Automatically register `gpu.edram_mode` CVar on Initialize().
  bool register_edram_mode_cvar = true;
};

struct EdramRovVertexInput {
  std::array<float, 4U> position = {0.0F, 0.0F, 0.0F, 1.0F};
  std::array<float, 4U> color0 = {0.0F, 0.0F, 0.0F, 1.0F};
  std::array<float, 4U> color1 = {0.0F, 0.0F, 0.0F, 1.0F};
  std::array<float, 4U> color2 = {0.0F, 0.0F, 0.0F, 1.0F};
  std::array<float, 4U> color3 = {0.0F, 0.0F, 0.0F, 1.0F};
};

struct EdramRovRenderTargetState {
  bool active = false;
  std::uint32_t edram_base = 0U;
  std::uint32_t pitch_tiles = 0U;  // 0 => auto-derived from surface_width, msaa, bpp
  ColorRenderTargetFormat color_format = ColorRenderTargetFormat::k_8_8_8_8;
  std::uint8_t write_mask = 0xFU;
  bool blend_enabled = false;
  bool dual_source_enable = false;
  RovBlendFactor src_rgb = RovBlendFactor::kOne;
  RovBlendFactor dst_rgb = RovBlendFactor::kZero;
  BlendOp rgb_op = BlendOp::kAdd;
  RovBlendFactor src_alpha = RovBlendFactor::kOne;
  RovBlendFactor dst_alpha = RovBlendFactor::kZero;
  BlendOp alpha_op = BlendOp::kAdd;
  std::int32_t exp_bias = 0;
  std::uint32_t subtile_offset_x = 0U;
  std::uint32_t subtile_offset_y = 0U;

  void ConfigureFromRbBlendControl(RbBlendControl bc, bool dual_source = false) noexcept {
    blend_enabled = bc.IsBlendEnabled();
    dual_source_enable = dual_source;
    src_rgb = ToRovBlendFactor(bc.color_src_blend());
    dst_rgb = ToRovBlendFactor(bc.color_dest_blend());
    rgb_op = bc.color_comb_fcn();
    src_alpha = ToRovBlendFactor(bc.alpha_src_blend());
    dst_alpha = ToRovBlendFactor(bc.alpha_dest_blend());
    alpha_op = bc.alpha_comb_fcn();
  }
};

struct EdramRovDepthState {
  bool active = false;
  std::uint32_t edram_base = 0U;
  std::uint32_t pitch_tiles = 0U;  // 0 => auto-derived from surface_width, msaa
  DepthRenderTargetFormat depth_format = DepthRenderTargetFormat::kD24FS8;
  RbDepthControl depth_control{};
  RbStencilRefMask stencil_ref_mask{};
  RbStencilRefMask stencil_ref_mask_bf{};
  bool depth_bounds_enable = false;
  float depth_bounds_min = 0.0F;
  float depth_bounds_max = 1.0F;
  bool round_20e4_nearest_even = false;
  bool ps_export_z = false;
  std::uint32_t subtile_offset_x = 0U;
  std::uint32_t subtile_offset_y = 0U;

  // [P1-GPU-11] Raw Xenos PA_SU_POLY_OFFSET_{FRONT,BACK}_{SCALE,OFFSET} register state.
  // Scale values are in Xenos 1/16-pixel subpixel units and are normalized by 1/16 inside
  // NormalizeRovPolyOffset / BuildDrawParams to match edram_rov_om.metal dfdx/dfdy slope units.
  bool poly_offset_front_enable = false;
  bool poly_offset_back_enable = false;
  bool poly_offset_separate_back = false;
  float poly_offset_front_scale = 0.0F;
  float poly_offset_front_offset = 0.0F;
  float poly_offset_back_scale = 0.0F;
  float poly_offset_back_offset = 0.0F;
};

// Pure C++23 normalized polygon-offset state packed into shaders::EdramRovDrawParams by
// EdramRovEngine::EncodeRovDraw (matches shaders/edram/edram_rov_om.metal).
struct EdramRovNormalizedPolyOffset {
  std::uint32_t depth_flags = 0U;
  float scale = 0.0F;
  float offset = 0.0F;
  std::uint32_t back_packed_half2 = 0U;

  [[nodiscard]] constexpr bool operator==(const EdramRovNormalizedPolyOffset&) const noexcept =
      default;
};

// Normalizes raw Xenos PA_SU_POLY_OFFSET_* fields on EdramRovDepthState (applying the exact 1/16
// PA_SU subpixel slope divisor and NaN/Inf sanitization) into ROV shader parameter layout.
[[nodiscard]] EdramRovNormalizedPolyOffset NormalizeRovPolyOffset(
    const EdramRovDepthState& depth) noexcept;

struct EdramRovDrawRequest {
  std::uint32_t surface_width = 80U;
  std::uint32_t surface_height = 16U;
  MsaaSamples msaa_samples = MsaaSamples::k1X;
  EdramRovExecutionMode execution_mode = EdramRovExecutionMode::kAuto;

  std::array<EdramRovRenderTargetState, 4U> rt{};
  EdramRovDepthState depth{};

  RbColorControl color_control{};
  float alpha_ref = 0.0F;
  std::uint32_t alpha_to_mask_offsets = 0xE4U;  // 2x2 offsets: (0, 1, 2, 3)
  bool use_dither_a2c = false;
  std::array<float, 4U> blend_constant = {0.0F, 0.0F, 0.0F, 0.0F};

  std::int32_t window_offset_x = 0;
  std::int32_t window_offset_y = 0;
  bool scissor_enable = false;
  std::uint32_t scissor_left = 0U;
  std::uint32_t scissor_top = 0U;
  std::uint32_t scissor_right = 0U;
  std::uint32_t scissor_bottom = 0U;

  CullMode cull_mode = CullMode::kNone;
  bool front_face_cw = false;
  bool fullscreen_triangle = false;
  bool skip_tile_load = false;

  // Triangle-list vertex payload (must contain >= 1 vertex when fullscreen_triangle == true,
  // or >= 3 vertices for explicit triangle draws).
  std::span<const EdramRovVertexInput> vertices{};
};

// Function-constant specialization key for Apple Silicon on-chip Imageblock ROV fragment shaders
// (`edram_rov_om_imageblock_1x_spec_fragment` / `edram_rov_om_imageblock_msaa_spec_fragment`).
// Maps 1:1 onto MTLFunctionConstantValues indices [0..7] (MTLDataTypeUInt) defined in
// shaders/edram/edram_rov_types.h so the AGX compiler dead-code-eliminates unused RT formats,
// blend switches, depth/stencil paths, and dead interpolators.
struct EdramRovImageblockSpecKey {
  static constexpr std::uint32_t k_attachment_inactive = 0xFFU;
  static constexpr std::uint32_t k_feat_depth_bounds = 1U << 0U;
  static constexpr std::uint32_t k_feat_round_20e4_ne = 1U << 1U;
  static constexpr std::uint32_t k_feat_scissor = 1U << 2U;
  static constexpr std::uint32_t k_feat_window_offset = 1U << 3U;
  static constexpr std::uint32_t k_feat_rt0_exp_bias = 1U << 4U;
  static constexpr std::uint32_t k_feat_use_dither_a2c = 1U << 5U;

  std::uint8_t sample_count = 1U;
  std::uint32_t rt0_format = k_attachment_inactive;
  std::uint32_t rt1_format = k_attachment_inactive;
  std::uint32_t rt0_blend_control = 0U;
  std::uint32_t rt0_write_mask = 0xFU;
  std::uint32_t depth_format = k_attachment_inactive;
  std::uint32_t depth_control = 0U;
  std::uint32_t color_control = 0U;
  std::uint32_t feature_flags = 0U;

  [[nodiscard]] constexpr std::array<std::uint32_t, 8U> FunctionConstantValues() const noexcept {
    return {
        rt0_format,   rt1_format,    rt0_blend_control, rt0_write_mask,
        depth_format, depth_control, color_control,     feature_flags,
    };
  }

  [[nodiscard]] constexpr bool operator==(const EdramRovImageblockSpecKey&) const noexcept =
      default;
};

[[nodiscard]] EdramRovImageblockSpecKey BuildImageblockSpecKey(
    const EdramRovDrawRequest& request) noexcept;

struct EdramRovClearRequest {
  std::uint32_t rect_x = 0U;
  std::uint32_t rect_y = 0U;
  std::uint32_t rect_width = 0U;
  std::uint32_t rect_height = 0U;
  MsaaSamples msaa_samples = MsaaSamples::k1X;

  bool clear_color = false;
  std::uint32_t color_edram_base = 0U;
  std::uint32_t color_pitch_tiles = 0U;  // 0 => auto-derived from rect_x + rect_width
  ColorRenderTargetFormat color_format = ColorRenderTargetFormat::k_8_8_8_8;
  std::uint8_t color_write_mask = 0xFU;
  std::array<float, 4U> clear_color_value = {0.0F, 0.0F, 0.0F, 0.0F};
  bool use_raw_color_words = false;
  std::uint32_t raw_color_lo = 0U;
  std::uint32_t raw_color_hi = 0U;
  std::uint32_t color_subtile_x = 0U;
  std::uint32_t color_subtile_y = 0U;

  bool clear_depth = false;
  bool clear_stencil = false;
  std::uint32_t depth_edram_base = 0U;
  std::uint32_t depth_pitch_tiles = 0U;  // 0 => auto-derived from rect_x + rect_width
  DepthRenderTargetFormat depth_format = DepthRenderTargetFormat::kD24FS8;
  float clear_depth_value = 0.0F;
  std::uint8_t clear_stencil_value = 0U;
  bool use_raw_depth_word = false;
  std::uint32_t raw_depth_word = 0U;
  std::uint32_t depth_subtile_x = 0U;
  std::uint32_t depth_subtile_y = 0U;
};

struct EdramRovColorResolveRequest {
  std::uint32_t edram_base = 0U;
  std::uint32_t edram_pitch_tiles = 0U;  // 0 => auto-derived from rect_x + rect_width
  ColorRenderTargetFormat src_rt_format = ColorRenderTargetFormat::k_8_8_8_8;
  MsaaSamples msaa_samples = MsaaSamples::k1X;

  std::uint32_t dest_base_bytes = 0U;
  std::uint32_t dest_pitch_pixels = 0U;
  std::uint32_t rect_x = 0U;
  std::uint32_t rect_y = 0U;
  std::uint32_t rect_width = 0U;
  std::uint32_t rect_height = 0U;
  std::uint32_t dest_offset_x = 0U;
  std::uint32_t dest_offset_y = 0U;

  ColorFormat dest_format = ColorFormat::k_8_8_8_8;
  Endian endian = Endian::kNone;
  CopySampleSelect sample_select = CopySampleSelect::kAverage4Samples;
  std::int32_t exp_bias = 0;

  bool dest_tiled = false;
  bool dest_swap_rb = false;
  bool src_pwl_gamma = false;
  bool dst_pwl_gamma = false;
  bool signed_dest = false;
  bool edram_expand_32 = false;
  bool integer_dest = false;
  bool raw_copy = false;  // Copy exact 32b/64b eDRAM sample words without format conversion

  bool clear_edram_after_resolve = false;
  std::uint8_t clear_write_mask = 0xFU;
  std::array<float, 4U> clear_color = {0.0F, 0.0F, 0.0F, 0.0F};
  std::uint32_t subtile_offset_x = 0U;
  std::uint32_t subtile_offset_y = 0U;
};

struct EdramRovDepthTransferRequest {
  std::uint32_t edram_base = 0U;
  std::uint32_t edram_pitch_tiles = 0U;  // 0 => auto-derived from rect_x + rect_width
  MsaaSamples msaa_samples = MsaaSamples::k1X;
  DepthRenderTargetFormat depth_format = DepthRenderTargetFormat::kD24FS8;

  std::uint32_t guest_base_bytes = 0U;
  std::uint32_t guest_pitch_pixels = 0U;
  std::uint32_t rect_x = 0U;
  std::uint32_t rect_y = 0U;
  std::uint32_t rect_width = 0U;
  std::uint32_t rect_height = 0U;
  std::uint32_t guest_offset_x = 0U;
  std::uint32_t guest_offset_y = 0U;

  Endian endian = Endian::kNone;
  CopySampleSelect sample_select = CopySampleSelect::kSample0;
  bool guest_tiled = false;
  bool include_stencil = true;
  bool clear_after_resolve = false;
  std::uint32_t clear_depth_word = 0U;
  bool write_all_msaa_samples = true;
  std::uint32_t subtile_offset_x = 0U;
  std::uint32_t subtile_offset_y = 0U;
};

struct EdramRovColorUploadRequest {
  std::uint32_t edram_base = 0U;
  std::uint32_t edram_pitch_tiles = 0U;  // 0 => auto-derived from rect_x + rect_width
  ColorRenderTargetFormat dst_rt_format = ColorRenderTargetFormat::k_8_8_8_8;
  MsaaSamples msaa_samples = MsaaSamples::k1X;

  std::uint32_t guest_base_bytes = 0U;
  std::uint32_t guest_pitch_pixels = 0U;
  std::uint32_t rect_x = 0U;
  std::uint32_t rect_y = 0U;
  std::uint32_t rect_width = 0U;
  std::uint32_t rect_height = 0U;
  std::uint32_t guest_offset_x = 0U;
  std::uint32_t guest_offset_y = 0U;

  ColorFormat src_format = ColorFormat::k_8_8_8_8;
  Endian endian = Endian::kNone;
  bool guest_tiled = false;
  bool swap_rb = false;
  bool raw_copy = false;
  bool signed_src = false;
  bool write_all_msaa_samples = true;
  std::uint32_t sample_index = 0U;
  std::uint32_t subtile_offset_x = 0U;
  std::uint32_t subtile_offset_y = 0U;
};

struct EdramRovStats {
  std::uint64_t draws_encoded = 0U;
  std::uint64_t direct_rov_draws = 0U;
  std::uint64_t imageblock_rov_draws = 0U;
  std::uint64_t passes_begun = 0U;
  std::uint64_t imageblock_cached_passes = 0U;
  std::uint64_t direct_rov_passes = 0U;
  std::uint64_t clears_encoded = 0U;
  std::uint64_t color_resolves_encoded = 0U;
  std::uint64_t depth_resolves_encoded = 0U;
  std::uint64_t color_uploads_encoded = 0U;
  std::uint64_t depth_uploads_encoded = 0U;
  std::uint64_t tier_transition_barriers = 0U;
  std::uint64_t pso_compilations = 0U;
  std::uint64_t specialized_imageblock_pso_compilations = 0U;
  std::uint64_t specialized_imageblock_draws = 0U;
  std::uint32_t last_imageblock_tile_width = 0U;
  std::uint32_t last_imageblock_tile_height = 0U;
  bool last_draw_used_imageblock = false;

  [[nodiscard]] constexpr bool operator==(const EdramRovStats&) const noexcept = default;
};

// Returns the MSL 4.1 source text of shaders/edram/edram_rov_om.metal (cached on first read;
// empty view if shader source file cannot be located on disk).
[[nodiscard]] std::string_view EdramRovMslSource() noexcept;

// Phase 7 Tier-B Bit-Exact ROV eDRAM Engine:
// - Allocates a single 10 MiB (2,048 x 5,120 B = 10,485,760 B) raw eDRAM MTLBuffer registered
//   in Metal4Context's persistent MTLResidencySet.
// - Executes bit-exact MSL 4.1 software Output-Merger via Apple Silicon Raster Order Groups
//   ([[raster_order_group(0)]]) and on-chip Imageblocks (Tile Load -> Frag -> Tile Store).
// - Models exact 80x16 sample tile addressing (1x/2x/4x MSAA, 32/64bpp), depth column swap
//   (0..39 <-> 40..79), 7e3 FP10 HDR, 20e4 reversed-Z + depth bounds, 4-segment PWL gamma,
//   signed 16-bit EXPAND, per-MRT write masks, alpha-to-coverage, and dual-source blending.
class EdramRovEngine {
 public:
  static constexpr std::size_t k_raw_edram_size_bytes = edram_size_bytes;  // 10,485,760 B

  struct Impl;

  EdramRovEngine();
  ~EdramRovEngine();

  EdramRovEngine(const EdramRovEngine&) = delete;
  EdramRovEngine& operator=(const EdramRovEngine&) = delete;
  EdramRovEngine(EdramRovEngine&&) = delete;
  EdramRovEngine& operator=(EdramRovEngine&&) = delete;

  [[nodiscard]] bool Initialize(Metal4Context& context, Metal4BarrierTracker& barrier_tracker,
                                const EdramRovConfig& config = {},
                                xello::memory::Memory* memory = nullptr);
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept;
  void AttachTextureCache(TextureCache* texture_cache) noexcept;

  // 10 MiB raw eDRAM buffer accessors.
  [[nodiscard]] std::uint64_t raw_edram_buffer_gpu_address() const noexcept;
  [[nodiscard]] std::size_t raw_edram_size_bytes() const noexcept;
  [[nodiscard]] const std::uint32_t* raw_edram_cpu_ptr() const noexcept;

  // CPU inspection helpers (valid when EdramRovConfig::enable_cpu_readback == true & GPU idle).
  [[nodiscard]] std::uint32_t ReadRawEdramWord(std::uint32_t byte_offset) const noexcept;
  [[nodiscard]] bool ReadRawEdramWords(std::uint32_t byte_offset,
                                       std::span<std::uint32_t> dst) const noexcept;
  [[nodiscard]] bool WriteRawEdramWords(std::uint32_t byte_offset,
                                        std::span<const std::uint32_t> src) noexcept;

  // Multi-draw Tier-B ROV render pass lifecycle (batches draws inside one MTL4RenderCommandEncoder
  // and keeps on-chip Imageblock data in Apple Silicon Tile Memory across all draws in the pass).
  [[nodiscard]] bool BeginRovRenderPass(const EdramRovDrawRequest& pass_setup);
  void EndRovRenderPass();
  [[nodiscard]] bool IsRovRenderPassActive() const noexcept;

  // Encodes a Tier-B ROV draw. If a ROV render pass is active, encodes directly into it; otherwise
  // opens and closes a self-contained ROV render pass automatically.
  [[nodiscard]] bool EncodeRovDraw(const EdramRovDrawRequest& request);

  // Unified MTL4ComputeCommandEncoder operations on the 10 MiB raw eDRAM buffer.
  // Caller must NOT have an active ROV render pass open (if open, it is closed automatically).
  [[nodiscard]] bool EncodeRovClear(const EdramRovClearRequest& request);
  [[nodiscard]] bool EncodeRovResolveColorToGuest(const EdramRovColorResolveRequest& request);
  [[nodiscard]] bool EncodeRovResolveDepthToGuest(const EdramRovDepthTransferRequest& request);
  [[nodiscard]] bool EncodeRovUploadColorFromGuest(const EdramRovColorUploadRequest& request);
  [[nodiscard]] bool EncodeRovUploadDepthFromGuest(const EdramRovDepthTransferRequest& request);

  // Records & plans an explicit MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias
  // barrier across Tier-A <-> Tier-B transitions via Metal4BarrierTracker.
  // If a ROV render pass is active, emits directly on the active encoder; otherwise arms
  // Metal4BarrierTracker so the next encoder emits the exact Device|ResourceAlias barrier.
  [[nodiscard]] BarrierRecord RecordTierTransitionBarrier(EdramTier from_tier, EdramTier to_tier,
                                                          GpuStage producer_stage,
                                                          GpuStage consumer_stage) noexcept;

  // Returns true when `request` has no intra-pass tile overlap and fits within the 16 B/sample
  // on-chip Apple Silicon Imageblock cache (RT0 32/64bpp + RT1 32bpp + Depth/Stencil).
  [[nodiscard]] static bool CanUseImageblockCache(const EdramRovDrawRequest& request) noexcept;

  // Automatic Tier-A <-> Tier-B escalation policy & telemetry accessors.
  [[nodiscard]] EdramTierPolicy& tier_policy() noexcept;
  [[nodiscard]] const EdramTierPolicy& tier_policy() const noexcept;
  [[nodiscard]] EdramRovStats Stats() const noexcept;
  void ResetStats() noexcept;

  // Internal PIMPL accessor for sibling Obj-C++23 translation units in src/gpu/metal4/.
  [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }
  [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace xello::gpu::metal4
