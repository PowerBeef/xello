// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/common/command_processor.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/xenos.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace xello::memory {
class Memory;
}  // namespace xello::memory

namespace xello::gpu::metal4 {

class Metal4Context;
class TextureCache;

// Exact Xenos R500 / Adreno a2xx Primitive Assembly Polygon-Offset register indices (IEEE float32).
inline constexpr std::uint32_t k_reg_pa_su_poly_offset_front_scale = 0x2380U;
inline constexpr std::uint32_t k_reg_pa_su_poly_offset_front_offset = 0x2381U;
inline constexpr std::uint32_t k_reg_pa_su_poly_offset_back_scale = 0x2382U;
inline constexpr std::uint32_t k_reg_pa_su_poly_offset_back_offset = 0x2383U;

// P0-7: Tier-A hardware decal depth-bias parameters mapped from Xenos PA_SU_POLY_OFFSET_*
// registers, PA_SU_SC_MODE_CNTL, and RB_DEPTH_INFO (D24S8 / D24FS8 20e4) onto Metal's
// MTL4RenderCommandEncoder::setDepthBias:slopeScale:clamp: (Depth32Float_Stencil8).
struct TierADepthBiasParams {
  bool enabled = false;
  bool using_back_face = false;
  bool reversed_z = false;
  DepthRenderTargetFormat depth_format = DepthRenderTargetFormat::kD24S8;
  float depth_bias = 0.0F;
  float slope_scale = 0.0F;
  float clamp = 0.0F;

  [[nodiscard]] constexpr bool operator==(const TierADepthBiasParams&) const noexcept = default;
};

// Pure C++23 helper computing exact Tier-A hardware depth bias parameters for Metal's
// Depth32Float_Stencil8 attachment from Xenos GPU register state (safe to invoke headlessly).
[[nodiscard]] TierADepthBiasParams ComputeTierADepthBias(const RegisterFile& regs) noexcept;

// Configuration for the 10 MiB Xenos eDRAM Two-Tier (Tier-A TBDR + Tier-B ROV) engine.
struct EdramManagerConfig {
  bool prefer_memoryless_transient = true;
  bool force_tier_b_telemetry = false;
  std::uint32_t max_cached_surfaces = 64U;
  std::uint64_t max_private_resident_bytes = 384ULL * 1024ULL * 1024ULL;
};

// Render pass configuration evaluated once per Xenos render-pass boundary.
struct EdramRenderPassRequest {
  EdramPassDesc pass_desc{};
  std::uint32_t width = 1280U;
  std::uint32_t height = 720U;
  MsaaSamples msaa_samples = MsaaSamples::k1X;
  bool transient_color = false;  // True -> MTLStorageModeMemoryless (0 B resident RAM)
  bool transient_depth = true;   // True -> MTLStorageModeMemoryless (0 B resident RAM)
  std::array<bool, 4U> clear_color = {true, false, false, false};
  std::array<bool, 4U> clear_color_already_in_rov = {false, false, false, false};
  std::array<std::array<float, 4U>, 4U> clear_color_values = {{
      {0.0F, 0.0F, 0.0F, 1.0F},
      {0.0F, 0.0F, 0.0F, 1.0F},
      {0.0F, 0.0F, 0.0F, 1.0F},
      {0.0F, 0.0F, 0.0F, 1.0F},
  }};
  bool clear_depth = true;
  bool clear_depth_already_in_rov = false;
  float clear_depth_value = 1.0F;
  bool clear_stencil = true;
  std::uint8_t clear_stencil_value = 0U;
  bool enable_depth_stencil = true;
  bool enable_multisample_resolve_target = false;
  bool force_tier_a = false;  // True -> force Tier-A TBDR (e.g. mesh/tess passes)
  bool force_tier_b = false;  // True -> force Tier-B ROV (e.g. cross-role pending clear aliasing)
};

// Resolved metadata for the active prepared render pass.
struct EdramActivePassInfo {
  EdramTier evaluated_tier = EdramTier::kTierA_NativeTBDR;
  EdramTier executed_tier = EdramTier::kTierA_NativeTBDR;
  EdramEscalationReason escalation_reason = EdramEscalationReason::kNone;
  EdramTierTransition tier_transition = EdramTierTransition::kNone;
  BarrierRecord tier_transition_barrier{};
  std::uint32_t sync_tile_count = 0U;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  std::uint8_t sample_count = 1U;
  std::uint8_t color_target_mask = 0x1U;
  std::array<ColorRenderTargetFormat, 4U> color_formats = {
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
  };
  DepthRenderTargetFormat depth_format = DepthRenderTargetFormat::kD24S8;
  bool color_is_memoryless = false;
  bool depth_is_memoryless = false;
  std::uint64_t memoryless_allocated_bytes = 0U;
};

// Parameters for on-chip Tile Shader MSAA color resolve directly into zero-copy guestRAMBuffer.
struct EdramColorResolveRequest {
  std::uint32_t rt_index = 0U;
  std::uint32_t dest_base_bytes = 0U;
  std::uint32_t dest_pitch_pixels = 0U;
  std::uint32_t rect_x = 0U;
  std::uint32_t rect_y = 0U;
  std::uint32_t rect_width = 0U;
  std::uint32_t rect_height = 0U;
  std::uint32_t dest_offset_x = 0U;
  std::uint32_t dest_offset_y = 0U;
  ColorFormat dest_format = ColorFormat::k_8_8_8_8;
  ColorRenderTargetFormat src_rt_format = ColorRenderTargetFormat::k_8_8_8_8;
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
  bool clear_edram_after_resolve = false;
  std::uint8_t clear_write_mask = 0xFU;
  std::array<float, 4U> clear_color = {0.0F, 0.0F, 0.0F, 0.0F};
};

// Parameters for unified MTL4ComputeCommandEncoder depth resolve/upload (D24FS8 20e4 & D24S8).
struct EdramDepthTransferRequest {
  std::uint32_t edram_base = 0U;
  std::uint32_t guest_base_bytes = 0U;
  std::uint32_t guest_pitch_pixels = 0U;
  std::uint32_t rect_x = 0U;
  std::uint32_t rect_y = 0U;
  std::uint32_t rect_width = 0U;
  std::uint32_t rect_height = 0U;
  std::uint32_t guest_offset_x = 0U;
  std::uint32_t guest_offset_y = 0U;
  MsaaSamples msaa_samples = MsaaSamples::k1X;
  DepthRenderTargetFormat depth_format = DepthRenderTargetFormat::kD24FS8;
  Endian endian = Endian::kNone;
  CopySampleSelect sample_select = CopySampleSelect::kSample0;
  bool guest_tiled = false;
  bool include_stencil = true;
  bool clear_after_resolve = false;
  float clear_depth_value = 1.0F;
  std::uint8_t clear_stencil_value = 0U;
};

// Telemetry counters for Two-Tier 10 MiB eDRAM (Tier-A Native TBDR + Tier-B Bit-Exact ROV).
struct EdramManagerStats {
  EdramTrackerStats tracker{};
  std::uint64_t tier_a_passes = 0U;
  std::uint64_t tier_b_passes = 0U;
  std::uint64_t tier_escalations = 0U;
  std::uint64_t tier_deescalations = 0U;
  std::uint64_t tier_a_to_b_materializations = 0U;
  std::uint64_t tier_b_to_a_unpacks = 0U;
  std::uint64_t tier_transition_barriers = 0U;
  std::uint64_t tier_b_escalation_candidates = 0U;
  std::uint32_t seen_escalation_reasons_mask = 0U;
  std::uint64_t memoryless_color_allocations = 0U;
  std::uint64_t memoryless_depth_allocations = 0U;
  std::uint64_t memoryless_resident_bytes = 0U;
  std::uint64_t private_color_allocations = 0U;
  std::uint64_t private_depth_allocations = 0U;
  std::uint64_t private_resident_bytes = 0U;
  std::uint64_t surface_evictions = 0U;
  std::uint64_t staging_buffer_bytes = 0U;
  std::uint64_t staging_trims = 0U;
  std::uint64_t tile_resolves_dispatched = 0U;
  std::uint64_t depth_resolves_dispatched = 0U;
  std::uint64_t depth_uploads_dispatched = 0U;
  std::uint64_t msaa_custom_position_passes = 0U;
  std::uint64_t depth_bounds_applications = 0U;
  std::uint64_t depth_bias_applications = 0U;
  std::uint64_t tile_pso_compilations = 0U;
  std::uint64_t compute_pso_compilations = 0U;

  [[nodiscard]] constexpr bool operator==(const EdramManagerStats&) const noexcept = default;
};

using EdramStats = EdramManagerStats;

// 10 MiB Xenos eDRAM Tier-A Native TBDR Engine:
// - Owns 2,048-tile EdramTileTracker (logging Tier-B ROV escalation candidates for Phase 7).
// - Uses MTLStorageModeMemoryless (0 B resident RAM) for transient single-pass MSAA color/depth
//   and MTLStorageModePrivate + MTLTextureCompressionTypeLossless for persistent eDRAM surfaces.
// - Applies exact Xenos 1x/2x/4x MSAA sample positions via setSamplePositions:count:.
// - Maps 7e3 / 16_EXPAND / PWL -> RGBA16Float and D24S8 / D24FS8 (20e4) -> Depth32Float_Stencil8.
// - Executes on-chip Tile Shader color resolves (MTL4TileRenderPipelineDescriptor) and unified
//   MTL4ComputeCommandEncoder depth resolve/upload directly with zero-copy guestRAMBuffer.
// Pure C++23 PIMPL header: zero Metal/Obj-C types leak to C++ callers.
class EdramManager {
 public:
  struct Impl;

  EdramManager();
  ~EdramManager();

  EdramManager(const EdramManager&) = delete;
  EdramManager& operator=(const EdramManager&) = delete;
  EdramManager(EdramManager&&) = delete;
  EdramManager& operator=(EdramManager&&) = delete;

  [[nodiscard]] bool Initialize(Metal4Context* context, xello::memory::Memory* memory = nullptr,
                                const EdramManagerConfig& config = {});
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept;

  // Attaches the live Tier-B EdramRovEngine and Metal4BarrierTracker so PrepareRenderPass()
  // executes real Tier-A <-> Tier-B escalations, tile materializations/unpacks, and explicit
  // MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias barriers.
  void AttachRovEngine(EdramRovEngine* rov_engine,
                       Metal4BarrierTracker* barrier_tracker = nullptr) noexcept;
  void AttachTextureCache(TextureCache* texture_cache) noexcept;
  [[nodiscard]] EdramRovEngine* rov_engine() noexcept;
  [[nodiscard]] const EdramRovEngine* rov_engine() const noexcept;
  [[nodiscard]] EdramTierPolicy& tier_policy() noexcept;
  [[nodiscard]] const EdramTierPolicy& tier_policy() const noexcept;

  // Evaluates EdramTileTracker, allocates/acquires Memoryless or Private+Lossless attachments,
  // configures exact Xenos MSAA sample positions, and prepares the MTL4RenderPassDescriptor.
  [[nodiscard]] bool PrepareRenderPass(const EdramRenderPassRequest& request,
                                       EdramActivePassInfo* out_info = nullptr);

  // Returns metadata for the most recently prepared render pass.
  [[nodiscard]] EdramActivePassInfo ActivePassInfo() const noexcept;
  [[nodiscard]] bool HasActiveColorAttachment(std::uint32_t rt_index) const noexcept;
  [[nodiscard]] bool HasActiveDepthAttachment() const noexcept;

  // Resets tile ownership for cleared/resolved tiles so subsequent passes stay on Tier-A TBDR.
  void ClearSurface(const EdramSurfaceDesc& surface) noexcept;
  void ClearTiles(std::uint32_t tile_begin, std::uint32_t tile_count) noexcept;
  void ResetTileTracker() noexcept;

  // Materializes all live persistent Tier-A eDRAM attachments (including 20e4 depth with the
  // exact Xenos 0..39 <-> 40..79 column swap) into the 10 MiB Tier-B ROV raw eDRAM buffer so a
  // cross-role resolve (e.g. resolving Tier-A depth tiles as color) reads bit-exact tile bytes.
  // Caller must NOT have an active MTL4RenderCommandEncoder open.
  [[nodiscard]] bool MaterializeLiveTierAToRovForResolve();

  // Dispatches unified MTL4ComputeCommandEncoder depth resolve (Depth32Float_Stencil8 -> Guest RAM
  // D24FS8 20e4 / D24S8). Caller must NOT have an active MTL4RenderCommandEncoder open.
  [[nodiscard]] bool ResolveDepthToGuestRam(const EdramDepthTransferRequest& request,
                                            Metal4BarrierTracker* barrier_tracker);

  // Performs a rect-bounded depth+stencil clear on the persistent Tier-A Depth32Float_Stencil8
  // surface at `edram_base`, preserving all surrounding depth/stencil pixels outside the rect.
  // Caller must NOT have an active MTL4RenderCommandEncoder open.
  [[nodiscard]] bool ClearDepthRect(std::uint32_t edram_base, MsaaSamples msaa_samples,
                                    std::uint32_t rect_x, std::uint32_t rect_y,
                                    std::uint32_t rect_width, std::uint32_t rect_height,
                                    float clear_depth_value, std::uint8_t clear_stencil_value,
                                    Metal4BarrierTracker* barrier_tracker);

  // Dispatches unified MTL4ComputeCommandEncoder depth upload (Guest RAM D24FS8 20e4 / D24S8 ->
  // persistent Depth32Float_Stencil8 eDRAM texture). Caller must NOT have a render encoder open.
  [[nodiscard]] bool UploadDepthFromGuestRam(const EdramDepthTransferRequest& request,
                                             std::uint32_t target_width,
                                             std::uint32_t target_height,
                                             Metal4BarrierTracker* barrier_tracker);

  // Translates Xenos PM4 ResolveInfo into EdramColorResolveRequest / EdramDepthTransferRequest.
  [[nodiscard]] static EdramColorResolveRequest BuildColorResolveRequest(
      const ResolveInfo& info, std::uint32_t rt_width, std::uint32_t rt_height) noexcept;
  [[nodiscard]] static EdramDepthTransferRequest BuildDepthResolveRequest(
      const ResolveInfo& info, std::uint32_t rt_width, std::uint32_t rt_height) noexcept;

  // Converts MsaaSamples enum to numeric sample count (1, 2, or 4).
  [[nodiscard]] static constexpr std::uint8_t MsaaSampleCount(MsaaSamples msaa) noexcept {
    switch (msaa) {
      case MsaaSamples::k1X:
        return 1U;
      case MsaaSamples::k2X:
        return 2U;
      case MsaaSamples::k4X:
        return 4U;
    }
    return 1U;
  }

  // Evaluates the exact Two-Tier execution tier `PrepareRenderPass` would choose without mutating
  // tile ownership or stats.
  [[nodiscard]] EdramTier PredictRenderPassTier(const EdramPassDesc& pass_desc,
                                                MsaaSamples msaa_samples,
                                                bool force_tier_a = false) const noexcept;

  // Returns true iff any live persistent Tier-A eDRAM surface overlaps an active non-cleared
  // surface in `pass_desc` (meaning Tier-A -> Tier-B compute materialization is required before
  // touching those tiles in Tier-B ROV).
  [[nodiscard]] bool HasOverlappingLiveTierASurfaces(const EdramPassDesc& pass_desc) const noexcept;

  // Commits newly touched surface tiles into EdramTileTracker as Tier-B ROV and invalidates any
  // Tier-A tile ownership markers while keeping the open attachmentless ROV encoder alive.
  void RecordInPassRovSurfaceUsage(const EdramPassDesc& pass_desc) noexcept;

  // Returns the live uncleared height (in pixels) of an existing Tier-A eDRAM surface at
  // `edram_base` matching `(is_depth, pitch_pixels, msaa_samples)`, or 0 if none is resident.
  [[nodiscard]] std::uint32_t LiveTierASurfaceHeight(std::uint32_t edram_base, bool is_depth,
                                                     std::uint32_t pitch_pixels,
                                                     MsaaSamples msaa_samples) const noexcept;

  // Direct ownership tracker & residency footprint accessors.
  [[nodiscard]] EdramTileTracker& tile_tracker() noexcept;
  [[nodiscard]] const EdramTileTracker& tile_tracker() const noexcept;
  [[nodiscard]] std::uint64_t MemorylessResidentBytes() const noexcept;
  [[nodiscard]] std::uint64_t PrivateResidentBytes() const noexcept;
  [[nodiscard]] std::uint64_t StagingBufferBytes() const noexcept;
  [[nodiscard]] EdramManagerStats Stats() const noexcept;
  void ResetStats() noexcept;

  // Internal PIMPL accessor for sibling Obj-C++23 translation units in src/gpu/metal4/.
  [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }
  [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }

 private:
  std::unique_ptr<Impl> impl_;
};

// Pure C++23 render-pass continuation decision model shared by
// Metal4GraphicsSystem::Impl::RenderPassConfigMatchesActive and headless unit tests.
struct RenderPassContinuationState {
  bool active_pass_is_rov = false;
  bool active_pass_depth_active = false;
  std::uint8_t active_sample_count = 1U;
  std::uint8_t active_color_mask = 0U;
  std::uint32_t active_pitch_px = 0U;
  std::uint32_t active_edram_height = 0U;
  std::uint32_t active_canvas_width = 0U;
  std::uint32_t active_canvas_height = 0U;
  std::array<std::uint32_t, 4U> active_color_bases{};
  std::array<ColorRenderTargetFormat, 4U> active_color_formats{};
  std::uint32_t active_depth_base = 0U;
  DepthRenderTargetFormat active_depth_format = DepthRenderTargetFormat::kD24S8;
};

struct RenderPassContinuationRequest {
  bool is_fast_clear_remap = false;
  bool has_active_ps = true;
  bool depth_active = false;
  bool dual_source_mrt_conflict = false;
  bool rov_enabled = true;
  bool has_pending_clear_conflict = false;
  bool has_overlapping_live_tier_a = false;
  bool has_rov_in_pass_layout_alias = false;
  std::uint8_t req_samples = 1U;
  std::uint8_t color_mask = 0U;
  std::uint32_t eff_pitch_px = 0U;
  std::uint32_t eff_edram_height = 0U;
  std::uint32_t req_canvas_width = 0U;
  std::uint32_t req_canvas_height = 0U;
  std::array<std::uint32_t, 4U> color_bases{};
  std::array<ColorRenderTargetFormat, 4U> color_formats{};
  std::uint32_t depth_base = 0U;
  DepthRenderTargetFormat depth_format = DepthRenderTargetFormat::kD24S8;
  EdramModeOverride mode_override = EdramModeOverride::kAuto;
};

[[nodiscard]] bool CanContinueActiveRenderPass(const RenderPassContinuationState& active,
                                               const RenderPassContinuationRequest& req) noexcept;

}  // namespace xello::gpu::metal4
